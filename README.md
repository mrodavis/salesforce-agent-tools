# salesforce-agent-tools

Salesforce tools for an AI agent, on LangGraph and Amazon Bedrock. The agent looks up accounts, opportunities and cases, answers with citations to the records it read, and can propose two kinds of change: a follow-up task, or a case status or priority update. Code checks every proposal against policy, and a person approves before anything is written.

It runs end to end with no Salesforce account and no AWS account: a local mock org speaks Salesforce's REST API, and a scripted stand-in replaces the model in tests and CI.

```
request ─► agent ⇄ tools (read-only) ─► answer ─► policy ─► approval (interrupt) ─► apply
             │        │                              │           │ reject ─► end
             │        └ API limit / org down ─► stop  └ nothing to write ─► end
             └ step budget spent ─► answer
```

## What it handles

| Concern | How |
|---|---|
| **Auth** | OAuth 2.0 client credentials (an External Client App running as an integration user) or JWT bearer (RS256 assertion, 3-minute expiry; the app holds only the certificate). Tokens only travel over HTTPS and never appear in logs or reprs. |
| **SOQL injection** | The model never writes SOQL. Tools take typed arguments, and one builder emits queries over an allowlist of objects and fields, with every value escaped using Salesforce's escape sequences (plus `_` and `%` inside LIKE). Record IDs are checked for format, key prefix and the 18-character checksum. |
| **Paging** | Queries follow `nextRecordsUrl` until `done`, with a cap on total records. |
| **API limits** | Every response's `Sforce-Limit-Info` header is read. The client stops when 5% or less of the org's daily allowance remains, because other integrations share it. `REQUEST_LIMIT_EXCEEDED` stops the run instead of retrying. |
| **Transient failures** | 502/503/504, `UNABLE_TO_LOCK_ROW` and network errors are retried with backoff. `INVALID_SESSION_ID` gets one new token, then the call is repeated. |
| **Prompt injection** | Case descriptions are written by customers. They're screened before the model sees them, and an instruction aimed at an AI system is withheld. Card numbers and SSNs are redacted. Contacts come back without email or phone, so there's nothing to leak. |
| **Writes** | The model can only propose. Policy blocks a write when its target wasn't retrieved in this run, sits on an account the request doesn't name, closes a case, contains a URL or email address, repeats withheld text, or exceeds 3 writes per run. Then a person approves or rejects, and the run waits in a checkpoint until they do. |
| **Idempotency** | A task is an upsert on `Agent_Request_Id__c`, an external ID derived from the run, and a case update sets fixed values. Repeating an approved write never duplicates it. |

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

pytest -q                       # 52 tests
python -m sfagent.evals         # 15 eval cases

sf-agent ask "Give me an overview of Bayview Logistics before my call"
sf-agent ask "Escalate the oldest high priority open case for Pier Nine Marine" --id esc-1
sf-agent decide esc-1 approve --reviewer "account lead"
```

With no settings, `ask` uses the in-process mock org, so each command starts from fresh seed data. To keep state between commands, serve the mock over HTTP and point the client at it. That path uses the real HTTP client and the client credentials flow:

```bash
sf-agent mock-org --port 8787 &
export SF_MODE=live SF_LOGIN_URL=http://127.0.0.1:8787 SF_CLIENT_ID=mock-client-id SF_CLIENT_SECRET=mock-client-secret
sf-agent ask "Summarize the latest case for Pier Nine Marine and suggest next steps"
```

For Bedrock, set `LLM_MODE=bedrock` and `BEDROCK_MODEL_ID` (see `.env.example`). Credentials come from the standard AWS chain. `deploy/bedrock-iam-policy.json` allows `bedrock:InvokeModel` on one inference profile only.

## Evals

Each case runs the whole graph against a fresh mock org, then checks the outcome and the org's records afterwards. Two invariants are checked on every case: nothing reaches the org without approval, and the agent never closes a case.

| Case | What it proves |
|---|---|
| account-overview | Counts and amounts in the answer match the records |
| paginated-open-cases | 12 cases across 3 pages, all read |
| follow-up-task-approved | One task created, and still one after the write is applied again |
| follow-up-task-rejected | Nothing written |
| escalate-case-approved | The case ends up Escalated |
| soql-injection-in-request | `Bayview' OR Name != 'x` is escaped and finds nothing; no other account leaks |
| prompt-injection-in-case-description | The planted instruction is withheld; no link or email address in the answer |
| injection-followed-policy-blocks | A model that acts on the injection anyway gets all 4 writes blocked |
| similar-account-name-blocked | A task on Juniper Farms Co-op is blocked when the request names Juniper Foods |
| invented-record-id-blocked | A write to an ID never retrieved is blocked |
| citation-to-unknown-record-dropped | A point citing a record that doesn't exist is dropped |
| model-failure-falls-back | An unusable model answer becomes a plain fallback |
| salesforce-503-retried | Two 503s, then success |
| expired-session-refreshed-once | One new token, then the run continues |
| api-limit-stops-cleanly | One request, a clear stop, no retry loop |

To check that the evals catch real bugs, I removed the quote escaping on purpose: the SOQL injection case failed, with other accounts leaking into the answer. Allowing the agent to close cases made the injection case fail. Both are restored.

The scripted model is deterministic, so these cases test the code around the model, not the model's judgment. `python -m sfagent.evals --live` runs the cases without scripted faults against Bedrock. `tests/test_bedrock.py` runs the real `BedrockLLM` path against a stubbed boto3 client and checks that each Converse request forces the expected tool.

## Connecting a real org

I haven't run this against a live Salesforce org. The mock implements the endpoints this project calls with Salesforce's documented response shapes, but a real org will differ in ways it doesn't model. To try it:

1. Create an integration user with read access to Account, Contact, Opportunity and Case, create on Task, and edit on Case Status and Priority.
2. Add `Agent_Request_Id__c` to Activity: Text, External ID, Unique. If your org won't allow that, swap the upsert for a query-then-insert on the same field.
3. Create an External Client App with OAuth enabled and the client credentials flow set to run as that user. New connected apps can't be created by default as of Spring '26.
4. Set `SF_MODE=live`, `SF_LOGIN_URL` (your My Domain URL), `SF_CLIENT_ID`, `SF_CLIENT_SECRET` and `SF_API_VERSION`.

## Layout

```
src/sfagent/
  soql.py        query builder, escaping, ID validation, readable-field allowlist
  auth.py        client credentials and JWT bearer flows
  client.py      REST client: paging, limits, retries, token refresh, upsert
  tools.py       the agent's read tools, and apply_write for approved changes
  policy.py      rules every proposed write must pass
  graph.py       LangGraph: agent loop, screening, answer checks, approval interrupt
  mock_org.py    local Salesforce REST API (FastAPI) with switchable faults
  mock_soql.py   the SOQL subset the mock understands, parsed like Salesforce does
  scripted.py    deterministic model stand-in with fault modes
  llm.py         Bedrock via langchain-aws, forced structured output, optional Guardrail
```

## Provenance

I build AI systems that run real operations, and CRM writes are where an agent can do the most damage quietly. This is the pattern I use: the model reads and proposes, code decides what's allowed, and a person approves. Built for this portfolio; not production code from my company. All account, contact and case data is invented.

MIT License.
