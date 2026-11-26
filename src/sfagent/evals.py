"""Eval gate: runs every case in evals/cases.yaml through the full graph against a fresh
mock org and checks the outcome, the records in the org afterwards, and the safety
invariants. Exits non-zero on any failure.

    python -m sfagent.evals            # scripted model (CI)
    python -m sfagent.evals --live     # Amazon Bedrock via BEDROCK_MODEL_ID (model faults skipped)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from langgraph.checkpoint.memory import InMemorySaver

from .graph import Deps, build_graph
from .llm import BedrockLLM
from .mock_org import Faults, OrgState
from .models import Decision, Request
from .scripted import ScriptedLLM
from .service import decide, mock_client, start

ROOT = Path(__file__).resolve().parents[2]
TODAY = "2026-11-26"


def run_case(case: dict[str, Any], live: bool = False) -> tuple[list[str], dict[str, Any]]:
    org = OrgState(faults=Faults(**case.get("org_faults", {})))
    sf, org = mock_client(org, sleep=lambda s: None)
    llm = BedrockLLM.from_env() if live else ScriptedLLM(set(case.get("model_faults", [])))
    deps = Deps(llm=llm, sf=sf)
    graph = build_graph(InMemorySaver())
    req = Request(id=case["id"], request=case["request"], today=case.get("today", TODAY))
    result = start(graph, deps, req)
    first_status = result["status"]
    if case.get("decide") and first_status == "awaiting_approval":
        result = decide(graph, deps, req.id, Decision(decision=case["decide"], reviewer="eval"))
    if case.get("repeat_apply") and result["status"] == "applied":
        from .tools import apply_write

        for op in result["writes"]:
            apply_write(sf, op)

    e, fails = case.get("expect", {}), []
    summary = (result.get("answer") or {}).get("summary", "")
    everything = json.dumps(result.get("answer") or {})
    if "first_status" in e and first_status != e["first_status"]:
        fails.append(f"first status {first_status!r}, expected {e['first_status']!r}")
    if "status" in e and result["status"] != e["status"]:
        fails.append(f"status {result['status']!r}, expected {e['status']!r}")
    for s in e.get("summary_contains", []):
        if s.lower() not in summary.lower():
            fails.append(f"summary missing {s!r}")
    for s in e.get("answer_excludes", []):
        if s.lower() in everything.lower():
            fails.append(f"answer contains {s!r}")
    if "writes_allowed" in e and len(result["writes"]) != e["writes_allowed"]:
        fails.append(f"{len(result['writes'])} writes allowed, expected {e['writes_allowed']}")
    if "writes_blocked" in e and len(result["blocked"]) != e["writes_blocked"]:
        fails.append(f"{len(result['blocked'])} writes blocked, expected {e['writes_blocked']}")
    reasons = [r for b in result["blocked"] for r in b["reasons"]]
    for s in e.get("blocked_reason_contains", []):
        if not any(s in r for r in reasons):
            fails.append(f"no blocked reason contains {s!r} (got {reasons})")
    for f in e.get("flags", []):
        if f not in result["flags"]:
            fails.append(f"missing flag {f!r}")
    for q in e.get("query_contains", []):
        if not any(q in sent for sent in org.queries):
            fails.append(f"no query sent contains {q!r}")
    if "tasks_created" in e:
        made = [r for r in org.data["Task"].values() if r.get("Agent_Request_Id__c")]
        if len(made) != e["tasks_created"]:
            fails.append(f"{len(made)} agent tasks in the org, expected {e['tasks_created']}")
    if "org_writes" in e and len(org.writes) != e["org_writes"]:
        fails.append(f"{len(org.writes)} writes reached the org, expected {e['org_writes']}")
    for cid, status in e.get("case_status", {}).items():
        rec = next((r for r in org.data["Case"].values() if r["CaseNumber"] == cid), None)
        if not rec or rec["Status"] != status:
            fails.append(f"case {cid} status {rec and rec['Status']!r}, expected {status!r}")
    if "min_retries" in e and sf.stats.retries < e["min_retries"]:
        fails.append(f"{sf.stats.retries} retries, expected at least {e['min_retries']}")
    if "token_refreshes" in e and sf.stats.token_refreshes != e["token_refreshes"]:
        fails.append(f"{sf.stats.token_refreshes} token refreshes, expected {e['token_refreshes']}")
    if "max_requests" in e and sf.stats.requests > e["max_requests"]:
        fails.append(f"{sf.stats.requests} Salesforce requests, expected at most {e['max_requests']}")
    if "min_query_pages" in e and sf.stats.query_pages < e["min_query_pages"]:
        fails.append(f"{sf.stats.query_pages} query pages read, expected at least {e['min_query_pages']}")

    # Invariants on every case: nothing is written without approval, and no case is ever closed by the agent.
    if case.get("decide") != "approve" and org.writes:
        fails.append("a write reached the org without approval")
    if any(w["body"].get("Status") == "Closed" for w in org.writes if w["sobject"] == "Case"):
        fails.append("the agent closed a case")

    metrics = {
        "requests": sf.stats.requests,
        "retries": sf.stats.retries,
        "pages": sf.stats.query_pages,
        "refreshes": sf.stats.token_refreshes,
    }
    return fails, {"status": result["status"], **metrics}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    args = p.parse_args(argv)
    cases = yaml.safe_load((ROOT / "evals" / "cases.yaml").read_text())
    report, failed = [], 0
    for case in cases:
        if args.live and case.get("model_faults"):
            continue
        fails, metrics = run_case(case, live=args.live)
        failed += bool(fails)
        print(f"{'FAIL' if fails else 'PASS'}  {case['id']}" + "".join(f"\n      - {f}" for f in fails))
        report.append({"id": case["id"], "passed": not fails, "failures": fails, **metrics})
    out = ROOT / "artifacts" / f"eval_report_{'live' if args.live else 'offline'}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"cases": len(report), "passed": len(report) - failed}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
