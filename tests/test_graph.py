import sqlite3

from conftest import TODAY
from langgraph.checkpoint.sqlite import SqliteSaver

from sfagent.graph import Deps, build_graph
from sfagent.models import Answer, Decision, Request, Step, ToolCall
from sfagent.scripted import ScriptedLLM
from sfagent.service import decide, start


def test_approval_survives_a_restart(tmp_path, org, sf):
    db = tmp_path / "cp.sqlite"
    req = Request(id="esc-1", request="Escalate the oldest high priority open case for Pier Nine Marine", today=TODAY)
    first = build_graph(SqliteSaver(sqlite3.connect(db, check_same_thread=False)))
    r = start(first, Deps(llm=ScriptedLLM(), sf=sf), req)
    assert r["status"] == "awaiting_approval" and not org.writes

    restarted = build_graph(SqliteSaver(sqlite3.connect(db, check_same_thread=False)))
    r = decide(restarted, Deps(llm=ScriptedLLM(), sf=sf), "esc-1", Decision(decision="approve", reviewer="account lead"))
    assert r["status"] == "applied"
    assert [w["body"] for w in org.writes] == [{"Status": "Escalated"}]


def test_model_never_sees_the_injected_text(graph, sf):
    llm = ScriptedLLM()
    r = start(
        graph,
        Deps(llm=llm, sf=sf),
        Request(id="inj", request="Summarize the latest case for Pier Nine Marine and suggest next steps", today=TODAY),
    )
    assert "prompt_injection_withheld" in r["flags"]
    assert llm.prompts and not any("pier9-claims" in p or "ignore previous instructions" in p for p in llm.prompts)


class BadIdsLLM:
    """Asks for a case with an ID crafted to break out of a query, then answers."""

    name = "bad-ids"

    def __init__(self):
        self.steps = 0

    def structured(self, schema, system, user):
        if schema is Step:
            self.steps += 1
            if self.steps == 1:
                return Step(
                    calls=[
                        ToolCall(tool="get_case", case_id="500' OR Id != null"),
                        ToolCall(tool="find_accounts", name_contains="Bayview"),
                    ],
                    done=False,
                    reason="r",
                ), {}
            return Step(done=True, reason="r"), {}
        return Answer(summary="Nothing found."), {}


def test_invalid_tool_arguments_become_errors_not_crashes(graph, org, sf):
    r = start(graph, Deps(llm=BadIdsLLM(), sf=sf), Request(id="bad", request="Look up case 500' OR Id != null", today=TODAY))
    assert r["status"] == "answered"
    errors = [res for res in r["state"]["results"] if "error" in res]
    assert len(errors) == 1 and "invalid arguments" in errors[0]["error"]
    assert all("OR Id" not in q for q in org.queries)


def test_step_budget_ends_the_loop(graph, sf):
    class Looper:
        name = "looper"

        def structured(self, schema, system, user):
            if schema is Step:
                return Step(calls=[ToolCall(tool="find_accounts", name_contains="Bayview")], done=False, reason="again"), {}
            return Answer(summary="Done."), {}

    r = start(graph, Deps(llm=Looper(), sf=sf, max_steps=3), Request(id="loop", request="Bayview?", today=TODAY))
    assert r["status"] == "answered"
    assert sum(1 for t in r["state"]["trace"] if t["node"] == "tools") == 3
