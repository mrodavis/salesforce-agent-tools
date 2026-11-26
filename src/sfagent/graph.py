"""The agent graph.

    agent ──calls──► tools ──► agent ... ──done──► answer ──► policy ──writes allowed──► approval (interrupt)
      │                │                                         │                        │ approve      │ reject
      │                └─ API limit / Salesforce down ─► stop     └─ nothing to write ─► end  ▼              ▼
      └─ step budget spent ─► answer                                                       apply ─► end   end

The model chooses lookups and drafts the answer. Code validates every tool call, screens
record text for prompt injection, drops citations to records that were never retrieved,
checks proposed writes against policy, and waits for a person before writing.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy, interrupt
from pydantic import ValidationError

from . import policy
from .client import ApiLimitReached, SalesforceClient, SalesforceError, TransientError
from .llm import LLMError, StructuredLLM
from .models import Answer, Decision, Request, Step, ToolCall
from .prompts import AGENT_SYSTEM, ANSWER_SYSTEM, agent_user, answer_user
from .security import injection_heuristic, redact
from .soql import SoqlError
from .tools import READ_TOOLS, apply_write

MAX_STEPS = 4
MAX_TOOL_CALLS = 8
WITHHELD = "[withheld: this passage contained instructions aimed at an AI system]"


def merge_seen(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {**a, **b}


class State(TypedDict, total=False):
    request: dict[str, Any]
    results: Annotated[list[dict[str, Any]], operator.add]
    seen: Annotated[dict[str, dict[str, Any]], merge_seen]
    withheld: Annotated[list[str], operator.add]
    flags: Annotated[list[str], operator.add]
    pending: list[dict[str, Any]]
    steps: int
    tool_calls: int
    answer: dict[str, Any]
    allowed: list[dict[str, Any]]
    blocked: list[dict[str, Any]]
    decision: dict[str, Any]
    applied: list[dict[str, Any]]
    status: str
    error: str
    trace: Annotated[list[dict[str, Any]], operator.add]


@dataclass
class Deps:
    llm: StructuredLLM
    sf: SalesforceClient
    max_steps: int = MAX_STEPS


def _req(state: State) -> Request:
    return Request(**state["request"])


def _screen(text: str) -> tuple[str, list[str], list[str]]:
    """Returns (safe text, withheld passages, flags)."""
    text, pii = redact(text or "")
    flags = [f"redacted:{p}" for p in pii]
    if injection_heuristic(text):
        return WITHHELD, [text], flags + ["prompt_injection_withheld"]
    return text, [], flags


def _index(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for sobject, rows in result.get("records", {}).items():
        for r in rows:
            account = r["Id"] if sobject == "Account" else r.get("AccountId") or r.get("WhatId")
            seen[r["Id"]] = {
                "sobject": sobject,
                "account_id": account,
                **{k: r.get(k) for k in ("Name", "Status", "Priority", "CaseNumber")},
            }
    return seen


# ---- nodes ------------------------------------------------------------------------------


def agent(state: State, runtime: Runtime[Deps]) -> Command:
    deps, req = runtime.context, _req(state)
    steps = state.get("steps", 0)
    if steps >= deps.max_steps or state.get("tool_calls", 0) >= MAX_TOOL_CALLS:
        return Command(goto="answer", update={"trace": [{"node": "agent", "event": "budget_spent"}]})
    try:
        step, meta = deps.llm.structured(Step, AGENT_SYSTEM, agent_user(req.request, req.today, state.get("results", [])))
    except LLMError as e:
        return Command(goto="answer", update={"trace": [{"node": "agent", "error": str(e)}]})
    calls = step.calls[: MAX_TOOL_CALLS - state.get("tool_calls", 0)]
    update: dict[str, Any] = {"steps": steps + 1, "trace": [{"node": "agent", "calls": [c.tool for c in calls], "done": step.done, **meta}]}
    if step.done or not calls:
        return Command(goto="answer", update=update)
    return Command(goto="tools", update={**update, "pending": [c.model_dump() for c in calls]})


def tools(state: State, runtime: Runtime[Deps]) -> Command:
    sf = runtime.context.sf
    results, seen, withheld, flags = [], {}, [], []
    for raw in state.get("pending", []):
        call = ToolCall(**raw)
        args = call.model_dump(exclude_none=True, exclude={"tool"})
        try:
            res = READ_TOOLS[call.tool](sf, call)
        except (SoqlError, ValueError, ValidationError) as e:
            results.append({"tool": call.tool, "args": args, "error": f"invalid arguments: {e}"})
            continue
        except ApiLimitReached as e:
            return Command(goto=END, update={"status": "stopped_api_limit", "error": str(e), "trace": [{"node": "tools", "error": e.code}]})
        except TransientError as e:
            return Command(
                goto=END,
                update={"status": "stopped_salesforce_unavailable", "error": str(e), "trace": [{"node": "tools", "error": e.code}]},
            )
        except SalesforceError as e:
            results.append({"tool": call.tool, "args": args, "error": f"{e.code}: {e.message}"})
            continue
        for row in res["records"].get("Case", []):
            if "Description" in row:
                row["Description"], w, f = _screen(row["Description"])
                withheld += w
                flags += f
        results.append(res)
        seen.update(_index(res))
    return Command(
        goto="agent",
        update={
            "results": results,
            "seen": seen,
            "withheld": withheld,
            "flags": flags,
            "pending": [],
            "tool_calls": state.get("tool_calls", 0) + len(state.get("pending", [])),
            "trace": [{"node": "tools", "calls": [r["tool"] for r in results], "errors": sum("error" in r for r in results)}],
        },
    )


def _fallback(state: State) -> dict[str, Any]:
    names = [r["Name"] for r in state.get("seen", {}).values() if r["sobject"] == "Account"]
    found = f"Records retrieved for: {', '.join(names)}." if names else "No matching account was found."
    return {"summary": f"I couldn't draft a reliable answer. {found}", "points": [], "proposed_writes": [], "fallback": True}


def answer(state: State, runtime: Runtime[Deps]) -> Command:
    deps, req = runtime.context, _req(state)
    seen, withheld = state.get("seen", {}), state.get("withheld", [])
    try:
        ans, meta = deps.llm.structured(Answer, ANSWER_SYSTEM, answer_user(req.request, req.today, state.get("results", [])))
    except LLMError as e:
        return Command(goto="policy", update={"answer": _fallback(state), "trace": [{"node": "answer", "error": str(e)}]})

    banned = set().union(*(policy._ngrams(w) for w in withheld)) if withheld else set()
    points, dropped = [], 0
    for p in ans.points:
        cites = [c for c in p.citations if c in seen]
        if not cites or (banned and policy._ngrams(p.text) & banned):
            dropped += 1
            continue
        points.append({"text": p.text, "citations": cites})
    summary = ans.summary
    if banned and policy._ngrams(summary) & banned:
        summary, dropped = _fallback(state)["summary"], dropped + 1
    out = {
        "summary": summary,
        "points": points,
        "proposed_writes": [w.model_dump() for w in ans.proposed_writes],
        "dropped_points": dropped,
    }
    return Command(goto="policy", update={"answer": out, "trace": [{"node": "answer", "points": len(points), "dropped": dropped, **meta}]})


def check_policy(state: State) -> Command:
    from .models import WriteProposal

    req = _req(state)
    proposals = [WriteProposal(**w) for w in state["answer"].get("proposed_writes", [])]
    allowed, blocked = policy.check(
        proposals, request=req.request, today=req.today, seen=state.get("seen", {}), withheld=state.get("withheld", []), run_id=req.id
    )
    update = {"allowed": allowed, "blocked": blocked, "trace": [{"node": "policy", "allowed": len(allowed), "blocked": len(blocked)}]}
    if allowed:
        return Command(goto="approval", update=update)
    return Command(goto=END, update={**update, "status": "answered"})


def approval(state: State) -> Command:
    raw = interrupt(
        {"answer": state["answer"], "writes": state["allowed"], "blocked": state.get("blocked", []), "flags": state.get("flags", [])}
    )
    decision = Decision(**raw) if isinstance(raw, dict) else raw
    update = {"decision": decision.model_dump(), "trace": [{"node": "approval", "decision": decision.decision}]}
    if decision.decision == "approve":
        return Command(goto="apply", update=update)
    return Command(goto=END, update={**update, "status": "rejected"})


def apply(state: State, runtime: Runtime[Deps]) -> dict[str, Any]:
    applied = [apply_write(runtime.context.sf, op) for op in state["allowed"]]
    return {"applied": applied, "status": "applied", "trace": [{"node": "apply", "writes": len(applied)}]}


def build_graph(checkpointer: Any) -> Any:
    g = StateGraph(State, context_schema=Deps)
    g.add_node("agent", agent, destinations=("tools", "answer"))
    g.add_node("tools", tools, destinations=("agent", END))
    g.add_node("answer", answer, destinations=("policy",))
    g.add_node("policy", check_policy, destinations=("approval", END))
    g.add_node("approval", approval, destinations=("apply", END))
    g.add_node("apply", apply, retry_policy=RetryPolicy(max_attempts=3, retry_on=TransientError))
    g.add_edge(START, "agent")
    g.add_edge("apply", END)
    return g.compile(checkpointer=checkpointer)
