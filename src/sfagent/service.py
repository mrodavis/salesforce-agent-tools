"""Wiring: which org, which model, and the start/decide calls shared by the CLI, tests
and evals.

Org selection (SF_MODE):
  mock       the in-process mock org (default; no network, no Salesforce account)
  live       a real org or the mock served over HTTP, using SF_LOGIN_URL and either
             SF_CLIENT_ID + SF_CLIENT_SECRET (client credentials) or
             SF_CLIENT_ID + SF_USERNAME + SF_PRIVATE_KEY_FILE (JWT bearer)
Model selection (LLM_MODE): offline (scripted, default) or bedrock.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from .auth import ClientCredentials, JwtBearer, TokenProvider
from .client import DEFAULT_API_VERSION, SalesforceClient
from .graph import Deps
from .llm import BedrockLLM, StructuredLLM
from .mock_org import OrgState, create_app
from .models import Decision, Request
from .scripted import ScriptedLLM

MOCK_BASE = "https://mock-org.my.salesforce.com"


def mock_client(state: OrgState | None = None, **kw: Any) -> tuple[SalesforceClient, OrgState]:
    from starlette.testclient import TestClient

    state = state or OrgState()
    http = TestClient(create_app(state), base_url=MOCK_BASE)
    auth = ClientCredentials(MOCK_BASE, "mock-client-id", "mock-client-secret")
    return SalesforceClient(auth=auth, http=http, **kw), state


def live_client() -> SalesforceClient:
    login = os.environ["SF_LOGIN_URL"]
    client_id = os.environ["SF_CLIENT_ID"]
    auth: TokenProvider
    if os.environ.get("SF_PRIVATE_KEY_FILE"):
        with open(os.environ["SF_PRIVATE_KEY_FILE"], encoding="utf-8") as f:
            key = f.read()
        auth = JwtBearer(
            login, client_id, os.environ["SF_USERNAME"], key, audience=os.environ.get("SF_JWT_AUDIENCE", "https://login.salesforce.com")
        )
    else:
        auth = ClientCredentials(login, client_id, os.environ["SF_CLIENT_SECRET"])
    http = httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0))
    return SalesforceClient(auth=auth, http=http, api_version=os.environ.get("SF_API_VERSION", DEFAULT_API_VERSION))


def llm_from_env() -> StructuredLLM:
    return BedrockLLM.from_env() if os.environ.get("LLM_MODE", "offline") == "bedrock" else ScriptedLLM()


def default_deps() -> Deps:
    sf = live_client() if os.environ.get("SF_MODE", "mock") == "live" else mock_client()[0]
    return Deps(llm=llm_from_env(), sf=sf)


def _summarize(graph: Any, thread_id: str) -> dict[str, Any]:
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    state = snap.values
    waiting = bool(snap.next)
    return {
        "thread_id": thread_id,
        "status": "awaiting_approval" if waiting else state.get("status", "unknown"),
        "answer": state.get("answer"),
        "writes": state.get("allowed", []),
        "blocked": state.get("blocked", []),
        "applied": state.get("applied", []),
        "flags": state.get("flags", []),
        "error": state.get("error"),
        "state": state,
    }


def start(graph: Any, deps: Deps, req: Request) -> dict[str, Any]:
    config = {"configurable": {"thread_id": req.id}, "recursion_limit": 40}
    graph.invoke({"request": req.model_dump(), "results": [], "seen": {}, "withheld": [], "flags": [], "trace": []}, config, context=deps)
    return _summarize(graph, req.id)


def decide(graph: Any, deps: Deps, thread_id: str, decision: Decision) -> dict[str, Any]:
    from langgraph.types import Command

    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    graph.invoke(Command(resume=decision.model_dump()), config, context=deps)
    return _summarize(graph, thread_id)
