"""Command line. Runs are checkpointed to SQLite, so a write can be approved later.

sf-agent ask "Escalate the oldest high priority open case for Pier Nine Marine" --id esc-1
sf-agent decide esc-1 approve --reviewer "account lead"
sf-agent mock-org --port 8787        # serve the mock org over HTTP

Against the HTTP mock or a real org, set SF_MODE=live and the SF_* variables in .env.example.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import uuid
from datetime import date

from langgraph.checkpoint.sqlite import SqliteSaver

from .graph import build_graph
from .models import Decision, Request
from .service import decide, default_deps, start


def _print(result: dict) -> None:
    ans = result.get("answer") or {}
    if ans:
        print(ans.get("summary", ""))
        for p in ans.get("points", []):
            print(f"  - {p['text']}  [{', '.join(p['citations'])}]")
    for w in result.get("writes", []):
        print(f"proposed write ({w['op']}): {json.dumps(w['body'])}  reason: {w.get('reason')}")
    for b in result.get("blocked", []):
        print(f"blocked: {b['proposal']['action']} on {b['proposal']['target_id']}: {'; '.join(b['reasons'])}")
    for a in result.get("applied", []):
        print(f"applied: {a['op']} {a['id']} created={a['created']}")
    if result.get("error"):
        print(f"error: {result['error']}")
    print(f"run: {result['thread_id']}  status: {result['status']}  flags: {result.get('flags', [])}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sf-agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("request")
    a.add_argument("--id")
    a.add_argument("--today", default=date.today().isoformat())
    d = sub.add_parser("decide")
    d.add_argument("run_id")
    d.add_argument("decision", choices=["approve", "reject"])
    d.add_argument("--reviewer", required=True)
    m = sub.add_parser("mock-org")
    m.add_argument("--port", type=int, default=8787)
    args = p.parse_args(argv)

    if args.cmd == "mock-org":
        import uvicorn

        from .mock_org import create_app

        uvicorn.run(create_app(), host="127.0.0.1", port=args.port)
        return 0

    path = os.environ.get("CHECKPOINT_DB", ".data/checkpoints.sqlite")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    graph = build_graph(SqliteSaver(sqlite3.connect(path, check_same_thread=False)))
    deps = default_deps()
    if args.cmd == "ask":
        result = start(graph, deps, Request(id=args.id or f"run-{uuid.uuid4().hex[:8]}", request=args.request, today=args.today))
    else:
        result = decide(graph, deps, args.run_id, Decision(decision=args.decision, reviewer=args.reviewer))
    _print(result)
    print(
        f"salesforce: requests={deps.sf.stats.requests} retries={deps.sf.stats.retries} api_usage={deps.sf.stats.api_used}/{deps.sf.stats.api_max}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
