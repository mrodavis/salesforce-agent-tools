"""Code-enforced rules for proposed writes. The model proposes; these checks decide what
a person is even asked to approve. A blocked proposal is shown to the reviewer with its
reason, and never reaches Salesforce.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from .models import WriteProposal
from .soql import SoqlError, object_of, validate_id

MAX_WRITES = 3
TASK_PRIORITIES = {"High", "Normal", "Low"}
CASE_PRIORITIES = {"High", "Medium", "Low"}
AGENT_CASE_STATUSES = {"New", "Working", "Escalated", "On Hold"}  # closing a case stays with people
_URL = re.compile(r"https?://|www\.", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def _ngrams(text: str, n: int = 6) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def scope_accounts(request: str, seen: dict[str, dict[str, Any]]) -> set[str]:
    """Accounts the request names: retrieved Account records whose full name appears in it."""
    text = request.lower()
    return {rid for rid, rec in seen.items() if rec["sobject"] == "Account" and rec.get("Name", "").lower() in text}


def check(
    proposals: list[WriteProposal],
    *,
    request: str,
    today: str,
    seen: dict[str, dict[str, Any]],
    withheld: list[str],
    run_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    allowed: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    scope = scope_accounts(request, seen)
    banned = set().union(*(_ngrams(w) for w in withheld)) if withheld else set()
    day0 = date.fromisoformat(today)

    for i, p in enumerate(proposals):
        reasons: list[str] = []
        try:
            target = validate_id(p.target_id)
        except SoqlError as e:
            blocked.append({"proposal": p.model_dump(), "reasons": [str(e)]})
            continue
        rec = seen.get(target)
        if rec is None:
            reasons.append("target record was never retrieved in this run")
        elif rec.get("account_id") not in scope:
            reasons.append("target is not on an account this request names")

        text = " ".join(filter(None, [p.subject, p.description]))
        if _URL.search(text):
            reasons.append("text contains a URL")
        if _EMAIL.search(text):
            reasons.append("text contains an email address")
        if banned and _ngrams(text) & banned:
            reasons.append("text repeats a passage that was withheld as a prompt injection")
        if len(allowed) >= MAX_WRITES:
            reasons.append(f"more than {MAX_WRITES} writes in one run")

        op: dict[str, Any] | None = None
        if p.action == "create_follow_up_task":
            if object_of(target) not in ("Account", "Opportunity", "Case"):
                reasons.append("a task must relate to an Account, Opportunity or Case")
            if not p.subject or len(p.subject) > 120:
                reasons.append("subject is required and at most 120 characters")
            if p.description and len(p.description) > 1000:
                reasons.append("description is longer than 1000 characters")
            priority = p.priority or "Normal"
            if priority not in TASK_PRIORITIES:
                reasons.append(f"task priority {priority!r} is not one of {sorted(TASK_PRIORITIES)}")
            try:
                due = date.fromisoformat(p.due_date or "")
                if not day0 <= due <= day0 + timedelta(days=90):
                    reasons.append("due date must be within the next 90 days")
            except ValueError:
                reasons.append("due_date must be YYYY-MM-DD")
            body = {"Subject": p.subject, "WhatId": target, "ActivityDate": p.due_date, "Priority": priority, "Status": "Not Started"}
            if p.description:
                body["Description"] = p.description
            op = {"op": "upsert_task", "external_id": f"{run_id}-{i + 1}", "body": body}
        else:
            if object_of(target) != "Case":
                reasons.append("update_case needs a Case ID")
            body = {}
            if p.status is not None:
                if p.status not in AGENT_CASE_STATUSES:
                    reasons.append(f"the agent may not set case status {p.status!r}")
                body["Status"] = p.status
            if p.priority is not None:
                if p.priority not in CASE_PRIORITIES:
                    reasons.append(f"case priority {p.priority!r} is not one of {sorted(CASE_PRIORITIES)}")
                body["Priority"] = p.priority
            if not body:
                reasons.append("update_case changes nothing")
            before = {k: (rec or {}).get(k) for k in body}
            op = {"op": "update_case", "id": target, "body": body, "before": before}

        if reasons:
            blocked.append({"proposal": p.model_dump(), "reasons": reasons})
        else:
            allowed.append({**op, "reason": p.reason})
    return allowed, blocked
