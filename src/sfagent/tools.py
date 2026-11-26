"""The agent's Salesforce tools. Reads run immediately. Writes are never run here: the
model can only propose them, policy.py checks each proposal, and a person approves
before apply_write() touches the org.

Contacts are returned without email or phone, because the model doesn't need them to
answer and a prompt-injected record can't ask for what was never retrieved.
"""

from __future__ import annotations

from typing import Any

from .client import SalesforceClient
from .soql import select, validate_id

ACCOUNT_FIELDS = ["Id", "Name", "Industry", "Type", "BillingCity", "BillingState", "AnnualRevenue", "LastActivityDate"]
CASE_LIST_FIELDS = ["Id", "AccountId", "CaseNumber", "Subject", "Status", "Priority", "CreatedDate"]
CASE_FIELDS = CASE_LIST_FIELDS + ["Description", "Origin"]


def _result(tool: str, args: dict[str, Any], records: dict[str, list[dict[str, Any]]], **extra: Any) -> dict[str, Any]:
    return {"tool": tool, "args": args, "records": records, **extra}


def find_accounts(sf: SalesforceClient, name_contains: str) -> dict[str, Any]:
    name_contains = name_contains.strip()[:80]
    if len(name_contains) < 2:
        raise ValueError("name_contains needs at least 2 characters")
    q = select("Account", ["Id", "Name", "Industry", "Type", "BillingCity", "BillingState"]).contains("Name", name_contains)
    rows = sf.query(q.order_by("Name").limit(10).build())
    return _result("find_accounts", {"name_contains": name_contains}, {"Account": rows})


def get_account_overview(sf: SalesforceClient, account_id: str) -> dict[str, Any]:
    account_id = validate_id(account_id, "Account")
    acct = sf.get("Account", account_id, ACCOUNT_FIELDS)
    opps = sf.query(
        select("Opportunity", ["Id", "AccountId", "Name", "StageName", "Amount", "CloseDate", "Probability"])
        .where("AccountId", "=", account_id)
        .where("IsClosed", "=", False)
        .order_by("CloseDate")
        .limit(20)
        .build()
    )
    cases = sf.query(
        select("Case", CASE_LIST_FIELDS)
        .where("AccountId", "=", account_id)
        .where("IsClosed", "=", False)
        .order_by("CreatedDate", "DESC")
        .build()
    )
    contacts = sf.query(
        select("Contact", ["Id", "AccountId", "FirstName", "LastName", "Title"]).where("AccountId", "=", account_id).limit(20).build()
    )
    tasks = sf.query(
        select("Task", ["Id", "WhatId", "Subject", "Status", "ActivityDate"])
        .where("WhatId", "=", account_id)
        .order_by("ActivityDate", "DESC")
        .limit(5)
        .build()
    )
    return _result(
        "get_account_overview",
        {"account_id": account_id},
        {"Account": [acct], "Opportunity": opps, "Case": cases, "Contact": contacts, "Task": tasks},
    )


def list_cases(sf: SalesforceClient, account_id: str, status: str = "open") -> dict[str, Any]:
    account_id = validate_id(account_id, "Account")
    q = select("Case", CASE_LIST_FIELDS).where("AccountId", "=", account_id)
    if status in ("open", "closed"):
        q = q.where("IsClosed", "=", status == "closed")
    rows = sf.query(q.order_by("CreatedDate", "DESC").build())
    return _result("list_cases", {"account_id": account_id, "status": status}, {"Case": rows})


def get_case(sf: SalesforceClient, case_id: str) -> dict[str, Any]:
    case_id = validate_id(case_id, "Case")
    return _result("get_case", {"case_id": case_id}, {"Case": [sf.get("Case", case_id, CASE_FIELDS)]})


READ_TOOLS = {
    "find_accounts": lambda sf, c: find_accounts(sf, c.name_contains or ""),
    "get_account_overview": lambda sf, c: get_account_overview(sf, c.account_id or ""),
    "list_cases": lambda sf, c: list_cases(sf, c.account_id or "", c.status or "open"),
    "get_case": lambda sf, c: get_case(sf, c.case_id or ""),
}


def apply_write(sf: SalesforceClient, op: dict[str, Any]) -> dict[str, Any]:
    """Runs one approved, policy-checked write. Safe to repeat: Tasks are upserted on an
    external ID derived from the run, and a Case update sets named fields to fixed values."""
    if op["op"] == "upsert_task":
        out = sf.upsert("Task", "Agent_Request_Id__c", op["external_id"], op["body"])
        return {"op": op["op"], "id": out["id"], "created": out["created"]}
    if op["op"] == "update_case":
        sf.update("Case", op["id"], op["body"])
        return {"op": op["op"], "id": op["id"], "created": False}
    raise ValueError(f"unknown write op {op['op']!r}")
