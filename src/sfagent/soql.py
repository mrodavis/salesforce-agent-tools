"""SOQL is built here and nowhere else. The model never writes SOQL: tools take typed
arguments, and this module turns them into a query over an allowlist of objects and
fields, with every value escaped as a literal.

Escaping follows Salesforce's quoted-string escape sequences (backslash, single and
double quotes, newline, carriage return, tab, backspace, form feed), plus _ and % when
the value sits inside a LIKE pattern.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

# Objects and fields the agent may read. Anything else is refused before a request is made.
SCHEMA: dict[str, set[str]] = {
    "Account": {"Id", "Name", "Industry", "Type", "BillingCity", "BillingState", "AnnualRevenue", "OwnerId", "LastActivityDate"},
    "Contact": {"Id", "AccountId", "FirstName", "LastName", "Title", "Email", "Phone"},
    "Opportunity": {"Id", "AccountId", "Name", "StageName", "Amount", "CloseDate", "IsClosed", "Probability"},
    "Case": {"Id", "AccountId", "CaseNumber", "Subject", "Description", "Status", "Priority", "Origin", "IsClosed", "CreatedDate"},
    "Task": {"Id", "WhatId", "Subject", "Status", "Priority", "ActivityDate", "Description", "Agent_Request_Id__c"},
}

KEY_PREFIX = {"Account": "001", "Contact": "003", "Opportunity": "006", "Case": "500", "Task": "00T", "User": "005"}
PREFIX_OBJECT = {v: k for k, v in KEY_PREFIX.items()}

_ID_RE = re.compile(r"^[a-zA-Z0-9]{15}([A-Z0-5]{3})?$")
_CHECK_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
_OPS = {"=", "!=", "<", ">", "<=", ">=", "LIKE", "IN"}


class SoqlError(ValueError):
    """A query the builder refuses to produce."""


def escape_literal(value: str) -> str:
    out = (
        value.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace("\b", "\\b")
        .replace("\f", "\\f")
    )
    return out


def escape_like(value: str) -> str:
    """For a value placed inside a LIKE pattern: escape the wildcards too."""
    return escape_literal(value).replace("_", "\\_").replace("%", "\\%")


def checksum_suffix(id15: str) -> str:
    suffix = ""
    for chunk in (id15[0:5], id15[5:10], id15[10:15]):
        n = sum(1 << i for i, ch in enumerate(chunk) if "A" <= ch <= "Z")
        suffix += _CHECK_ALPHABET[n]
    return suffix


def to_18(id15: str) -> str:
    return id15 + checksum_suffix(id15)


def validate_id(record_id: str, sobject: str | None = None) -> str:
    """Accept a 15 or 18 character Salesforce ID, check the 18-character checksum and,
    when sobject is given, the key prefix. Returns the 18-character form."""
    if not isinstance(record_id, str) or not _ID_RE.match(record_id):
        raise SoqlError(f"not a Salesforce record ID: {record_id!r}")
    id18 = to_18(record_id[:15])
    if len(record_id) == 18 and record_id != id18:
        raise SoqlError(f"record ID checksum does not match: {record_id!r}")
    if sobject is not None and record_id[:3] != KEY_PREFIX[sobject]:
        raise SoqlError(f"{record_id!r} is not a {sobject} ID")
    return id18


def object_of(record_id: str) -> str | None:
    return PREFIX_OBJECT.get(record_id[:3])


def _literal(value: Any, like: bool = False) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        return "'" + (escape_like(value) if like else escape_literal(value)) + "'"
    raise SoqlError(f"unsupported literal type {type(value).__name__}")


@dataclass
class Query:
    sobject: str
    fields: list[str]
    conditions: list[tuple[str, str, Any]] = field(default_factory=list)
    order: tuple[str, str] | None = None
    limit_n: int | None = None

    def where(self, fld: str, op: str, value: Any) -> "Query":
        self._check_field(fld)
        if op not in _OPS:
            raise SoqlError(f"operator {op!r} not allowed")
        self.conditions.append((fld, op, value))
        return self

    def contains(self, fld: str, text: str) -> "Query":
        return self.where(fld, "LIKE", ("contains", text))

    def order_by(self, fld: str, direction: str = "ASC") -> "Query":
        self._check_field(fld)
        if direction not in ("ASC", "DESC"):
            raise SoqlError("direction must be ASC or DESC")
        self.order = (fld, direction)
        return self

    def limit(self, n: int) -> "Query":
        if not 1 <= n <= 2000:
            raise SoqlError("limit must be between 1 and 2000")
        self.limit_n = n
        return self

    def _check_field(self, fld: str) -> None:
        if fld not in SCHEMA[self.sobject]:
            raise SoqlError(f"{self.sobject}.{fld} is not readable by the agent")

    def build(self) -> str:
        parts = [f"SELECT {', '.join(self.fields)} FROM {self.sobject}"]
        if self.conditions:
            clauses = []
            for fld, op, value in self.conditions:
                if op == "LIKE" and isinstance(value, tuple) and value[0] == "contains":
                    clauses.append(f"{fld} LIKE '%{escape_like(value[1])}%'")
                elif op == "IN":
                    if not value:
                        raise SoqlError("IN needs at least one value")
                    clauses.append(f"{fld} IN ({', '.join(_literal(v) for v in value)})")
                else:
                    clauses.append(f"{fld} {op} {_literal(value, like=(op == 'LIKE'))}")
            parts.append("WHERE " + " AND ".join(clauses))
        if self.order:
            parts.append(f"ORDER BY {self.order[0]} {self.order[1]}")
        if self.limit_n:
            parts.append(f"LIMIT {self.limit_n}")
        return " ".join(parts)


def select(sobject: str, fields: list[str]) -> Query:
    if sobject not in SCHEMA:
        raise SoqlError(f"{sobject} is not readable by the agent")
    bad = [f for f in fields if f not in SCHEMA[sobject]]
    if bad:
        raise SoqlError(f"not readable on {sobject}: {', '.join(bad)}")
    return Query(sobject, list(fields))
