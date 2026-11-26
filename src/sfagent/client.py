"""A small Salesforce REST client with the failure handling an agent needs.

- Queries follow nextRecordsUrl until done, with a hard cap on records.
- Every response's Sforce-Limit-Info header is read. Below a reserve of the org's daily
  API allowance, the client stops making calls, because other integrations share it.
- 401 INVALID_SESSION_ID: fetch a new token once and repeat the call.
- 502/503/504, UNABLE_TO_LOCK_ROW and network errors: retry with backoff.
- REQUEST_LIMIT_EXCEEDED: stop. Retrying burns more of a limit that is already spent.
- Writes are an upsert on an external ID or a PATCH of named fields, so repeating
  one never creates a duplicate.
"""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from .auth import Token, TokenProvider
from .soql import SCHEMA, validate_id

DEFAULT_API_VERSION = "v67.0"
_LIMIT_RE = re.compile(r"api-usage=(\d+)/(\d+)")
RETRYABLE_STATUS = {502, 503, 504}
RETRYABLE_CODES = {"UNABLE_TO_LOCK_ROW", "SERVER_UNAVAILABLE"}

# The in-process mock org runs on Starlette's TestClient, which is built on httpx2.
try:
    import httpx2

    NETWORK_ERRORS: tuple[type[Exception], ...] = (httpx.TransportError, httpx2.TransportError)
except ImportError:  # pragma: no cover
    NETWORK_ERRORS = (httpx.TransportError,)


class SalesforceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


class ApiLimitReached(SalesforceError):
    """The org's API allowance is spent, or below the reserve this client keeps for others."""


class TransientError(SalesforceError):
    """Still failing after retries. Safe to try again later."""


@dataclass
class CallStats:
    requests: int = 0
    retries: int = 0
    token_refreshes: int = 0
    api_used: int | None = None
    api_max: int | None = None
    query_pages: int = 0


@dataclass
class SalesforceClient:
    auth: TokenProvider
    http: Any  # httpx.Client, or Starlette's TestClient for the mock org
    api_version: str = DEFAULT_API_VERSION
    max_retries: int = 3
    max_records: int = 200
    reserve_fraction: float = 0.05
    sleep: Callable[[float], None] = time.sleep
    stats: CallStats = field(default_factory=CallStats)
    _token: Token | None = field(default=None, repr=False)

    # ---- plumbing -------------------------------------------------------------

    def _ensure_token(self, refresh: bool = False) -> Token:
        if self._token is None or refresh:
            if self._token is not None:
                self.stats.token_refreshes += 1
            self._token = self.auth.fetch(self.http)
        return self._token

    def _base(self) -> str:
        return f"{self._ensure_token().instance_url}/services/data/{self.api_version}"

    def _check_reserve(self) -> None:
        s = self.stats
        if s.api_used is not None and s.api_max and s.api_max - s.api_used <= s.api_max * self.reserve_fraction:
            raise ApiLimitReached(429, "API_RESERVE", f"only {s.api_max - s.api_used} of {s.api_max} daily API calls left; stopping")

    def _record_limits(self, r: Any) -> None:
        m = _LIMIT_RE.search(r.headers.get("Sforce-Limit-Info", ""))
        if m:
            self.stats.api_used, self.stats.api_max = int(m.group(1)), int(m.group(2))

    @staticmethod
    def _error(r: Any) -> SalesforceError:
        try:
            body = r.json()
            first = body[0] if isinstance(body, list) and body else body
            code, message = first.get("errorCode", "UNKNOWN"), first.get("message", "")
        except (ValueError, AttributeError):
            code, message = "UNKNOWN", r.text[:200]
        if code == "REQUEST_LIMIT_EXCEEDED":
            return ApiLimitReached(r.status_code, code, message)
        return SalesforceError(r.status_code, code, message)

    def request(self, method: str, path: str, **kw: Any) -> Any:
        """path is relative to /services/data/vXX.X, or an absolute /services/... path."""
        refreshed = False
        attempt = 0
        while True:
            self._check_reserve()
            token = self._ensure_token()
            url = token.instance_url + path if path.startswith("/services/") else self._base() + path
            headers = {"Authorization": f"Bearer {token.access_token}", "Accept": "application/json"}
            self.stats.requests += 1
            try:
                r = self.http.request(method, url, headers=headers, **kw)
            except NETWORK_ERRORS as e:
                err: SalesforceError = TransientError(0, "NETWORK", str(e))
            else:
                self._record_limits(r)
                if r.status_code < 300:
                    return r
                err = self._error(r)
                if r.status_code == 401 and err.code == "INVALID_SESSION_ID" and not refreshed:
                    refreshed = True
                    self._ensure_token(refresh=True)
                    continue
                if not (r.status_code in RETRYABLE_STATUS or err.code in RETRYABLE_CODES):
                    raise err
            if attempt >= self.max_retries:
                raise TransientError(err.status, err.code, f"{err.message} (after {attempt} retries)")
            attempt += 1
            self.stats.retries += 1
            self.sleep(min(8.0, 0.5 * 2 ** (attempt - 1)) + random.uniform(0, 0.25))

    # ---- reads ----------------------------------------------------------------

    def query(self, soql: str) -> list[dict[str, Any]]:
        r = self.request("GET", "/query", params={"q": soql})
        records: list[dict[str, Any]] = []
        while True:
            self.stats.query_pages += 1
            body = r.json()
            records.extend({k: v for k, v in rec.items() if k != "attributes"} for rec in body["records"])
            if len(records) >= self.max_records:
                return records[: self.max_records]
            if body.get("done", True) or not body.get("nextRecordsUrl"):
                return records
            r = self.request("GET", body["nextRecordsUrl"])

    def get(self, sobject: str, record_id: str, fields: list[str]) -> dict[str, Any]:
        record_id = validate_id(record_id, sobject)
        bad = [f for f in fields if f not in SCHEMA[sobject]]
        if bad:
            raise ValueError(f"not readable on {sobject}: {bad}")
        r = self.request("GET", f"/sobjects/{sobject}/{record_id}", params={"fields": ",".join(fields)})
        return {k: v for k, v in r.json().items() if k != "attributes"}

    # ---- writes (idempotent by construction) ----------------------------------

    def upsert(self, sobject: str, ext_field: str, ext_value: str, body: dict[str, Any]) -> dict[str, Any]:
        r = self.request("PATCH", f"/sobjects/{sobject}/{ext_field}/{quote(ext_value, safe='')}", json=body)
        out = r.json() if r.content else {}
        return {"id": out.get("id"), "created": bool(out.get("created", r.status_code == 201))}

    def update(self, sobject: str, record_id: str, body: dict[str, Any]) -> None:
        record_id = validate_id(record_id, sobject)
        self.request("PATCH", f"/sobjects/{sobject}/{record_id}", json=body)
