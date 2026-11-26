"""A local stand-in for a Salesforce org's REST API, so the agent, tests and evals run
with no Salesforce account. It implements only what this project calls, with
Salesforce's response shapes: the OAuth token endpoint (client credentials and JWT
bearer), SOQL query with nextRecordsUrl paging, sObject read, PATCH update, upsert on
an external ID, the Sforce-Limit-Info header and the error bodies.

Faults can be switched on per test: 503s, an expired session, a spent API limit.

    sf-agent mock-org --port 8787      # serve it over HTTP
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .mock_soql import MalformedQuery, parse, run
from .org_data import WRITABLE, seed
from .soql import KEY_PREFIX, SCHEMA, to_18


@dataclass
class Faults:
    unavailable: int = 0  # next N data calls return 503
    expire_session: int = 0  # next N data calls see the token as expired
    limit_exceeded: bool = False


@dataclass
class OrgState:
    data: dict[str, dict[str, dict[str, Any]]] = field(default_factory=seed)
    clients: dict[str, str] = field(default_factory=lambda: {"mock-client-id": "mock-client-secret"})
    jwt_public_key: str | None = None
    jwt_users: set[str] = field(default_factory=lambda: {"integration@harbor-supply.example"})
    page_size: int = 5
    api_used: int = 1200
    api_max: int = 15000
    faults: Faults = field(default_factory=Faults)
    tokens: set[str] = field(default_factory=set)
    cursors: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    queries: list[str] = field(default_factory=list)
    writes: list[dict[str, Any]] = field(default_factory=list)
    token_requests: int = 0


def _err(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse([{"message": message, "errorCode": code}], status_code=status, headers=headers)


def create_app(state: OrgState | None = None) -> FastAPI:
    app = FastAPI(title="Mock Salesforce org")
    app.state.org = state or OrgState()

    def org() -> OrgState:
        return app.state.org

    @app.post("/services/oauth2/token")
    async def token(request: Request) -> JSONResponse:
        s = org()
        s.token_requests += 1
        form = {k: v[0] for k, v in parse_qs((await request.body()).decode()).items()}
        grant = form.get("grant_type")
        if grant == "client_credentials":
            if s.clients.get(str(form.get("client_id"))) != form.get("client_secret"):
                return JSONResponse({"error": "invalid_client", "error_description": "invalid client credentials"}, status_code=400)
        elif grant == "urn:ietf:params:oauth:grant-type:jwt-bearer":
            import jwt

            try:
                claims = jwt.decode(
                    str(form.get("assertion")), s.jwt_public_key or "", algorithms=["RS256"], audience="https://login.salesforce.com"
                )
            except jwt.PyJWTError as e:
                return JSONResponse({"error": "invalid_grant", "error_description": str(e)}, status_code=400)
            if claims.get("iss") not in s.clients or claims.get("sub") not in s.jwt_users:
                return JSONResponse({"error": "invalid_grant", "error_description": "user hasn't approved this consumer"}, status_code=400)
        else:
            return JSONResponse({"error": "unsupported_grant_type", "error_description": "grant type not supported"}, status_code=400)
        tok = "00DHs0000mock!" + secrets.token_urlsafe(24)
        s.tokens.add(tok)
        return JSONResponse(
            {
                "access_token": tok,
                "instance_url": str(request.base_url).rstrip("/"),
                "id": "https://login.salesforce.com/id/00DHs0000000001/005Hs0000000001",
                "token_type": "Bearer",
                "issued_at": str(int(time.time() * 1000)),
            }
        )

    @app.middleware("http")
    async def gate(request: Request, call_next: Any) -> Response:
        if not request.url.path.startswith("/services/data/"):
            return await call_next(request)
        s = org()
        bearer = request.headers.get("authorization", "").removeprefix("Bearer ")
        if s.faults.expire_session > 0:
            s.faults.expire_session -= 1
            s.tokens.discard(bearer)
        if bearer not in s.tokens:
            return _err(401, "INVALID_SESSION_ID", "Session expired or invalid")
        if s.faults.limit_exceeded:
            return _err(403, "REQUEST_LIMIT_EXCEEDED", "TotalRequests Limit exceeded.")
        s.api_used += 1
        limit = {"Sforce-Limit-Info": f"api-usage={s.api_used}/{s.api_max}"}
        if s.faults.unavailable > 0:
            s.faults.unavailable -= 1
            return _err(503, "SERVER_UNAVAILABLE", "Server temporarily unavailable", limit)
        response = await call_next(request)
        response.headers.update(limit)
        return response

    def _page(version: str, cursor: str, offset: int) -> dict[str, Any]:
        s = org()
        rows = s.cursors[cursor]
        page = rows[offset : offset + s.page_size]
        done = offset + s.page_size >= len(rows)
        body: dict[str, Any] = {"totalSize": len(rows), "done": done, "records": page}
        if not done:
            body["nextRecordsUrl"] = f"/services/data/{version}/query/{cursor}-{offset + s.page_size}"
        return body

    @app.get("/services/data/{version}/query")
    def query(version: str, q: str) -> Any:
        s = org()
        s.queries.append(q)
        try:
            parsed = parse(q)
        except MalformedQuery as e:
            return _err(400, "MALFORMED_QUERY", str(e))
        if parsed["sobject"] not in s.data or parsed["sobject"] not in SCHEMA:
            return _err(400, "INVALID_TYPE", f"sObject type '{parsed['sobject']}' is not supported.")
        unknown = [f for f in parsed["fields"] + [c[0] for g in parsed["where"] for c in g] if f not in SCHEMA[parsed["sobject"]]]
        if unknown:
            return _err(400, "INVALID_FIELD", f"No such column '{unknown[0]}' on entity '{parsed['sobject']}'.")
        rows = [{"attributes": {"type": parsed["sobject"]}, **r} for r in run(parsed, s.data[parsed["sobject"]])]
        cursor = "01gHs" + secrets.token_hex(6)
        s.cursors[cursor] = rows
        return _page(version, cursor, 0)

    @app.get("/services/data/{version}/query/{locator}")
    def query_more(version: str, locator: str) -> Any:
        cursor, _, offset = locator.rpartition("-")
        if cursor not in org().cursors:
            return _err(400, "INVALID_QUERY_LOCATOR", "invalid query locator")
        return _page(version, cursor, int(offset))

    @app.get("/services/data/{version}/sobjects/{sobject}/{record_id}")
    def read(version: str, sobject: str, record_id: str, fields: str = "") -> Any:
        rec = org().data.get(sobject, {}).get(record_id)
        if rec is None:
            return _err(404, "NOT_FOUND", "The requested resource does not exist")
        names = [f for f in fields.split(",") if f] or list(rec)
        return {"attributes": {"type": sobject}, **{f: rec.get(f) for f in names}}

    def _check_writable(sobject: str, body: dict[str, Any]) -> JSONResponse | None:
        bad = [k for k in body if k not in WRITABLE.get(sobject, set())]
        if bad:
            return _err(400, "INVALID_FIELD_FOR_INSERT_UPDATE", f"Unable to create/update fields: {', '.join(bad)}.")
        return None

    @app.patch("/services/data/{version}/sobjects/{sobject}/{record_id}")
    async def update(version: str, sobject: str, record_id: str, request: Request) -> Any:
        s = org()
        rec = s.data.get(sobject, {}).get(record_id)
        if rec is None:
            return _err(404, "NOT_FOUND", "The requested resource does not exist")
        body = await request.json()
        if bad := _check_writable(sobject, body):
            return bad
        rec.update(body)
        if sobject == "Case" and "Status" in body:
            rec["IsClosed"] = body["Status"] == "Closed"
        s.writes.append({"op": "update", "sobject": sobject, "id": record_id, "body": body})
        return Response(status_code=204)

    @app.patch("/services/data/{version}/sobjects/{sobject}/{ext_field}/{ext_value}")
    async def upsert(version: str, sobject: str, ext_field: str, ext_value: str, request: Request) -> Any:
        s = org()
        if sobject != "Task" or ext_field != "Agent_Request_Id__c":
            return _err(400, "INVALID_FIELD", f"{ext_field} is not an external ID field on {sobject}")
        body = await request.json()
        if bad := _check_writable(sobject, body):
            return bad
        existing = next((r for r in s.data[sobject].values() if r.get(ext_field) == ext_value), None)
        if existing:
            existing.update(body)
            s.writes.append({"op": "upsert-update", "sobject": sobject, "id": existing["Id"], "body": body})
            return JSONResponse({"id": existing["Id"], "success": True, "errors": [], "created": False}, status_code=200)
        rid = to_18(f"{KEY_PREFIX[sobject]}Hs00009{len(s.data[sobject]) + 1:05d}")
        s.data[sobject][rid] = {"Id": rid, "Status": "Not Started", **body, ext_field: ext_value}
        s.writes.append({"op": "upsert-create", "sobject": sobject, "id": rid, "body": body})
        return JSONResponse({"id": rid, "success": True, "errors": [], "created": True}, status_code=201)

    return app
