import httpx
import pytest
from conftest import account_id, faulty

from sfagent.auth import AuthError, ClientCredentials
from sfagent.client import ApiLimitReached, SalesforceClient, TransientError
from sfagent.service import mock_client
from sfagent.tools import list_cases


def test_query_follows_next_records_url_to_the_end(org, sf):
    res = list_cases(sf, account_id(org, "Bayview Logistics"), "open")
    assert len(res["records"]["Case"]) == 12
    assert sf.stats.query_pages == 3  # 5 + 5 + 2


def test_record_cap_stops_paging(org):
    sf, _ = mock_client(org, sleep=lambda s: None, max_records=6)
    rows = sf.query("SELECT Id FROM Case")
    assert len(rows) == 6 and sf.stats.query_pages == 2


def test_limit_header_is_tracked_and_the_reserve_is_kept(org):
    org.api_used, org.api_max = 14200, 15000
    sf, _ = mock_client(org, sleep=lambda s: None)
    sf.query("SELECT Id FROM Account LIMIT 1")
    assert (sf.stats.api_used, sf.stats.api_max) == (14201, 15000)
    org.api_used = 14260  # 740 left, under the 5% reserve of 750
    sf.query("SELECT Id FROM Account LIMIT 1")
    with pytest.raises(ApiLimitReached, match="stopping"):
        sf.query("SELECT Id FROM Account LIMIT 1")


def test_503_is_retried_then_succeeds():
    sf, org = mock_client(faulty(unavailable=2), sleep=lambda s: None)
    assert sf.query("SELECT Id FROM Account")
    assert sf.stats.retries == 2


def test_503_gives_up_after_max_retries():
    sf, _ = mock_client(faulty(unavailable=10), sleep=lambda s: None, max_retries=3)
    with pytest.raises(TransientError, match="after 3 retries"):
        sf.query("SELECT Id FROM Account")
    assert sf.stats.requests == 4


def test_request_limit_exceeded_is_not_retried():
    sf, _ = mock_client(faulty(limit_exceeded=True), sleep=lambda s: None)
    with pytest.raises(ApiLimitReached):
        sf.query("SELECT Id FROM Account")
    assert sf.stats.requests == 1 and sf.stats.retries == 0


def test_expired_session_gets_one_new_token(org):
    sf, _ = mock_client(org, sleep=lambda s: None)
    sf.query("SELECT Id FROM Account")
    org.faults.expire_session = 1
    sf.query("SELECT Id FROM Account")
    assert sf.stats.token_refreshes == 1 and org.token_requests == 2


def test_upsert_on_external_id_never_duplicates(org, sf):
    body = {"Subject": "Call back", "WhatId": account_id(org, "Bayview Logistics"), "ActivityDate": "2026-12-01", "Priority": "Normal"}
    first = sf.upsert("Task", "Agent_Request_Id__c", "run-1-1", body)
    again = sf.upsert("Task", "Agent_Request_Id__c", "run-1-1", body)
    assert first["created"] is True and again["created"] is False and first["id"] == again["id"]
    assert sum(1 for t in org.data["Task"].values() if t.get("Agent_Request_Id__c") == "run-1-1") == 1


def test_network_errors_are_retried():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/services/oauth2/token":
            return httpx.Response(200, json={"access_token": "t", "instance_url": "https://acme.my.salesforce.com", "issued_at": "0"})
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("connection reset")
        return httpx.Response(200, json={"totalSize": 0, "done": True, "records": []}, headers={"Sforce-Limit-Info": "api-usage=5/15000"})

    sf = SalesforceClient(
        auth=ClientCredentials("https://login.salesforce.com", "id", "secret"),
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    assert sf.query("SELECT Id FROM Account") == []
    assert sf.stats.retries == 2


def test_token_is_never_sent_over_plain_http():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"access_token": "t", "instance_url": "http://evil.example.net", "issued_at": "0"})

    sf = SalesforceClient(
        auth=ClientCredentials("https://login.salesforce.com", "id", "s"), http=httpx.Client(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(AuthError, match="HTTPS required"):
        sf.query("SELECT Id FROM Account")
