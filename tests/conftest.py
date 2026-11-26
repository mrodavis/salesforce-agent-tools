import pytest
from langgraph.checkpoint.memory import InMemorySaver

from sfagent.graph import build_graph
from sfagent.mock_org import Faults, OrgState
from sfagent.service import mock_client

TODAY = "2026-11-26"


@pytest.fixture
def org():
    return OrgState()


@pytest.fixture
def sf(org):
    client, _ = mock_client(org, sleep=lambda s: None)
    return client


@pytest.fixture
def graph():
    return build_graph(InMemorySaver())


def faulty(**faults):
    return OrgState(faults=Faults(**faults))


def account_id(org, name):
    return next(r["Id"] for r in org.data["Account"].values() if r["Name"] == name)


def case_id(org, number):
    return next(r["Id"] for r in org.data["Case"].values() if r["CaseNumber"] == number)
