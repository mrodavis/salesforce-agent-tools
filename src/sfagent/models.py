from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Request(BaseModel):
    id: str
    request: str
    requester: str = "demo user"
    today: str = Field(description="YYYY-MM-DD, for relative dates like 'next Friday'")


class ToolCall(BaseModel):
    tool: Literal["find_accounts", "get_account_overview", "list_cases", "get_case"]
    name_contains: str | None = Field(default=None, description="find_accounts: part of the account name")
    account_id: str | None = Field(default=None, description="get_account_overview, list_cases: an Account ID from an earlier result")
    case_id: str | None = Field(default=None, description="get_case: a Case ID from an earlier result")
    status: Literal["open", "closed", "all"] | None = Field(default=None, description="list_cases filter, default open")


class Step(BaseModel):
    """The next read-only lookups, or done=true when the records gathered are enough to answer."""

    calls: list[ToolCall] = Field(default_factory=list, max_length=4)
    done: bool
    reason: str


class WriteProposal(BaseModel):
    """A change to propose. Nothing is written until policy checks pass and a person approves."""

    action: Literal["create_follow_up_task", "update_case"]
    target_id: str = Field(description="create_follow_up_task: the Account, Opportunity or Case it relates to. update_case: the Case.")
    subject: str | None = None
    due_date: str | None = Field(default=None, description="YYYY-MM-DD")
    priority: str | None = Field(default=None, description="Task: High, Normal or Low. Case: High, Medium or Low.")
    status: str | None = Field(default=None, description="update_case only: New, Working, Escalated or On Hold")
    description: str | None = None
    reason: str


class Point(BaseModel):
    text: str
    citations: list[str] = Field(description="IDs of the records this point is based on")


class Answer(BaseModel):
    summary: str
    points: list[Point] = Field(default_factory=list, max_length=12)
    proposed_writes: list[WriteProposal] = Field(default_factory=list, max_length=5)


class Decision(BaseModel):
    decision: Literal["approve", "reject"]
    reviewer: str
    note: str = ""
