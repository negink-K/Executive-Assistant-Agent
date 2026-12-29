"""Strict Pydantic v2 schemas for tool contracts and executive briefing output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PriorityLevel = Literal["urgent", "high", "normal", "low"]
ChannelType = Literal["email", "calendar_decline"]


class CalendarEvent(BaseModel):
    """Represents a scheduled block on the synthetic executive calendar."""

    event_id: str = Field(description="Unique event identifier.", min_length=2)
    title: str = Field(description="Meeting title.", min_length=2)
    start_time: str = Field(description="24-hour HH:MM start time.", pattern=r"^\d{2}:\d{2}$")
    end_time: str = Field(description="24-hour HH:MM end time.", pattern=r"^\d{2}:\d{2}$")
    attendees: list[str] = Field(default_factory=list)
    is_flexible: bool = Field(description="Whether the block can be moved if needed.")


class InboxMessage(BaseModel):
    """Represents a triaged message from the synthetic executive inbox."""

    message_id: str = Field(description="Unique message identifier.", min_length=2)
    sender_name: str = Field(description="Sender display name.", min_length=2)
    sender_email: str = Field(description="Sender email address.")
    subject: str = Field(description="Message subject line.", min_length=2)
    priority: PriorityLevel = Field(description="Assigned triage urgency.")
    action_needed: str = Field(description="Summary of requested action.")


class ActionItem(BaseModel):
    """Represents a prioritized follow-up action in the executive briefing."""

    owner: str = Field(description="Person or stakeholder involved.", min_length=2)
    priority: PriorityLevel = Field(description="Action urgency level.")
    summary: str = Field(description="Concrete action summary.", min_length=5)
    recommended_slot: str | None = Field(
        default=None,
        description="Optional conflict-free time window (e.g. '11:00-11:30').",
    )


class ExecutiveBriefing(BaseModel):
    """Structured final output emitted by the tool-free briefing formatter agent."""

    executive_name: str = Field(description="Supported executive name.")
    briefing_date: str = Field(description="ISO YYYY-MM-DD briefing date.", pattern=r"^\d{4}-\d{2}-\d{2}$")
    top_priorities: list[ActionItem] = Field(
        description="Ordered list of urgent and high-priority actions.",
        min_length=1,
    )
    open_focus_windows: list[str] = Field(
        default_factory=list,
        description="Available conflict-free calendar windows.",
    )
    drafted_replies_count: int = Field(
        description="Number of stakeholder reply drafts prepared.",
        ge=0,
        le=20,
    )
    safety_summary: str = Field(
        description="Confirmation that no external sends ran without HITL approval."
    )


class CommunicationResult(BaseModel):
    """Result returned after HITL confirmation and communication dispatch."""

    status: Literal["confirmed", "pending_confirmation", "rejected", "error"]
    dispatch_id: str | None = Field(default=None)
    recipient_email: str
    channel: ChannelType
    message: str


class StructuredToolError(BaseModel):
    """Guided error payload returned to the LLM for self-recovery."""

    status: Literal["error"] = "error"
    error_code: str = Field(description="Machine-readable error category.")
    error_message: str = Field(description="Human-readable description of the error.")
    recovery_instruction: str = Field(
        description="Next step the model should take to recover safely."
    )
