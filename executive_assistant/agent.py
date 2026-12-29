"""Multi-agent ADK orchestration, plugins, compaction, persistent runner, and Agent Engine app."""

from __future__ import annotations

import os
from typing import Any

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.runners import Runner
from google.adk.tools import FunctionTool
from google.genai import types as genai_types

from executive_assistant.core import (
    AgentObservabilityPlugin,
    AppSettings,
    ExecutiveGuardrailPlugin,
    approve_briefing_and_exit_loop,
    build_compaction_config,
    build_directory_mcp_toolset,
    build_memory_service,
    build_session_service,
    check_executive_calendar,
    configure_logging,
    configure_tracing,
    draft_stakeholder_reply,
    find_open_meeting_slots,
    requires_communication_confirmation,
    schedule_async_memory_consolidation,
    send_external_communication,
    triage_priority_inbox,
)
from executive_assistant.prompts import (
    CALENDAR_READER_INSTRUCTION,
    COMMS_DISPATCH_INSTRUCTION,
    COORDINATOR_INSTRUCTION,
    CRITIC_INSTRUCTION,
    FORMATTER_INSTRUCTION,
    GLOBAL_CONSTITUTION,
    INBOX_READER_INSTRUCTION,
    STRATEGIST_INSTRUCTION,
)
from executive_assistant.schemas import ExecutiveBriefing

configure_logging()
_SETTINGS = AppSettings.from_env()
configure_tracing(enable_cloud_trace=_SETTINGS.enable_cloud_trace)
_ROUTER = _SETTINGS.model_router

_SAFETY_CONFIG = genai_types.GenerateContentConfig(
    safety_settings=[
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            threshold=genai_types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            threshold=genai_types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
    ]
)

calendar_reader_agent = LlmAgent(
    name="calendar_reader_agent",
    model=_ROUTER.select_model("retrieval"),
    description="Inspects scheduled executive meetings and identifies conflicts.",
    instruction=CALENDAR_READER_INSTRUCTION,
    include_contents="none",
    tools=[check_executive_calendar],
    output_key="calendar_snapshot",
    generate_content_config=_SAFETY_CONFIG,
)

inbox_reader_agent = LlmAgent(
    name="inbox_reader_agent",
    model=_ROUTER.select_model("retrieval"),
    description="Triages executive inbox messages by priority and action needed.",
    instruction=INBOX_READER_INSTRUCTION,
    include_contents="none",
    tools=[triage_priority_inbox],
    output_key="inbox_snapshot",
    generate_content_config=_SAFETY_CONFIG,
)

context_gatherer_agent = ParallelAgent(
    name="context_gatherer",
    description="Reads calendar and inbox context concurrently.",
    sub_agents=[calendar_reader_agent, inbox_reader_agent],
)

briefing_strategist_agent = LlmAgent(
    name="briefing_strategist_agent",
    model=_ROUTER.select_model("planning"),
    description="Synthesizes daily priorities, open meeting slots, and stakeholder reply drafts.",
    instruction=STRATEGIST_INSTRUCTION,
    tools=[find_open_meeting_slots, draft_stakeholder_reply],
    output_key="draft_briefing",
    generate_content_config=_SAFETY_CONFIG,
)
if os.getenv("ENABLE_DIRECTORY_MCP", "false").lower() == "true":
    briefing_strategist_agent.tools.append(
        build_directory_mcp_toolset(_SETTINGS.directory_mcp_url)
    )

executive_critic_agent = LlmAgent(
    name="executive_critic_agent",
    model=_ROUTER.select_model("critique"),
    description="Validates urgent follow-ups and conflict-free scheduling before approval.",
    instruction=CRITIC_INSTRUCTION,
    tools=[approve_briefing_and_exit_loop],
    output_key="critic_feedback",
    generate_content_config=_SAFETY_CONFIG,
)

briefing_refinement_loop = LoopAgent(
    name="briefing_refinement_loop",
    description="Refines the executive briefing until safety and scheduling checks pass.",
    sub_agents=[briefing_strategist_agent, executive_critic_agent],
    max_iterations=3,
)

# Dedicated tool-free formatter agent so output_schema never disables upstream tools.
briefing_formatter_agent = LlmAgent(
    name="briefing_formatter_agent",
    model=_ROUTER.select_model("formatting"),
    description="Formats the approved briefing into the strict ExecutiveBriefing schema.",
    instruction=FORMATTER_INSTRUCTION,
    output_schema=ExecutiveBriefing,
    output_key="final_briefing",
    generate_content_config=_SAFETY_CONFIG,
)

briefing_pipeline = SequentialAgent(
    name="briefing_pipeline",
    description=(
        "End-to-end daily briefing pipeline: concurrent calendar/inbox reads, "
        "critic refinement loop, and structured JSON formatting."
    ),
    sub_agents=[context_gatherer_agent, briefing_refinement_loop, briefing_formatter_agent],
)

comms_dispatch_agent = LlmAgent(
    name="comms_dispatch_agent",
    model=_ROUTER.select_model("dispatch"),
    description=(
        "Drafts stakeholder replies and dispatches external emails only after "
        "human-in-the-loop confirmation."
    ),
    instruction=COMMS_DISPATCH_INSTRUCTION,
    tools=[
        draft_stakeholder_reply,
        FunctionTool(
            send_external_communication,
            require_confirmation=requires_communication_confirmation,
        ),
    ],
    generate_content_config=_SAFETY_CONFIG,
)

root_agent = LlmAgent(
    name="executive_assistant_coordinator",
    model=_ROUTER.select_model("coordination"),
    description="Primary coordinator routing briefing requests and approved communications.",
    global_instruction=GLOBAL_CONSTITUTION,
    instruction=COORDINATOR_INSTRUCTION,
    sub_agents=[briefing_pipeline, comms_dispatch_agent],
    after_agent_callback=schedule_async_memory_consolidation,
    generate_content_config=_SAFETY_CONFIG,
)

app = App(
    name="executive_assistant",
    root_agent=root_agent,
    events_compaction_config=build_compaction_config(),
    resumability_config=ResumabilityConfig(is_resumable=True),
    plugins=[
        ExecutiveGuardrailPlugin(),
        AgentObservabilityPlugin(),
    ],
)


def create_runner(settings: AppSettings | None = None) -> Runner:
    """Create a persistent ADK Runner wired with SQL/Vertex sessions and memory."""
    cfg = settings or _SETTINGS
    return Runner(
        app=app,
        session_service=build_session_service(cfg),
        memory_service=build_memory_service(cfg),
    )


def create_agent_engine_app() -> Any:
    """Build a Vertex AI Agent Engine AdkApp wrapper with Cloud Trace enabled."""
    from vertexai.agent_engines import AdkApp

    os.environ.setdefault("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", "true")
    return AdkApp(app=app, enable_tracing=True)
