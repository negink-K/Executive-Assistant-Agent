# Executive Assistant Agent

A synthetic multi-agent Executive Assistant built with the Google Agent Development Kit (ADK), Streamable HTTP Model Context Protocol (MCP), OpenTelemetry tracing, and production AgentOps best practices.

## Architecture

    User Request
       |
       v
    executive_assistant_coordinator [gemini-2.5-flash]
       |-- briefing_pipeline (SequentialAgent)
       |     |-- context_gatherer (ParallelAgent)
       |     |     |-- calendar_reader_agent [gemini-2.5-flash] -> check_executive_calendar
       |     |     +-- inbox_reader_agent [gemini-2.5-flash] -> triage_priority_inbox
       |     |-- briefing_refinement_loop (LoopAgent, max_iterations=3)
       |     |     |-- briefing_strategist_agent [gemini-2.5-pro] -> find_open_meeting_slots, draft_stakeholder_reply
       |     |     +-- executive_critic_agent [gemini-2.5-flash] -> approve_briefing_and_exit_loop
       |     +-- briefing_formatter_agent [gemini-2.5-flash] (tool-free, output_schema=ExecutiveBriefing)
       +-- comms_dispatch_agent [gemini-2.5-flash]
             |-- draft_stakeholder_reply
             +-- send_external_communication (HITL pause via request_confirmation)

## Mapping to the 5 Training Modules

1. Module 1 - Multi-Agent Orchestration: Coordinator + SequentialAgent + ParallelAgent + LoopAgent + tool-free formatter + strategic ModelRouter (gemini-2.5-flash vs. gemini-2.5-pro).
2. Module 2 - Tools, Schemas & MCP: Typed verb_object tools with Google-style docstrings, Pydantic v2 schemas (ExecutiveBriefing), structured recovery_instruction error handling, and a Streamable HTTP MCPServer (mcp>=2.0) with allowlisted McpToolset.
3. Module 3 - Context & Memory: EventsCompactionConfig + token-aware sliding-window compaction, persistent DatabaseSessionService / VertexAiSessionService, and background asyncio.create_task memory consolidation.
4. Module 4 - Quality, Guardrails & Observability: Deterministic BasePlugin guardrails, ResumabilityConfig + ToolContext.request_confirmation() HITL stops, structlog JSON logging of tool_intent vs. tool_outcome, OpenTelemetry + Cloud Trace export, and regex + Cloud DLP PII redaction.
5. Module 5 - Prototype to Production: Offline unit tests, golden ADK eval suite (adk eval), GitHub Actions CI, Dockerfile, Terraform IaC, and Secret Manager integration.

## Local Quickstart

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    cp .env.example .env
    pytest tests/test_executive_assistant.py -v
    ruff check .
    adk eval executive_assistant tests/evals/executive_assistant.evalset.json --config_file_path=tests/evals/test_config.json
    adk web --trace_to_cloud .

## Deployment & Infrastructure as Code

Vertex AI Agent Engine:

    adk deploy agent_engine --project=$GOOGLE_CLOUD_PROJECT --region=us-central1 --display_name="Executive Assistant Agent" --trace_to_cloud executive_assistant

Cloud Run:

    gcloud run deploy executive-assistant-agent --source . --region us-central1 --project $GOOGLE_CLOUD_PROJECT --no-allow-unauthenticated --set-env-vars="ENABLE_CLOUD_TRACE=true,ENABLE_CLOUD_DLP=true,SECRET_MANAGER_ENABLED=true" --set-secrets="SESSION_DB_URL=executive-assistant-session-db-url:latest"

Terraform:

    cd infra/terraform
    terraform init
    terraform plan -var="project_id=$GOOGLE_CLOUD_PROJECT"
    terraform apply -var="project_id=$GOOGLE_CLOUD_PROJECT"
