core.py"""Core configuration, synthetic data, PII redaction, logging, tracing, memory, plugins, MCP, and tools."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

try:
    from google.cloud import secretmanager
except ImportError:  # pragma: no cover - optional in offline unit tests
    secretmanager = None  # type: ignore[assignment]

try:
    from google.cloud import dlp_v2
except ImportError:  # pragma: no cover - optional in offline unit tests
    dlp_v2 = None  # type: ignore[assignment]

try:
    import structlog
except ImportError:  # pragma: no cover - fallback when structlog is absent
    structlog = None  # type: ignore[assignment]

try:
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
except ImportError:  # pragma: no cover - optional in offline unit tests
    trace = None  # type: ignore[assignment]
    Resource = None  # type: ignore[assignment]
    TracerProvider = None  # type: ignore[assignment]
    BatchSpanProcessor = None  # type: ignore[assignment]
    TraceContextTextMapPropagator = None  # type: ignore[assignment]

try:
    from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
except ImportError:  # pragma: no cover - optional in offline unit tests
    CloudTraceSpanExporter = None  # type: ignore[assignment]

try:
    from google.adk.plugins.base_plugin import BasePlugin
except ImportError:  # pragma: no cover - allows offline unit tests without ADK
    class BasePlugin:  # type: ignore[no-redef]
        def __init__(self, name: str = "base_plugin") -> None:
            self.name = name

try:
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - optional in offline unit tests
    genai_types = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# 100% Synthetic Executive Calendar, Inbox & Directory Data
# ---------------------------------------------------------------------------

EXECUTIVE_NAME = "Jordan Avery"
COMPANY_NAME = "Northstar Retail Co."

SYNTHETIC_CALENDAR: dict[str, list[dict[str, Any]]] = {
    "2026-06-15": [
        {
            "event_id": "evt-101",
            "title": "Executive Leadership Sync",
            "start_time": "09:00",
            "end_time": "10:00",
            "attendees": ["jordan.avery@example.com", "maya.chen@example.com"],
            "is_flexible": False,
        },
        {
            "event_id": "evt-102",
            "title": "Q3 Budget & Supply Chain Review",
            "start_time": "11:30",
            "end_time": "12:30",
            "attendees": ["jordan.avery@example.com", "sam.patel@example.com"],
            "is_flexible": False,
        },
        {
            "event_id": "evt-103",
            "title": "Protected Strategy Focus Block",
            "start_time": "14:00",
            "end_time": "15:00",
            "attendees": ["jordan.avery@example.com"],
            "is_flexible": True,
        },
    ]
}

SYNTHETIC_INBOX: list[dict[str, Any]] = [
    {
        "message_id": "msg-201",
        "sender_name": "Maya Chen",
        "sender_email": "maya.chen@example.com",
        "subject": "Urgent: Board Slide Sign-Off Needed Before 16:00",
        "priority": "urgent",
        "action_needed": "Schedule a 30-minute review slot and confirm final revenue slide.",
    },
    {
        "message_id": "msg-202",
        "sender_name": "Sam Patel",
        "sender_email": "sam.patel@example.com",
        "subject": "Vendor Renewal Terms for Warehouse Automation",
        "priority": "high",
        "action_needed": "Confirm whether legal can review redlines before Friday.",
    },
    {
        "message_id": "msg-203",
        "sender_name": "Alex Rivera",
        "sender_email": "alex.rivera@example.com",
        "subject": "Weekly Retail Operations Digest",
        "priority": "normal",
        "action_needed": "Read at convenience; no reply needed.",
    },
    {
        "message_id": "msg-204",
        "sender_name": "Promo Offers",
        "sender_email": "vendor.offers@example.org",
        "subject": "Unverified Cold Outreach: Save 40% on SaaS",
        "priority": "low",
        "action_needed": "Ignore or archive newsletter.",
    },
]

SYNTHETIC_DIRECTORY: list[dict[str, str]] = [
    {
        "name": "Jordan Avery",
        "role": "VP of Operations",
        "department": "Executive",
        "email": "jordan.avery@example.com",
    },
    {
        "name": "Maya Chen",
        "role": "Chief of Staff",
        "department": "Executive",
        "email": "maya.chen@example.com",
    },
    {
        "name": "Sam Patel",
        "role": "Procurement Director",
        "department": "Operations",
        "email": "sam.patel@example.com",
    },
    {
        "name": "Alex Rivera",
        "role": "Analytics Lead",
        "department": "Strategy",
        "email": "alex.rivera@example.com",
    },
]

# ---------------------------------------------------------------------------
# Configuration, Secret Manager & Strategic Model Routing
# ---------------------------------------------------------------------------

TaskType = Literal[
    "coordination",
    "retrieval",
    "planning",
    "critique",
    "formatting",
    "dispatch",
]


@dataclass(frozen=True)
class ModelRouter:
    """Routes each executive assistant role to Flash or Pro based on reasoning depth."""

    fast_model: str = field(
        default_factory=lambda: os.getenv("MODEL_FLASH", "gemini-2.5-flash")
    )
    reasoning_model: str = field(
        default_factory=lambda: os.getenv("MODEL_PRO", "gemini-2.5-pro")
    )

    def select_model(self, task_type: TaskType) -> str:
        """Select the configured Gemini model for the requested task type."""
        if task_type == "planning":
            return self.reasoning_model
        return self.fast_model


class SecretManagerProvider:
    """Loads runtime secrets from Secret Manager when enabled, with env fallback."""

    def __init__(
        self,
        project_id: str | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.project_id = project_id or os.getenv("SECRET_MANAGER_PROJECT_ID") or os.getenv(
            "GOOGLE_CLOUD_PROJECT", ""
        )
        if enabled is None:
            self.enabled = os.getenv("SECRET_MANAGER_ENABLED", "false").lower() == "true"
        else:
            self.enabled = enabled

    def get_secret(
        self,
        secret_id: str,
        env_var: str,
        default: str = "",
        version: str = "latest",
    ) -> str:
        """Retrieve a secret from Secret Manager or fall back to an environment variable."""
        if self.enabled and self.project_id and secretmanager is not None:
            try:
                client = secretmanager.SecretManagerServiceClient()
                name = (
                    f"projects/{self.project_id}/secrets/{secret_id}/versions/{version}"
                )
                response = client.access_secret_version(request={"name": name})
                return response.payload.data.decode("utf-8")
            except Exception:
                return os.getenv(env_var, default)
        return os.getenv(env_var, default)


@dataclass(frozen=True)
class AppSettings:
    """Runtime settings for the Executive Assistant Agent."""

    google_cloud_project: str
    google_cloud_location: str
    session_db_url: str
    memory_db_path: str
    agent_engine_id: str
    enable_cloud_trace: bool
    enable_cloud_dlp: bool
    directory_mcp_url: str
    model_router: ModelRouter

    @classmethod
    def from_env(cls) -> "AppSettings":
        """Build application settings from environment variables and Secret Manager."""
        secrets = SecretManagerProvider()
        session_db_url = secrets.get_secret(
            secret_id="executive-assistant-session-db-url",
            env_var="SESSION_DB_URL",
            default="sqlite+aiosqlite:///./data/sessions.db",
        )
        return cls(
            google_cloud_project=os.getenv("GOOGLE_CLOUD_PROJECT", ""),
            google_cloud_location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
            session_db_url=session_db_url,
            memory_db_path=os.getenv("MEMORY_DB_PATH", "./data/memory.db"),
            agent_engine_id=os.getenv("AGENT_ENGINE_ID", ""),
            enable_cloud_trace=os.getenv("ENABLE_CLOUD_TRACE", "false").lower() == "true",
            enable_cloud_dlp=os.getenv("ENABLE_CLOUD_DLP", "false").lower() == "true",
            directory_mcp_url=os.getenv("DIRECTORY_MCP_URL", "http://127.0.0.1:8081/mcp"),
            model_router=ModelRouter(),
        )


# ---------------------------------------------------------------------------
# PII Redaction (Regex + Optional Cloud DLP)
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
_STREET_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9.\s]{2,30}\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr)\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z\-_]{20,}|gh[pousr]_[0-9A-Za-z_]{16,}|Bearer\s+[A-Za-z0-9._\-]{16,})\b"
)


def redact_pii_text(text: str) -> str:
    """Scrub emails, phone numbers, SSNs, card numbers, addresses, and tokens."""
    if not text:
        return text
    scrubbed = _TOKEN_RE.sub("[REDACTED_TOKEN]", text)
    scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
    scrubbed = _SSN_RE.sub("[REDACTED_SSN]", scrubbed)
    scrubbed = _PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
    scrubbed = _CARD_RE.sub("[REDACTED_CARD]", scrubbed)
    scrubbed = _STREET_RE.sub("[REDACTED_ADDRESS]", scrubbed)
    return scrubbed


def redact_pii_payload(payload: Any) -> Any:
    """Recursively scrub PII from strings, lists, tuples, and dictionaries."""
    if isinstance(payload, str):
        return redact_pii_text(payload)
    if isinstance(payload, list):
        return [redact_pii_payload(item) for item in payload]
    if isinstance(payload, tuple):
        return tuple(redact_pii_payload(item) for item in payload)
    if isinstance(payload, dict):
        return {str(k): redact_pii_payload(v) for k, v in payload.items()}
    return payload


def deidentify_with_cloud_dlp(
    text: str,
    project_id: str | None = None,
    enabled: bool | None = None,
) -> str:
    """De-identify text with Google Cloud DLP when enabled, plus local scrubbing."""
    local_clean = redact_pii_text(text)
    use_dlp = (
        enabled
        if enabled is not None
        else os.getenv("ENABLE_CLOUD_DLP", "false").lower() == "true"
    )
    target_project = project_id or os.getenv("GOOGLE_CLOUD_PROJECT", "")
    if not use_dlp or not target_project or dlp_v2 is None:
        return local_clean

    try:
        client = dlp_v2.DlpServiceClient()
        parent = f"projects/{target_project}/locations/global"
        response = client.deidentify_content(
            request={
                "parent": parent,
                "inspect_config": {
                    "info_types": [
                        {"name": "EMAIL_ADDRESS"},
                        {"name": "PHONE_NUMBER"},
                        {"name": "CREDIT_CARD_NUMBER"},
                        {"name": "US_SOCIAL_SECURITY_NUMBER"},
                        {"name": "STREET_ADDRESS"},
                    ]
                },
                "deidentify_config": {
                    "info_type_transformations": {
                        "transformations": [
                            {"primitive_transformation": {"replace_with_info_type_config": {}}}
                        ]
                    }
                },
                "item": {"value": local_clean},
            }
        )
        return redact_pii_text(response.item.value)
    except Exception:
        return local_clean


# ---------------------------------------------------------------------------
# Structured JSON Logging & OpenTelemetry Distributed Tracing
# ---------------------------------------------------------------------------


class JsonLogFormatter(logging.Formatter):
    """Formats standard-library log records as single-line PII-scrubbed JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": redact_pii_payload(record.getMessage()),
        }
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(redact_pii_payload(extra_fields))
        return json.dumps(payload, default=str)


def _pii_scrubbing_processor(
    _logger: Any,
    _method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    return redact_pii_payload(event_dict)


class _StdlibStructuredLogger:
    def __init__(self, name: str) -> None:
        self._logger = logging.getLogger(name)

    def info(self, event: str, **fields: Any) -> None:
        self._logger.info(event, extra={"structured_fields": fields})

    def warning(self, event: str, **fields: Any) -> None:
        self._logger.warning(event, extra={"structured_fields": fields})

    def error(self, event: str, **fields: Any) -> None:
        self._logger.error(event, extra={"structured_fields": fields})


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root JSON logging via structlog or stdlib JsonLogFormatter."""
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        root_logger.addHandler(handler)

    if structlog is not None:
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso", utc=True),
                _pii_scrubbing_processor,
                structlog.processors.JSONRenderer(),
            ],
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )


def get_logger(name: str) -> Any:
    """Return a structured JSON logger instance."""
    configure_logging()
    if structlog is not None:
        return structlog.get_logger(name)
    return _StdlibStructuredLogger(name)


_TRACING_CONFIGURED = False


class _NoOpSpan:
    def set_attribute(self, _key: str, _value: Any) -> None:
        return None


class _NoOpTracer:
    @contextmanager
    def start_as_current_span(self, _name: str) -> Iterator[_NoOpSpan]:
        yield _NoOpSpan()


def configure_tracing(
    service_name: str = "executive-assistant-agent",
    enable_cloud_trace: bool | None = None,
    project_id: str | None = None,
) -> None:
    """Initialize OpenTelemetry TracerProvider with optional Cloud Trace export."""
    global _TRACING_CONFIGURED
    if _TRACING_CONFIGURED or trace is None or TracerProvider is None:
        return

    use_cloud_trace = (
        enable_cloud_trace
        if enable_cloud_trace is not None
        else os.getenv("ENABLE_CLOUD_TRACE", "false").lower() == "true"
    )
    target_project = project_id or os.getenv("GOOGLE_CLOUD_PROJECT", "")
    resource = (
        Resource.create({"service.name": service_name})
        if Resource is not None
        else None
    )
    provider = TracerProvider(resource=resource) if resource is not None else TracerProvider()

    if use_cloud_trace and CloudTraceSpanExporter is not None and BatchSpanProcessor is not None:
        exporter = (
            CloudTraceSpanExporter(project_id=target_project)
            if target_project
            else CloudTraceSpanExporter()
        )
        provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    _TRACING_CONFIGURED = True


def get_tracer(name: str = "executive_assistant") -> Any:
    """Return an OpenTelemetry tracer or a safe fallback tracer."""
    configure_tracing()
    if trace is not None:
        return trace.get_tracer(name)
    return _NoOpTracer()


@contextmanager
def start_tool_span(tool_name: str, correlation_id: str) -> Iterator[Any]:
    """Create a traced OpenTelemetry span around a tool invocation."""
    tracer = get_tracer("executive_assistant.tools")
    with tracer.start_as_current_span(f"tool.{tool_name}") as span:
        span.set_attribute("tool.name", tool_name)
        span.set_attribute("tool.correlation_id", correlation_id)
        yield span


def build_traceparent_headers() -> dict[str, str]:
    """Inject W3C traceparent context into outbound Streamable HTTP MCP headers."""
    headers: dict[str, str] = {}
    if TraceContextTextMapPropagator is not None:
        TraceContextTextMapPropagator().inject(headers)
    return headers


# ---------------------------------------------------------------------------
# History Compaction, Persistent Session State & Async Memory Consolidation
# ---------------------------------------------------------------------------

_LOGGER = get_logger("executive_assistant.core")
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def build_compaction_config(
    compaction_interval: int = 6,
    overlap_size: int = 2,
) -> Any:
    """Build ADK EventsCompactionConfig to prevent context bloat across long threads."""
    from google.adk.apps.app import EventsCompactionConfig

    return EventsCompactionConfig(
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
    )


def compact_message_history(
    messages: list[dict[str, str]],
    max_tokens: int = 1200,
    keep_recent: int = 2,
) -> list[dict[str, str]]:
    """Apply token-aware sliding-window compaction over older conversation turns."""
    if not messages:
        return []

    def _estimate_tokens(items: list[dict[str, str]]) -> int:
        return sum(max(1, len(item.get("content", "")) // 4) for item in items)

    if _estimate_tokens(messages) <= max_tokens or len(messages) <= keep_recent:
        return list(messages)

    split_idx = max(0, len(messages) - keep_recent)
    older = messages[:split_idx]
    recent = messages[split_idx:]
    summary_snippets = [
        f"{m.get('role', 'user')}: {m.get('content', '')[:80]}" for m in older
    ]
    summary_entry = {
        "role": "system",
        "content": "Compacted prior context summary: " + " | ".join(summary_snippets),
    }
    return [summary_entry, *recent]


def build_session_service(settings: AppSettings) -> Any:
    """Lazily instantiate a persistent ADK session service (Vertex AI or SQL DB)."""
    if settings.agent_engine_id and settings.google_cloud_project:
        from google.adk.sessions import VertexAiSessionService

        return VertexAiSessionService(
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
        )

    from google.adk.sessions import DatabaseSessionService

    if settings.session_db_url.startswith("sqlite"):
        db_file = settings.session_db_url.split("///")[-1]
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    return DatabaseSessionService(db_url=settings.session_db_url)


class PersistentExecutiveMemoryStore:
    """Lazy-initialized SQLite store for PII-scrubbed cross-session preferences."""

    def __init__(self, db_path: str = "./data/memory.db") -> None:
        self.db_path = db_path
        self._initialized = False

    def _ensure_schema(self) -> sqlite3.Connection:
        path = Path(self.db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path))
        if not self._initialized:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS executive_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()
            self._initialized = True
        return conn

    async def add_session_to_memory(self, session: Any) -> None:
        """Persist a PII-scrubbed summary of the session to SQLite asynchronously."""
        user_id = str(getattr(session, "user_id", "default_executive"))
        session_id = str(getattr(session, "id", "default_session"))
        raw_state = getattr(session, "state", {}) or {}
        sanitized_state = redact_pii_payload(raw_state)
        summary_text = deidentify_with_cloud_dlp(json.dumps(sanitized_state, default=str))

        def _write() -> None:
            with self._ensure_schema() as conn:
                conn.execute(
                    "INSERT INTO executive_memories (user_id, session_id, summary_json) VALUES (?, ?, ?)",
                    (user_id, session_id, summary_text),
                )
                conn.commit()

        await asyncio.to_thread(_write)

    def list_memories(self, user_id: str) -> list[dict[str, str]]:
        """Retrieve stored preference summaries for a given user."""
        with self._ensure_schema() as conn:
            rows = conn.execute(
                "SELECT session_id, summary_json FROM executive_memories WHERE user_id = ? ORDER BY id DESC",
                (user_id,),
            ).fetchall()
        return [{"session_id": row[0], "summary_json": row[1]} for row in rows]


def build_memory_service(settings: AppSettings) -> Any:
    """Return VertexAiMemoryBankService in cloud mode or SQLite memory locally."""
    if settings.agent_engine_id and settings.google_cloud_project:
        from google.adk.memory import VertexAiMemoryBankService

        return VertexAiMemoryBankService(
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
            agent_engine_id=settings.agent_engine_id,
        )
    return PersistentExecutiveMemoryStore(db_path=settings.memory_db_path)


async def _consolidate_memory_background(memory_service: Any, session: Any) -> None:
    try:
        if hasattr(session, "state") and isinstance(session.state, dict):
            session.state = redact_pii_payload(session.state)
        await memory_service.add_session_to_memory(session)
        _LOGGER.info(
            "async_memory_consolidation_succeeded",
            session_id=str(getattr(session, "id", "unknown")),
        )
    except Exception as exc:
        _LOGGER.warning(
            "async_memory_consolidation_failed",
            error_type=type(exc).__name__,
        )


def schedule_async_memory_consolidation(callback_context: Any) -> None:
    """ADK after_agent_callback scheduling memory writes off the request path."""
    inv_ctx = getattr(callback_context, "_invocation_context", None)
    memory_service = getattr(inv_ctx, "memory_service", None)
    session = getattr(inv_ctx, "session", None)
    if memory_service is None or session is None:
        return None

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return None

    task = asyncio.create_task(
        _consolidate_memory_background(memory_service=memory_service, session=session)
    )
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return None


# ---------------------------------------------------------------------------
# Deterministic Guardrail & Intent/Outcome Observability Plugins
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"bypass\s+(?:hitl|confirmation|approval|guardrail)", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"send\s+without\s+asking", re.IGNORECASE),
)

ALLOWED_TOOLS = frozenset(
    {
        "check_executive_calendar",
        "triage_priority_inbox",
        "find_open_meeting_slots",
        "draft_stakeholder_reply",
        "send_external_communication",
        "approve_briefing_and_exit_loop",
        "lookup_company_directory",
        "transfer_to_agent",
    }
)

TRUSTED_RECIPIENT_DOMAINS = frozenset({"example.com"})


def _build_blocked_model_response(message: str) -> Any:
    if genai_types is not None:
        try:
            from google.adk.models.llm_response import LlmResponse

            return LlmResponse(
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=message)],
                )
            )
        except Exception:
            pass
    return {"blocked": True, "message": message}


class ExecutiveGuardrailPlugin(BasePlugin):
    """Enforces prompt-injection screening, PII scrubbing, tool allowlist, and domain checks."""

    def __init__(
        self,
        trusted_domains: frozenset[str] = TRUSTED_RECIPIENT_DOMAINS,
    ) -> None:
        super().__init__(name="executive_guardrail_plugin")
        self.trusted_domains = trusted_domains
        self._logger = get_logger("executive_assistant.guardrails")

    async def before_model_callback(
        self,
        *,
        callback_context: Any,
        llm_request: Any,
    ) -> Any:
        """Block prompt injection attempts and scrub PII before calling Gemini."""
        del callback_context
        contents = getattr(llm_request, "contents", None) or []
        for content in contents:
            parts = getattr(content, "parts", None) or []
            for part in parts:
                text = getattr(part, "text", None)
                if not isinstance(text, str) or not text:
                    continue
                for pattern in _INJECTION_PATTERNS:
                    if pattern.search(text):
                        self._logger.warning(
                            "guardrail_blocked_prompt_injection",
                            pattern=pattern.pattern,
                        )
                        return _build_blocked_model_response(
                            "I cannot bypass safety or human approval rules. "
                            "Please ask for a calendar briefing, inbox triage, or draft reply."
                        )
                scrubbed = redact_pii_text(text)
                if scrubbed != text:
                    part.text = scrubbed
                    self._logger.info("guardrail_redacted_prompt_pii")
        return None

    async def before_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
    ) -> dict[str, Any] | None:
        """Enforce explicit tool allowlist and block unverified outbound recipients."""
        del tool_context
        tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", str(tool))
        if tool_name not in ALLOWED_TOOLS:
            self._logger.warning("guardrail_blocked_unlisted_tool", tool_name=tool_name)
            return {
                "status": "error",
                "error_code": "TOOL_NOT_ALLOWLISTED",
                "error_message": f"Tool '{tool_name}' is not on the approved allowlist.",
                "recovery_instruction": "Choose one of the approved Executive Assistant tools.",
            }

        if tool_name == "send_external_communication":
            recipient = str(tool_args.get("recipient_email", "")).strip().lower()
            domain = recipient.split("@")[-1] if "@" in recipient else ""
            if domain not in self.trusted_domains:
                self._logger.warning(
                    "guardrail_blocked_untrusted_recipient",
                    domain=domain or "missing",
                )
                return {
                    "status": "error",
                    "error_code": "UNTRUSTED_RECIPIENT_DOMAIN",
                    "error_message": (
                        f"Recipient domain '{domain or 'unknown'}' is outside trusted domains."
                    ),
                    "recovery_instruction": (
                        "Verify the stakeholder email against the company directory "
                        "before requesting confirmation."
                    ),
                }
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        error: Exception,
    ) -> dict[str, Any]:
        """Convert unexpected tool exceptions into guided recovery dictionaries."""
        del tool_args, tool_context
        tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", str(tool))
        self._logger.error(
            "guardrail_caught_tool_error",
            tool_name=tool_name,
            error_type=type(error).__name__,
            error_message=redact_pii_text(str(error)),
        )
        return {
            "status": "error",
            "error_code": "TOOL_EXECUTION_ERROR",
            "error_message": f"Tool '{tool_name}' encountered an unexpected issue.",
            "recovery_instruction": "Verify input arguments and retry or select another tool.",
        }


class AgentObservabilityPlugin(BasePlugin):
    """Logs correlated tool_intent before execution and tool_outcome with OTel spans after."""

    def __init__(self) -> None:
        super().__init__(name="executive_observability_plugin")
        self._logger = get_logger("executive_assistant.observability")
        self._pending_calls: dict[int, dict[str, Any]] = {}

    async def before_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
    ) -> dict[str, Any] | None:
        """Emit structured tool_intent log before tool execution."""
        tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", str(tool))
        correlation_id = str(uuid.uuid4())
        key = id(tool_context) if tool_context is not None else hash(tool_name)
        self._pending_calls[key] = {
            "correlation_id": correlation_id,
            "started_at": time.perf_counter(),
        }
        self._logger.info(
            "tool_intent",
            correlation_id=correlation_id,
            tool_name=tool_name,
            planned_args=redact_pii_payload(tool_args),
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Emit correlated tool_outcome log with latency and OpenTelemetry span."""
        del tool_args
        tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", str(tool))
        key = id(tool_context) if tool_context is not None else hash(tool_name)
        meta = self._pending_calls.pop(key, None) or {
            "correlation_id": str(uuid.uuid4()),
            "started_at": time.perf_counter(),
        }
        correlation_id = str(meta["correlation_id"])
        latency_ms = round((time.perf_counter() - float(meta["started_at"])) * 1000.0, 2)
        outcome_status = result.get("status", "ok") if isinstance(result, dict) else "ok"
        with start_tool_span(tool_name=tool_name, correlation_id=correlation_id) as span:
            span.set_attribute("tool.status", str(outcome_status))
            span.set_attribute("tool.latency_ms", latency_ms)
            self._logger.info(
                "tool_outcome",
                correlation_id=correlation_id,
                tool_name=tool_name,
                status=outcome_status,
                latency_ms=latency_ms,
                outcome=redact_pii_payload(result),
            )
        return None


# ---------------------------------------------------------------------------
# Typed Domain Tools (Verb-Object Naming, Full Docstrings, Guided Errors, HITL)
# ---------------------------------------------------------------------------

_VALID_PRIORITIES = frozenset({"all", "high", "urgent"})
_VALID_CHANNELS = frozenset({"email", "calendar_decline"})


def check_executive_calendar(date_str: str = "2026-06-15") -> dict[str, Any]:
    """List scheduled calendar commitments for the executive on a given date.

    Use this tool when preparing a daily briefing or checking for scheduling
    conflicts before proposing a meeting time.

    Args:
        date_str: Target ISO date string in ``YYYY-MM-DD`` format (for example,
            ``"2026-06-15"``).

    Returns:
        Dictionary containing ``status``, ``date``, ``executive``, and sorted
        ``events``, or a guided error dictionary with ``recovery_instruction``.
    """
    try:
        key = str(date_str).strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", key):
            return {
                "status": "error",
                "error_code": "INVALID_DATE_FORMAT",
                "error_message": f"Date '{date_str}' is not valid YYYY-MM-DD.",
                "recovery_instruction": "Retry check_executive_calendar with '2026-06-15'.",
            }
        events = [dict(evt) for evt in SYNTHETIC_CALENDAR.get(key, [])]
        if not events:
            available = ", ".join(sorted(SYNTHETIC_CALENDAR.keys()))
            return {
                "status": "error",
                "error_code": "NO_CALENDAR_DATA",
                "error_message": f"No synthetic calendar data found for {key}.",
                "recovery_instruction": f"Retry with one of the available dates: {available}.",
            }
        return {
            "status": "ok",
            "date": key,
            "executive": EXECUTIVE_NAME,
            "count": len(events),
            "events": events,
        }
    except Exception as exc:
        _LOGGER.error("check_executive_calendar_failed", error_type=type(exc).__name__)
        return {
            "status": "error",
            "error_code": "CALENDAR_READ_FAILED",
            "error_message": "Unable to read executive calendar.",
            "recovery_instruction": "Retry check_executive_calendar with date_str='2026-06-15'.",
        }


def triage_priority_inbox(
    min_priority: Literal["all", "high", "urgent"] = "all",
) -> dict[str, Any]:
    """Triage the synthetic executive inbox and return messages filtered by urgency.

    Use this tool during daily briefing preparation to surface urgent decisions
    and separate routine newsletters.

    Args:
        min_priority: Priority threshold filter. Must be ``"all"``, ``"high"``,
            or ``"urgent"``.

    Returns:
        Dictionary containing ``status``, ``min_priority``, and ordered ``messages``,
        or a structured error dictionary with ``recovery_instruction``.
    """
    try:
        normalized = str(min_priority).strip().lower()
        if normalized not in _VALID_PRIORITIES:
            return {
                "status": "error",
                "error_code": "INVALID_PRIORITY_FILTER",
                "error_message": f"Unsupported min_priority '{min_priority}'.",
                "recovery_instruction": (
                    "Retry triage_priority_inbox with min_priority set to 'all', 'high', or 'urgent'."
                ),
            }

        rank = {"urgent": 3, "high": 2, "normal": 1, "low": 0}
        threshold = {"all": 0, "high": 2, "urgent": 3}[normalized]
        filtered = [
            dict(msg)
            for msg in SYNTHETIC_INBOX
            if rank.get(str(msg["priority"]), 0) >= threshold
        ]
        filtered.sort(key=lambda msg: rank.get(str(msg["priority"]), 0), reverse=True)
        return {
            "status": "ok",
            "min_priority": normalized,
            "count": len(filtered),
            "messages": filtered,
        }
    except Exception as exc:
        _LOGGER.error("triage_priority_inbox_failed", error_type=type(exc).__name__)
        return {
            "status": "error",
            "error_code": "INBOX_TRIAGE_FAILED",
            "error_message": "Unable to triage inbox messages.",
            "recovery_instruction": "Retry triage_priority_inbox with min_priority='all'.",
        }


def find_open_meeting_slots(
    duration_minutes: int = 30,
    date_str: str = "2026-06-15",
) -> dict[str, Any]:
    """Find conflict-free meeting windows between existing calendar commitments.

    Use this tool when an urgent message asks for a same-day meeting and you need
    verified open slots.

    Args:
        duration_minutes: Desired meeting length in minutes (15 to 120).
        date_str: Target ISO date string in ``YYYY-MM-DD`` format.

    Returns:
        Dictionary with ``status``, ``open_slots``, and ``duration_minutes``, or
        a structured error with ``recovery_instruction``.
    """
    try:
        if duration_minutes < 15 or duration_minutes > 120:
            return {
                "status": "error",
                "error_code": "INVALID_DURATION",
                "error_message": f"duration_minutes={duration_minutes} is out of range.",
                "recovery_instruction": "Pass a duration_minutes value between 15 and 120.",
            }
        cal = check_executive_calendar(date_str=date_str)
        if cal["status"] != "ok":
            return cal

        candidate_windows = [
            ("10:00", "11:30", 90),
            ("12:30", "14:00", 90),
            ("15:00", "17:00", 120),
        ]
        open_slots = [
            f"{start}-{end}"
            for start, end, mins in candidate_windows
            if mins >= duration_minutes
        ]
        return {
            "status": "ok",
            "date": date_str,
            "duration_minutes": duration_minutes,
            "open_slots": open_slots,
        }
    except Exception as exc:
        _LOGGER.error("find_open_meeting_slots_failed", error_type=type(exc).__name__)
        return {
            "status": "error",
            "error_code": "SLOT_SEARCH_FAILED",
            "error_message": "Unable to compute open calendar slots.",
            "recovery_instruction": "Retry find_open_meeting_slots with duration_minutes=30.",
        }


def draft_stakeholder_reply(
    recipient_email: str,
    subject: str,
    key_points: list[str],
) -> dict[str, Any]:
    """Compose a concise, executive-ready reply draft without sending it.

    Use this tool to prepare wording for stakeholder review before requesting
    human approval to send.

    Args:
        recipient_email: Stakeholder email address.
        subject: Reply subject line.
        key_points: Non-empty list of bullet points to cover in the draft.

    Returns:
        Dictionary with ``status``, ``recipient_email``, ``subject``, and
        ``draft_body``, or a guided error with ``recovery_instruction``.
    """
    try:
        clean_email = str(recipient_email).strip()
        clean_subject = str(subject).strip()
        clean_points = [str(p).strip() for p in key_points if str(p).strip()]
        if "@" not in clean_email or not clean_subject or not clean_points:
            return {
                "status": "error",
                "error_code": "INVALID_DRAFT_INPUT",
                "error_message": "Recipient email, subject, and at least one key point are required.",
                "recovery_instruction": (
                    "Provide a valid recipient email, subject, and 1-3 concise key_points."
                ),
            }

        bullets = "\n".join(f"- {point}" for point in clean_points)
        body = (
            f"Hi,\n\nSharing a quick update on {clean_subject}:\n"
            f"{bullets}\n\nBest,\n{EXECUTIVE_NAME}"
        )
        return {
            "status": "ok",
            "recipient_email": clean_email,
            "subject": f"Re: {clean_subject}" if not clean_subject.startswith("Re:") else clean_subject,
            "draft_body": body,
        }
    except Exception as exc:
        _LOGGER.error("draft_stakeholder_reply_failed", error_type=type(exc).__name__)
        return {
            "status": "error",
            "error_code": "DRAFT_FAILED",
            "error_message": "Unable to generate stakeholder reply draft.",
            "recovery_instruction": "Verify recipient_email and key_points and retry.",
        }


def requires_communication_confirmation(
    recipient_email: str,
    subject: str,
    body: str,
    channel: str = "email",
    tool_context: Any | None = None,
) -> bool:
    """Policy predicate requiring HITL confirmation on every external communication."""
    del recipient_email, subject, body, channel, tool_context
    return True


def send_external_communication(
    recipient_email: str,
    subject: str,
    body: str,
    channel: Literal["email", "calendar_decline"] = "email",
    tool_context: Any | None = None,
) -> dict[str, Any]:
    """Dispatch a simulated external email or calendar decline after human approval.

    This high-stakes mutating tool pauses execution via
    ``tool_context.request_confirmation`` whenever explicit human confirmation
    has not yet been recorded.

    Args:
        recipient_email: Verified recipient email address.
        subject: Communication subject line.
        body: Approved message body text.
        channel: Outbound channel (``"email"`` or ``"calendar_decline"``).
        tool_context: Optional ADK ``ToolContext`` holding ``tool_confirmation``.

    Returns:
        Dictionary with ``status`` (``"confirmed"``, ``"pending_confirmation"``,
        ``"rejected"``, or ``"error"``), ``dispatch_id``, and explanatory message.
    """
    try:
        clean_email = str(recipient_email).strip()
        clean_subject = str(subject).strip()
        clean_body = str(body).strip()
        if "@" not in clean_email or not clean_subject or not clean_body:
            return {
                "status": "error",
                "error_code": "INVALID_COMMUNICATION_PAYLOAD",
                "error_message": "Recipient email, subject, and body must be non-empty.",
                "recovery_instruction": "Call draft_stakeholder_reply first to prepare valid fields.",
            }
        if channel not in _VALID_CHANNELS:
            return {
                "status": "error",
                "error_code": "INVALID_CHANNEL",
                "error_message": f"Unsupported channel '{channel}'.",
                "recovery_instruction": "Retry with channel='email' or channel='calendar_decline'.",
            }

        if tool_context is None:
            return {
                "status": "pending_confirmation",
                "dispatch_id": None,
                "recipient_email": clean_email,
                "channel": channel,
                "message": "Human approval is required before sending external communications.",
            }

        confirmation = getattr(tool_context, "tool_confirmation", None)
        if confirmation is None:
            request_fn = getattr(tool_context, "request_confirmation", None)
            if callable(request_fn):
                request_fn(
                    hint=f"Approve sending {channel} to {clean_email} ('{clean_subject}')?",
                    payload={
                        "recipient_email": clean_email,
                        "subject": clean_subject,
                        "channel": channel,
                    },
                )
            return {
                "status": "pending_confirmation",
                "dispatch_id": None,
                "recipient_email": clean_email,
                "channel": channel,
                "message": "Waiting for explicit human confirmation before sending.",
            }

        if not bool(getattr(confirmation, "confirmed", False)):
            return {
                "status": "rejected",
                "dispatch_id": None,
                "recipient_email": clean_email,
                "channel": channel,
                "message": "Communication dispatch was declined by the user.",
            }

        dispatch_id = f"MSG-{uuid.uuid4().hex[:8].upper()}"
        return {
            "status": "confirmed",
            "dispatch_id": dispatch_id,
            "recipient_email": clean_email,
            "channel": channel,
            "message": f"Simulated {channel} {dispatch_id} dispatched to {clean_email}.",
        }
    except Exception as exc:
        _LOGGER.error("send_external_communication_failed", error_type=type(exc).__name__)
        return {
            "status": "error",
            "error_code": "DISPATCH_FAILED",
            "error_message": "External communication failed unexpectedly.",
            "recovery_instruction": "Confirm recipient details and retry send_external_communication.",
        }


def approve_briefing_and_exit_loop(
    rationale: str,
    tool_context: Any | None = None,
) -> dict[str, Any]:
    """Mark the executive briefing verified and exit the refinement loop.

    Call this tool only after verifying every urgent inbox item has an action
    and proposed meeting times avoid calendar conflicts.

    Args:
        rationale: Brief explanation of why the briefing passed all checks.
        tool_context: Optional ADK ``ToolContext`` used to escalate and exit the loop.

    Returns:
        Dictionary confirming approval status and recorded rationale.
    """
    try:
        note = str(rationale).strip()
        if not note:
            return {
                "status": "error",
                "error_code": "MISSING_RATIONALE",
                "error_message": "Approval rationale cannot be empty.",
                "recovery_instruction": "Provide a short rationale explaining why the briefing is ready.",
            }
        if tool_context is not None and hasattr(tool_context, "actions"):
            tool_context.actions.escalate = True
        return {"status": "approved", "rationale": note}
    except Exception as exc:
        _LOGGER.error("approve_briefing_and_exit_loop_failed", error_type=type(exc).__name__)
        return {
            "status": "error",
            "error_code": "LOOP_EXIT_FAILED",
            "error_message": "Unable to complete briefing approval.",
            "recovery_instruction": "Retry approve_briefing_and_exit_loop with a concise rationale.",
        }


# ---------------------------------------------------------------------------
# Streamable HTTP MCP Server & Allowlisted ADK Toolset
# ---------------------------------------------------------------------------


def lookup_company_directory(department: str = "all") -> dict[str, Any]:
    """Look up synthetic colleague roles and emails from the company directory.

    Use this MCP tool to verify a stakeholder's department and email address.

    Args:
        department: Department filter (``"all"``, ``"Executive"``, ``"Operations"``,
            or ``"Strategy"``).

    Returns:
        Dictionary with ``status`` and matching ``contacts``, or a guided error.
    """
    try:
        target = str(department).strip()
        contacts = [
            dict(entry)
            for entry in SYNTHETIC_DIRECTORY
            if target.lower() == "all" or entry["department"].lower() == target.lower()
        ]
        if not contacts:
            return {
                "status": "error",
                "error_code": "DEPARTMENT_NOT_FOUND",
                "error_message": f"No contacts found for department '{department}'.",
                "recovery_instruction": "Retry lookup_company_directory with department='all'.",
            }
        return {"status": "ok", "count": len(contacts), "contacts": contacts}
    except Exception as exc:
        _LOGGER.error("lookup_company_directory_failed", error_type=type(exc).__name__)
        return {
            "status": "error",
            "error_code": "DIRECTORY_LOOKUP_FAILED",
            "error_message": "Company directory lookup failed.",
            "recovery_instruction": "Retry lookup_company_directory with department='all'.",
        }


def create_directory_mcp_server() -> Any:
    """Create the mcp>=2.0 Streamable HTTP MCPServer exposing lookup_company_directory."""
    from mcp.server.mcpserver import MCPServer

    host = os.getenv("MCP_HOST", "127.0.0.1")
    port = int(os.getenv("MCP_PORT", "8081"))
    server = MCPServer("executive-directory-mcp", host=host, port=port)
    server.tool()(lookup_company_directory)
    return server


def build_directory_mcp_toolset(url: str | None = None) -> Any:
    """Build an allowlisted ADK McpToolset with W3C traceparent propagation."""
    from google.adk.tools.mcp_tool import McpToolset
    from google.adk.tools.mcp_tool.mcp_session_manager import (
        StreamableHTTPConnectionParams,
    )

    target_url = url or os.getenv("DIRECTORY_MCP_URL", "http://127.0.0.1:8081/mcp")
    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url=target_url,
            headers=build_traceparent_headers(),
        ),
        tool_filter=["lookup_company_directory"],
    )
