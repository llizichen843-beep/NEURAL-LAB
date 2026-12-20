"""Structured, redacted audit logging for agent execution.

Audit events are single-line JSON on the ``neural_lab.agent.audit``
logger. Arguments are redacted and truncated, results are recorded by
length only, and error messages pass through the same redaction, so
secrets a caller pastes into a task never land in the log verbatim.
"""

import json
import logging
import re

from core.identity import current_user_id

logger = logging.getLogger("neural_lab.agent.audit")

_MAX_LOGGED_ARGUMENT = 120

_REDACTIONS = (
    # Authorization-style bearer tokens.
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-+/=]{8,}"), "Bearer ***"),
    # Common API-key shapes (sk-..., sk-proj-...).
    (re.compile(r"\bsk-[A-Za-z0-9._\-]{8,}"), "sk-***"),
    # key=value / key: value pairs for secret-like field names.
    (
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|password|"
            r"passwd|secret|token)\s*[:=]\s*\S+"
        ),
        r"\1=***",
    ),
)


def redact(text: str) -> str:
    """Mask secret-like substrings; safe to call on any caller text."""
    redacted = text
    for pattern, replacement in _REDACTIONS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def summarize_argument(argument: str) -> dict:
    """Redacted, truncated view of a step argument for audit events."""
    redacted = redact(argument)
    return {
        "argument_preview": redacted[:_MAX_LOGGED_ARGUMENT],
        "argument_length": len(argument),
        "argument_truncated": len(redacted) > _MAX_LOGGED_ARGUMENT,
    }


def emit(event: str, **fields) -> None:
    """Write one structured audit event as a JSON log line.

    Every event carries the authenticated ``user_id`` (an
    operator-chosen name, never a key) for per-user attribution.
    """
    record = {"event": event, "user_id": current_user_id(), **fields}
    logger.info(json.dumps(record, ensure_ascii=False, default=str))
