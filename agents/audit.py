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
    # Credentials embedded in a URL's userinfo
    # (postgres://admin:hunter2@db.internal/app): no secret-like
    # field name precedes the password, so the key=value rule
    # below never fires and it landed in the log verbatim. The
    # userinfo must sit before the first "/" after the scheme,
    # so a colon later in the path (https://host/a:b@c) and a
    # bare port (https://host:8443/) stay readable.
    (
        re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://[^/\s:@]*):[^/\s@]+@"),
        r"\1:***@",
    ),
    # Authorization-style bearer tokens.
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-+/=]{8,}"), "Bearer ***"),
    # Authorization: Basic <base64 credentials> (and other schemes
    # named after the header). Anchored on the header name so ordinary
    # prose like "basic understanding" is left alone.
    (
        re.compile(
            r"(?i)(\bauthorization\s*[:=]\s*(?:basic|bearer|token)\s+)\S+"
        ),
        r"\1***",
    ),
    # Authorization: Digest carries comma-separated parameters
    # (username=..., response="<hash>"); masking only the first
    # \S+ would leave the response hash in the log, so mask to
    # the end of the line.
    (
        re.compile(r"(?i)(\bauthorization\s*[:=]\s*digest\s+)[^\r\n]*"),
        r"\1***",
    ),
    # Cookie / Set-Cookie headers: session cookies are bearer
    # credentials, and the key=value rule below would mask only
    # the first cookie of a "a=1; b=2" list (and names like
    # sessionid/csrftoken match no secret keyword at all), so
    # mask the whole header value to the end of the line.
    (
        re.compile(r"(?i)(\b(?:set-)?cookie\s*[:=]\s*)[^\r\n]*"),
        r"\1***",
    ),
    # Common API-key shapes (sk-..., sk-proj-...).
    (re.compile(r"\bsk-[A-Za-z0-9._\-]{8,}"), "sk-***"),
    # PEM private-key blocks pasted whole. The base64 body has no
    # field name, so only the BEGIN/END markers identify it; mask
    # the whole block (DOTALL: real blocks span lines). A block
    # truncated before its END marker (copy/paste cut short) has
    # no closing marker to stop at, so mask from BEGIN to the end
    # of the text instead of leaking the body. OpenPGP armor adds
    # a BLOCK suffix (-----BEGIN PGP PRIVATE KEY BLOCK-----), so
    # allow it or the whole armored key leaks. Public keys /
    # certificates stay readable -- they are not secrets.
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
            r"(?:.*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
            r"|.*\Z)",
            re.DOTALL,
        ),
        "***",
    ),
    # The mirror truncation: only the tail of a private-key block
    # was pasted, so an END marker appears with no BEGIN before
    # it and the base64 lines ahead of it are key material. Mask
    # everything up to that marker; over-masking prose before a
    # stray END marker is fine for an audit log. Complete blocks
    # are already gone by the rule above, so this only fires on
    # orphan END markers.
    (
        re.compile(
            r".*-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
            re.DOTALL,
        ),
        "***",
    ),
    # Bare JWTs pasted without a field name or Bearer prefix. The
    # header segment base64url-encodes a JSON object, so it starts
    # with "eyJ"; requiring that plus two more segments keeps
    # ordinary dotted text (versions, filenames) readable.
    (
        re.compile(
            r"\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"
        ),
        "***",
    ),
    # Bare provider tokens pasted without a field name. Each
    # prefix is distinctive and the body length is at least the
    # provider's real token length, so prose mentioning the
    # prefix (hf_model, npm_package) stays readable.
    (
        re.compile(
            r"\b(?:AKIA[0-9A-Z]{16}"
            r"|AIza[0-9A-Za-z_\-]{35}"
            r"|gh[pousr]_[0-9A-Za-z]{36,}"
            r"|github_pat_[0-9A-Za-z_]{40,}"
            r"|glpat-[0-9A-Za-z_\-]{20,}"
            r"|xox[baprs]-[0-9A-Za-z\-]{10,}"
            r"|npm_[0-9A-Za-z]{36,}"
            r"|hf_[0-9A-Za-z]{30,}"
            r"|pypi-[0-9A-Za-z_\-]{40,}"
            r"|dop_v1_[0-9a-f]{64}"
            # Stripe-style underscore keys: the sk- rule above
            # misses sk_live_/rk_live_, and whsec_ webhook
            # secrets have no other marker.
            r"|(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}"
            r"|whsec_[0-9A-Za-z]{16,})"
        ),
        "***",
    ),
    # key=value / key: value pairs for secret-like field names. The
    # field name may be quoted (JSON / dict repr pasted into a task:
    # {"api_key": "..."}), and the value may be a quoted string
    # containing spaces (password="correct horse ..."); a bare \S+
    # value would stop at the first space and leak the rest. The
    # secret keyword may also sit inside a compound name
    # (client_secret, refresh_token, aws_secret_access_key,
    # secret_key): a bare \b anchor misses those entirely because
    # "_" is a word character, so allow [_-]-separated segments
    # around the keyword. That over-masks harmless names like
    # token_count=5, which is fine for an audit log; names merely
    # containing a keyword (monkey=..., secretary=...) have no
    # separator and stay readable.
    # camelCase / PascalCase compound field names (clientSecret,
    # refreshToken, secretKey, passwordHash): the generic rule
    # below needs a [_-] separator around the keyword, and a case
    # transition is not one, so these leaked verbatim. Case
    # sensitive on purpose: the keyword must sit on a case
    # boundary (start, end, or a lower->upper transition), which
    # keeps names merely containing a keyword (secretary, monkey)
    # readable. Harmless over-masking (tokenCount) is acceptable,
    # matching token_count in the generic rule.
    (
        re.compile(
            r"[\"']?\b((?:[a-z][a-z0-9]*?|[A-Z][a-z0-9]*?)?"
            r"(?:[Ss]ecret|[Tt]oken|[Pp]assword|[Pp]asswd|[Cc]ookie|"
            r"[Ss]ession|[Cc]redentials?|[Aa]uthorization|"
            r"apiKey|ApiKey|accessKey|AccessKey|"
            r"privateKey|PrivateKey)"
            r"(?:[A-Z][a-zA-Z0-9]*)?)[\"']?\s*[:=]\s*"
            r"(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|\S+)"
        ),
        r"\1=***",
    ),
    (
        re.compile(
            r"(?i)[\"']?\b((?:[a-z0-9]+[_-])*"
            r"(?:api[_-]?key|access[_-]?token|auth[_-]?token|"
            r"authorization|password|passwd|secret|token|cookie|"
            r"session(?:[_-]?id)?|"
            r"private[_-]?key|access[_-]?key|credentials?)"
            r"(?:[_-][a-z0-9]+)*)[\"']?\s*[:=]\s*"
            r"(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|\S+)"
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
