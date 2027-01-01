import asyncio
import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

import app.main as main
from agents.audit import redact, summarize_argument
from agents.executor import AgentExecutor, AgentTimeoutError
from agents.planner import (
    Plan,
    PlanStep,
    PlanValidationError,
    StepKind,
    make_plan,
    validate_plan,
)
from agents.tools import ToolRegistry
from app.config import Settings

client = TestClient(main.app)


class _FakeKnowledgeBase:
    def search(self, query, top_k=3):
        return []


class _FakeRouter:
    def __init__(self, answer="模型回答", delay=0.0):
        self.answer = answer
        self.delay = delay

    async def generate(self, prompt, system=None, user_id=None):
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.answer


def _executor(router=None, **kwargs):
    return AgentExecutor(
        ToolRegistry(_FakeKnowledgeBase()), router or _FakeRouter(), **kwargs
    )


def test_structured_plan_success_tool_step():
    result = asyncio.run(_executor().run("计算 12 * 8"))
    assert result["result"] == "96"
    assert result["tool"] == "calculator"
    (step,) = result["steps"]
    assert step["step_id"] == "step-1"
    assert step["kind"] == "tool"
    assert step["tool"] == "calculator"
    assert step["status"] == "succeeded"
    assert step["result"] == "96"
    assert step["error"] is None
    assert step["duration_ms"] is not None and step["duration_ms"] >= 0


def test_structured_plan_success_model_step():
    result = asyncio.run(_executor(_FakeRouter("你好")).run("解释 Transformer"))
    assert result["result"] == "你好"
    assert result["tool"] is None
    (step,) = result["steps"]
    assert step["kind"] == "model"
    assert step["status"] == "succeeded"


def test_plan_backward_compatible_views():
    plan = make_plan("计算12*8")
    assert plan.tool_name == "calculator"
    assert plan.argument == "12*8"
    assert "计算器" in plan.explanation


def test_validate_plan_rejects_unknown_tool():
    plan = Plan(
        task="x",
        steps=[
            PlanStep(
                step_id="s1", kind=StepKind.TOOL, tool_name="shell", argument="ls",
                explanation="bad",
            )
        ],
    )
    with pytest.raises(PlanValidationError):
        validate_plan(plan, ["calculator", "knowledge_search"])


def test_validate_plan_rejects_empty_duplicate_and_blank():
    with pytest.raises(PlanValidationError):
        validate_plan(Plan(task="x", steps=[]), ["calculator"])
    dup = Plan(
        task="x",
        steps=[
            PlanStep(step_id="s1", kind=StepKind.MODEL, argument="a", explanation=""),
            PlanStep(step_id="s1", kind=StepKind.MODEL, argument="b", explanation=""),
        ],
    )
    with pytest.raises(PlanValidationError):
        validate_plan(dup, ["calculator"])
    blank = Plan(
        task="x",
        steps=[PlanStep(step_id="s1", kind=StepKind.MODEL, argument="  ", explanation="")],
    )
    with pytest.raises(PlanValidationError):
        validate_plan(blank, ["calculator"])


def test_tool_timeout_raises_agent_timeout():
    executor = _executor(tool_timeout_seconds=0.05)

    def slow_run(name, argument):
        time.sleep(0.5)
        return "late"

    executor.tools.run = slow_run
    with pytest.raises(AgentTimeoutError):
        asyncio.run(executor.run("计算 1 + 1"))


def test_model_timeout_raises_agent_timeout():
    executor = _executor(_FakeRouter(delay=0.5), model_timeout_seconds=0.05)
    with pytest.raises(AgentTimeoutError):
        asyncio.run(executor.run("解释 Transformer"))


def test_executor_rejects_invalid_timeouts():
    with pytest.raises(ValueError):
        _executor(tool_timeout_seconds=0)
    with pytest.raises(ValueError):
        _executor(model_timeout_seconds=301)
    # True would silently become a 1-second timeout and "10"/None
    # crashed the range check with TypeError instead of ValueError.
    for bad_timeout in (True, "10", None):
        with pytest.raises(ValueError):
            _executor(tool_timeout_seconds=bad_timeout)
        with pytest.raises(ValueError):
            _executor(model_timeout_seconds=bad_timeout)


def test_redact_masks_secrets():
    text = "api_key=sk-1234567890abcdef Bearer abcdefgh12345678 password=hunter2"
    redacted = redact(text)
    assert "sk-1234567890abcdef" not in redacted
    assert "abcdefgh12345678" not in redacted
    assert "hunter2" not in redacted
    assert "***" in redacted


def test_redact_masks_quoted_and_basic_auth_secrets():
    # JSON / dict-repr pasted into a task quotes the field name, which
    # the bare key=value pattern used to miss entirely; a quoted value
    # with spaces used to leak everything after the first word; and
    # Authorization: Basic credentials were not masked at all.
    samples = [
        ('{"api_key": "abcdefgh12345678", "model": "x"}',
         "abcdefgh12345678"),
        ("{'password': 'hunter2secret'}", "hunter2secret"),
        ('{"x-api-key": "abcdefgh12345678"}', "abcdefgh12345678"),
        ("Authorization: Basic dXNlcjpwYXNzd29yZA==",
         "dXNlcjpwYXNzd29yZA"),
    ]
    for text, leaked in samples:
        redacted = redact(text)
        assert leaked not in redacted
        assert "***" in redacted
    redacted = redact('password="correct horse battery"')
    for word in ("correct", "horse", "battery"):
        assert word not in redacted
    # Ordinary prose mentioning the scheme word stays readable.
    assert redact("basic understanding of tokens") == (
        "basic understanding of tokens"
    )


def test_redact_masks_compound_secret_field_names():
    # The secret keyword inside a compound name (client_secret,
    # refresh_token, secret_key, ...) used to leak verbatim: "_"
    # is a word character, so the \b anchor never matched, and a
    # suffix like _key after "secret" blocked the [:=] check.
    samples = [
        ("client_secret=abcdefgh12345678", "abcdefgh12345678"),
        ("refresh_token=abcdefgh12345678", "abcdefgh12345678"),
        ("aws_secret_access_key=abcdefgh12345678", "abcdefgh12345678"),
        ("secret_key=abcdefgh12345678", "abcdefgh12345678"),
        ("private_key=abcdefgh12345678", "abcdefgh12345678"),
        ("db-password: abcdefgh12345678", "abcdefgh12345678"),
        ('{"client_secret": "abcdefgh12345678"}', "abcdefgh12345678"),
    ]
    for text, leaked in samples:
        redacted = redact(text)
        assert leaked not in redacted
        assert "***" in redacted
    # Names merely containing a keyword, and ordinary prose, stay
    # readable.
    assert redact("monkey=banana") == "monkey=banana"
    assert redact("secretary=jane") == "secretary=jane"
    assert redact("the token economy") == "the token economy"


def test_redact_masks_camelcase_secret_field_names():
    # camelCase/PascalCase compounds have no [_-] separator around
    # the keyword -- only a case transition -- so clientSecret,
    # refreshToken, secretKey and passwordHash leaked verbatim.
    samples = [
        ('{"clientSecret": "abcdefgh12345678"}', "abcdefgh12345678"),
        ("refreshToken=abcdefgh12345678", "abcdefgh12345678"),
        ("secretKey: abcdefgh12345678", "abcdefgh12345678"),
        ("passwordHash=abcdefgh12345678", "abcdefgh12345678"),
        ("ClientSecret=abcdefgh12345678", "abcdefgh12345678"),
    ]
    for text, leaked in samples:
        redacted = redact(text)
        assert leaked not in redacted
        assert "***" in redacted
    # Names merely containing a keyword stay readable.
    assert redact("monkey=banana") == "monkey=banana"
    assert redact("secretary=jane") == "secretary=jane"
    assert redact("Secretary=jane") == "Secretary=jane"
    assert redact("tokens=5") == "tokens=5"


def test_redact_masks_url_userinfo_passwords():
    # A password embedded in a URL (postgres://admin:hunter2@db)
    # has no secret-like field name before it, so it used to land
    # in the audit log verbatim.
    samples = [
        ("postgres://admin:hunter2pass@db.internal:5432/app", "hunter2pass"),
        ("https://user:s3cr3t-value@example.com/path", "s3cr3t-value"),
        ("redis://:onlypass@127.0.0.1:6379/0", "onlypass"),
        ("amqp://guest:guestpass@mq:5672/%2f", "guestpass"),
    ]
    for text, leaked in samples:
        redacted = redact(text)
        assert leaked not in redacted
        assert ":***@" in redacted
    # No userinfo password: ports, path colons, and plain URLs
    # stay readable.
    assert redact("https://example.com:8443/path") == (
        "https://example.com:8443/path"
    )
    assert redact("see https://example.com/a:b@c for info") == (
        "see https://example.com/a:b@c for info"
    )
    assert redact("https://example.com/path?x=1") == (
        "https://example.com/path?x=1"
    )


def test_redact_masks_bare_jwts():
    # A JWT pasted without a field name or Bearer prefix used to
    # land in the audit log verbatim.
    jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
        ".eyJzdWIiOiIxMjM0NTY3ODkwIn0"
        ".dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    )
    redacted = redact(f"login with {jwt} please")
    assert jwt not in redacted
    assert "eyJ" not in redacted
    assert "***" in redacted
    # Ordinary dotted text stays readable.
    assert redact("version 1.2.3 released") == "version 1.2.3 released"
    assert redact("see notes.txt today") == "see notes.txt today"


def test_redact_masks_bare_provider_tokens():
    # Provider tokens pasted without a field name used to land
    # in the audit log verbatim.
    tokens = [
        "AKIA" + "A" * 16,
        "AIza" + "a" * 35,
        "ghp_" + "a" * 36,
        "github_pat_" + "a" * 40,
        "glpat-" + "a" * 20,
        "xoxb-" + "1" * 12 + "-" + "a" * 10,
        "npm_" + "a" * 36,
        "hf_" + "a" * 34,
        "pypi-" + "a" * 40,
        "dop_v1_" + "a" * 64,
    ]
    for token in tokens:
        redacted = redact(f"use {token} here")
        assert token not in redacted
        assert "***" in redacted
    # Prose mentioning a prefix stays readable.
    assert redact("the hf_model and npm_package") == (
        "the hf_model and npm_package"
    )


def test_redact_masks_stripe_keys_and_pem_private_keys():
    # Stripe underscore keys miss the sk- rule, whsec_ has no
    # other marker, and a PEM private-key block's base64 body
    # has no field name; all landed in the log verbatim.
    tokens = [
        "sk_live_" + "a" * 24,
        "rk_test_" + "b" * 24,
        "whsec_" + "c" * 32,
    ]
    for token in tokens:
        redacted = redact(f"use {token} here")
        assert token not in redacted
        assert "***" in redacted
    pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n"
        "-----END RSA PRIVATE KEY-----"
    )
    redacted = redact(f"key:\n{pem}\ndone")
    assert "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC" not in redacted
    assert "***" in redacted
    # Public keys are not secrets and stay readable.
    pub = "-----BEGIN PUBLIC KEY----- abc -----END PUBLIC KEY-----"
    assert redact(pub) == pub
    assert redact("sk_live is a mode") == "sk_live is a mode"


def test_redact_masks_truncated_pem_private_keys():
    # A private-key block truncated before its END marker, or a
    # pasted tail carrying only the END marker, leaked its base64
    # body verbatim because the block rule required both markers.
    body = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC"
    truncated = f"key:\n-----BEGIN RSA PRIVATE KEY-----\n{body}"
    redacted = redact(truncated)
    assert body not in redacted
    assert "BEGIN" not in redacted
    assert redacted.startswith("key:")
    tail = f"{body}\n-----END RSA PRIVATE KEY-----\ndone"
    redacted = redact(tail)
    assert body not in redacted
    assert "END" not in redacted
    assert redacted.endswith("done")
    # A truncated public key is still not a secret.
    pub = "-----BEGIN PUBLIC KEY-----\nabc"
    assert redact(pub) == pub


def test_redact_masks_pgp_private_key_block():
    # OpenPGP armor carries a BLOCK suffix the PEM rule did not
    # allow, so a pasted PGP private key landed in the log whole.
    body = "lQOYBGTsecretbody1234567890"
    pgp = (
        "-----BEGIN PGP PRIVATE KEY BLOCK-----\n"
        f"{body}\n"
        "-----END PGP PRIVATE KEY BLOCK-----"
    )
    redacted = redact(f"key:\n{pgp}\ndone")
    assert body not in redacted
    assert "BEGIN" not in redacted
    assert "***" in redacted
    assert redacted.endswith("done")
    # Truncated and tail-only PGP blocks mask the same way.
    truncated = f"-----BEGIN PGP PRIVATE KEY BLOCK-----\n{body}"
    assert body not in redact(truncated)
    tail = f"{body}\n-----END PGP PRIVATE KEY BLOCK-----\ndone"
    redacted = redact(tail)
    assert body not in redacted
    assert redacted.endswith("done")
    # A PGP public key block is not a secret and stays readable.
    pub = (
        "-----BEGIN PGP PUBLIC KEY BLOCK-----\n"
        "abc\n"
        "-----END PGP PUBLIC KEY BLOCK-----"
    )
    assert redact(pub) == pub


def test_redact_masks_cookie_and_digest_credentials():
    # Session cookies are bearer credentials: the key=value rule
    # masked only the first cookie of a list, and names like
    # sessionid/csrftoken matched no secret keyword. Digest auth
    # parameters after the first (the response hash) also leaked.
    samples = [
        ("Cookie: sessionid=abc123def456; csrftoken=xyz789secret",
         "abc123def456"),
        ("Cookie: sessionid=abc123def456; csrftoken=xyz789secret",
         "xyz789secret"),
        ("Set-Cookie: auth_session=abc123def456; HttpOnly",
         "abc123def456"),
        ('curl -H "Cookie: session=abc123def456" https://x.test',
         "abc123def456"),
        ("sessionid=abc123def456", "abc123def456"),
        ("auth_session=abc123def456", "abc123def456"),
        ('Authorization: Digest username="admin", '
         'response="6629fae49393a05397450978507c4ef1"',
         "6629fae49393a05397450978507c4ef1"),
    ]
    for text, leaked in samples:
        redacted = redact(text)
        assert leaked not in redacted
        assert "***" in redacted
    # Ordinary prose stays readable.
    assert redact("cookies are tasty") == "cookies are tasty"
    assert redact("the session starts at nine") == (
        "the session starts at nine"
    )


def test_summarize_argument_truncates():
    summary = summarize_argument("x" * 500)
    assert len(summary["argument_preview"]) == 120
    assert summary["argument_length"] == 500
    assert summary["argument_truncated"] is True


def test_audit_log_redacts_and_structures(caplog):
    secret = "sk-1234567890abcdef"
    with caplog.at_level(logging.INFO, logger="neural_lab.agent.audit"):
        asyncio.run(_executor().run(f"搜索知识库 api_key={secret}"))
    assert secret not in caplog.text
    events = [json.loads(r.message)["event"] for r in caplog.records]
    assert events == ["plan_created", "step_started", "step_succeeded", "run_completed"]


def test_agent_api_returns_structured_steps():
    response = client.post("/agent", json={"task": "计算 12 * 8"})
    assert response.status_code == 200
    body = response.json()
    assert body["result"] == "96"
    assert body["steps"][0]["status"] == "succeeded"


def test_agent_api_model_timeout_returns_504(monkeypatch):
    async def slow_generate(prompt, system=None, user_id=None):
        await asyncio.sleep(0.5)
        return "late"

    monkeypatch.setattr(main.model_router, "generate", slow_generate)
    monkeypatch.setattr(main.agent, "model_timeout_seconds", 0.05)
    response = client.post("/agent", json={"task": "解释 Transformer"})
    assert response.status_code == 504


def test_agent_timeout_settings_validated():
    settings = Settings()
    assert settings.agent_tool_timeout_seconds == 10.0
    assert settings.agent_model_timeout_seconds == 60.0
    with pytest.raises(ValueError):
        Settings(agent_tool_timeout_seconds=0)
    with pytest.raises(ValueError):
        Settings(agent_model_timeout_seconds=301)
