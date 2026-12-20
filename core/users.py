"""Multi-user API-key registry.

Configuration (``API_USERS_JSON``) maps user ids to keys::

    {"alice": "<key>", "bob": {"sha256": "<hex digest of bob's key>"}}

Plain keys exist only in the operator's environment/config; the
registry keeps SHA-256 digests only, so no plaintext key is stored
in memory structures that get logged, persisted to the database, or
returned by the API. Operators who prefer not to put plaintext keys
in config at all can configure the pre-hashed form. The legacy
single ``API_KEY`` keeps working and authenticates as user
``default``; with neither configured, auth stays disabled (local
mode, user ``local``).

Authentication hashes the presented key and compares the digest
against every configured digest with ``hmac.compare_digest``,
without early exit, so timing does not reveal which user (if any)
a guessed key is close to.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re

from core.identity import DEFAULT_USER_ID, LOCAL_USER_ID

_USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def parse_user_keys(api_key: str, api_users_json: str) -> dict[str, str]:
    """Return ``{user_id: sha256_hex_digest}`` or raise ``ValueError``.

    An empty result means auth is disabled (local mode). Duplicate
    keys across users are rejected: one key must identify exactly
    one user, otherwise usage/budget attribution would be ambiguous.
    """
    digests: dict[str, str] = {}
    raw = (api_users_json or "").strip()
    if raw:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"API_USERS_JSON 不是合法 JSON：{exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("API_USERS_JSON 必须是 JSON 对象（用户 -> 密钥）")
        for user_id, entry in data.items():
            if not isinstance(user_id, str) or not _USER_ID_RE.match(user_id):
                raise ValueError(
                    "API_USERS_JSON 的用户名必须是 1-64 位字母/数字/._-，"
                    f"收到 {user_id!r}"
                )
            if user_id == LOCAL_USER_ID:
                raise ValueError(
                    "API_USERS_JSON 不能使用保留用户名 'local'"
                    "（它表示未启用认证的本地模式）"
                )
            digests[user_id] = _entry_digest(user_id, entry)
    single = (api_key or "").strip()
    if single:
        if DEFAULT_USER_ID in digests:
            raise ValueError(
                "API_KEY 与 API_USERS_JSON 中的 'default' 用户冲突："
                "单密钥固定对应 default 用户，请改名或只保留其一"
            )
        digests[DEFAULT_USER_ID] = hash_key(single)
    seen: dict[str, str] = {}
    for user_id, digest in digests.items():
        if digest in seen:
            raise ValueError(
                f"API_USERS_JSON 中用户 {seen[digest]!r} 与 {user_id!r} "
                "使用了相同密钥：一把密钥只能对应一个用户"
            )
        seen[digest] = user_id
    return digests


def _entry_digest(user_id: str, entry) -> str:
    if isinstance(entry, str):
        key = entry.strip()
        if not key:
            raise ValueError(f"API_USERS_JSON[{user_id!r}] 密钥不能为空")
        return hash_key(key)
    if isinstance(entry, dict):
        if set(entry) != {"sha256"}:
            raise ValueError(
                f"API_USERS_JSON[{user_id!r}] 对象形式只支持 "
                '{"sha256": "<64 位十六进制摘要>"}'
            )
        digest = entry["sha256"]
        if not isinstance(digest, str) or not _SHA256_RE.match(digest.strip()):
            raise ValueError(
                f"API_USERS_JSON[{user_id!r}].sha256 必须是 64 位十六进制摘要"
            )
        return digest.strip().lower()
    raise ValueError(
        f"API_USERS_JSON[{user_id!r}] 必须是密钥字符串或 "
        '{"sha256": "..."} 对象'
    )


def authenticate_key(presented: str | None, digests: dict[str, str]) -> str | None:
    """User id for ``presented``, or ``None``. Constant-time per digest,
    and every configured digest is checked (no early exit)."""
    if not presented:
        return None
    presented_digest = hash_key(presented)
    matched: str | None = None
    for user_id, digest in digests.items():
        if hmac.compare_digest(presented_digest, digest):
            matched = user_id
    return matched
