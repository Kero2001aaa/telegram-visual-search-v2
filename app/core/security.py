from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64url(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def issue_access_cookie(signing_key: str, ttl_seconds: int) -> str:
    expires_at = int(time.time()) + ttl_seconds
    nonce = secrets.token_urlsafe(24)
    payload = f"{expires_at}.{nonce}".encode("utf-8")
    signature = hmac.new(signing_key.encode("utf-8"), payload, hashlib.sha256).digest()
    return f"{_b64url(payload)}.{_b64url(signature)}"


def verify_access_cookie(token: str | None, signing_key: str) -> bool:
    if not token or not signing_key or "." not in token:
        return False
    try:
        payload_part, signature_part = token.split(".", 1)
        payload = _unb64url(payload_part)
        signature = _unb64url(signature_part)
        expected = hmac.new(signing_key.encode("utf-8"), payload, hashlib.sha256).digest()
        if not hmac.compare_digest(signature, expected):
            return False
        expiry_text, nonce = payload.decode("utf-8").split(".", 1)
        return bool(nonce) and int(expiry_text) >= int(time.time())
    except (ValueError, UnicodeError, TypeError):
        return False


def constant_time_password_check(candidate: str, expected: str) -> bool:
    return bool(expected) and hmac.compare_digest(candidate.encode(), expected.encode())
