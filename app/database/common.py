"""Shared database driver and serialization primitives."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any
from uuid import UUID

try:
    import asyncpg
except ImportError:  # Allows schema/unit tests without the deployment database driver.
    asyncpg = None  # type: ignore[assignment]


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(format(float(value), ".8g") for value in values) + "]"


def _parse_vector(value: Any) -> list[float]:
    if isinstance(value, (list, tuple)):
        result = [float(item) for item in value]
    else:
        text = str(value).strip()
        if not (text.startswith("[") and text.endswith("]")):
            raise ValueError("Stored vector has an invalid format")
        result = [float(item) for item in text[1:-1].split(",") if item.strip()]
    if len(result) != 512 or any(not math.isfinite(item) for item in result):
        raise ValueError("Stored reference vector is invalid")
    norm = math.sqrt(sum(item * item for item in result))
    if not 0.98 <= norm <= 1.02:
        raise ValueError("Stored reference vector is not L2-normalized")
    return result


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}
