"""Shared FastAPI dependencies for authentication and laptop-host authorization."""
from __future__ import annotations
import hashlib
from typing import Annotated, Any
from fastapi import Depends, HTTPException, Request
from .. import db
from ..config import get_settings

settings = get_settings()

def get_pool(request: Request) -> Any:
    pool = getattr(request.app.state, "db_pool", None)
    if pool is None:
        raise HTTPException(status_code=503, detail="قاعدة البيانات غير متصلة. راجع إعداد DATABASE_URL")
    return pool

async def require_access(request: Request) -> None:
    from ..core.security import verify_access_cookie
    if not verify_access_cookie(request.cookies.get(settings.cookie_name), settings.cookie_signing_key):
        raise HTTPException(status_code=401, detail="افتح التطبيق بكلمة مرور الوصول أولًا")

async def require_processing_host(request: Request, pool: Any = Depends(get_pool)) -> str:
    token = request.headers.get("X-Host-Token", "")
    if len(token) < 40 or len(token) > 128:
        raise HTTPException(status_code=401, detail="Laptop host token is missing or invalid")
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    if not await db.verify_processing_host(pool, token_hash):
        raise HTTPException(status_code=403, detail="This device is not the registered processing host")
    return token_hash

Access = Annotated[None, Depends(require_access)]
Pool = Annotated[Any, Depends(get_pool)]
HostToken = Annotated[str, Depends(require_processing_host)]
