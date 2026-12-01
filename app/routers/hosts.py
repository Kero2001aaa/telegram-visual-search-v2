"""HOSTS API routes."""
from ._common import *

router = APIRouter()

@router.post("/api/host/register", dependencies=[Depends(require_access)])
async def register_laptop_host(body: HostRegistrationBody, pool: Pool):
    token_hash = hashlib.sha256(body.token.encode("utf-8")).hexdigest()
    await db.register_processing_host(pool, token_hash, body.host_label)
    return {"ok": True, "registered": True}


@router.get("/api/host/status", dependencies=[Depends(require_access)])
async def laptop_host_status(pool: Pool):
    return {"ok": True, **(await db.get_processing_host_status(pool))}


@router.post("/api/host/heartbeat")
async def laptop_host_heartbeat(body: HostHeartbeatBody, pool: Pool, token_hash: HostToken):
    await db.heartbeat_processing_host(pool, body.active_job_id)
    return {"ok": True, "server_time": datetime.utcnow().isoformat() + "Z"}


@router.get("/api/host/next-job")
async def laptop_host_next_job(pool: Pool, token_hash: HostToken):
    job_id = await db.claim_next_job(pool)
    if job_id is None:
        return {"ok": True, "job": None}
    job = await db.get_job(pool, job_id)
    return {"ok": True, "job": job}
