"""TELEGRAM API routes."""
from ._common import *

router = APIRouter()

@router.put("/api/telegram/dialogs", dependencies=[Depends(require_access)])
async def sync_telegram_dialogs(body: TelegramDialogsBody, pool: Pool):
    await db.replace_telegram_dialogs(pool, [item.model_dump() for item in body.items])
    return {"ok": True, "count": len(body.items)}


@router.get("/api/telegram/dialogs", dependencies=[Depends(require_access)])
async def read_telegram_dialogs(pool: Pool):
    items = await db.list_telegram_dialogs(pool)
    return {"ok": True, "items": items}


@router.delete("/api/telegram/chats/{chat_id}/indexed-assets", dependencies=[Depends(require_access)])
async def delete_indexed_chat_assets(chat_id: int, pool: Pool):
    if chat_id == 0:
        raise HTTPException(status_code=400, detail="معرّف المحادثة غير صالح")
    async with db.chat_asset_scope_lock(pool, chat_id) as connection:
        active = await connection.fetchval(
            """SELECT EXISTS(
                 SELECT 1 FROM search_jobs
                 WHERE status IN ('queued','running','paused')
                   AND $1=ANY(selected_chat_ids)
               )""",
            chat_id,
        )
        if active:
            raise HTTPException(
                status_code=409,
                detail="أوقف أو ألغِ مهام الفحص المرتبطة بهذه المحادثة قبل حذف فهرسها.",
            )
        deleted, deleted_previews = await db.delete_telegram_assets_for_chat_on_connection(
            connection, chat_id
        )
    return {
        "ok": True,
        "chat_id": str(chat_id),
        "deleted_assets": deleted,
        "deleted_previews": deleted_previews,
        "cleanup_queued": deleted_previews > 0,
        "telegram_messages_untouched": True,
    }
