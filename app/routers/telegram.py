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
    try:
        result = await db.delete_telegram_assets_for_chat(pool, chat_id)
    except db.ActiveTelegramChatJobError:
        raise HTTPException(
            status_code=409,
            detail="أوقف أو ألغِ مهام الفحص المرتبطة بهذه المحادثة قبل حذف فهرسها.",
        )
    except Exception:
        logger.exception("Telegram chat index deletion failed")
        raise HTTPException(status_code=500, detail="تعذر حذف فهرس المحادثة")
    return {
        "ok": True,
        "chat_id": str(chat_id),
        "deleted_assets": result["deleted_assets"],
        "queued_previews": result["queued_previews"],
        "preview_cleanup": "queued",
        "telegram_messages_untouched": True,
    }
