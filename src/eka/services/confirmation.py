import json
import secrets
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession

from eka.db.models import DocumentStatus, User, UserRole
from eka.repositories.document import delete_document, get_document_or_404

TTL = 300


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(pattern=r"^[a-f0-9]{64}$")


class PendingDelete(Confirmation):
    doc_id: UUID
    expires_in: int = TTL
    message: str = "Подтвердите удаление"


def pending_key(user: User, token: str) -> str:
    if user.role not in (UserRole.admin, UserRole.superadmin):
        raise HTTPException(403, "Insufficient permissions")
    # Scope the key before GETDEL so another user cannot consume the request.
    return f"pending:delete:{user.tenant_id}:{user.id}:{token}"


async def request_delete(doc_id: UUID, user: User, db: AsyncSession, redis: Redis) -> PendingDelete:
    token = secrets.token_hex(32)
    key = pending_key(user, token)
    document = await get_document_or_404(doc_id, user.tenant_id, db)
    if document.status == DocumentStatus.processing:
        raise HTTPException(409, "Cannot delete document while it is being processed")
    payload = json.dumps(
        {"tenant_id": str(user.tenant_id), "user_id": str(user.id), "doc_id": str(doc_id)}
    )
    try:
        if not await redis.set(key, payload, ex=TTL, nx=True):
            raise HTTPException(503, "Could not create confirmation")
    except RedisError as exc:
        raise HTTPException(503, "Confirmation service unavailable") from exc
    return PendingDelete(token=token, doc_id=doc_id)


async def confirm_delete(token: str, user: User, db: AsyncSession, redis: Redis) -> None:
    key = pending_key(user, token)
    try:
        raw = await redis.getdel(key)
    except RedisError as exc:
        raise HTTPException(503, "Confirmation service unavailable") from exc
    pending = json.loads(raw) if raw else {}
    if pending.get("tenant_id") != str(user.tenant_id) or pending.get("user_id") != str(user.id):
        raise HTTPException(404, "Confirmation not found or expired")
    await delete_document(UUID(pending["doc_id"]), user.tenant_id, db)
    await db.commit()
