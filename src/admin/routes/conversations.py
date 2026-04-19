"""Conversation routes: list & detail."""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from src.admin.dependencies import get_current_admin
from src.admin.schemas import PaginatedConversations, ConversationOut, ConversationDetailOut

router = APIRouter(prefix="/api/conversations", tags=["conversations"])

_queries = None


def set_queries(queries):
    global _queries
    _queries = queries


@router.get("", response_model=PaginatedConversations)
async def list_conversations(
    page: int = 1,
    limit: int = 50,
    user_id: Optional[int] = None,
    query_type: Optional[str] = None,
    channel: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    search: Optional[str] = None,
    min_score: Optional[float] = None,
    _admin: str = Depends(get_current_admin),
):
    page = max(1, page)
    limit = max(1, min(limit, 100))
    try:
        df = datetime.fromisoformat(date_from) if date_from else None
        dt = datetime.fromisoformat(date_to) if date_to else None
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format — use ISO 8601 (e.g. 2026-01-15)")

    # Guard: keep search term short-ish; silently truncate on oversized input.
    if search:
        search = search.strip()[:200] or None

    conversations, total = _queries.get_conversations_paginated(
        page=page,
        limit=limit,
        user_id=user_id,
        query_type=query_type,
        channel=channel,
        date_from=df,
        date_to=dt,
        search=search,
        min_score=min_score,
    )
    return PaginatedConversations(
        total=total,
        page=page,
        limit=limit,
        conversations=[ConversationOut(**c) for c in conversations],
    )


@router.get("/{conversation_id}")
async def get_conversation(conversation_id: int, _admin: str = Depends(get_current_admin)):
    detail = _queries.get_conversation_detail(conversation_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return ConversationDetailOut(**detail)
