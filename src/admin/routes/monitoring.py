"""Monitoring routes: health, system stats, ops alerts, usage."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy import text

from src.admin.dependencies import get_current_admin
from src.admin.schemas import SystemStats, HealthCheck
from src.config.settings import settings
from src.utils.logger import get_logger

router = APIRouter(prefix="/api/monitoring", tags=["monitoring"])
logger = get_logger(__name__)

_queries = None


def set_queries(queries):
    global _queries
    _queries = queries


@router.get("/health", response_model=HealthCheck)
async def health_check(response: Response):
    """Real health check (Item 9).

    Pings the database directly, verifies LLM + Shopify config is present
    (not a stub), and returns 503 if any component is unhealthy so the
    container orchestrator / load balancer can act on it.

    Does NOT make real LLM or Shopify API calls — those would burn
    quota on every 30-second probe. "Configured" is the best honest
    signal at zero cost. Actual failures show up in ops_alerts.
    """
    db_status = "ok"
    try:
        # Minimal round-trip through the ORM session factory.
        session = _queries.db_ops.get_session()
        try:
            session.execute(text("SELECT 1"))
        finally:
            session.close()
    except Exception as exc:
        logger.error("Health check: database failed", error=str(exc))
        db_status = "error"

    anthropic_key = (settings.anthropic.api_key or "").strip()
    openai_key = (settings.openai.api_key or "").strip()
    llm_configured = bool(
        (settings.llm_provider == "anthropic" and anthropic_key)
        or (settings.llm_provider == "openai" and openai_key)
    )

    shopify_configured = bool(
        (settings.shopify.shop_domain or "").strip()
        and (settings.shopify.access_token or "").strip()
    )

    all_ok = db_status == "ok" and llm_configured and shopify_configured
    if not all_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthCheck(
        status="healthy" if all_ok else "degraded",
        database=db_status,
        bot_running=all_ok,
    )


@router.get("/stats", response_model=SystemStats)
async def system_stats(_admin: str = Depends(get_current_admin)):
    return SystemStats(**_queries.get_system_stats())


# ─── Ops Alerts (Item 9) ────────────────────────────────────────────

class OpsAlertOut(BaseModel):
    id: int
    bucket: str
    code: str
    message: str
    source: Optional[str] = None
    user_id: Optional[int] = None
    created_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class OpsAlertsList(BaseModel):
    total: int
    alerts: List[OpsAlertOut]


@router.get("/alerts", response_model=OpsAlertsList)
async def list_alerts(_admin: str = Depends(get_current_admin)):
    """Unresolved operational alerts for the dashboard widget."""
    rows = _queries.db_ops.get_unresolved_alerts(limit=50)
    return OpsAlertsList(
        total=len(rows),
        alerts=[OpsAlertOut.model_validate(r) for r in rows],
    )


@router.post("/alerts/{alert_id}/resolve")
async def resolve_alert(alert_id: int, _admin: str = Depends(get_current_admin)):
    """Dismiss an alert from the dashboard (doesn't fix the underlying issue)."""
    ok = _queries.db_ops.resolve_alert(alert_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Alert not found or already resolved")
    return {"message": "resolved"}


# ─── Cost & usage (Item 18) ────────────────────────────────────────

class UsageSummary(BaseModel):
    days: int
    total_estimated_usd: float
    by_provider: List[Dict[str, Any]]


@router.get("/usage", response_model=UsageSummary)
async def usage(days: int = 30, _admin: str = Depends(get_current_admin)):
    """Aggregate API usage for the last N days (default 30)."""
    if days < 1 or days > 365:
        raise HTTPException(status_code=400, detail="days must be 1..365")
    return UsageSummary(**_queries.db_ops.get_usage_summary(days=days))
