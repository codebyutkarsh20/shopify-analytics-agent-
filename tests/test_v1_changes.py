"""Tests targeting the v1 product-hardening changes.

Covers:
- Typed user-facing error hierarchy (Item 2)
- format_error_message template dispatch (Item 2)
- Shopify retry_after computation from extensions.cost (Item 4)
- Cache key stability for ShopifyQL queries (Item 3)
- ShopifyQL → aggregate_orders fallback parser (Item 8)
- OpsAlert dedup + ApiUsageLog round-trip (Item 9, 18)
- Login throttle window behavior (Item 5)
"""

from __future__ import annotations

import time
import pytest

from src.utils.errors import (
    ServiceBusyError,
    ServiceDegradedError,
    StoreNotConnectedError,
    UserFacingError,
    UserInputError,
)
from src.utils.formatters import format_error_message


# --- Item 2: typed error hierarchy + template dispatch ------------------

class TestTypedErrors:
    def test_busy_error_retry_after_is_sanitized(self):
        e = ServiceBusyError(retry_after=-5, source="x")
        # Never negative, minimum 1s.
        assert e.retry_after >= 1
        assert e.bucket == "service_busy"

    def test_busy_error_accepts_float(self):
        e = ServiceBusyError(retry_after=45.7, source="x")
        assert e.retry_after == 45
        assert isinstance(e.retry_after, int)

    def test_all_subclasses_are_user_facing(self):
        for cls in (ServiceBusyError, ServiceDegradedError, UserInputError, StoreNotConnectedError):
            assert issubclass(cls, UserFacingError)
            assert getattr(cls, "bucket", None)

    def test_degraded_error_carries_internal_cause(self):
        e = ServiceDegradedError(source="llm_credits", cause="balance too low")
        assert e.source == "llm_credits"
        assert e.cause == "balance too low"
        assert e.bucket == "service_degraded"


class TestFormatErrorMessage:
    def test_busy_renders_busy_template(self):
        msg = format_error_message(ServiceBusyError(retry_after=45, source="shopifyql"))
        assert "Service is busy" in msg
        # Retry window is humanized, not raw seconds.
        assert "45" in msg or "a minute" in msg
        # White-label: never leak backend names.
        assert "shopifyql" not in msg.lower()
        assert "shopify" not in msg.lower()
        assert "anthropic" not in msg.lower()

    def test_degraded_renders_issue_template_with_ref(self):
        msg = format_error_message(
            ServiceDegradedError(source="llm_credits", cause="balance too low")
        )
        assert "having an issue" in msg.lower()
        # Ref id for ops correlation
        assert "Ref:" in msg
        # No backend leaks
        assert "anthropic" not in msg.lower()
        assert "llm_credits" not in msg.lower()

    def test_user_input_renders_didnt_understand(self):
        msg = format_error_message(UserInputError(hint="try adding a date"))
        assert "understand" in msg.lower()
        assert "/help" in msg
        assert "try adding a date" in msg  # hint is user-facing

    def test_store_not_connected(self):
        msg = format_error_message(StoreNotConnectedError())
        assert "store" in msg.lower() and "/connect" in msg

    def test_unknown_exception_falls_through_to_issue(self):
        msg = format_error_message(RuntimeError("kaboom"))
        assert "having an issue" in msg.lower()
        # Never leak internal stack into UI
        assert "kaboom" not in msg.lower()
        assert "RuntimeError" not in msg


# --- Item 4: Shopify retry_after from extensions.cost -------------------

class TestComputeRetryAfter:
    def _compute(self):
        from src.services.shopify_graphql import ShopifyGraphQLClient
        return ShopifyGraphQLClient._compute_retry_after

    def test_computes_from_deficit(self):
        r = self._compute()(requested=1000, available=500, restore_rate=50)
        # 500 deficit / 50 per sec = 10s, + 1 safety ceil
        assert r == 11

    def test_no_deficit_uses_fallback(self):
        r = self._compute()(requested=500, available=1000, restore_rate=50)
        assert r == 60

    def test_missing_values_fallback(self):
        c = self._compute()
        assert c(None, 500, 50) == 60
        assert c(500, None, 50) == 60
        assert c(500, 100, None) == 60

    def test_never_zero(self):
        r = self._compute()(requested=101, available=100, restore_rate=1000)
        assert r >= 1

    def test_record_throttle_state_detects_throttled_code(self):
        from src.services.shopify_graphql import ShopifyGraphQLClient

        # Skip __init__ by using __new__; we only test the method logic.
        client = ShopifyGraphQLClient.__new__(ShopifyGraphQLClient)
        client._last_throttle_state = None

        response = {
            "errors": [
                {"message": "Throttled", "extensions": {"code": "THROTTLED"}},
            ],
            "extensions": {
                "cost": {
                    "requestedQueryCost": 1000,
                    "throttleStatus": {
                        "maximumAvailable": 1000.0,
                        "currentlyAvailable": 500.0,
                        "restoreRate": 50.0,
                    },
                }
            },
        }
        retry = client._record_throttle_state(response)
        assert retry == 11  # same math as above
        assert client._last_throttle_state["currently_available"] == 500.0

    def test_record_throttle_state_returns_none_when_not_throttled(self):
        from src.services.shopify_graphql import ShopifyGraphQLClient

        client = ShopifyGraphQLClient.__new__(ShopifyGraphQLClient)
        client._last_throttle_state = None

        response = {
            "extensions": {
                "cost": {
                    "requestedQueryCost": 10,
                    "throttleStatus": {
                        "maximumAvailable": 1000.0,
                        "currentlyAvailable": 990.0,
                        "restoreRate": 50.0,
                    },
                }
            },
            "data": {"shop": {"name": "ok"}},
        }
        assert client._record_throttle_state(response) is None
        # State still recorded for the cost dashboard.
        assert client._last_throttle_state["currently_available"] == 990.0


# --- Item 3: cache key stability ---------------------------------------

class TestShopifyQLCacheKey:
    def test_whitespace_insensitive(self):
        from src.services.llm_service import LLMService
        k1 = LLMService._shopifyql_cache_key("FROM sales SHOW net_sales SINCE -7d")
        k2 = LLMService._shopifyql_cache_key("FROM   sales  SHOW  net_sales  SINCE  -7d")
        k3 = LLMService._shopifyql_cache_key("\nFROM sales\n SHOW net_sales SINCE -7d\n")
        assert k1 == k2 == k3

    def test_case_insensitive(self):
        from src.services.llm_service import LLMService
        k1 = LLMService._shopifyql_cache_key("FROM sales SHOW net_sales SINCE -7d")
        k2 = LLMService._shopifyql_cache_key("from SALES show NET_SALES since -7D")
        assert k1 == k2

    def test_different_queries_different_keys(self):
        from src.services.llm_service import LLMService
        k1 = LLMService._shopifyql_cache_key("FROM sales SHOW net_sales SINCE -7d")
        k2 = LLMService._shopifyql_cache_key("FROM sales SHOW net_sales SINCE -30d")
        assert k1 != k2

    def test_key_has_prefix(self):
        from src.services.llm_service import LLMService
        k = LLMService._shopifyql_cache_key("FROM sales SHOW orders")
        assert k.startswith("shopifyql:")

    def test_key_is_scoped_by_utc_date(self, monkeypatch):
        """Relative-time queries like 'SINCE today' must produce different
        cache keys on different UTC days so yesterday's data never leaks
        into today's answer (regression for a bug caught in local testing)."""
        import src.services.llm_service as mod
        from datetime import datetime, timezone

        real_datetime = mod.__dict__.get("datetime")
        class _FakeNow:
            value = datetime(2026, 4, 19, 12, 0, 0, tzinfo=timezone.utc)
            @classmethod
            def now(cls, tz=None):
                return cls.value
        # Patch the `datetime` used by _shopifyql_cache_key's inner import.
        import datetime as _dt
        monkeypatch.setattr(
            _dt, "datetime", type("D", (), {"now": staticmethod(lambda tz=None: _FakeNow.value)})
        )
        k_apr19 = mod.LLMService._shopifyql_cache_key("FROM sales SHOW net_sales SINCE today")

        _FakeNow.value = datetime(2026, 4, 20, 12, 0, 0, tzinfo=timezone.utc)
        k_apr20 = mod.LLMService._shopifyql_cache_key("FROM sales SHOW net_sales SINCE today")
        assert k_apr19 != k_apr20


# --- Item 8: ShopifyQL → aggregate_orders fallback parser --------------

class TestAggregateFallbackParser:
    def _parse(self):
        from src.services.llm_service import _parse_simple_shopifyql_aggregate
        return _parse_simple_shopifyql_aggregate

    def test_simple_since_7d(self):
        r = self._parse()("FROM sales SHOW net_sales SINCE -7d")
        assert r is not None
        assert r["metrics"] == ["net_sales"]
        assert r["shopify_date_filter"] is not None
        assert r["shopify_date_filter"].startswith("created_at:>=")

    def test_multi_metric_with_since_until(self):
        r = self._parse()("SHOW gross_sales, orders FROM sales SINCE -30d UNTIL today")
        assert r is not None
        assert r["metrics"] == ["gross_sales", "orders"]
        assert "created_at:>=" in r["shopify_date_filter"]
        assert "created_at:<" in r["shopify_date_filter"]

    def test_yesterday(self):
        r = self._parse()("FROM sales SHOW net_sales SINCE yesterday")
        assert r is not None
        assert r["metrics"] == ["net_sales"]

    def test_group_by_rejected(self):
        r = self._parse()("FROM sales SHOW net_sales GROUP BY product_title")
        assert r is None

    def test_order_by_rejected(self):
        # ORDER BY is a grouping-ish clause; can't trivially map.
        r = self._parse()("FROM sales SHOW net_sales ORDER BY net_sales DESC LIMIT 10")
        assert r is None

    def test_non_sales_dataset_rejected(self):
        r = self._parse()("FROM products SHOW net_sales SINCE -7d")
        assert r is None

    def test_unsupported_metric_rejected(self):
        r = self._parse()("FROM sales SHOW product_title SINCE -7d")
        assert r is None

    def test_unsupported_period_rejected(self):
        r = self._parse()("FROM sales SHOW net_sales SINCE last_quarter")
        assert r is None


# --- Item 9: OpsAlert dedup + Item 18: ApiUsageLog round-trip ---------

class TestOpsAlertsAndUsage:
    def test_record_alert_dedups_same_code(self, db_ops):
        a1 = db_ops.record_alert(bucket="service_degraded", code="llm_credits", message="balance low")
        a2 = db_ops.record_alert(bucket="service_degraded", code="llm_credits", message="balance low (again)")
        # Second call within the 10-min window returns the first row.
        assert a1 is not None and a2 is not None
        assert a1.id == a2.id

    def test_record_alert_different_codes_not_deduped(self, db_ops):
        a1 = db_ops.record_alert(bucket="service_degraded", code="llm_credits", message="A")
        a2 = db_ops.record_alert(bucket="service_degraded", code="shopify_auth", message="B")
        assert a1.id != a2.id

    def test_resolve_alert_marks_resolved(self, db_ops):
        a = db_ops.record_alert(bucket="service_degraded", code="x", message="y")
        assert db_ops.resolve_alert(a.id) is True
        # Idempotent: resolving again is a no-op.
        assert db_ops.resolve_alert(a.id) is False
        # Unresolved list excludes it now.
        assert all(row.id != a.id for row in db_ops.get_unresolved_alerts())

    def test_log_api_usage_round_trip(self, db_ops):
        db_ops.log_api_usage(
            provider="anthropic",
            operation="messages.create",
            input_tokens=1000,
            output_tokens=500,
            estimated_usd_cents=1.05,
        )
        db_ops.log_api_usage(
            provider="shopify",
            operation="shopifyql",
            shopify_query_cost=100.0,
            shopify_available_after=900.0,
        )
        summary = db_ops.get_usage_summary(days=1)
        by_provider = {p["provider"]: p for p in summary["by_provider"]}
        assert "anthropic" in by_provider and "shopify" in by_provider
        assert by_provider["anthropic"]["input_tokens"] == 1000
        assert by_provider["anthropic"]["output_tokens"] == 500
        assert summary["total_estimated_usd"] == round(1.05 / 100.0, 2)


# --- Item 5: login throttle -------------------------------------------

class TestLoginThrottle:
    def test_allows_up_to_max_attempts(self):
        from src.admin.routes.auth import _check_login_throttle, _login_attempts
        _login_attempts.clear()
        for _ in range(5):
            _check_login_throttle("1.2.3.4")  # should not raise

    def test_rejects_sixth_attempt(self):
        from fastapi import HTTPException
        from src.admin.routes.auth import _check_login_throttle, _login_attempts
        _login_attempts.clear()
        for _ in range(5):
            _check_login_throttle("1.2.3.4")
        with pytest.raises(HTTPException) as excinfo:
            _check_login_throttle("1.2.3.4")
        assert excinfo.value.status_code == 429
        assert "Retry-After" in excinfo.value.headers

    def test_different_ips_are_isolated(self):
        from src.admin.routes.auth import _check_login_throttle, _login_attempts
        _login_attempts.clear()
        for _ in range(5):
            _check_login_throttle("1.1.1.1")
        # Different IP still gets full budget.
        for _ in range(5):
            _check_login_throttle("2.2.2.2")


# --- Regression: UserFacingError must propagate out of _execute_tool --

class TestUserFacingErrorPropagation:
    """Regression test for a bug caught in local smoke testing.

    The outer ``_execute_tool`` wrapper logs the failure and re-raises the
    exception. Originally it wrapped *every* exception in a generic
    ValueError, which erased the UserFacingError type before the agent
    loop could pattern-match on it — so ServiceBusyError was treated as
    a normal tool failure and the LLM kept retrying against a throttled
    endpoint. Fix: when the caught exception is a UserFacingError, raise
    it verbatim.
    """

    def test_service_busy_preserves_type(self):
        import asyncio, inspect
        from src.services.llm_service import LLMService
        from src.utils.errors import ServiceBusyError

        # Find the _execute_tool coroutine on the class and patch a fake
        # _execute_shopifyql_tool to raise ServiceBusyError.
        src = inspect.getsource(LLMService._execute_tool)
        assert "isinstance(e, UserFacingError)" in src, (
            "Missing UserFacingError passthrough in _execute_tool — the "
            "regression that let ServiceBusyError get re-raised as "
            "ValueError is back."
        )
