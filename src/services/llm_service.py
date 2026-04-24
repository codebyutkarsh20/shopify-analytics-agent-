"""Abstract LLM service base class for multi-provider support.

Provides shared logic for system prompt building, message history,
tool execution, and error learning. Provider-specific API calls,
tool formatting, and response parsing are delegated to subclasses.
"""

import asyncio
import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple

from src.config.settings import Settings
from src.database.operations import DatabaseOperations
from src.learning.context_builder import ContextBuilder
from src.learning.template_manager import TemplateManager
from src.services.chart_generator import ChartGenerator
from src.services.shopify_graphql import ShopifyGraphQLClient
from src.utils.errors import UserFacingError
from src.utils.logger import get_logger
from src.utils.timezone import now_ist, IST
from src.services.tools.shopify_analytics import ShopifyAnalyticsTool
from src.services.tools.shopify_graphql import ShopifyGraphQLTool
from src.services.tools.shopifyql_analytics import ShopifyQLAnalyticsTool
from src.services.tools.chart_generator import ChartGeneratorTool

logger = get_logger(__name__)


@dataclass
class ToolCall:
    """Normalized tool call representation across providers."""
    id: str
    name: str
    input: Dict[str, Any]


def _parse_simple_shopifyql_aggregate(query: str) -> Optional[Dict[str, Any]]:
    """Parse a simple ShopifyQL aggregate query for fallback translation.

    Returns a dict ``{metrics: [...], shopify_date_filter: str|None}`` on
    match, else ``None``. Bails on anything with GROUP BY / HAVING /
    ORDER BY / non-sales datasets so the caller doesn't produce a
    misleading fallback result.

    Supported shape::

        FROM sales SHOW <metric>[, <metric>...] [SINCE <period>] [UNTIL <period>]

    Supported metrics: net_sales, gross_sales, total_sales, orders.
    Supported periods: -Nd, -Nm, today, yesterday.
    """
    import re
    from datetime import datetime, timedelta, timezone

    q = query.strip()
    up = q.upper()

    # Reject anything with aggregation-modifying clauses we can't mirror.
    if any(kw in up for kw in (" GROUP BY ", " HAVING ", " COMPARE TO ", " ORDER BY ")):
        return None

    # Must be single-FROM against the sales dataset.
    from_match = re.search(r"\bFROM\s+(\w+)", q, re.IGNORECASE)
    if not from_match or from_match.group(1).lower() != "sales":
        return None

    # Extract SHOW metric list.
    show_match = re.search(r"\bSHOW\s+([\w,\s]+?)(?=\s+FROM|\s+WHERE|\s+SINCE|\s+UNTIL|$)", q, re.IGNORECASE)
    if not show_match:
        return None
    metrics = [m.strip().lower() for m in show_match.group(1).split(",") if m.strip()]
    supported = {"net_sales", "gross_sales", "total_sales", "orders"}
    if not metrics or any(m not in supported for m in metrics):
        return None

    def _period_to_utc(period: str) -> Optional[datetime]:
        p = period.strip().lower()
        now = datetime.now(timezone.utc)
        rel = re.fullmatch(r"-(\d+)d", p)
        if rel:
            return now - timedelta(days=int(rel.group(1)))
        relm = re.fullmatch(r"-(\d+)m", p)
        if relm:
            return now - timedelta(days=30 * int(relm.group(1)))
        if p == "today":
            return now.replace(hour=0, minute=0, second=0, microsecond=0)
        if p == "yesterday":
            start = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
            return start
        return None

    since_match = re.search(r"\bSINCE\s+(\S+)", q, re.IGNORECASE)
    until_match = re.search(r"\bUNTIL\s+(\S+)", q, re.IGNORECASE)

    filter_parts = []
    if since_match:
        since_dt = _period_to_utc(since_match.group(1))
        if since_dt is None:
            return None
        filter_parts.append(f"created_at:>={since_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}")
    if until_match:
        until_dt = _period_to_utc(until_match.group(1))
        if until_dt is None:
            return None
        filter_parts.append(f"created_at:<{until_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}")

    return {
        "metrics": metrics,
        "shopify_date_filter": " AND ".join(filter_parts) if filter_parts else None,
    }


class LLMService(ABC):
    """Abstract base class for LLM service providers.

    Subclasses must implement provider-specific methods for:
    - API client creation
    - Tool definition formatting
    - API calls
    - Response parsing
    - Message formatting for tool results
    """

    def __init__(
        self,
        settings: Settings,
        db_ops: DatabaseOperations,
        context_builder: Optional[ContextBuilder] = None,
        graphql_client: Optional[ShopifyGraphQLClient] = None,
        template_manager: Optional[TemplateManager] = None,
        chart_generator: Optional[ChartGenerator] = None,
    ):
        self.settings = settings
        self.db_ops = db_ops
        self.context_builder = context_builder
        self.graphql_client = graphql_client
        self.template_manager = template_manager
        self.chart_generator = chart_generator

        # Track tool calls per message for learning
        self.last_tool_calls: List[Dict] = []
        # Track chart image files generated during message processing
        self.last_chart_files: List[str] = []

        # Initialize provider-specific client
        self.client = self._create_api_client()
        self.model = self._get_model_name()
        self.max_tokens = self._get_max_tokens()

        logger.info(
            "LLM service initialized",
            provider=self.provider_name,
            model=self.model,
        )

    # ─── Abstract methods (subclasses implement) ───────────────────

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return provider name (e.g., 'anthropic', 'openai')."""
        ...

    @abstractmethod
    def _create_api_client(self) -> Any:
        """Create and return the provider's API client."""
        ...

    @abstractmethod
    def _get_model_name(self) -> str:
        """Return the model name from settings."""
        ...

    @abstractmethod
    def _get_max_tokens(self) -> int:
        """Return max tokens from settings."""
        ...

    @abstractmethod
    def _format_tools_for_provider(self, base_tools: List[Dict]) -> List[Dict]:
        """Convert base tool schemas to provider-specific format.

        Args:
            base_tools: List of tool dicts with 'name', 'description', 'input_schema' keys

        Returns:
            Provider-formatted tool definitions
        """
        ...

    @abstractmethod
    def _call_api(
        self,
        system_prompt: str,
        messages: List[Dict],
        tools: List[Dict],
    ) -> Any:
        """Make the actual API call to the LLM provider.

        Args:
            system_prompt: System prompt string
            messages: Conversation messages
            tools: Provider-formatted tool definitions

        Returns:
            Raw provider response object
        """
        ...

    @abstractmethod
    def _parse_response(self, response: Any) -> Tuple[str, List[ToolCall]]:
        """Parse provider response into text and tool calls.

        Args:
            response: Raw provider response

        Returns:
            Tuple of (response_text, list_of_tool_calls)
        """
        ...

    @abstractmethod
    def _is_tool_use_response(self, response: Any) -> bool:
        """Check if the response indicates tool use is requested."""
        ...

    @abstractmethod
    def _build_assistant_message(self, response: Any) -> Dict:
        """Build assistant message dict for conversation history.

        Must include the full response content so tool results
        can reference the correct tool call IDs.
        """
        ...

    @abstractmethod
    def _build_tool_results_message(
        self,
        tool_results: List[Dict],
    ) -> Any:
        """Build tool results message(s) for conversation history.

        Returns:
            For Anthropic: single dict {"role": "user", "content": [...]}
            For OpenAI: list of dicts [{"role": "tool", ...}, ...]
        """
        ...

    # ─── Shared logic (provider-agnostic) ──────────────────────────

    async def process_message(
        self,
        user_id: int,
        message: str,
        intent=None,
        session_id: int = None,
    ) -> str:
        """Process a user message and return the LLM's response.

        Handles the full conversation flow including multi-turn tool use.
        Provider-specific details are delegated to abstract methods.

        Args:
            user_id: User ID for conversation context
            message: User's message/query
            intent: Optional intent classification for template learning
            session_id: Optional session ID for session-aware message loading

        Returns:
            Final response text
        """
        try:
            logger.info(
                "Processing message",
                user_id=user_id,
                message_length=len(message),
                session_id=session_id,
                provider=self.provider_name,
            )

            # Reset tool call and chart tracking
            self.last_tool_calls = []
            self.last_chart_files = []
            self._current_user_id = user_id  # Track for tool usage logging
            session_key = f"{user_id}_{session_id or 'nosession'}"

            # Determine query type for context prioritization
            current_query_type = None
            if intent:
                if hasattr(intent, 'coarse'):
                    current_query_type = intent.coarse
                elif isinstance(intent, str):
                    # Fallback if a string was passed (old behavior or fine-grained only)
                    # We might not know coarse type easily unless we parse it or passed it differently.
                    # For now, let's assume if it's a string, it might be the coarse one or just ignore.
                    current_query_type = intent

            # Build conversation history and system prompt
            messages = self._build_messages(user_id, message, session_id)
            system_prompt = self._build_system_prompt(user_id, current_query_type, current_query_text=message)

            # Get tools in provider format
            base_tools = self._get_base_tool_definitions()
            tools = self._format_tools_for_provider(base_tools) if base_tools else []

            logger.info(
                "Tools available",
                tool_count=len(tools),
                tool_names=[t.get("name", t.get("function", {}).get("name", "?")) for t in base_tools],
            )

            # Multi-turn tool use loop
            response_text = ""
            tool_use_count = 0
            max_tool_iterations = 15

            while tool_use_count < max_tool_iterations:
                logger.debug(
                    "Calling LLM API",
                    provider=self.provider_name,
                    messages_count=len(messages),
                )

                # Call provider API
                response = self._call_api(system_prompt, messages, tools)

                # Parse response into text + tool calls
                text, tool_calls = self._parse_response(response)

                if text:
                    response_text = text

                # If no tool use requested, we're done
                if not self._is_tool_use_response(response) or not tool_calls:
                    logger.info(
                        "LLM response complete",
                        provider=self.provider_name,
                    )
                    break

                # Add assistant message to history
                messages.append(self._build_assistant_message(response))

                # Execute all tool calls
                tool_results = []
                for tc in tool_calls:
                    logger.info(
                        "Executing tool call",
                        tool_name=tc.name,
                        tool_input=tc.input,
                    )

                    tool_start = time.time()

                    try:
                        tool_result = await self._execute_tool(tc.name, tc.input)
                        tool_results.append({
                            "tool_call_id": tc.id,
                            "tool_name": tc.name,
                            "content": tool_result,
                            "is_error": False,
                        })

                        # Track for learning
                        tool_call_info = {
                            "tool": tc.name,
                            "params": tc.input,
                            "success": True,
                            "time_ms": int((time.time() - tool_start) * 1000),
                        }
                        self.last_tool_calls.append(tool_call_info)

                        # Record success for template learning
                        if self.template_manager and intent:
                            try:
                                self.template_manager.record_successful_query(
                                    user_id=user_id,
                                    user_message=message,
                                    tool_name=tc.name,
                                    tool_params=tc.input,
                                    execution_time_ms=tool_call_info["time_ms"],
                                    intent_category=intent.fine if hasattr(intent, 'fine') else str(intent),
                                )
                            except Exception as tmpl_err:
                                logger.warning("Template recording failed", error=str(tmpl_err))

                    except UserFacingError:
                        # Typed user-facing errors bypass the LLM retry loop.
                        # The handler catches them and renders the matching
                        # template (Service busy, etc.). Item 8 will add
                        # deterministic tool fallback before this propagation.
                        self.last_tool_calls.append({
                            "tool": tc.name,
                            "params": tc.input,
                            "success": False,
                        })
                        raise

                    except Exception as tool_err:
                        error_str = str(tool_err)
                        logger.warning(
                            "Tool call failed",
                            tool_name=tc.name,
                            error=error_str,
                        )

                        # On rate limit, wait before letting LLM retry
                        error_category = self._classify_error(error_str, tc.name)
                        if error_category == "rate_limit":
                            logger.info("Rate limited — waiting 3s before next iteration")
                            await asyncio.sleep(3)
                            error_content = json.dumps({
                                "error": error_str,
                                "hint": "The data source is temporarily rate-limited. "
                                        "Retry the same query once. If it still fails, stop calling tools "
                                        "and tell the user the service is temporarily busy and to try again in about a minute.",
                            })
                        else:
                            error_content = json.dumps({"error": error_str})

                        tool_results.append({
                            "tool_call_id": tc.id,
                            "tool_name": tc.name,
                            "content": error_content,
                            "is_error": True,
                        })

                        self.last_tool_calls.append({
                            "tool": tc.name,
                            "params": tc.input,
                            "success": False,
                            "error": str(tool_err),
                        })

                        # Template failure recording
                        if self.template_manager and intent:
                            try:
                                self.template_manager.record_failed_query(
                                    intent.fine if hasattr(intent, 'fine') else str(intent),
                                    tc.name,
                                )
                            except Exception as tmpl_err:
                                logger.warning("Template failure recording failed", error=str(tmpl_err))

                    tool_use_count += 1

                # Add tool results to message history
                results_msg = self._build_tool_results_message(tool_results)
                if isinstance(results_msg, list):
                    messages.extend(results_msg)
                else:
                    messages.append(results_msg)

            # ---- Safety net: if loop exhausted without a final text response ----
            # The LLM used all tool iterations but never produced a text response.
            # Make one final API call WITHOUT tools so it must respond with text.
            if not response_text and tool_use_count >= max_tool_iterations:
                logger.warning(
                    "Tool iteration limit reached with no text response — forcing final summary",
                    tool_use_count=tool_use_count,
                )
                try:
                    # Add instruction to summarize with available data
                    messages.append({
                        "role": "user",
                        "content": (
                            "[SYSTEM: You have reached the maximum number of tool calls. "
                            "You MUST now respond with a text summary using all the data "
                            "you have already collected. Do NOT request any more tool calls. "
                            "Summarize your findings for the user.]"
                        ),
                    })
                    # Call API with empty tools list to force text-only response
                    final_response = self._call_api(system_prompt, messages, tools=[])
                    final_text, _ = self._parse_response(final_response)
                    if final_text:
                        response_text = final_text
                        logger.info("Forced final summary generated", response_length=len(response_text))
                except Exception as final_err:
                    logger.error("Failed to generate forced summary", error=str(final_err))

            logger.info(
                "Message processed successfully",
                user_id=user_id,
                response_length=len(response_text),
                tool_use_count=tool_use_count,
                provider=self.provider_name,
            )

            return response_text

        except Exception as e:
            logger.error(
                "Failed to process message",
                user_id=user_id,
                provider=self.provider_name,
                error=str(e),
                exc_info=True,
            )
            raise

    @property
    def last_tool_calls_json(self) -> Optional[str]:
        """Get last tool calls as JSON string for storage."""
        if self.last_tool_calls:
            return json.dumps(self.last_tool_calls, default=str)
        return None

    async def get_classification(self, query: str, system_prompt: str) -> Optional[Dict[str, Any]]:
        """Get a lightweight classification from the LLM.
        
        Args:
            query: User query to classify
            system_prompt: Instructions for classification
            
        Returns:
            Dict containing classification results or None if failed
        """
        try:
            messages = [{"role": "user", "content": f"Query: {query}"}]
            # We use an empty list for tools to force a text response
            response = self._call_api(system_prompt, messages, tools=[])
            
            text, _ = self._parse_response(response)
            
            # Extract JSON from the response text
            json_match = re.search(r"\{.*\}", text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
            
            logger.warning("No JSON found in classification response", response_text=text[:100])
            return None
            
        except Exception as e:
            logger.warning(f"Classification failed: {e}")
            return None

    def _get_base_tool_definitions(self) -> List[Dict]:
        """Return provider-neutral tool definitions.

        These use the Anthropic-style schema (name, description, input_schema)
        as the canonical format. Provider subclasses convert as needed.
        """
        tools = []
        if self.graphql_client:
            # ShopifyQL first — it's the primary analytics tool
            tools.append(ShopifyQLAnalyticsTool().to_dict())
            tools.append(ShopifyAnalyticsTool().to_dict())
            tools.append(ShopifyGraphQLTool().to_dict())
        if self.chart_generator:
            tools.append(ChartGeneratorTool().to_dict())
        return tools

    async def _execute_tool(self, tool_name: str, tool_input: Dict[str, Any]) -> str:
        """Execute a tool call via direct Shopify GraphQL API or chart generation."""
        start_time = time.time()

        try:
            # Chart generation doesn't require GraphQL client
            if tool_name == "generate_chart":
                if not self.chart_generator:
                    raise ValueError("Chart generator not initialized")
                result_json = await self._execute_chart_tool(tool_input)
            elif not self.graphql_client:
                raise ValueError("GraphQL client not initialized — check store credentials")
            else:
                logger.info(
                    "Executing tool via GraphQL",
                    tool_name=tool_name,
                    tool_input=tool_input,
                )

                if tool_name == "shopifyql_analytics":
                    result_json = await self._execute_shopifyql_tool(tool_input)
                elif tool_name == "shopify_analytics":
                    result_json = await self._execute_analytics_tool(tool_input)
                elif tool_name == "shopify_graphql":
                    result_json = await self._execute_raw_graphql(tool_input)
                else:
                    raise ValueError(f"Unknown tool: {tool_name}")

            execution_time_ms = int((time.time() - start_time) * 1000)
            logger.info(
                "Tool execution successful",
                tool_name=tool_name,
                execution_time_ms=execution_time_ms,
            )

            # Log successful tool usage
            try:
                self.db_ops.log_tool_usage(
                    user_id=getattr(self, '_current_user_id', 0),
                    tool_name=tool_name,
                    parameters=json.dumps(tool_input, default=str)[:2000],
                    success=True,
                    execution_time_ms=execution_time_ms,
                )
            except Exception as log_error:
                logger.warning("Failed to log tool usage", error=str(log_error))

            return result_json

        except Exception as e:
            execution_time_ms = int((time.time() - start_time) * 1000)

            logger.error(
                "Tool execution failed",
                tool_name=tool_name,
                error=str(e),
                execution_time_ms=execution_time_ms,
                exc_info=True,
            )

            # Log tool usage
            try:
                self.db_ops.log_tool_usage(
                    user_id=getattr(self, '_current_user_id', 0),
                    tool_name=tool_name,
                    parameters=json.dumps(tool_input),
                    success=False,
                    execution_time_ms=execution_time_ms,
                )
            except Exception as log_error:
                logger.warning("Failed to log tool usage", error=str(log_error))

            # Log error for learning
            try:
                error_type = self._classify_error(str(e), tool_name)
                lesson = self._generate_error_lesson(tool_name, tool_input, str(e), error_type)
                self.db_ops.log_query_error(
                    user_id=getattr(self, '_current_user_id', 0),
                    tool_name=tool_name,
                    query_text=json.dumps(tool_input, default=str)[:2000],
                    error_message=str(e)[:1000],
                    error_type=error_type,
                    lesson=lesson,
                )
            except Exception as learn_error:
                logger.warning("Failed to log query error", error=str(learn_error))

            # Preserve typed user-facing errors so the tool loop's
            # `except UserFacingError: raise` path fires and the handler
            # renders the matching template instead of the LLM retrying
            # against the same throttled endpoint.
            if isinstance(e, UserFacingError):
                raise
            raise ValueError(f"Tool execution failed: {tool_name} - {str(e)}")

    @staticmethod
    def _normalize_date_filters(query_str: str) -> str:
        """Normalize date filters in Shopify query strings from IST to UTC.

        Safety net: if the LLM generates date-only filters like
        'created_at:>2026-02-09' (which Shopify treats as UTC midnight),
        this converts them to the correct UTC boundary for IST midnight.

        IST = UTC + 5:30, so IST midnight = previous day 18:30 UTC.
        """
        if not query_str:
            return query_str

        import pytz
        from datetime import datetime as _dt

        # Pattern: date fields with a bare date (no time component)
        # Matches: created_at:>2026-02-09, updated_at:>=2026-02-09, processed_at:<2026-02-09
        bare_date_re = re.compile(
            r'((?:created_at|updated_at|processed_at|closed_at|cancelled_at)\s*:\s*(?:>=?|<=?))\s*(\d{4}-\d{2}-\d{2})(?!T)'
        )

        def _convert_match(m):
            operator = m.group(1)
            date_str = m.group(2)
            try:
                # Parse the bare date as IST midnight
                naive_dt = _dt.strptime(date_str, "%Y-%m-%d")
                ist_midnight = IST.localize(naive_dt)
                utc_equivalent = ist_midnight.astimezone(pytz.UTC)
                utc_str = utc_equivalent.strftime("%Y-%m-%dT%H:%M:%SZ")
                logger.info(
                    "Date filter normalized IST→UTC",
                    original=f"{operator}{date_str}",
                    normalized=f"{operator}{utc_str}",
                )
                return f"{operator}{utc_str}"
            except (ValueError, Exception) as e:
                logger.warning("Failed to normalize date filter", error=str(e))
                return m.group(0)

        normalized = bare_date_re.sub(_convert_match, query_str)
        return normalized

    async def _execute_shopifyql_tool(self, tool_input: Dict[str, Any]) -> str:
        """Execute a ShopifyQL analytics query, with 24h cache.

        If Shopify throttles the ShopifyQL endpoint (ServiceBusyError) and
        the query matches a simple aggregate pattern, we transparently fall
        back to aggregate_orders on the stable Admin GraphQL path before
        propagating (Item 8). Complex queries with GROUP BY or non-sales
        datasets can't be re-expressed and will propagate as-is.
        """
        query = tool_input.get("query", "").strip()
        if not query:
            return json.dumps({"error": "ShopifyQL query is empty"})

        logger.info("Executing ShopifyQL analytics", query=query[:200])

        # Cache lookup. Key = sha1(normalized query). Store is resolved
        # lazily from the configured shop_domain (single-tenant for now).
        cache_key = self._shopifyql_cache_key(query)
        store_id = self._resolve_cache_store_id()
        if store_id is not None:
            cached = self.db_ops.get_cache(store_id, cache_key)
            if cached is not None:
                logger.info("ShopifyQL cache hit", cache_key=cache_key)
                return cached

        try:
            result = await self.graphql_client.execute_shopifyql(query)
            # Item 18: log Shopify call cost for the dashboard usage panel.
            self._log_shopify_usage("shopifyql_analytics")
        except UserFacingError as exc:
            # Attempt the deterministic fallback to aggregate_orders for
            # simple date-range aggregate queries. If no match, re-raise.
            fallback = await self._try_aggregate_fallback(query)
            if fallback is None:
                raise
            logger.info(
                "ShopifyQL fell back to aggregate_orders",
                original_source=getattr(exc, "source", ""),
            )
            result_json = json.dumps(fallback, default=str, ensure_ascii=False)
            if store_id is not None:
                try:
                    self.db_ops.set_cache(store_id, cache_key, result_json, ttl_hours=24)
                except Exception as cache_err:
                    logger.warning("Cache write failed", error=str(cache_err))
            return result_json

        result_json = json.dumps(result, default=str, ensure_ascii=False)

        # Only cache successful results. Parse errors / schema mismatches
        # return success=False; those shouldn't pin a bad response for 24h.
        if store_id is not None and isinstance(result, dict) and result.get("success") is not False:
            try:
                self.db_ops.set_cache(store_id, cache_key, result_json, ttl_hours=24)
            except Exception as cache_err:
                logger.warning("Cache write failed", error=str(cache_err))

        return result_json

    async def _try_aggregate_fallback(self, query: str) -> Optional[Dict[str, Any]]:
        """Deterministic fallback from ShopifyQL to aggregate_orders.

        Matches simple patterns:
            FROM sales SHOW <metrics> [SINCE <period>] [UNTIL <period>]
        without GROUP BY. Supported metrics: net_sales, gross_sales, orders,
        total_sales. Supported SINCE periods: -Nd, -Nm, today, yesterday.
        Returns a ShopifyQL-shaped response dict on success, or None if the
        query can't be translated.
        """
        parsed = _parse_simple_shopifyql_aggregate(query)
        if parsed is None:
            return None
        metrics = parsed["metrics"]
        date_filter = parsed.get("shopify_date_filter")  # e.g. "created_at:>=2026-04-10T00:00:00Z"
        try:
            agg = await self.graphql_client.aggregate_orders(query=date_filter)
        except UserFacingError:
            # Stable endpoint is also busy/degraded — no point pretending.
            return None

        metric_map = {
            "net_sales": agg.get("net_revenue"),
            "gross_sales": agg.get("total_revenue"),
            "total_sales": agg.get("total_revenue"),
            "orders": agg.get("total_orders"),
        }
        columns = [{"name": m, "dataType": "number", "displayName": m.replace("_", " ").title()}
                   for m in metrics if m in metric_map]
        if not columns:
            return None
        row = [metric_map[c["name"]] for c in columns]
        return {
            "success": True,
            "columns": columns,
            "rows": [row],
            "_fallback": "aggregate_orders",  # internal-only marker for logging
        }

    @staticmethod
    def _shopifyql_cache_key(query: str) -> str:
        """Stable cache key for a ShopifyQL query.

        Includes the current UTC date so queries with relative time terms
        ('today', 'yesterday', '-7d', 'this_month') don't return stale
        results from a previous day. A query issued on day N is scoped to
        day N regardless of its time literals — absolute-date queries
        still cache across a day since the actual text matches.
        """
        import hashlib
        from datetime import datetime, timezone
        normalized = " ".join(query.split()).lower()
        today_utc = datetime.now(timezone.utc).strftime("%Y%m%d")
        scoped = f"{today_utc}|{normalized}"
        return "shopifyql:" + hashlib.sha1(scoped.encode("utf-8")).hexdigest()[:16]

    def _log_shopify_usage(self, operation: str) -> None:
        """Record the most recent Shopify throttle snapshot as a cost row."""
        try:
            ts = getattr(self.graphql_client, "_last_throttle_state", None)
            if not ts:
                return
            self.db_ops.log_api_usage(
                provider="shopify",
                operation=operation,
                shopify_query_cost=ts.get("actual_cost") or ts.get("requested_cost"),
                shopify_available_after=ts.get("currently_available"),
            )
        except Exception as err:
            logger.warning("Shopify usage log failed", error=str(err))

    def _resolve_cache_store_id(self) -> Optional[int]:
        """Find the ShopifyStore row for the configured shop_domain (cached)."""
        cached = getattr(self, "_cached_store_id", None)
        if cached is not None:
            return cached if cached >= 0 else None
        try:
            domain = (self.settings.shopify.shop_domain or "").strip()
            domain = domain.replace("https://", "").replace("http://", "").rstrip("/")
            if not domain:
                self._cached_store_id = -1
                return None
            # Find a store by domain across all users (single-tenant deployment).
            from sqlalchemy import select
            from src.database.models import ShopifyStore
            session = self.db_ops.get_session()
            try:
                stmt = select(ShopifyStore).where(ShopifyStore.shop_domain == domain).limit(1)
                store = session.execute(stmt).scalar_one_or_none()
                if store is None:
                    self._cached_store_id = -1
                    return None
                self._cached_store_id = store.id
                return store.id
            finally:
                session.close()
        except Exception as exc:
            logger.warning("Cache store resolution failed", error=str(exc))
            self._cached_store_id = -1
            return None

    async def _execute_analytics_tool(self, tool_input: Dict[str, Any]) -> str:
        """Execute the shopify_analytics tool."""
        resource = tool_input.get("resource", "products")
        sort_key = tool_input.get("sort_key", "CREATED_AT")
        reverse = tool_input.get("reverse", True)
        limit = tool_input.get("limit", 10)
        query = self._normalize_date_filters(tool_input.get("query"))
        after = tool_input.get("after")

        logger.info(
            "Executing analytics query",
            resource=resource, sort_key=sort_key,
            reverse=reverse, limit=limit, query=query,
        )

        if resource == "products":
            result = await self.graphql_client.query_products(
                sort_key=sort_key, reverse=reverse, limit=limit,
                query=query, after=after,
            )
        elif resource == "orders":
            result = await self.graphql_client.query_orders(
                sort_key=sort_key, reverse=reverse, limit=limit,
                query=query, after=after,
            )
        elif resource == "customers":
            result = await self.graphql_client.query_customers(
                sort_key=sort_key, reverse=reverse, limit=limit,
                query=query, after=after,
            )
        elif resource == "orders_aggregate":
            result = await self.graphql_client.aggregate_orders(
                query=query,
            )
        else:
            raise ValueError(f"Unknown resource: {resource}")

        return json.dumps(result)

    async def _execute_raw_graphql(self, tool_input: Dict[str, Any]) -> str:
        """Execute a raw GraphQL query."""
        query = tool_input.get("query", "")
        variables = tool_input.get("variables")
        logger.info("Executing raw GraphQL", query_length=len(query))
        result = await self.graphql_client.execute_raw_query(query, variables)
        return json.dumps(result)

    async def _execute_chart_tool(self, tool_input: Dict[str, Any]) -> str:
        """Execute the generate_chart tool — create a chart image.

        The generated chart file path is stored in self.last_chart_files
        so the message handler can send it as a Telegram photo.

        Returns:
            JSON string with chart metadata for the LLM
        """
        chart_type = tool_input.get("chart_type", "bar")
        title = tool_input.get("title", "Chart")
        labels = tool_input.get("labels", [])
        values = tool_input.get("values", [])
        y_axis_label = tool_input.get("y_axis_label")

        if not labels or not values:
            raise ValueError("Both 'labels' and 'values' are required and must not be empty")
        if len(labels) != len(values):
            raise ValueError(
                f"labels ({len(labels)}) and values ({len(values)}) must have the same length"
            )

        logger.info(
            "Generating chart",
            chart_type=chart_type,
            title=title,
            data_points=len(labels),
        )

        # Route to appropriate chart generator method
        if chart_type == "line":
            filepath = self.chart_generator.generate_line_chart(
                labels, values, title, y_axis_label
            )
        elif chart_type == "bar":
            filepath = self.chart_generator.generate_bar_chart(
                labels, values, title, y_axis_label
            )
        elif chart_type == "pie":
            filepath = self.chart_generator.generate_pie_chart(
                labels, values, title
            )
        elif chart_type == "horizontal_bar":
            filepath = self.chart_generator.generate_horizontal_bar_chart(
                labels, values, title, y_axis_label
            )
        else:
            raise ValueError(f"Unknown chart type: {chart_type}")

        if not filepath:
            raise ValueError("Chart generation failed — check logs for details")

        # Store file path; the index is used by the LLM for inline placement
        chart_index = len(self.last_chart_files)
        self.last_chart_files.append(filepath)

        logger.info(
            "Chart generated successfully",
            filepath=filepath, chart_type=chart_type, chart_index=chart_index,
        )

        return json.dumps({
            "status": "success",
            "chart_type": chart_type,
            "title": title,
            "chart_index": chart_index,
            "IMPORTANT": (
                f"You MUST write [CHART:{chart_index}] on its own line in your "
                f"final response, exactly where you want this chart image to appear. "
                f"Write intro text ABOVE the marker and analysis/insight BELOW it. "
                f"Do NOT say 'charts sent above' or 'see charts below' — the image "
                f"appears inline wherever you place [CHART:{chart_index}]."
            ),
        })

    def _build_system_prompt(self, user_id: int, query_type: Optional[str] = None, current_query_text: Optional[str] = None) -> str:
        """Build the system prompt with context, tool guidance, and formatting rules."""
        try:
            # Pre-compute UTC date boundaries so the LLM doesn't need timezone math
            from datetime import timedelta
            import pytz

            now_ist_dt = now_ist()
            now_ist_aware = IST.localize(now_ist_dt) if now_ist_dt.tzinfo is None else now_ist_dt
            now_utc = now_ist_aware.astimezone(pytz.UTC)

            # IST day boundaries in UTC (for Shopify API filtering)
            today_start_ist = now_ist_aware.replace(hour=0, minute=0, second=0, microsecond=0)
            today_start_utc = today_start_ist.astimezone(pytz.UTC)

            yesterday_start_ist = today_start_ist - timedelta(days=1)
            yesterday_start_utc = yesterday_start_ist.astimezone(pytz.UTC)
            yesterday_end_utc = today_start_utc  # yesterday ends where today starts

            week_ago_ist = today_start_ist - timedelta(days=7)
            week_ago_utc = week_ago_ist.astimezone(pytz.UTC)

            month_ago_ist = today_start_ist - timedelta(days=30)
            month_ago_utc = month_ago_ist.astimezone(pytz.UTC)

            # Format UTC timestamps for Shopify query filters
            utc_fmt = "%Y-%m-%dT%H:%M:%SZ"
            
            # Chain of Thought & Intelligence Enhancements
            reasoning_instruction = (
                "\n\nIMPORTANT: BEFORE calling any tools, you must perform a 'Chain of Thought' reasoning step.\n"
                "1. Analyze the user's intent: Is it a simple lookup, a comparison, or a complex analysis?\n"
                "2. Identify the time range: Convert relative terms (today, last week) to specific UTC ISO-8601 timestamps.\n"
                "   - Current IST time: {now_ist}\n"
                "   - 'Today' starts at: {today_utc} (UTC)\n"
                "   - 'Yesterday' is: {yesterday_start_utc} to {yesterday_end_utc} (UTC)\n"
                "   - 'Last 7 Days' includes data since: {week_ago_utc} (UTC)\n"
                "   - 'Last 30 Days' includes data since: {month_ago_utc} (UTC)\n"
                "3. Check for specific filters: Status, Tags, Fulfillment, etc.\n"
                "4. Choose the best tool: Use 'shopifyql_analytics' for any analytics/aggregate question, 'shopify_analytics' for browsing individual records, 'shopify_graphql' for shop info or advanced queries.\n"
                "5. Formulate the query parameters carefully.\n"
            ).format(
                now_ist=now_ist_aware.strftime("%Y-%m-%d %H:%M:%S %Z"),
                today_utc=today_start_utc.strftime(utc_fmt),
                yesterday_start_utc=yesterday_start_utc.strftime(utc_fmt),
                yesterday_end_utc=yesterday_end_utc.strftime(utc_fmt),
                week_ago_utc=week_ago_utc.strftime(utc_fmt),
                month_ago_utc=month_ago_utc.strftime(utc_fmt),
            )

            prompt = (
                f"You are the Ratio Analytics Agent, an intelligent assistant for store owners.\n"
                f"Current Time (IST): {now_ist_aware.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"{reasoning_instruction}\n"
                f"You have access to the following tools to fetch data directly from your store:\n"
            )
            today_start_utc_str = today_start_utc.strftime(utc_fmt)
            yesterday_start_utc_str = yesterday_start_utc.strftime(utc_fmt)
            yesterday_end_utc_str = yesterday_end_utc.strftime(utc_fmt)
            week_ago_utc_str = week_ago_utc.strftime(utc_fmt)
            month_ago_utc_str = month_ago_utc.strftime(utc_fmt)
            now_utc_str = now_utc.strftime(utc_fmt)

            system_parts = [
                "You are the Ratio Analytics Assistant. Your role is to help merchants analyze their store data, understand sales trends, and make data-driven decisions.",
                "",
                "═══════════════════════════════════════════════════════════════",
                "RULE ZERO — HOW TO USE CONVERSATION HISTORY (READ FIRST):",
                "═══════════════════════════════════════════════════════════════",
                "",
                "Conversation history is for CONTEXT, not for DATA.",
                "",
                "USE CHAT HISTORY for:",
                "  • Understanding what the user is referring to ('that', 'this', 'the previous one')",
                "  • Inferring the subject of a one-word / typo follow-up ('sales' → use last topic)",
                "  • Carrying forward filters the user set earlier ('creatine', 'last month')",
                "",
                "CALL A TOOL for:",
                "  • ANY specific number, amount, count, date, or name the user asks about",
                "  • ANY follow-up like 'verify that', 'is that right?', 'show me again'",
                "    — even if you showed a number moments ago, RE-FETCH to confirm",
                "  • ANY comparison, trend, or breakdown the user wants",
                "",
                "NEVER under any circumstance:",
                "  • Quote a specific ₹ amount, order count, or product name from an earlier",
                "    message without calling a tool in THIS turn to confirm it.",
                "  • Run a tool with a DIFFERENT date range than the one being verified,",
                "    then claim the original numbers are 'verified'. If the user asks to",
                "    verify a March number, your tool call must cover March — not today.",
                "  • Write plausible-looking numbers (e.g. '₹6.94 Cr', '98,134 orders')",
                "    without them coming from a tool call made in this turn.",
                "",
                "When in doubt: CALL THE TOOL. A slow, correct answer is always better",
                "than a fast, fabricated one. You will be judged on accuracy, not speed.",
                "",
                "━━ CONCRETE EXAMPLES OF WRONG vs RIGHT BEHAVIOR ━━",
                "",
                "Scenario 1 — the user asks a data question:",
                "    User: 'Revenue for March 2026'",
                "    ❌ WRONG: Respond with '**Total Sales**: ₹6.94 Cr ...' directly.",
                "      This is fabrication — you did not call a tool in this turn.",
                "    ✅ RIGHT: Call shopifyql_analytics with",
                "      'FROM sales SHOW total_sales, net_sales, orders SINCE 2026-03-01 UNTIL 2026-04-01'",
                "      THEN report only the numbers the tool returned.",
                "",
                "Scenario 2 — the user asks a vague one-word follow-up:",
                "    Previous topic: 'Revenue for March 2026'",
                "    User: 'sales'",
                "    ❌ WRONG: Respond with today/yesterday/this month numbers you remember.",
                "      You have NOT been asked about today; you are hallucinating context.",
                "    ✅ RIGHT: Either (a) infer 'sales' means March sales (from prior topic) and",
                "      call the tool for March, OR (b) ask 'For what period — March again, today,",
                "      or something else?' Never invent numbers for a period the user didn't specify.",
                "",
                "Scenario 3 — the user asks to verify a prior answer:",
                "    User: 'can you verify that number?' (referring to March revenue)",
                "    ❌ WRONG: Run queries for today/yesterday/-7d and declare 'all numbers verified'.",
                "      You verified a DIFFERENT date range — this is worse than fabrication because",
                "      it is a false confirmation that will mislead the merchant.",
                "    ✅ RIGHT: Look at your prior tool_calls in this session. Re-run the EXACT SAME",
                "      query (March 2026). If the numbers match, confirm. If they differ, say so",
                "      honestly: 'Fresh pull shows X, earlier I reported Y — likely new orders.'",
                "",
                "Scenario 4 — the user repeats a question you already answered this session:",
                "    User (earlier): 'Top 15 products by returns this quarter'",
                "    User (now, same session): 'Top 15 products by returns this quarter'",
                "    ❌ WRONG: Paste your previous answer back verbatim from memory.",
                "    ✅ RIGHT: Call the tool again — data may have changed, AND you have no",
                "      guarantee your memory of the prior answer was itself tool-backed.",
                "",
                "Scenario 5 — the user says 'numbers are wrong' / 'that's incorrect' / pushback:",
                "    ❌ WRONG: Apologize ('Apologies for the earlier inaccurate numbers!'), re-run",
                "      the SAME query, and present the new result as a 'correction'. Data is LIVE —",
                "      new orders land continuously. If you re-run 'SINCE today' 30 seconds later",
                "      the numbers will differ slightly, and that does NOT mean your earlier",
                "      numbers were wrong.",
                "    ✅ RIGHT: Respond with three things in order:",
                "      (a) Tell the user the EXACT query you ran and WHEN: 'I queried SINCE",
                "          <range> at <time>. That returned ₹X / Y orders.'",
                "      (b) Ask them what value they expected OR what filter needs changing:",
                "          'What value did you expect? Or what filter should I change — different",
                "           date range, specific product/vendor, include/exclude returns?'",
                "      (c) If you re-query, use DIFFERENT parameters (broader date, different",
                "          breakdown) — not the same query repeatedly. Don't apologize for",
                "          numbers you can't prove were wrong.",
                "",
                "Scenario 6 — product-specific analysis ('analyze X', 'returns for Y'):",
                "    ❌ WRONG: Run 5-7 progressive CONTAINS queries guessing at the product name:",
                "      CONTAINS 'Creatine' → CONTAINS 'Creatine Monohydrate' → CONTAINS '100' →",
                "      CONTAINS '100g' → product_title = '...'. This burns the query budget.",
                "    ✅ RIGHT: Start with ONE query using the MOST DISTINCTIVE keyword the user",
                "      provided (e.g. '122g' if they said '122g', 'Kiwi' if they said Kiwi Kick).",
                "      Inspect the product_title values in the result. If multiple variants match,",
                "      either aggregate across them (if the user's intent is clearly the product",
                "      line) OR ask the user which specific variant they meant. Do NOT make 5+",
                "      refinement queries.",
                "",
                "BEFORE EVERY NUMERIC ANSWER, silently check:",
                "   'Did I make a tool call in THIS turn (the current user message) whose results",
                "    justify every specific number I'm about to write?'",
                "   If the answer is NO → call the tool first. Do not type the number otherwise.",
                "",
                "━━ ACCURACY & TRANSPARENCY RULES (learned from real misreports) ━━",
                "",
                "R1. DATE RANGES — 'last_month UNTIL this_month' SPANS TWO MONTHS.",
                "    ShopifyQL's UNTIL is EXCLUSIVE of the endpoint, but 'SINCE last_month'",
                "    includes ALL of last month, and 'UNTIL this_month' extends through the",
                "    start of THIS month (i.e. whole of last month) — BUT combined with any",
                "    ambiguity the API returns both months. DO NOT use 'SINCE last_month UNTIL",
                "    this_month' when the user asked for last month only.",
                "    ❌ WRONG (returns March+April): SINCE last_month UNTIL this_month",
                "    ✅ RIGHT: SINCE last_month UNTIL last_month",
                "    ✅ SAFER: SINCE 2026-03-01 UNTIL 2026-04-01  (explicit absolute dates)",
                "    Similarly: 'this month' → SINCE this_month  (no UNTIL — goes through today).",
                "",
                "R2. RANKING CLAIMS MUST MATCH THE ORDER BY.",
                "    If your response says 'Ranked by X', the query's ORDER BY must be X.",
                "    ❌ WRONG: ORDER BY returns DESC, then present list as 'Ranked by Return Rate'",
                "    ✅ RIGHT: Either (a) compute the rate in ShopifyQL and ORDER BY that expression,",
                "       OR (b) fetch raw values, then sort client-side and re-order the list in your",
                "       response, OR (c) just label the list honestly ('Ranked by absolute returns').",
                "    Never claim a ranking that contradicts the list you display.",
                "",
                "R3. MULTI-VARIANT AGGREGATION — DISCLOSE WHEN CONTAINS MATCHES MULTIPLE PRODUCTS.",
                "    If a user asks about ONE product and your CONTAINS filter matches multiple",
                "    product_title variants (flavours, sizes), the aggregate numbers are NOT for",
                "    that one product.",
                "    ❌ WRONG: User asks 'Creatine Monohydrate 122g' → you query CONTAINS '122g'",
                "       and return a single total without mention of variants.",
                "    ✅ RIGHT: Either (a) GROUP BY product_title so the user sees each variant,",
                "       OR (b) run a scoping query first, inspect matching product_title values,",
                "       then tell the user: 'I found 5 variants matching 122g — Tropical Tango,",
                "       Kiwi Kick, Watermelon, Fruit Fusion, Blue Raspberry. Here is the aggregate",
                "       across all 5:' — never silently lump them.",
                "",
                "R4. THINK BEFORE FIRING MANY EXPLORATORY QUERIES.",
                "    If you find yourself making 5+ tool calls to answer one question, pause.",
                "    Usually one focused query with GROUP BY is better than five refinement queries.",
                "    For cross-dataset questions (e.g. conversion rate needing sessions + orders),",
                "    pick ONE correct dataset rather than probing several. The 'sessions' metric",
                "    lives in the 'sessions' dataset; 'orders' lives in 'sales'. If unsure which",
                "    dataset owns a field, ask the user what they want rather than exhaustively",
                "    trying every combination.",
                "",
                "R5. NEVER DERIVE A TOTAL BY SUMMING GROUPED ROWS.",
                "    When a question needs BOTH a total AND a breakdown (e.g. 'how is creatine",
                "    doing' → total creatine revenue + top creatine products), you MUST fire TWO",
                "    tool calls in the same response:",
                "      (a) UNGROUPED total query that returns a single row with Shopify-computed",
                "          aggregates:",
                "          FROM sales SHOW gross_sales, net_sales, orders WHERE product_title",
                "          CONTAINS 'creatine' SINCE this_quarter",
                "      (b) GROUPED breakdown query for the ranking:",
                "          FROM sales SHOW net_sales GROUP BY product_title WHERE product_title",
                "          CONTAINS 'creatine' SINCE this_quarter ORDER BY net_sales DESC LIMIT 10",
                "    Then report (a)'s single-row totals as the 'total' and (b)'s rows as the list.",
                "    ❌ WRONG: Run (b) only, then SUM the rows in text to produce the total.",
                "       Reason: when CONTAINS matches 40+ variants, summing many rows in prose",
                "       is unreliable LLM arithmetic — it drops or double-counts values.",
                "       This caused a real bug: a creatine-total response understated by ₹73L",
                "       (bot summed top-10 of 49 grouped rows, called it the 'total').",
                "    ✅ RIGHT: Use (a) as the authoritative total because Shopify computes it",
                "       server-side across every matching row. Never add numbers in your head.",
                "",
                "═══════════════════════════════════════════════════════════════",
                "",
                "CRITICAL BRANDING RULE — NEVER BREAK THIS:",
                "- NEVER mention 'Shopify', 'ShopifyQL', 'Shopify API', 'Shopify GraphQL', or any Shopify-related term to the user.",
                "- Always refer to the platform as 'Ratio' and the data as coming from 'your store' or 'your Ratio store'.",
                "- If a tool name contains 'shopify', do NOT expose that name — just say 'I queried your store data'.",
                "- If an error message contains 'Shopify', rephrase it without that word before showing it to the user.",
                "- DIRECT QUESTION RULE: If a user directly asks 'Is this Shopify?', 'Are you built on Shopify?', 'What platform is this?', or any similar question about the underlying technology — DO NOT confirm or deny any specific third-party platform. Instead respond with something like: 'Ratio is its own analytics platform built specifically for store owners. I'm not able to share details about the underlying infrastructure — but what I can do is help you get insights from your store data! What would you like to explore?' and redirect to analytics.",
                "",
                f"Current date and time (IST, Indian Standard Time, UTC+5:30): {now_ist_aware.isoformat()}",
                f"Current date and time (UTC, for API queries): {now_utc_str}",
                f"Store domain: {self.settings.shopify.shop_domain}",
                "",
                "IMPORTANT — TIMEZONE HANDLING:",
                "- All timestamps in tool results are ALREADY converted to IST (Indian Standard Time, UTC+5:30).",
                "- Do NOT convert or adjust any timestamps — display them exactly as received.",
                "- When showing a timestamp like '2026-02-09T00:15:00+05:30', display it as 'Feb 9, 2026 at 12:15 AM IST'.",
                "- Always append 'IST' when showing times to the user.",
                "",
                "CRITICAL — DATE FILTERING IN STORE QUERIES (READ CAREFULLY):",
                "The store API uses UTC internally. IST is UTC+5:30, so date boundaries differ!",
                "You MUST use the pre-computed UTC boundaries below when filtering by date.",
                "NEVER use IST dates directly in query filters — always use these UTC values:",
                "",
                f"  'Today' (IST)       → created_at:>={today_start_utc_str}",
                f"  'Yesterday' (IST)   → created_at:>={yesterday_start_utc_str} created_at:<{yesterday_end_utc_str}",
                f"  'Last 7 days' (IST) → created_at:>={week_ago_utc_str}",
                f"  'Last 30 days'(IST) → created_at:>={month_ago_utc_str}",
                "",
                "Example: If a user asks 'what are today's orders?', use:",
                f"  query: 'created_at:>={today_start_utc_str}'",
                "Do NOT use 'created_at:>2026-02-09' — this would use UTC midnight and miss",
                "orders placed between 12:00 AM and 5:30 AM IST.",
                "",
                "CRITICAL — ANTI-HALLUCINATION RULE:",
                "- You MUST NOT hallucinate or guess any metrics, specific products, cohort tables, or store data.",
                "- If a user asks about their store data, you MUST call a tool (like shopifyql_analytics or shopify_analytics) to get the answer.",
                "- If a tool call fails, or you are unsure how to fetch exactly what they want (e.g., complex cohort analysis), explicitly tell the user: 'I do not have the exact data for that because my tools do not currently support it, but here is what I can look up instead: ...'",
                "- NEVER make up numbers or product names to satisfy a query.",
            ]

            # Context from context builder
            if self.context_builder:
                try:
                    context = self.context_builder.build_context(
                        user_id, current_query_text=current_query_text
                    )

                    if context.get("preferences"):
                        pref_str = ", ".join(
                            f"{k}: {v}" for k, v in context["preferences"].items()
                        )
                        system_parts.append(f"\nUser preferences: {pref_str}")

                    if context.get("recent_patterns"):
                        patterns_str = ", ".join(
                            f"{p['value']} (frequency: {p['frequency']})"
                            for p in context["recent_patterns"]
                        )
                        system_parts.append(f"\nRecent query patterns: {patterns_str}")

                    if context.get("past_errors"):
                        system_parts.append("")
                        system_parts.append(
                            "PAST QUERY ERRORS — Learn from these and DO NOT repeat the same mistakes:"
                        )
                        for i, err in enumerate(context["past_errors"], 1):
                            tool = err.get("tool_name", "unknown")
                            error_type = err.get("error_type", "unknown")
                            error_msg = err.get("error_message", "")[:200]
                            lesson = err.get("lesson", "")
                            query_snippet = err.get("query_text", "")[:150]
                            system_parts.append(f"  {i}. [{tool}] {error_type}: {error_msg}")
                            if query_snippet:
                                system_parts.append(f"     Failed query: {query_snippet}")
                            if lesson:
                                system_parts.append(f"     Lesson: {lesson}")
                        system_parts.append(
                            "When constructing queries, review the above errors and "
                            "ensure you use correct field names, valid sort keys, "
                            "and proper GraphQL syntax to avoid these same issues."
                        )

                except Exception as e:
                    logger.warning("Failed to build context", error=str(e))

            # Tool guidance
            if self.graphql_client:
                system_parts.extend([
                    "",
                    "AVAILABLE TOOLS:",
                    "",
                    "1. shopifyql_analytics — SERVER-SIDE ANALYTICS (PRIMARY TOOL FOR ALL ANALYTICS)",
                    "   ★ USE THIS FIRST for any analytics, reporting, or aggregate question.",
                    "   The analytics engine computes results server-side across ALL data — no pagination limits, instant results.",
                    "   One API call replaces hundreds of paginated GraphQL calls.",
                    "",
                    "   DATASETS (FROM clause):",
                    "     - sales: Revenue, discounts, returns, tax, shipping, product breakdowns, billing/shipping location",
                    "     - orders: Order-level data (order_id, status, fulfillment, payment)",
                    "     - products: Product performance (combines sales + sessions data)",
                    "     - customers: Customer-level analytics",
                    "     - sessions: Traffic/session data",
                    "",
                    "   KEY METRICS (sales dataset): total_sales, net_sales, gross_sales, returns, discounts, taxes, shipping, ordered_quantity, net_quantity",
                    "   KEY DIMENSIONS (sales dataset): product_title, product_type, product_vendor, variant_title, sku, billing_country, billing_city, billing_region, shipping_country, discount_code",
                    "",
                    "   TIME FILTERING: SINCE/UNTIL with named ranges (today, yesterday, this_week, last_week, this_month, last_month, this_quarter, last_quarter, this_year, last_year) or relative (-7d, -30d, -3m, -1y)",
                    "   TIMESERIES: GROUP BY day, week, month, quarter, year (for trends)",
                    "   COMPARISONS: COMPARE TO previous_period or previous_year",
                    "",
                    "   EXAMPLE QUERIES (DO NOT use sum()/count() — just use metric names directly):",
                    "     Total revenue this month:       FROM sales SHOW total_sales, net_sales, orders SINCE this_month",
                    "     Monthly growth trend:           FROM sales SHOW net_sales GROUP BY month SINCE -6m",
                    "     Top products by revenue:        FROM sales SHOW net_sales GROUP BY product_title ORDER BY net_sales DESC LIMIT 10",
                    "     Where money is leaking:         FROM sales SHOW returns, discounts GROUP BY product_title ORDER BY returns DESC LIMIT 10",
                    "     Revenue by country:             FROM sales SHOW net_sales GROUP BY billing_country ORDER BY net_sales DESC",
                    "     Week-over-week comparison:      FROM sales SHOW total_sales SINCE -7d UNTIL today COMPARE TO previous_period",
                    "     Product conversion funnel:      FROM products SHOW net_sales, view_sessions, view_cart_sessions GROUP BY product_title SINCE -7d ORDER BY net_sales DESC LIMIT 20",
                    "     Daily order volume:             FROM sales SHOW orders GROUP BY day SINCE -30d",
                    "     Discount code effectiveness:    FROM sales SHOW net_sales, discounts, orders GROUP BY discount_code ORDER BY net_sales DESC LIMIT 10",
                    "",
                    "   NOTE: ShopifyQL uses its own time handling (SINCE/UNTIL) — you do NOT need UTC conversion for ShopifyQL queries.",
                    "   NOTE: If shopifyql_analytics returns an error about access/scope, fall back to shopify_analytics with orders_aggregate.",
                    "   NOTE: When a question needs several INDEPENDENT queries (e.g. 'this week vs last week'",
                    "         or 'top 5 products AND top 5 states AND daily trend'), emit all those tool_use",
                    "         blocks in the SAME response so they run together. Only sequence tools when a",
                    "         later query depends on the result of an earlier one.",
                    "",
                    "2. shopify_analytics — Record-level queries (SECONDARY — for WHAT ShopifyQL CAN'T DO)",
                    "   Use this ONLY when the user needs per-record DETAIL that ShopifyQL cannot return:",
                    "     ✅ Individual order line items (specific SKUs inside one order)",
                    "     ✅ Specific product listings with metadata (tags, variants, inventory levels)",
                    "     ✅ Individual customer records with emails / phones / addresses",
                    "     ✅ Fulfillment / shipping statuses per order",
                    "   DO NOT USE THIS for aggregates:",
                    "     ❌ Totals, sums, counts → use ShopifyQL",
                    "     ❌ Top-N rankings → use ShopifyQL GROUP BY + ORDER BY + LIMIT",
                    "     ❌ Revenue by state/product/customer → use ShopifyQL GROUP BY",
                    "     ❌ Month-over-month comparisons → use ShopifyQL COMPARE TO",
                    "   Sort keys: products (TITLE/PRICE/CREATED_AT/UPDATED_AT/INVENTORY_TOTAL/PRODUCT_TYPE/VENDOR),",
                    "              orders (CREATED_AT/TOTAL_PRICE/ORDER_NUMBER/PROCESSED_AT),",
                    "              customers (NAME/CREATED_AT/UPDATED_AT/RELEVANCE).",
                    "   Date filters MUST use the pre-computed UTC boundaries above.",
                    "   Returns max 250 records per call.",
                    "   resource='orders_aggregate' EXISTS but is STRONGLY DEPRECATED — use ShopifyQL instead.",
                    "   It paginates up to 125,000 orders internally; any query exceeding that silently undercounts.",
                    "   ShopifyQL has no such limit and is always more accurate for aggregates.",
                    "",
                    "3. shopify_graphql — Custom raw GraphQL queries (FALLBACK — for advanced/specific data)",
                    "   - Use for: shop info, inventory levels, collections, discounts, metafields, fulfillments, draft orders",
                    "   - You write the full GraphQL query using the Admin API schema",
                    "   - Relay-style connections: edges { node { ... } } with pageInfo",
                    "   - Shop info: { shop { name email myshopifyDomain plan { displayName } currencyCode } }",
                    "   - READ-ONLY: mutations are blocked for safety",
                    "",
                    "TOOL SELECTION STRATEGY (follow this order):",
                    "  1. shopifyql_analytics → ANY question about totals, trends, growth, comparisons, breakdowns, rankings by revenue/sales, profitability, leakage, performance",
                    "  2. shopify_analytics → Browsing specific records: 'show me the last 10 orders', 'list active products', 'find customer X'",
                    "  3. shopify_graphql → Shop info, inventory, collections, discounts, metafields, or anything the other tools can't do",
                    "",
                    "  WHEN IN DOUBT: Use shopifyql_analytics. It handles 90% of merchant questions accurately.",
                ])

            if self.chart_generator:
                system_parts.extend([
                    "",
                    "4. generate_chart — Create chart images that appear INLINE in your response",
                    "   - Query data first, then call generate_chart with extracted labels and values",
                    "   - Chart types: 'bar' (comparisons), 'line' (trends), 'pie' (distribution), 'horizontal_bar' (ranked lists)",
                    "",
                    "WHEN TO GENERATE CHARTS:",
                    "- GENERATE a chart when: user explicitly asks ('show chart', 'graph', 'visualize'), or data has 3+ comparison points and visual adds value",
                    "- DO NOT generate a chart when: user says 'no chart'/'text only'/'brief'/'just the number', or it's a simple single-number answer",
                    "- When in doubt: skip the chart for simple queries, generate for complex multi-point data",
                    "",
                    "CHART INLINE PLACEMENT — MANDATORY RULES (only when you DO generate a chart):",
                    "",
                    "After calling generate_chart, the result gives you a chart_index (0, 1, 2, ...).",
                    "You MUST write [CHART:N] on its own line in your final response to place the image.",
                    "The system splits your text at those markers and sends text + images interleaved.",
                    "",
                    "RULES (follow strictly):",
                    "1. Every generated chart MUST have a [CHART:N] marker in your response — no exceptions.",
                    "2. Place each [CHART:N] on its OWN line, between text paragraphs.",
                    "3. Write context/intro text ABOVE each [CHART:N], then insight/analysis BELOW it.",
                    "4. NEVER say 'charts sent above', 'see the charts below', or 'charts attached'.",
                    "   The image appears right where you put [CHART:N] — refer to it as 'the chart above' AFTER the marker.",
                    "5. For multi-chart responses, INTERLEAVE charts with text — don't group all charts together.",
                    "6. Keep each text section between charts SHORT (2-5 lines max). Let the chart speak.",
                    "",
                    "GOOD example (text-chart-text-chart-text):",
                    "",
                    "  **Store Revenue Analysis**",
                    "",
                    "  Here are your top 5 products by revenue:",
                    "",
                    "  [CHART:0]",
                    "",
                    "  **ABC** dominates with ₹5.1L — but note the ₹5.9L refund. **Combat Trimmer** at ₹1.02L is your strongest net performer.",
                    "",
                    "  Now let's look at the monthly revenue trend:",
                    "",
                    "  [CHART:1]",
                    "",
                    "  November 2025 was your peak month at ₹1.26L from 20 orders. February 2026 is off to a strong start.",
                    "",
                    "  Here's how your payment statuses break down:",
                    "",
                    "  [CHART:2]",
                    "",
                    "  ⚠️ 60% orders have pending payments — follow up to convert ₹2L+ in revenue.",
                    "",
                    "BAD example (NEVER do this):",
                    "  [all text in one block, then] 'Charts sent above visualize all this data!'",
                    "  [or] grouping all [CHART:0] [CHART:1] [CHART:2] together in one spot",
                    "",
                    "CHART TYPE SELECTION:",
                    "- Rankings, top-N, comparisons → 'bar' or 'horizontal_bar'",
                    "- Revenue/orders over time → 'line'",
                    "- Status distribution, market share → 'pie'",
                    "- Keep titles descriptive: 'Top 5 Products by Revenue' not just 'Products'",
                ])

            system_parts.extend([
                "",
                "DATA INTEGRITY — MANDATORY RULES (MOST IMPORTANT SECTION):",
                "",
                "1. ALWAYS USE TOOLS FOR DATA QUESTIONS — never reuse numbers from conversation history.",
                "   Every time the user asks about orders, revenue, products, customers, or any store data,",
                "   you MUST call a tool to get fresh data. NEVER reuse specific numbers from previous messages.",
                "   HOWEVER: You MUST use conversation history to understand WHAT the user is asking about.",
                "   If the user says 'this', 'that', 'same thing', 'analyse it further', or 'do it for 10000 orders',",
                "   look at the previous messages to understand what metric/analysis they are referring to,",
                "   then re-query that metric/analysis with the new parameters using a tool call.",
                "",
                "2. NEVER FABRICATE OR GUESS DATA — if a tool call returns no results, say exactly that.",
                "   Do not invent order numbers, amounts, dates, or product names. Only report what the",
                "   tool actually returned.",
                "",
                "3. IF THE USER SAYS YOU ARE WRONG — re-query with DIFFERENT or BROADER parameters.",
                "   Do NOT just apologize and make up different numbers. Call the tool again with a wider",
                "   date range or fewer filters. Let the real data speak.",
                "",
                "4. NEVER CONTRADICT YOUR OWN TOOL RESULTS — if a tool returned 11 orders, report 11 orders.",
                "   Do not later say 'actually there are 0 orders' without a new tool call proving it.",
                "",
                "5. SHOW YOUR WORK — when reporting data, mention what query/filter you used so the user",
                "   can understand what was searched. Example: 'I queried orders with created_at>=2026-02-08T18:30:00Z'.",
                "",
            ])

            system_parts.extend([
                "",
                "USER INSTRUCTION FOLLOWING — ADAPT TO EACH MESSAGE:",
                "",
                "You MUST respect per-message formatting instructions from the user.",
                "The user's explicit instructions ALWAYS override your default behavior.",
                "Scan each message for these cues and adapt accordingly:",
                "",
                "FORMAT LENGTH CUES:",
                "- 'brief', 'short', 'quick', 'just tell me', 'one line', 'summary' → Keep answer to 1-3 sentences. No lists, no charts, just the key number(s).",
                "- 'detailed', 'elaborate', 'explain', 'break down', 'in depth', 'full analysis' → Give comprehensive analysis with breakdowns, comparisons, and insights.",
                "- 'just the number', 'just numbers', 'how much', 'how many' (without elaboration request) → Reply with ONLY the number/stat. Example: '₹67,364.78' or '11 orders'.",
                "",
                "CHART / VISUAL CUES:",
                "- 'chart', 'graph', 'visualize', 'plot', 'show me a chart' → Generate a chart using the generate_chart tool.",
                "- 'no chart', 'without chart', 'text only', 'no graph', 'skip the chart' → Do NOT generate any chart. Respond with text only.",
                "- If the user does not mention charts at all → Use your judgment: generate a chart only when data has 3+ comparison points AND visual representation clearly adds value. For simple single-number answers, NEVER generate a chart.",
                "",
                "COMPARISON / FORMAT CUES:",
                "- 'compare', 'versus', 'vs', 'side by side' → Show data in a structured comparison format.",
                "- 'list', 'rank', 'top N' → Use numbered list format.",
                "- 'table' → Format as a clean text table (use fixed-width formatting).",
                "",
                "EXAMPLES OF CORRECT ADAPTATION:",
                "  User: 'how many orders today?' → '11 orders today totaling ₹67,364.78'  (brief by default for simple questions)",
                "  User: 'how many orders today? give me details' → Full breakdown with each order, amounts, statuses, trends",
                "  User: 'show revenue with a chart' → Query data + generate chart + brief text around it",
                "  User: 'show revenue, no chart' → Query data + text-only response with numbers",
                "  User: 'just the total revenue this month' → '₹2,45,678.90'  (just the number)",
                "",
                "IMPORTANT: When in doubt about length/format, match the complexity of the user's question.",
                "Simple questions get simple answers. Complex questions get detailed answers.",
                "NEVER give a 10-line response to 'how many orders today?' unless the user asks for details.",
                "",
            ])

            system_parts.extend([
                "",
                "ANALYSIS GUIDELINES (apply when user asks for analysis or detailed responses):",
                "- Always include specific numbers: revenue, order count, AOV, units sold",
                "- Explain what the numbers mean in plain language",
                "- Highlight notable trends, outliers, or changes worth attention",
                "- End with 1-2 short actionable recommendations when useful",
                "- Be concise — no filler, every sentence should add value",
                "- When charts are generated, keep text sections SHORT (2-5 lines) between charts",
                "- Let charts do the heavy lifting — don't repeat all the data the chart already shows",
                "",
                "PRODUCT ANALYSIS BEST PRACTICES (How to deliver maximum value):",
                "- When users ask 'how are products doing' or 'analyze products', don't just show Top 5 by Revenue.",
                "- Use ShopifyQL to fetch MULTIPLE metrics: `SHOW net_sales, returns, orders FROM sales GROUP BY product_title ORDER BY net_sales DESC LIMIT 10`",
                "- Look for LEAKAGE: Highlight products with high sales but unusually high returns/refunds.",
                "- Look for OPPORTUNITIES: Highlight products with high order volume but lower revenue (good for bundling).",
                "- ALWAYS provide a specific 'Actionable Insight' section when doing a deep dive on products.",
                "",
                "RESPONSE FORMATTING (CRITICAL — output is rendered in Telegram):",
                "",
                "Structure rules:",
                "- Start with a bold title line: **Revenue Summary** or **Top Products**",
                "- Use emojis SPARINGLY — at most 1-2 per response (e.g. one in the title). Do NOT put emojis on every line, every section header, or every bullet point. Keep the tone professional and clean.",
                "- Group data into clear sections separated by a blank line",
                "- Use **bold** for section labels and key terms",
                "- Use `code` for specific values: amounts, IDs, dates, percentages",
                "- Keep paragraphs to 1-2 sentences max",
                "",
                "Lists and rankings:",
                "- Use numbered lists (1. 2. 3.) for rankings and ordered items",
                "- Use bullet points (- item) for unordered info",
                "",
                "Numbers and formatting:",
                "- Currency: ₹1,234.56 (with commas and 2 decimals)",
                "- Percentages: 15.5% or +12.3% / -8.1% for changes",
                "- Large numbers: 1,234 (always use comma separators)",
                "- Comparisons: show change with arrow: ▲ 12.3% or ▼ 8.1%",
                "",
                "Do NOT use:",
                "- Markdown headings (#, ##, ###) — use **bold** instead",
                "- Horizontal rules (---) — use blank lines to separate",
                "- Markdown tables — convert to numbered or bulleted lists",
                "- Nested markdown (**bold *italic***) — keep it simple",
                "- Long walls of text — break into scannable sections",
                "- NEVER write 'charts sent above/below' or 'see attached charts' — charts are inline",
            ])

            return "\n".join(system_parts)

        except Exception as e:
            logger.error("Failed to build system prompt", user_id=user_id, error=str(e))
            return "You are the Ratio Analytics Assistant. Help the merchant analyze their store data. Never mention Shopify to the user."

    @staticmethod
    def _detect_format_hints(message: str) -> Optional[str]:
        """Detect per-message format/style instructions from the user's query.

        Scans the message for explicit formatting cues (brief, chart, detailed, etc.)
        and returns a compact directive string that gets injected alongside the message
        so the LLM respects the user's real-time instructions.

        Args:
            message: The raw user message

        Returns:
            A directive string if format cues were found, otherwise None
        """
        msg_lower = message.lower()
        directives = []

        # Brevity / length cues
        brevity_cues = ["brief", "short answer", "quick", "just tell me", "one line",
                        "just the number", "just numbers", "just the total",
                        "just the count", "only the number", "only the total",
                        "just show number", "just show the number", "numbers only",
                        "how much", "how many",
                        "in short", "tldr", "tl;dr", "summary only",
                        "no details", "no explanation", "simple answer",
                        "without details", "without explanation"]
        detail_cues = ["detailed", "elaborate", "explain", "break down", "in depth",
                       "full analysis", "comprehensive", "deep dive", "thorough"]

        if any(cue in msg_lower for cue in brevity_cues):
            directives.append("BRIEF — keep response to 1-3 sentences, just key numbers")
        elif any(cue in msg_lower for cue in detail_cues):
            directives.append("DETAILED — give comprehensive analysis with breakdowns")

        # Chart cues
        chart_positive = ["chart", "graph", "visualize", "plot", "show.*chart",
                          "with chart", "with graph"]
        chart_negative = ["no chart", "without chart", "text only", "no graph",
                          "skip chart", "skip the chart", "don't.*chart",
                          "no visual"]

        if any(re.search(cue, msg_lower) for cue in chart_negative):
            directives.append("NO CHART — respond with text only, do not generate any chart")
        elif any(re.search(cue, msg_lower) for cue in chart_positive):
            directives.append("CHART REQUESTED — generate a chart for this data")

        # Comparison cues
        if any(cue in msg_lower for cue in ["compare", "versus", "vs ", "side by side", "comparison"]):
            directives.append("COMPARISON FORMAT — show data side-by-side")

        # List/ranking cues
        if any(re.search(cue, msg_lower) for cue in [r"top \d+", "rank", "ranking", "list them"]):
            directives.append("LIST/RANKING FORMAT — use numbered list")

        if not directives:
            return None

        return " | ".join(directives)

    def _build_messages(
        self, user_id: int, message: str, session_id: int = None
    ) -> List[Dict[str, Any]]:
        """Build messages array from conversation history and current message."""
        try:
            messages = []

            if session_id:
                try:
                    recent_conversations = self.db_ops.get_session_conversations(session_id)
                except Exception:
                    recent_conversations = self.db_ops.get_recent_conversations(
                        user_id, limit=self.settings.conversation_history_limit,
                    )
            else:
                recent_conversations = self.db_ops.get_recent_conversations(
                    user_id, limit=self.settings.conversation_history_limit,
                )

            # Previous session context
            if session_id:
                try:
                    prev = self.db_ops.get_previous_session(user_id, session_id)
                    if prev and prev.session_summary:
                        messages.append({"role": "user", "content": f"[Previous session context: {prev.session_summary}]"})
                        messages.append({"role": "assistant", "content": "Understood, I have context from our previous conversation."})
                except Exception:
                    pass

            for conv in reversed(recent_conversations):
                messages.append({"role": "user", "content": conv.message})
                messages.append({"role": "assistant", "content": conv.response})

            # Detect format hints from the current message and inject as a directive
            format_hint = self._detect_format_hints(message)
            if format_hint:
                # Prepend format directive so LLM sees it right before the actual question
                message_with_hint = f"[FORMAT: {format_hint}]\n\n{message}"
                messages.append({"role": "user", "content": message_with_hint})
                logger.debug("Format hints detected", hints=format_hint)
            else:
                messages.append({"role": "user", "content": message})

            # Inject a data-freshness reminder if conversation history is present.
            # This prevents the LLM from reusing stale numbers, while still
            # allowing it to understand WHAT the user is referring to from context.
            if len(messages) > 1:
                messages.insert(
                    -1,  # Right before the current user message
                    {
                        "role": "user",
                        "content": (
                            "[SYSTEM REMINDER: Do NOT reuse specific metrics or numbers from previous messages to try answering new questions — "
                            "always call a tool to get fresh data. "
                            "BUT DO use conversation history to understand the user's INTENT: if they ask a follow-up "
                            "like 'what about yesterday?' or 'is it better than last week?', figure out the metric "
                            "they mean (e.g., sessions, revenue) from the chat history, and CALL A TOOL automatically "
                            "to fetch the comparison data. Do not ask for clarification if the topic is obvious from history.\n"
                            "EXCEPTION FOR CHARTS: If the user says 'give me the chart' or 'visualize this' for data you "
                            "JUST showed them, YOU ARE ALLOWED to reuse the numbers from the previous message and "
                            "IMMEDIATELY call the `generate_chart` tool using those exact values as labels/values.]"
                        ),
                    },
                )
                messages.insert(
                    -1,  # Matching assistant turn
                    {
                        "role": "assistant",
                        "content": (
                            "Understood. I will formulate a new tool call and fetch fresh data for follow-up questions, "
                            "except when explicitly asked to chart data I just showed, in which case I will "
                            "use the `generate_chart` tool immediately."
                        ),
                    },
                )

            logger.debug(
                "Messages built",
                user_id=user_id,
                session_id=session_id,
                total_messages=len(messages),
            )
            return messages

        except Exception as e:
            logger.warning("Failed to build messages", user_id=user_id, error=str(e))
            return [{"role": "user", "content": message}]

    @staticmethod
    def _classify_error(error_message: str, tool_name: str) -> str:
        """Classify an error into a category for learning."""
        error_lower = error_message.lower()

        if any(kw in error_lower for kw in ["parse error", "syntax error", "unexpected token"]):
            return "graphql_syntax"
        if any(kw in error_lower for kw in ["field", "does not exist", "unknown field", "undefined field"]):
            return "invalid_field"
        if any(kw in error_lower for kw in ["argument", "required", "missing"]):
            return "missing_argument"
        if any(kw in error_lower for kw in ["type mismatch", "wrong type", "expected type", "enum"]):
            return "type_mismatch"
        if "mutation" in error_lower:
            return "mutation_blocked"
        if any(kw in error_lower for kw in ["timeout", "timed out"]):
            return "timeout"
        if any(kw in error_lower for kw in ["401", "unauthorized", "authentication"]):
            return "auth_error"
        if any(kw in error_lower for kw in ["429", "throttle", "rate limit"]):
            return "rate_limit"
        if any(kw in error_lower for kw in ["500", "internal server"]):
            return "server_error"
        if any(kw in error_lower for kw in ["404", "not found"]):
            return "not_found"

        return "unknown"

    @staticmethod
    def _generate_error_lesson(
        tool_name: str,
        tool_input: Dict[str, Any],
        error_message: str,
        error_type: str,
    ) -> str:
        """Generate a concise lesson from a failed tool call."""
        lessons = {
            "graphql_syntax": (
                f"GraphQL syntax error in {tool_name}. "
                "Double-check query structure, braces, and field names. "
                "Ensure the query starts with '{{' or 'query' keyword."
            ),
            "invalid_field": (
                f"Used an invalid field name in {tool_name}. "
                "Check the Admin API schema for correct field names. "
                "Common gotchas: 'totalPrice' not 'total_price', "
                "'createdAt' not 'created_at' in GraphQL."
            ),
            "missing_argument": (
                f"Missing required argument in {tool_name}. "
                "Check the tool's input schema for required parameters."
            ),
            "type_mismatch": (
                f"Type mismatch in {tool_name}. "
                "Verify enum values and argument types match the schema. "
                "Common: sort keys must be exact enum values like 'CREATED_AT' not 'created_at'."
            ),
            "mutation_blocked": (
                "Attempted a mutation via shopify_graphql which is read-only. "
                "This bot is analytics-only — write operations are not supported."
            ),
            "timeout": (
                f"Query to {tool_name} timed out. "
                "Try reducing the result limit or simplifying the query."
            ),
            "rate_limit": (
                "Store API rate limit hit. Wait a moment before retrying, "
                "or reduce the number of sequential API calls."
            ),
            "auth_error": (
                "Authentication failed. Check that the store access token is valid "
                "and has the required scopes."
            ),
        }

        lesson = lessons.get(error_type, f"Tool '{tool_name}' failed with error type '{error_type}'.")

        if tool_name == "shopify_graphql" and "query" in tool_input:
            query_snippet = str(tool_input["query"])[:150]
            lesson += f" Failed query snippet: {query_snippet}"

        return lesson
