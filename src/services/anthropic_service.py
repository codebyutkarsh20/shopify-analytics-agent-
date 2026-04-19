"""Anthropic (Claude) LLM service implementation."""

from typing import Any, Dict, List, Tuple

import anthropic

from src.services.llm_service import LLMService, ToolCall
from src.utils.errors import ServiceBusyError, ServiceDegradedError
from src.utils.logger import get_logger

logger = get_logger(__name__)


class AnthropicService(LLMService):
    """Anthropic Claude API implementation.

    Uses the Anthropic Messages API with native tool use support.
    """

    @property
    def provider_name(self) -> str:
        return "anthropic"

    def _create_api_client(self) -> Any:
        return anthropic.Anthropic(api_key=self.settings.anthropic.api_key)

    def _get_model_name(self) -> str:
        return self.settings.anthropic.model

    def _get_max_tokens(self) -> int:
        return self.settings.anthropic.max_tokens

    def _format_tools_for_provider(self, base_tools: List[Dict]) -> List[Dict]:
        """Anthropic uses the base format directly (name, description, input_schema)."""
        return base_tools

    def _call_api(
        self,
        system_prompt: str,
        messages: List[Dict],
        tools: List[Dict],
    ) -> Any:
        """Call Anthropic Messages API."""
        logger.debug(
            "Calling Anthropic API",
            model=self.model,
            messages_count=len(messages),
            tool_count=len(tools),
        )

        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system_prompt,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools

        try:
            response = self.client.messages.create(**kwargs)
        except anthropic.RateLimitError as exc:
            retry_after = _parse_retry_after(exc) or 60
            raise ServiceBusyError(retry_after=retry_after, source="llm_throttle") from exc
        except anthropic.AuthenticationError as exc:
            raise ServiceDegradedError(source="llm_auth", cause=str(exc)) from exc
        except anthropic.BadRequestError as exc:
            # Anthropic surfaces "credit balance is too low" as a 400 BadRequest.
            msg = str(exc).lower()
            if "credit balance" in msg or "quota" in msg or "billing" in msg:
                raise ServiceDegradedError(source="llm_credits", cause=str(exc)) from exc
            raise  # genuine client-side error; bubble up
        except anthropic.APIStatusError as exc:
            # Any other 4xx/5xx from Anthropic — degraded, not user's fault.
            raise ServiceDegradedError(source="llm_api", cause=str(exc)) from exc

        logger.debug(
            "Anthropic response received",
            stop_reason=response.stop_reason,
            content_blocks=len(response.content),
        )

        # Cost log (Item 18). Anthropic returns token counts on response.usage.
        # Pricing is approximate — uses Sonnet input/output rates as a stable
        # baseline; swap in settings.anthropic.price_* if you want precision.
        try:
            usage = getattr(response, "usage", None)
            in_tok = getattr(usage, "input_tokens", 0) or 0
            out_tok = getattr(usage, "output_tokens", 0) or 0
            # Sonnet 3.5 pricing (USD per 1M tokens): in $3.00, out $15.00.
            # Expressed in cents for the integer column.
            cents = (in_tok * 0.0003 + out_tok * 0.0015)
            self.db_ops.log_api_usage(
                provider="anthropic",
                operation="messages.create",
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_usd_cents=cents,
            )
        except Exception as log_err:
            logger.warning("API usage log failed", error=str(log_err))

        return response

    def _parse_response(self, response: Any) -> Tuple[str, List[ToolCall]]:
        """Parse Anthropic response into text and tool calls."""
        text_parts = []
        tool_calls = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.id,
                    name=block.name,
                    input=block.input,
                ))

        response_text = "\n".join(text_parts) if text_parts else ""
        return response_text, tool_calls

    def _is_tool_use_response(self, response: Any) -> bool:
        """Check if Anthropic response requests tool use."""
        return response.stop_reason == "tool_use"

    def _build_assistant_message(self, response: Any) -> Dict:
        """Build assistant message with full Anthropic content blocks."""
        return {
            "role": "assistant",
            "content": response.content,
        }

    def _build_tool_results_message(self, tool_results: List[Dict]) -> Dict:
        """Build Anthropic-format tool results (single user message with tool_result blocks)."""
        results = []
        for tr in tool_results:
            result_block = {
                "type": "tool_result",
                "tool_use_id": tr["tool_call_id"],
                "content": tr["content"],
            }
            if tr.get("is_error"):
                result_block["is_error"] = True
            results.append(result_block)

        return {
            "role": "user",
            "content": results,
        }


def _parse_retry_after(exc: Exception) -> int | None:
    """Best-effort retry-after extraction from an Anthropic RateLimitError."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    try:
        headers = getattr(response, "headers", {}) or {}
        retry = headers.get("retry-after") or headers.get("Retry-After")
        return int(retry) if retry else None
    except (ValueError, TypeError):
        return None
