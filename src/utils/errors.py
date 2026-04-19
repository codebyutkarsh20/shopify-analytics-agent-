"""User-facing error hierarchy.

Every error that should end up in front of a user is one of these four types.
Handlers catch them and render the matching template from
``src.utils.formatters``. Any other exception that escapes becomes a generic
``ServiceDegradedError`` at the handler boundary.

Fields prefixed with ``source`` / ``cause`` are internal-only — they are
logged and rendered in the admin dashboard, but must NEVER be surfaced to
the end user (white-label: users see "the service", not "Shopify" /
"Anthropic" / "GraphQL" / etc.).
"""

from __future__ import annotations


class UserFacingError(Exception):
    """Base class for every error that surfaces to the end user."""

    #: Short stable identifier used by formatters/dashboards. Set by subclass.
    bucket: str = "unknown"


class ServiceBusyError(UserFacingError):
    """Transient throttle/rate-limit. User should retry in a bit.

    Rendered as the "Service is busy" bucket.
    """

    bucket = "service_busy"

    def __init__(self, retry_after: int = 60, source: str = ""):
        #: Seconds the user should wait before retrying.
        self.retry_after = max(1, int(retry_after))
        #: Internal only — never shown to the user.
        self.source = source
        super().__init__(f"{source or 'service'} busy, retry in {self.retry_after}s")


class ServiceDegradedError(UserFacingError):
    """Unrecoverable at our side (auth, credits, unexpected 5xx).

    Rendered as the "We're having an issue" bucket. Operator should be
    alerted separately (Item 9).
    """

    bucket = "service_degraded"

    def __init__(self, source: str = "", cause: str = ""):
        #: Internal only — e.g. "llm_credits", "llm_auth", "unknown".
        self.source = source
        #: Internal only — original exception string. Goes to logs, not users.
        self.cause = cause
        super().__init__(f"{source or 'service'}: {cause}" if cause else source or "service degraded")


class UserInputError(UserFacingError):
    """We can't understand the ask — user must rephrase.

    Rendered as the "Didn't quite understand" bucket.
    """

    bucket = "user_input"

    def __init__(self, hint: str = ""):
        #: Optional short hint — may be shown to the user. Keep generic.
        self.hint = hint
        super().__init__(hint or "could not parse user intent")


class StoreNotConnectedError(UserFacingError):
    """User hasn't linked a store yet. Guide them to /connect.

    Rendered as the "Store not connected" bucket.
    """

    bucket = "store_not_connected"

    def __init__(self):
        super().__init__("store not connected")
