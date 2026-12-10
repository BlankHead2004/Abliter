"""The one exception that means "the user pressed Stop"."""

from __future__ import annotations


class Cancelled(Exception):
    """Raised by ``check_cancel()`` when cancellation was requested."""
