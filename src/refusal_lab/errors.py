"""Domain errors. Each carries a plain-language message and a hint; the API maps them to HTTP statuses."""

from __future__ import annotations


class LabError(Exception):
    status = 400
    code = "bad_request"

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.message = message
        self.hint = hint


class NotFound(LabError):
    status = 404
    code = "not_found"


class Conflict(LabError):
    status = 409
    code = "conflict"


class IllegalTransition(Conflict):
    code = "illegal_state_transition"


class InvalidRequest(LabError):
    """A well-formed request whose values do not make sense together (not a schema error)."""

    status = 422
    code = "invalid_request"
