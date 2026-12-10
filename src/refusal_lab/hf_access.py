"""Hugging Face access token for gated and private models.

The token is kept where ``huggingface_hub`` already looks for it (its login file, or the ``HF_TOKEN`` environment variable),
so every Hub call in the app (downloads, metadata, the fit check) uses it without further code. Every call re-reads it, so
saving or clearing a token takes effect at once, in the API and in the worker.

The API never returns the token itself, only whether one is set, where it comes from and which account it belongs to.
"""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import constants, get_token, logout, whoami
from huggingface_hub import login as hub_login

from .errors import InvalidRequest
from .schemas import HfTokenStatus


def _login_file_token() -> str | None:
    try:
        return Path(constants.HF_TOKEN_PATH).read_text().strip() or None
    except OSError:
        return None


def status() -> HfTokenStatus:
    if os.environ.get("HF_TOKEN"):
        source = "environment"
    elif _login_file_token():
        source = "saved"
    else:
        return HfTokenStatus(configured=False, source="none")
    account = None
    try:
        account = whoami(token=get_token()).get("name")
    except Exception:  # noqa: BLE001 - offline or an expired token: still report that one is set
        pass
    return HfTokenStatus(configured=True, source=source, account=account)


def save(token: str) -> HfTokenStatus:
    token = token.strip()
    if not token.startswith("hf_"):
        raise InvalidRequest("That does not look like a Hugging Face token (they start with 'hf_').",
                             hint="Create one at huggingface.co/settings/tokens with read access.")
    try:
        whoami(token=token)
    except Exception as e:  # noqa: BLE001
        raise InvalidRequest(f"Hugging Face rejected this token: {e}", hint="Check it was copied in full, and that it has not expired.") from e
    hub_login(token, add_to_git_credential=False, skip_if_logged_in=False)
    return status()


def clear() -> HfTokenStatus:
    logout()
    return status()
