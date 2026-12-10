"""The Hugging Face token: saved where huggingface_hub reads it, checked before saving, never echoed back."""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from huggingface_hub import constants

from refusal_lab import hf_access
from refusal_lab.api import create_app
from refusal_lab.errors import InvalidRequest

GOOD = "hf_" + "a" * 34


@pytest.fixture
def token_file(tmp_path, monkeypatch):
    path = tmp_path / "token"
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    accepted = {GOOD: "tester"}

    def fake_whoami(token=None, cache=False):
        if token not in accepted:
            raise RuntimeError("401 Unauthorized")
        return {"name": accepted[token]}

    def fake_login(token, add_to_git_credential=False, skip_if_logged_in=True):
        Path(constants.HF_TOKEN_PATH).write_text(token)

    def fake_logout(token_name=None):
        Path(constants.HF_TOKEN_PATH).unlink(missing_ok=True)

    monkeypatch.setattr(hf_access, "whoami", fake_whoami)
    monkeypatch.setattr(hf_access, "hub_login", fake_login)
    monkeypatch.setattr(hf_access, "logout", fake_logout)
    return path


def test_status_without_a_token(token_file):
    s = hf_access.status()
    assert s.configured is False and s.source == "none"


def test_saved_token_is_read_back_and_removed(token_file):
    assert hf_access.save(GOOD).model_dump() == {"configured": True, "source": "saved", "account": "tester"}
    assert token_file.read_text() == GOOD
    assert hf_access.clear().configured is False and not token_file.exists()


def test_environment_token_is_reported_as_such(token_file, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", GOOD)
    assert hf_access.status().source == "environment"


def test_bad_tokens_are_refused_and_nothing_is_saved(token_file):
    with pytest.raises(InvalidRequest, match="does not look like"):
        hf_access.save("not-a-token")
    with pytest.raises(InvalidRequest, match="rejected"):
        hf_access.save("hf_" + "b" * 34)
    assert not token_file.exists()


def test_api_never_returns_the_token(token_file, monkeypatch, tmp_path):
    monkeypatch.setenv("REFUSAL_LAB_NO_STATIC", "1")
    client = TestClient(create_app(tmp_path / "data"))
    assert client.get("/api/settings/hf-token").json()["configured"] is False
    r = client.put("/api/settings/hf-token", json={"token": GOOD})
    assert r.status_code == 200 and r.json() == {"configured": True, "source": "saved", "account": "tester"}
    assert GOOD not in client.get("/api/settings/hf-token").text
    bad = client.put("/api/settings/hf-token", json={"token": "hf_" + "c" * 34})
    assert bad.status_code == 422 and bad.json()["error"] == "invalid_request"
    assert client.delete("/api/settings/hf-token").json()["configured"] is False
