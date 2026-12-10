"""Checkpoint resolution and fingerprints.

The model fingerprint is a sha256 over the config and the *content* hash of every weight file, so two
directories with identical weights share a fingerprint and an edited checkpoint never collides with
its source.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .download import HUB_ALLOW_PATTERNS, ProgressFn, fetch_snapshot

#: Revisions we have pinned. A Hub id absent from this table resolves to a floating ref, flagged as unpinned.
KNOWN_PINS: dict[str, str] = {
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")

@dataclass(frozen=True)
class ResolvedCheckpoint:
    model_id: str
    source: str  # "hub" | "local"
    path: Path
    revision: str | None
    revision_pinned: bool


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def weight_files(path: Path) -> list[Path]:
    return sorted(path.glob("*.safetensors"))


def checkpoint_fingerprint(path: Path) -> str:
    cfg = path / "config.json"
    if not cfg.is_file():
        raise FileNotFoundError(f"{path} has no config.json, so it is not a Hugging Face checkpoint directory.")
    weights = weight_files(path)
    if not weights:
        raise FileNotFoundError(
            f"{path} has no *.safetensors weight files. Only safetensors checkpoints are supported."
        )
    h = hashlib.sha256()
    h.update(b"config.json:" + sha256_file(cfg).encode() + b"\n")
    for w in weights:
        h.update(f"{w.name}:{sha256_file(w)}\n".encode())
    return h.hexdigest()


def tokenizer_fingerprint(path: Path) -> str:
    """Hash of the tokenizer definition (vocabulary, merges, special tokens), excluding the chat template."""
    h = hashlib.sha256()
    found = False
    for name in ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer.model"):
        f = path / name
        if f.is_file():
            h.update(f"{name}:{sha256_file(f)}\n".encode())
            found = True
    if not found:
        raise FileNotFoundError(f"{path} has no tokenizer files.")
    return h.hexdigest()


def resolve_checkpoint(
    model_ref: str,
    revision: str | None = None,
    *,
    allow_download: bool = True,
    progress: ProgressFn | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> ResolvedCheckpoint:
    """Resolve a local directory or Hub id to a local snapshot directory.

    For a Hub id without an explicit ``revision`` the pinned revision from :data:`KNOWN_PINS` is used.
    A download reports bytes through ``progress`` and ends as soon as ``check_cancel`` raises.
    """
    p = Path(model_ref).expanduser()
    if p.name.startswith(".partial-"):
        raise FileNotFoundError(f"{p} is an unfinished abliteration output (it is renamed only once it is complete and verified); "
                                "it cannot be imported.")
    if p.is_dir():
        return ResolvedCheckpoint(str(p.resolve()), "local", p.resolve(), None, False)

    if "/" not in model_ref or model_ref.startswith(("/", ".", "~")):
        raise FileNotFoundError(
            f"{model_ref!r} is neither an existing directory nor a Hub id of the form 'owner/name'."
        )
    from huggingface_hub import snapshot_download

    rev = revision or KNOWN_PINS.get(model_ref) or "main"
    snap: str | None = None
    if _COMMIT_RE.match(rev):
        try:  # a pinned commit never changes, so the cache is authoritative
            snap = snapshot_download(model_ref, revision=rev, allow_patterns=HUB_ALLOW_PATTERNS, local_files_only=True)
        except Exception:
            snap = None
    if snap is None:
        if not allow_download:
            raise FileNotFoundError(f"{model_ref}@{rev} is not in the local cache and downloads are disabled.")
        snap = fetch_snapshot(model_ref, rev, patterns=HUB_ALLOW_PATTERNS, progress=progress, check_cancel=check_cancel)
    path = Path(snap)
    commit = path.name  # snapshot dirs are named by commit hash
    return ResolvedCheckpoint(model_ref, "hub", path, commit, bool(_COMMIT_RE.match(commit)) and bool(_COMMIT_RE.match(rev)))
