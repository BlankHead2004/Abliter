"""Hub downloads that report bytes and can always be stopped.

``snapshot_download`` reports nothing to a caller and cannot be interrupted while a socket is stuck, so
a stalled download looked like a hung import that Stop could not end. Here the download runs in a child
process (``python -m refusal_lab.download``): the parent measures progress from the Hub cache folder and
checks for a Stop request every half second, and killing the child ends even a hung transfer. Partial
files stay in the cache, so the next attempt resumes where this one stopped.

The module imports only ``huggingface_hub``, so the child starts fast.
"""

from __future__ import annotations

import fnmatch
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

#: Files a snapshot needs. Avoids downloading duplicate weight formats.
HUB_ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.txt",
    "*.jinja",
    "*.model",
    "*.tiktoken",
    "LICENSE*",
    "README.md",
]

ProgressFn = Callable[[str, "float | None", str], None]

#: Command that runs the download in a child process; tests replace it.
CHILD_COMMAND = [sys.executable, "-m", "refusal_lab.download"]
#: Seconds without a new byte before the message says the connection may be stalled.
STALL_AFTER_S = 20.0


@dataclass(frozen=True)
class RemoteFile:
    name: str
    size: int
    #: Name of the blob in the cache: the LFS sha256, or the git blob id for small files.
    blob: str


# -- the download itself (runs in the child, or in-process when nobody is watching) ---------------------
def download_snapshot(model_ref: str, rev: str, patterns: list[str] | None = None) -> str:
    """``snapshot_download`` with the Hub's common refusals turned into instructions."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError

    try:
        return snapshot_download(model_ref, revision=rev, allow_patterns=patterns or HUB_ALLOW_PATTERNS)
    except GatedRepoError as e:
        raise PermissionError(f"{model_ref} is a gated model: accept its licence on huggingface.co, then add a Hugging Face token "
                              "with read access in the Overview tab ('Hugging Face access').") from e
    except RevisionNotFoundError as e:
        raise FileNotFoundError(f"{model_ref} has no revision {rev!r} on the Hub.") from e
    except RepositoryNotFoundError as e:
        raise FileNotFoundError(f"{model_ref} was not found on the Hub (check the spelling, or it is private and needs HF_TOKEN).") from e


def _child_main(argv: list[str]) -> int:
    model_ref, rev = argv[0], argv[1]
    try:
        out = {"path": download_snapshot(model_ref, rev, json.loads(argv[2]) if len(argv) > 2 else None)}
    except (PermissionError, FileNotFoundError) as e:
        out = {"error": type(e).__name__, "message": str(e)}
    except Exception as e:  # the parent shows this text to the user
        out = {"error": "RuntimeError", "message": f"{type(e).__name__}: {e}"}
    print(json.dumps(out), flush=True)
    return 0 if "path" in out else 1


# -- measuring progress -----------------------------------------------------------------------------------
def remote_files(model_ref: str, rev: str, patterns: list[str]) -> list[RemoteFile] | None:
    """Sizes of the files a snapshot will fetch, or ``None`` if the Hub will not say (gated, offline).

    Files that share one blob in the cache (identical content) are listed once.
    """
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model_ref, revision=rev, files_metadata=True)
        found: dict[str, RemoteFile] = {}
        for s in info.siblings or []:
            if any(fnmatch.fnmatch(s.rfilename, p) for p in patterns):
                blob = (s.lfs.sha256 if s.lfs else None) or s.blob_id or s.rfilename
                found.setdefault(blob, RemoteFile(s.rfilename, int(s.size or 0), blob))
        return list(found.values())
    except Exception:
        return None


def bytes_on_disk(model_ref: str, files: list[RemoteFile]) -> int:
    """Bytes of ``files`` already in the cache: finished blobs count in full, partial ones by their size.

    A partial download is ``<blob>.<suffix>.incomplete`` (or ``<blob>.incomplete`` in older versions).
    """
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name

    blobs = Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=model_ref, repo_type="model") / "blobs"
    done = 0
    for f in files:
        try:
            if (blobs / f.blob).is_file():
                done += f.size
                continue
            done += max((p.stat().st_size for p in blobs.glob(f"{f.blob}*.incomplete")), default=0)
        except OSError:
            pass
    return min(done, sum(f.size for f in files))


def gb(n: float) -> str:
    return f"{n / 1e9:.1f}"


def _describe(done: int, total: int, speed: float, idle_s: float) -> str:
    text = f"Downloading {gb(done)} of {gb(total)} GB" if total else f"Downloading ({gb(done)} GB so far)"
    if idle_s >= STALL_AFTER_S:
        return f"{text}. No data has arrived for {int(idle_s)} s: the connection may be stalled. Press Stop to cancel, then import again to resume."
    return f"{text} ({speed / 1e6:.0f} MB/s)" if speed > 0 else text


# -- the parent side --------------------------------------------------------------------------------------
def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def fetch_snapshot(
    model_ref: str,
    rev: str,
    *,
    patterns: list[str] | None = None,
    progress: ProgressFn | None = None,
    check_cancel: Callable[[], None] | None = None,
    poll_s: float = 0.5,
) -> str:
    """Download a snapshot and return its local path.

    With neither ``progress`` nor ``check_cancel`` nobody is watching, so it downloads in-process.
    Otherwise ``progress("download", fraction|None, message)`` is called about every ``poll_s`` seconds
    and ``check_cancel()`` may raise (e.g. :class:`~refusal_lab.cancel.Cancelled`), which kills the
    download immediately.
    """
    patterns = patterns or HUB_ALLOW_PATTERNS
    if progress is None and check_cancel is None:
        return download_snapshot(model_ref, rev, patterns)

    files = remote_files(model_ref, rev, patterns)
    total = sum(f.size for f in files) if files else 0
    emit = progress or (lambda *_: None)
    check = check_cancel or (lambda: None)
    emit("download", 0.0, f"Starting the download of {model_ref}" + (f" ({gb(total)} GB)" if total else ""))

    with tempfile.TemporaryFile("w+") as errlog:
        proc = subprocess.Popen(
            [*CHILD_COMMAND, model_ref, rev, json.dumps(patterns)],
            stdout=subprocess.PIPE, stderr=errlog, text=True,
            env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        )
        try:
            samples: deque[tuple[float, int]] = deque(maxlen=12)
            last = -1
            changed_at = time.monotonic()
            while True:
                try:
                    proc.wait(timeout=poll_s)
                    break
                except subprocess.TimeoutExpired:
                    pass
                check()
                now = time.monotonic()
                done = bytes_on_disk(model_ref, files) if files else 0
                if done != last:
                    last, changed_at = done, now
                samples.append((now, done))
                speed = (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0]) if len(samples) > 1 else 0.0
                emit("download", (done / total) if total else None, _describe(done, total, speed, now - changed_at))
            check()
        except BaseException:
            _kill(proc)
            raise
        out = (proc.stdout.read() if proc.stdout else "").strip().splitlines()
        errlog.seek(0)
        err_tail = errlog.read()[-600:].strip()

    try:
        result = json.loads(out[-1]) if out else {}
    except ValueError:
        result = {}
    if "path" in result:
        emit("download", 1.0, "Download complete")
        return result["path"]
    kind = {"PermissionError": PermissionError, "FileNotFoundError": FileNotFoundError}.get(result.get("error", ""), RuntimeError)
    raise kind(result.get("message") or f"The download process exited with code {proc.returncode}. {err_tail}".strip())


if __name__ == "__main__":
    sys.exit(_child_main(sys.argv[1:]))
