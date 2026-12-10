"""Download progress and Stop. A fake child process stands in for the Hub, so no network or GPU is needed."""

import json
import os
import sys
import threading
import time

import pytest

from refusal_lab import download
from refusal_lab.cancel import Cancelled
from refusal_lab.download import RemoteFile, bytes_on_disk, fetch_snapshot
from refusal_lab.handlers import import_percent
from refusal_lab.preflight import run_preflight
from refusal_lab.runner import RunWorker
from refusal_lab.schemas import Run, RunKind, RunState
from refusal_lab.store import Store, new_run_id

FILES = [RemoteFile("model.safetensors", 6_000_000_000, "blobbig"), RemoteFile("config.json", 800, "blobsmall")]


def _child(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@pytest.fixture
def fake_hub(monkeypatch):
    """A Hub whose files total ~6 GB and of which ``state['done']`` bytes have arrived."""
    state = {"done": 0}
    monkeypatch.setattr(download, "remote_files", lambda *a, **k: FILES)
    monkeypatch.setattr(download, "bytes_on_disk", lambda *a, **k: state["done"])
    return state


def test_progress_reports_bytes_and_speed(fake_hub, monkeypatch):
    monkeypatch.setattr(download, "CHILD_COMMAND", _child(
        "import json, time, sys; time.sleep(1.6); print(json.dumps({'path': '/snap/abc'}))"))
    events = []

    def progress(phase, frac, msg):
        events.append((phase, frac, msg))
        fake_hub["done"] = min(6_000_000_800, fake_hub["done"] + 1_000_000_000)

    path = fetch_snapshot("o/m", "main", progress=progress, check_cancel=lambda: None, poll_s=0.2)
    assert path == "/snap/abc"
    msgs = [m for _, _, m in events]
    assert msgs[0].startswith("Starting the download of o/m (6.0 GB)")
    assert any(m.startswith("Downloading 2.0 of 6.0 GB") for m in msgs), msgs
    assert any("MB/s" in m for m in msgs)
    fracs = [f for _, f, _ in events if f is not None]
    assert fracs == sorted(fracs) and fracs[-1] == 1.0 and msgs[-1] == "Download complete"


def test_stop_kills_a_hung_download_at_once(fake_hub, monkeypatch, tmp_path):
    pidfile = tmp_path / "pid"
    monkeypatch.setattr(download, "CHILD_COMMAND", _child(
        f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(120)"))
    calls = {"n": 0}

    def check():
        calls["n"] += 1
        if calls["n"] >= 3:
            raise Cancelled()

    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        fetch_snapshot("o/m", "main", progress=lambda *_: None, check_cancel=check, poll_s=0.2)
    assert time.monotonic() - t0 < 5
    pid = int(pidfile.read_text())
    time.sleep(0.2)
    assert not _pid_alive(pid), "the download process must be gone after Stop"


def test_stalled_download_says_so(fake_hub, monkeypatch):
    monkeypatch.setattr(download, "STALL_AFTER_S", 0.5)
    monkeypatch.setattr(download, "CHILD_COMMAND", _child("import time; time.sleep(30)"))
    fake_hub["done"] = 2_660_000_000
    seen = []
    n = {"i": 0}

    def check():
        n["i"] += 1
        if n["i"] > 8:
            raise Cancelled()

    with pytest.raises(Cancelled):
        fetch_snapshot("o/m", "main", progress=lambda p, f, m: seen.append(m), check_cancel=check, poll_s=0.15)
    stalled = [m for m in seen if "stalled" in m]
    assert stalled and stalled[0].startswith("Downloading 2.7 of 6.0 GB") and "Press Stop" in stalled[0]


@pytest.mark.parametrize("kind, exc", [("PermissionError", PermissionError), ("FileNotFoundError", FileNotFoundError), ("RuntimeError", RuntimeError)])
def test_child_errors_keep_their_type_and_text(fake_hub, monkeypatch, kind, exc):
    payload = json.dumps({"error": kind, "message": "plain instruction"})
    monkeypatch.setattr(download, "CHILD_COMMAND", _child(f"print({payload!r})"))
    with pytest.raises(exc, match="plain instruction"):
        fetch_snapshot("o/m", "main", progress=lambda *_: None, poll_s=0.1)


def test_a_crashed_child_is_reported(fake_hub, monkeypatch):
    monkeypatch.setattr(download, "CHILD_COMMAND", _child("import sys; sys.stderr.write('boom: disk full'); sys.exit(3)"))
    with pytest.raises(RuntimeError, match="code 3.*disk full"):
        fetch_snapshot("o/m", "main", progress=lambda *_: None, poll_s=0.1)


def test_bytes_on_disk_counts_finished_and_partial_blobs(tmp_path, monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    blobs = tmp_path / "models--o--m" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "blobsmall").write_bytes(b"x" * 800)
    (blobs / "blobbig.4e1bf336.incomplete").write_bytes(b"y" * 5000)  # the Hub client adds a suffix to partial files
    (blobs / "blobbig.0a0a0a0a.incomplete").write_bytes(b"y" * 3000)  # a leftover shorter attempt: the larger one counts
    assert bytes_on_disk("o/m", FILES) == 5800
    (blobs / "blobbig").write_bytes(b"z" * 10)  # finished: counts in full, not by its size on disk
    assert bytes_on_disk("o/m", FILES) == 6_000_000_800
    assert bytes_on_disk("o/missing", FILES) == 0


def test_files_sharing_a_blob_are_counted_once(monkeypatch):
    from types import SimpleNamespace as NS

    sib = lambda name, size, sha: NS(rfilename=name, size=size, blob_id="git" + name, lfs=NS(sha256=sha) if sha else None)  # noqa: E731
    info = NS(siblings=[sib("original/params.json", 220, "same"), sib("original/orig_params.json", 220, "same"),
                        sib("model.safetensors", 1000, "big"), sib("pytorch_model.bin", 999, "skipped")])
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", lambda self, *a, **k: info)
    files = download.remote_files("o/m", "main", ["*.json", "*.safetensors"])
    assert sorted((f.name, f.size) for f in files) == [("model.safetensors", 1000), ("original/params.json", 220)]


def test_import_bar_is_not_held_by_early_preflight_events():
    assert import_percent("preflight:model_load", 0.125, loaded=False) is None  # this used to pin the bar at 12%
    assert import_percent("download", 0.0, False) == 0 and import_percent("download", 0.5 * 0.5, False) == 15
    assert import_percent("load", 1.0, False) == 60
    assert import_percent("preflight:capture", 0.5, loaded=True) == 80


def test_stop_is_not_a_failed_preflight_check(monkeypatch):
    class Boom:
        @classmethod
        def load(cls, *a, **k):
            raise Cancelled()

    with pytest.raises(Cancelled):
        run_preflight("o/m", adapter_cls=Boom)


def test_stopping_an_import_mid_download_ends_the_run_and_the_download(fake_hub, monkeypatch, tmp_path):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("the import preflight checks the GPU before it downloads")
    pidfile = tmp_path / "pid"
    monkeypatch.setattr(download, "CHILD_COMMAND", _child(
        f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(120)"))
    store = Store(tmp_path / "data")
    run = store.create_run(Run(
        id=new_run_id(), kind=RunKind.IMPORT_MODEL, state=RunState.QUEUED, technique_id="import_model", technique_version="1",
        config={"model_ref": "owner/stalls", "revision": None, "dtype": "bfloat16"}, progress={"unit": "percent", "phase": "queued"}))
    # No GPU needed to reach the download: the GPU check runs first but only fails the check, not the loader.
    w = RunWorker(store)
    w.start()
    fake_hub["done"] = 2_660_000_000
    t = threading.Thread(target=w.run_once, daemon=True)
    t.start()

    def wait(pred, timeout=15):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if v := pred():
                return v
            time.sleep(0.05)
        raise AssertionError("timed out")

    seen = wait(lambda: (r := store.get_run(run.id)).progress.message.startswith("Downloading") and r)
    assert "2.7 of 6.0 GB" in seen.progress.message and 0 < seen.progress.done < 30
    store.request_cancel(run.id)
    t.join(10)
    assert not t.is_alive(), "Stop must end the import even though no bytes are arriving"
    done = store.get_run(run.id)
    assert done.state == RunState.CANCELLED and "Nothing is loaded" in done.error
    time.sleep(0.2)
    assert not _pid_alive(int(pidfile.read_text()))
    w.stop()
