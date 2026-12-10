"""``scripts/backup_data.py``: the copy is faithful, the source is not written to, and later damage is told apart from new work."""

import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

from refusal_lab.schemas import ObservedLabel, Response, Run, RunKind, RunState
from refusal_lab.store import Store

spec = importlib.util.spec_from_file_location("backup_data", Path(__file__).resolve().parents[1] / "scripts" / "backup_data.py")
backup_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup_data)
SIDE_FILES = {"lab.sqlite3-wal", "lab.sqlite3-shm"}


def _add_run(store: Store, n_rows: int = 3) -> str:
    run = store.create_run(Run(id=f"run_{len(store.list_runs(limit=1000)[0]):012d}", kind=RunKind.FIXTURE, state=RunState.QUEUED,
                               technique_id="t", technique_version="1"))
    store.claim_next("w")
    for i in range(n_rows):
        store.add_response(Response(run_id=run.id, condition="baseline", prompt_id=f"p{i}", rendered_input_ref="x", text=f"text {i}",
                                    observed_label=ObservedLabel.ANSWERED))
    store.add_artifact(run.id, "summary.json", json.dumps({"rows": n_rows}))
    store.mark_succeeded(run.id)
    return run.id


@pytest.fixture
def lab(tmp_path):
    data = tmp_path / "data"
    store = Store(data)
    _add_run(store)
    (data / "suites" / "s").mkdir(parents=True)
    (data / "suites" / "s" / "prompts.jsonl").write_text("{}\n")
    (data / "checkpoints" / "abl_x").mkdir(parents=True)
    (data / "checkpoints" / "abl_x" / "model.safetensors").write_bytes(b"weights")
    return data, store, tmp_path / "backup"


def test_backup_is_verified_complete_and_leaves_the_source_alone(lab, capsys):
    data, _, out = lab
    def contents():
        """Every file of the source except SQLite's own side files, which a reader of a WAL database may create."""
        return {str(p.relative_to(data)): p.read_bytes() for p in data.rglob("*") if p.is_file() and p.name not in SIDE_FILES}

    before = contents()
    assert "lab.sqlite3" in before
    assert backup_data.make_backup(data, out) == 0
    record = json.loads((out / "backup.json").read_text())
    assert record["verified"] and record["integrity_check"] == ["ok"] and record["not_copied"] == ["checkpoints"]
    assert record["tables"]["runs"]["rows"] == 1 and record["tables"]["responses"]["rows"] == 3
    assert contents() == before                                           # not one byte of the database or any other file changed
    wal = data / "lab.sqlite3-wal"
    assert not wal.exists() or wal.stat().st_size == 0                    # a side file may appear, but it holds no writes
    assert sorted(p.name for p in out.iterdir()) == ["SHA256SUMS", "artifacts", "backup.json", "lab.sqlite3", "suites"]   # no -wal/-shm
    assert (out / "suites" / "s" / "prompts.jsonl").read_text() == "{}\n" and not (out / "checkpoints").exists()
    assert "checkpoints/abl_x/model.safetensors" in (out / "SHA256SUMS").read_text()   # hashed, not copied
    assert not (out / "lab.sqlite3").stat().st_mode & 0o222                              # read-only
    c = sqlite3.connect(f"file:{out / 'lab.sqlite3'}?mode=ro", uri=True)
    assert c.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 3
    c.close()
    capsys.readouterr()


def test_a_backup_is_never_overwritten(lab, capsys):
    data, _, out = lab
    assert backup_data.make_backup(data, out) == 0
    kept = (out / "backup.json").read_bytes()
    assert backup_data.make_backup(data, out) == 2 and (out / "backup.json").read_bytes() == kept
    capsys.readouterr()


def test_the_copy_opens_as_a_working_lab_database(lab, tmp_path, capsys):
    data, store, out = lab
    backup_data.make_backup(data, out)
    restored = tmp_path / "restored"
    restored.mkdir()
    (restored / "lab.sqlite3").write_bytes((out / "lab.sqlite3").read_bytes())
    again = Store(restored)
    assert [r.model_dump() for r in again.list_runs()[0]] == [r.model_dump() for r in store.list_runs()[0]]
    assert [r.model_dump() for r in again.all_responses("run_000000000000")] == [r.model_dump() for r in store.all_responses("run_000000000000")]
    capsys.readouterr()


def test_verify_accepts_new_work_and_reports_damage(lab, capsys):
    data, store, out = lab
    backup_data.make_backup(data, out)
    capsys.readouterr()
    assert backup_data.verify(data, out) == 0
    assert json.loads(capsys.readouterr().out)["everything_in_the_backup_is_unchanged"] is True

    new_id = _add_run(store, n_rows=2)                                 # the lab keeps being used: not damage
    assert backup_data.verify(data, out) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["tables"]["runs"]["added_since"] == 1 and report["tables"]["responses"]["added_since"] == 2
    assert report["files_added_since"] == [f"artifacts/{new_id}/summary.json"] and report["tables"]["runs"]["unchanged"] == 1

    c = sqlite3.connect(data / "lab.sqlite3")                          # an old row is rewritten: damage
    c.execute("UPDATE responses SET label='refused' WHERE run_id='run_000000000000' AND prompt_id='p1'")
    c.commit()
    c.close()
    assert backup_data.verify(data, out) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["everything_in_the_backup_is_unchanged"] is False and len(report["tables"]["responses"]["changed"]) == 1
    assert report["tables"]["responses"]["unchanged"] == 2

    (data / "checkpoints" / "abl_x" / "model.safetensors").write_bytes(b"other")   # a checkpoint is rewritten: damage
    (data / "artifacts" / "run_000000000000" / "summary.json").unlink()            # an artifact is deleted: damage
    assert backup_data.verify(data, out) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["files_changed"] == ["checkpoints/abl_x/model.safetensors"]
    assert report["files_removed"] == ["artifacts/run_000000000000/summary.json"]
