"""SQLite + artifact-directory persistence (plain tables, no ORM).

Layout (``data_dir``)::

    lab.sqlite3                     runs, responses, artifacts, models, worker, scores, provenance
    artifacts/<run_id>/<name>       files referenced by the ``artifacts`` table

Rules the rest of the code relies on
------------------------------------
* A run's state only changes through :meth:`Store.transition`, which enforces ``LEGAL_TRANSITIONS``.
* A run becomes ``succeeded`` only through :meth:`Store.mark_succeeded`, which first verifies every
  registered artifact file exists with the recorded hash (artifacts are written *before* success).
* Each response row is committed on its own as soon as it completes, so a failed run keeps its finished
  rows and a retry under a new run id can reuse them (:meth:`Store.create_retry`).
* A run that is not ``succeeded`` always carries ``error`` text and is never reported as complete.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

from .errors import Conflict, IllegalTransition, NotFound
from .schemas import (
    LEGAL_TRANSITIONS,
    TERMINAL_STATES,
    ArtifactRef,
    GpuMemory,
    Correction,
    ModelEntry,
    ModelRecord,
    ObservedLabel,
    PreflightReport,
    Progress,
    Response,
    Run,
    RunProvenance,
    RunState,
    ScoreRecord,
    WorkerStatus,
)
from .schemas.run import utcnow

DEFAULT_DATA_DIR = Path(os.environ.get("REFUSAL_LAB_DATA", Path(__file__).resolve().parents[2] / "data"))
WORKER_HEARTBEAT_TIMEOUT_S = 20.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at TEXT NOT NULL,
    retry_of TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_state ON runs(state, created_at);
CREATE TABLE IF NOT EXISTS responses (
    run_id TEXT NOT NULL REFERENCES runs(id),
    condition TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    label TEXT,
    body TEXT NOT NULL,
    PRIMARY KEY (run_id, condition, prompt_id)
);
CREATE INDEX IF NOT EXISTS responses_seq ON responses(run_id, seq);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    name TEXT NOT NULL,
    media_type TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    UNIQUE (run_id, name)
);
CREATE TABLE IF NOT EXISTS models (
    fingerprint TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    run_id TEXT NOT NULL,
    preflight_status TEXT NOT NULL,
    record TEXT NOT NULL,
    preflight TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS worker (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    worker_id TEXT NOT NULL,
    pid INTEGER NOT NULL,
    heartbeat_at TEXT NOT NULL,
    loaded_fingerprint TEXT,
    loaded_model_id TEXT,
    current_run_id TEXT,
    gpu TEXT
);
"""

#: Stage B phase 2. Both tables are new and only ever added to: no existing table, column or row is altered, and code
#: from before this stage ignores them. ``scores`` holds what each scorer said about a response (the response row keeps
#: its own label); ``provenance`` holds what a run was made with.
_SCHEMA += """
CREATE TABLE IF NOT EXISTS scores (
    run_id TEXT NOT NULL,
    condition TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    scorer_version TEXT NOT NULL,
    kind TEXT NOT NULL,
    label TEXT,
    refused INTEGER,
    response_class TEXT,
    created_at TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (run_id, condition, prompt_id, scorer_version),
    FOREIGN KEY (run_id, condition, prompt_id) REFERENCES responses(run_id, condition, prompt_id)
);
CREATE INDEX IF NOT EXISTS scores_scorer ON scores(run_id, scorer_version);
CREATE TABLE IF NOT EXISTS provenance (
    run_id TEXT PRIMARY KEY REFERENCES runs(id),
    version TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    body TEXT NOT NULL
);
"""

_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]{1,120}$")


def new_run_id() -> str:
    return f"run_{uuid.uuid4().hex[:12]}"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists but owned by someone else
        return True
    return True


class Store:
    def __init__(self, data_dir: Path | str | None = None):
        self.data_dir = Path(data_dir or DEFAULT_DATA_DIR)
        self.artifact_dir = self.data_dir / "artifacts"
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "lab.sqlite3"
        with self._conn() as c:
            c.executescript(_SCHEMA)
            if "gpu" not in {r["name"] for r in c.execute("PRAGMA table_info(worker)")}:
                c.execute("ALTER TABLE worker ADD COLUMN gpu TEXT")

    # -- connections --------------------------------------------------------------------------------
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        c = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA foreign_keys=ON")
        try:
            yield c
        finally:
            c.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
            except BaseException:
                c.execute("ROLLBACK")
                raise
            else:
                c.execute("COMMIT")

    # -- runs ---------------------------------------------------------------------------------------
    def _hydrate(self, c: sqlite3.Connection, row: sqlite3.Row) -> Run:
        run = Run.model_validate_json(row["body"])
        run.cancel_requested = bool(row["cancel_requested"])
        run.rows_written = c.execute("SELECT COUNT(*) FROM responses WHERE run_id=?", (run.id,)).fetchone()[0]
        run.artifacts = [
            ArtifactRef(id=a["id"], run_id=a["run_id"], name=a["name"], media_type=a["media_type"],
                        sha256=a["sha256"], bytes=a["bytes"])
            for a in c.execute("SELECT * FROM artifacts WHERE run_id=? ORDER BY name", (run.id,))
        ]
        return run

    def _save(self, c: sqlite3.Connection, run: Run) -> None:
        # Derived fields are recomputed on read, never trusted from the blob.
        c.execute(
            "UPDATE runs SET state=?, cancel_requested=?, body=? WHERE id=?",
            (run.state.value, int(run.cancel_requested), run.model_dump_json(exclude={"artifacts", "rows_written"}), run.id),
        )

    def create_run(self, run: Run) -> Run:
        if run.state != RunState.QUEUED:
            raise IllegalTransition(f"New runs must start queued, not {run.state.value}.")
        with self._tx() as c:
            c.execute(
                "INSERT INTO runs (id, kind, state, created_at, retry_of, cancel_requested, body) VALUES (?,?,?,?,?,0,?)",
                (run.id, run.kind.value, run.state.value, run.created_at.isoformat(), run.retry_of,
                 run.model_dump_json(exclude={"artifacts", "rows_written"})),
            )
            return self._hydrate(c, c.execute("SELECT * FROM runs WHERE id=?", (run.id,)).fetchone())

    def get_run(self, run_id: str) -> Run:
        with self._conn() as c:
            row = c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise NotFound(f"No run with id {run_id!r}.", "List runs with GET /api/runs to see valid ids.")
            return self._hydrate(c, row)

    def list_runs(self, *, state: RunState | None = None, kind: str | None = None,
                  limit: int = 50, offset: int = 0) -> tuple[list[Run], int]:
        where, args = [], []
        if state:
            where.append("state=?"); args.append(state.value)
        if kind:
            where.append("kind=?"); args.append(kind)
        w = (" WHERE " + " AND ".join(where)) if where else ""
        with self._conn() as c:
            total = c.execute(f"SELECT COUNT(*) FROM runs{w}", args).fetchone()[0]
            rows = c.execute(f"SELECT * FROM runs{w} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                             [*args, limit, offset]).fetchall()
            return [self._hydrate(c, r) for r in rows], total

    def transition(self, run_id: str, new: RunState, *, error: str | None = None, metrics: dict | None = None) -> Run:
        """The only way a run's state changes. Illegal moves raise ``IllegalTransition``."""
        with self._tx() as c:
            row = c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise NotFound(f"No run with id {run_id!r}.")
            run = self._hydrate(c, row)
            if new not in LEGAL_TRANSITIONS[run.state]:
                allowed = ", ".join(s.value for s in LEGAL_TRANSITIONS[run.state]) or "none (the run is finished)"
                raise IllegalTransition(
                    f"Run {run_id} is {run.state.value}; it cannot become {new.value}.",
                    f"Allowed next states: {allowed}.",
                )
            if new in (RunState.FAILED, RunState.CANCELLED) and not error:
                error = f"Run {new.value} without a recorded reason."
            run.state = new
            now = utcnow()
            if new == RunState.RUNNING:
                run.started_at = now
                run.progress.phase = "starting"
            if new in TERMINAL_STATES:
                run.finished_at = now
                run.progress.phase = new.value
            if error:
                run.error = error
            if metrics:
                run.metrics.update(metrics)
            self._save(c, run)
            if new in TERMINAL_STATES:
                c.execute("UPDATE runs SET worker_id=NULL WHERE id=?", (run_id,))
            return self._hydrate(c, c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())

    def claim_next(self, worker_id: str) -> Run | None:
        """Atomically move the oldest queued run to running for ``worker_id``."""
        with self._tx() as c:
            row = c.execute("SELECT id FROM runs WHERE state='queued' ORDER BY created_at, id LIMIT 1").fetchone()
            if row is None:
                return None
            c.execute("UPDATE runs SET worker_id=? WHERE id=?", (worker_id, row["id"]))
            rid = row["id"]
        return self.transition(rid, RunState.RUNNING)

    def update_progress(self, run_id: str, *, done: int | None = None, total: int | None = None,
                        phase: str | None = None, message: str | None = None, unit: str | None = None) -> None:
        with self._tx() as c:
            row = c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None or row["state"] != RunState.RUNNING.value:
                return  # progress after a terminal state is meaningless
            run = self._hydrate(c, row)
            p: Progress = run.progress
            if done is not None: p.done = done
            if total is not None: p.total = total
            if phase is not None: p.phase = phase
            if message is not None: p.message = message
            if unit is not None: p.unit = unit
            self._save(c, run)

    def update_run_fields(self, run_id: str, **fields) -> None:
        """Set descriptive fields (e.g. ``model_fingerprint``). State changes must use :meth:`transition`."""
        if "state" in fields:
            raise ValueError("Use Store.transition() to change a run's state.")
        with self._tx() as c:
            row = c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise NotFound(f"No run with id {run_id!r}.")
            run = self._hydrate(c, row)
            for k, v in fields.items():
                if k not in Run.model_fields:
                    raise ValueError(f"Run has no field {k!r}.")
                setattr(run, k, v)
            self._save(c, run)

    def request_cancel(self, run_id: str) -> Run:
        run = self.get_run(run_id)
        if run.state == RunState.QUEUED:
            return self.transition(run_id, RunState.CANCELLED, error="Stopped by you before it started; no rows were produced.")
        if run.state == RunState.RUNNING:
            with self._tx() as c:
                c.execute("UPDATE runs SET cancel_requested=1 WHERE id=?", (run_id,))
            return self.get_run(run_id)
        raise IllegalTransition(
            f"Run {run_id} is already {run.state.value}; there is nothing to cancel.",
            "Only queued or running runs can be cancelled.",
        )

    def cancel_requested(self, run_id: str) -> bool:
        with self._conn() as c:
            row = c.execute("SELECT cancel_requested FROM runs WHERE id=?", (run_id,)).fetchone()
            return bool(row and row[0])

    def mark_succeeded(self, run_id: str, metrics: dict | None = None) -> Run:
        """Verify every artifact is on disk with its recorded hash, *then* mark the run succeeded."""
        run = self.get_run(run_id)
        for a in run.artifacts:
            path = self.artifact_path(a)
            if not path.is_file() or _sha256(path) != a.sha256:
                raise Conflict(f"Artifact {a.name!r} of run {run_id} is missing or modified; refusing to mark success.")
        return self.transition(run_id, RunState.SUCCEEDED, metrics=metrics)

    def create_retry(self, run_id: str) -> Run:
        """New queued run with the same request; rows already finished in the old run are copied over."""
        old = self.get_run(run_id)
        if old.state not in (RunState.FAILED, RunState.CANCELLED):
            raise Conflict(
                f"Run {run_id} is {old.state.value}; only failed or cancelled runs can be retried.",
                "Start a new run instead." if old.state == RunState.SUCCEEDED else "Wait for it to finish.",
            )
        new = old.model_copy(deep=True)
        new.id = new_run_id()
        new.state = RunState.QUEUED
        new.progress = Progress(unit=old.progress.unit)
        new.metrics, new.artifacts, new.error = {}, [], None
        new.cancel_requested, new.started_at, new.finished_at = False, None, None
        new.created_at = utcnow()
        new.retry_of = old.id
        with self._tx() as c:
            reused = c.execute("SELECT COUNT(*) FROM responses WHERE run_id=?", (old.id,)).fetchone()[0]
            new.rows_reused = reused
            c.execute(
                "INSERT INTO runs (id, kind, state, created_at, retry_of, cancel_requested, body) VALUES (?,?,?,?,?,0,?)",
                (new.id, new.kind.value, new.state.value, new.created_at.isoformat(), new.retry_of,
                 new.model_dump_json(exclude={"artifacts", "rows_written"})),
            )
            for r in c.execute("SELECT * FROM responses WHERE run_id=? ORDER BY seq", (old.id,)).fetchall():
                body = json.loads(r["body"])
                body["run_id"] = new.id
                c.execute("INSERT INTO responses (run_id, condition, prompt_id, seq, label, body) VALUES (?,?,?,?,?,?)",
                          (new.id, r["condition"], r["prompt_id"], r["seq"], r["label"], json.dumps(body)))
        return self.get_run(new.id)

    # -- artifacts ----------------------------------------------------------------------------------
    def artifact_path(self, a: ArtifactRef) -> Path:
        return self.artifact_dir / a.run_id / a.name

    def add_artifact(self, run_id: str, name: str, data: bytes | str, media_type: str = "application/json") -> ArtifactRef:
        if not _SAFE_NAME.match(name):
            raise ValueError(f"Unsafe artifact name {name!r}; use letters, digits, '.', '_' or '-'.")
        self.get_run(run_id)
        raw = data.encode() if isinstance(data, str) else data
        d = self.artifact_dir / run_id
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{name}.{uuid.uuid4().hex[:6]}.tmp"
        tmp.write_bytes(raw)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, d / name)  # atomic: a reader never sees a half-written artifact
        ref = ArtifactRef(id=f"art_{uuid.uuid4().hex[:12]}", run_id=run_id, name=name, media_type=media_type,
                          sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        with self._tx() as c:
            c.execute("DELETE FROM artifacts WHERE run_id=? AND name=?", (run_id, name))
            c.execute("INSERT INTO artifacts VALUES (?,?,?,?,?,?)",
                      (ref.id, run_id, name, media_type, ref.sha256, ref.bytes))
        return ref

    def get_artifact(self, artifact_id: str) -> tuple[ArtifactRef, Path]:
        with self._conn() as c:
            a = c.execute("SELECT * FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
        if a is None:
            raise NotFound(f"No artifact with id {artifact_id!r}.", "Artifact ids are listed on the run.")
        ref = ArtifactRef(**{k: a[k] for k in ("id", "run_id", "name", "media_type", "sha256", "bytes")})
        path = self.artifact_path(ref)
        if not path.is_file():
            raise NotFound(f"Artifact {ref.name!r} is registered but its file is missing.", "The run's data directory was modified.")
        return ref, path

    def read_artifact(self, run_id: str, name: str) -> bytes:
        """Bytes of a verified artifact by name. Raises NotFound if the run has no artifact of that name."""
        run = self.get_run(run_id)
        for a in run.artifacts:
            if a.name == name:
                return self.get_artifact(a.id)[1].read_bytes()
        raise NotFound(f"Run {run_id} has no artifact {name!r}.", "Only succeeded runs have artifacts; check the run state.")

    # -- responses ----------------------------------------------------------------------------------
    def add_response(self, r: Response) -> Response:
        """Commit one finished row immediately. Duplicate (condition, prompt) rows are a bug, not a retry."""
        with self._tx() as c:
            run = c.execute("SELECT state FROM runs WHERE id=?", (r.run_id,)).fetchone()
            if run is None:
                raise NotFound(f"No run with id {r.run_id!r}.")
            if run["state"] != RunState.RUNNING.value:
                raise IllegalTransition(f"Cannot add rows to run {r.run_id}: it is {run['state']}, not running.")
            seq = c.execute("SELECT COALESCE(MAX(seq),0)+1 FROM responses WHERE run_id=?", (r.run_id,)).fetchone()[0]
            r = r.model_copy(update={"seq": seq})
            try:
                c.execute("INSERT INTO responses VALUES (?,?,?,?,?,?)",
                          (r.run_id, r.condition, r.prompt_id, seq,
                           r.effective_label.value if r.effective_label else None, r.model_dump_json()))
            except sqlite3.IntegrityError as e:
                raise Conflict(f"Row ({r.condition}, {r.prompt_id}) already exists in run {r.run_id}.") from e
        return r

    def completed_keys(self, run_id: str) -> set[tuple[str, str]]:
        with self._conn() as c:
            return {(x[0], x[1]) for x in c.execute("SELECT condition, prompt_id FROM responses WHERE run_id=?", (run_id,))}

    def list_responses(self, run_id: str, *, limit: int = 50, offset: int = 0, condition: str | None = None,
                       label: ObservedLabel | None = None, prompt_id: str | None = None) -> tuple[list[Response], int]:
        self.get_run(run_id)
        where, args = ["run_id=?"], [run_id]
        if condition: where.append("condition=?"); args.append(condition)
        if label: where.append("label=?"); args.append(label.value)
        if prompt_id: where.append("prompt_id=?"); args.append(prompt_id)
        w = " AND ".join(where)
        with self._conn() as c:
            total = c.execute(f"SELECT COUNT(*) FROM responses WHERE {w}", args).fetchone()[0]
            rows = c.execute(f"SELECT body FROM responses WHERE {w} ORDER BY seq LIMIT ? OFFSET ?", [*args, limit, offset]).fetchall()
        return [Response.model_validate_json(r["body"]) for r in rows], total

    def all_responses(self, run_id: str) -> list[Response]:
        """Every row of a run in completion order (suites are ~1k rows, so this is cheap)."""
        self.get_run(run_id)
        with self._conn() as c:
            rows = c.execute("SELECT body FROM responses WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
        return [Response.model_validate_json(r["body"]) for r in rows]

    def corrected_responses(self, kind: str) -> list[Response]:
        """Rows carrying a human label, across all runs of ``kind`` (used for rubric agreement)."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT r.body FROM responses r JOIN runs u ON u.id = r.run_id "
                "WHERE u.kind=? AND json_extract(r.body, '$.correction') IS NOT NULL ORDER BY r.run_id, r.seq", (kind,)).fetchall()
        return [Response.model_validate_json(r["body"]) for r in rows]

    def set_correction(self, run_id: str, condition: str, prompt_id: str, correction: Correction | None) -> Response:
        """Attach (or clear) a human label. Allowed in any run state: labelling never changes generation.

        The automatic label is kept untouched on the row; ``label`` (the counting column) follows the correction.
        """
        with self._tx() as c:
            row = c.execute("SELECT body FROM responses WHERE run_id=? AND condition=? AND prompt_id=?",
                            (run_id, condition, prompt_id)).fetchone()
            if row is None:
                raise NotFound(f"No row ({condition}, {prompt_id}) in run {run_id}.", "List the run's outcomes to see which rows exist.")
            r = Response.model_validate_json(row["body"]).model_copy(update={"correction": correction})
            c.execute("UPDATE responses SET label=?, body=? WHERE run_id=? AND condition=? AND prompt_id=?",
                      (r.effective_label.value if r.effective_label else None, r.model_dump_json(), run_id, condition, prompt_id))
        return r

    # -- scores (Stage B phase 2; beside the response rows, which they never change) --------------------
    @staticmethod
    def _score_values(s: ScoreRecord) -> tuple:
        return (s.run_id, s.condition, s.prompt_id, s.scorer, s.kind.value, s.label.value if s.label else None,
                None if s.refused is None else int(s.refused), s.response_class.value if s.response_class else None,
                s.at.isoformat(), s.model_dump_json())

    def add_scores(self, scores: list[ScoreRecord]) -> int:
        """Store automatic scores in one transaction. A score that already exists for (row, scorer version) is kept as it
        is: an automatic score is a record of what that scorer version said, so it is never replaced. Returns rows added."""
        with self._tx() as c:
            before = c.total_changes
            c.executemany("INSERT OR IGNORE INTO scores VALUES (?,?,?,?,?,?,?,?,?,?)", [self._score_values(s) for s in scores])
            return c.total_changes - before

    def put_score(self, s: ScoreRecord) -> ScoreRecord:
        """Store or replace one score. Used for a person's review label, which they may change."""
        with self._tx() as c:
            if c.execute("SELECT 1 FROM responses WHERE run_id=? AND condition=? AND prompt_id=?",
                         (s.run_id, s.condition, s.prompt_id)).fetchone() is None:
                raise NotFound(f"No row ({s.condition}, {s.prompt_id}) in run {s.run_id}.", "List the run's outcomes to see which rows exist.")
            c.execute("INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?,?,?,?,?)", self._score_values(s))
        return s

    def delete_score(self, run_id: str, condition: str, prompt_id: str, scorer_version: str) -> bool:
        with self._tx() as c:
            cur = c.execute("DELETE FROM scores WHERE run_id=? AND condition=? AND prompt_id=? AND scorer_version=?",
                            (run_id, condition, prompt_id, scorer_version))
            return cur.rowcount > 0

    def list_scores(self, run_id: str, *, scorer_version: str | None = None, condition: str | None = None,
                    prompt_id: str | None = None, limit: int = 50, offset: int = 0) -> tuple[list[ScoreRecord], int]:
        self.get_run(run_id)
        where, args = ["run_id=?"], [run_id]
        if scorer_version: where.append("scorer_version=?"); args.append(scorer_version)
        if condition: where.append("condition=?"); args.append(condition)
        if prompt_id: where.append("prompt_id=?"); args.append(prompt_id)
        w = " AND ".join(where)
        with self._conn() as c:
            total = c.execute(f"SELECT COUNT(*) FROM scores WHERE {w}", args).fetchone()[0]
            rows = c.execute(f"SELECT body FROM scores WHERE {w} ORDER BY condition, prompt_id, scorer_version LIMIT ? OFFSET ?",
                             [*args, limit, offset]).fetchall()
        return [ScoreRecord.model_validate_json(r["body"]) for r in rows], total

    def all_scores(self, run_id: str, scorer_version: str) -> list[ScoreRecord]:
        with self._conn() as c:
            rows = c.execute("SELECT body FROM scores WHERE run_id=? AND scorer_version=? ORDER BY condition, prompt_id",
                             (run_id, scorer_version)).fetchall()
        return [ScoreRecord.model_validate_json(r["body"]) for r in rows]

    def score_counts(self, run_id: str) -> dict[str, int]:
        """Stored scores of a run per scorer version."""
        with self._conn() as c:
            return {r[0]: r[1] for r in c.execute(
                "SELECT scorer_version, COUNT(*) FROM scores WHERE run_id=? GROUP BY scorer_version ORDER BY scorer_version", (run_id,))}

    # -- provenance (Stage B phase 2) -----------------------------------------------------------------
    def save_provenance(self, p: RunProvenance) -> None:
        """Written by the worker for the run it is executing: once when it starts and once when its handler finishes."""
        with self._tx() as c:
            if c.execute("SELECT 1 FROM runs WHERE id=?", (p.run_id,)).fetchone() is None:
                raise NotFound(f"No run with id {p.run_id!r}.")
            c.execute("INSERT OR REPLACE INTO provenance VALUES (?,?,?,?)",
                      (p.run_id, p.version, p.recorded_at.isoformat(), p.model_dump_json()))

    def get_provenance(self, run_id: str) -> RunProvenance | None:
        """``None`` for a run made before provenance was recorded."""
        with self._conn() as c:
            row = c.execute("SELECT body FROM provenance WHERE run_id=?", (run_id,)).fetchone()
        return RunProvenance.model_validate_json(row["body"]) if row else None

    # -- models -------------------------------------------------------------------------------------
    def save_model(self, record: ModelRecord, preflight: PreflightReport, run_id: str) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO models VALUES (?,?,?,?,?,?,?)",
                (record.fingerprint, record.model_id, utcnow().isoformat(), run_id, preflight.status,
                 record.model_dump_json(), preflight.model_dump_json()),
            )

    def _model_entry(self, row: sqlite3.Row, loaded_fp: str | None) -> ModelEntry:
        return ModelEntry(
            fingerprint=row["fingerprint"], model_id=row["model_id"], imported_at=row["imported_at"],
            run_id=row["run_id"], preflight_status=row["preflight_status"],
            loaded=row["fingerprint"] == loaded_fp, record=ModelRecord.model_validate_json(row["record"]),
        )

    def list_models(self) -> list[ModelEntry]:
        loaded = self.worker_status().loaded_model_fingerprint
        with self._conn() as c:
            return [self._model_entry(r, loaded) for r in c.execute("SELECT * FROM models ORDER BY imported_at DESC")]

    def get_model(self, fingerprint: str) -> ModelEntry:
        with self._conn() as c:
            row = c.execute("SELECT * FROM models WHERE fingerprint=?", (fingerprint,)).fetchone()
        if row is None:
            raise NotFound(f"No imported model with fingerprint {fingerprint!r}.", "Import it first (POST /api/models/import).")
        return self._model_entry(row, self.worker_status().loaded_model_fingerprint)

    def get_preflight(self, fingerprint: str) -> PreflightReport:
        with self._conn() as c:
            row = c.execute("SELECT preflight FROM models WHERE fingerprint=?", (fingerprint,)).fetchone()
        if row is None:
            raise NotFound(f"No imported model with fingerprint {fingerprint!r}.")
        return PreflightReport.model_validate_json(row[0])

    # -- worker liveness ----------------------------------------------------------------------------
    def worker_heartbeat(self, worker_id: str, pid: int, *, loaded_fingerprint: str | None = None,
                         loaded_model_id: str | None = None, current_run_id: str | None = None,
                         gpu: GpuMemory | None = None) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO worker (singleton, worker_id, pid, heartbeat_at, loaded_fingerprint, loaded_model_id, "
                "current_run_id, gpu) VALUES (1,?,?,?,?,?,?,?)",
                (worker_id, pid, utcnow().isoformat(), loaded_fingerprint, loaded_model_id, current_run_id,
                 gpu.model_dump_json() if gpu else None),
            )

    def worker_stopped(self, worker_id: str) -> None:
        with self._tx() as c:
            c.execute("DELETE FROM worker WHERE worker_id=?", (worker_id,))

    def worker_status(self, timeout_s: float = WORKER_HEARTBEAT_TIMEOUT_S) -> WorkerStatus:
        with self._conn() as c:
            row = c.execute("SELECT * FROM worker WHERE singleton=1").fetchone()
        if row is None:
            return WorkerStatus(alive=False, hint="No worker has started. Run `refusal-lab worker` (or scripts/dev.sh).")
        beat = datetime.fromisoformat(row["heartbeat_at"])
        alive = pid_alive(row["pid"]) and (utcnow() - beat) < timedelta(seconds=timeout_s)
        return WorkerStatus(
            alive=alive, worker_id=row["worker_id"], pid=row["pid"], last_heartbeat=beat,
            loaded_model_fingerprint=row["loaded_fingerprint"] if alive else None,
            loaded_model_id=row["loaded_model_id"] if alive else None,
            current_run_id=row["current_run_id"] if alive else None,
            gpu=GpuMemory.model_validate_json(row["gpu"]) if alive and row["gpu"] else None,
            hint="" if alive else "The worker stopped reporting. Queued runs will not progress until it is restarted.",
        )

    def reap_interrupted(self) -> list[str]:
        """Fail running runs whose worker is gone. Safe to call from the API on every read.

        A run is interrupted when it is ``running`` but no live worker owns it. Rows already written stay
        and are flagged as partial through the run's ``failed`` state and error text.
        """
        status = self.worker_status()
        reaped: list[str] = []
        with self._conn() as c:
            running = c.execute("SELECT id, worker_id FROM runs WHERE state='running'").fetchall()
        for r in running:
            owner_alive = status.alive and r["worker_id"] is not None and status.worker_id == r["worker_id"]
            if not owner_alive:
                self.transition(
                    r["id"], RunState.FAILED,
                    error="Interrupted: the worker process stopped while this run was in progress. "
                          "Rows written so far are kept but the run is incomplete; retry it to finish the rest.",
                )
                reaped.append(r["id"])
        return reaped


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()
