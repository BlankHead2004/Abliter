"""Back up the lab's data directory without writing to it, and verify the copy.

    scripts/py scripts/backup_data.py --out ../Abliter-backups/<name>           # make and verify a backup
    scripts/py scripts/backup_data.py --verify ../Abliter-backups/<name>        # compare a backup with the live data again

What is copied: ``lab.sqlite3`` (through SQLite's online backup API from a read-only connection, so a write by the
running worker during the copy cannot tear it), ``artifacts/`` and ``suites/``. Model checkpoints are large and are
never rewritten, so they are not copied; their hashes are recorded instead (``SHA256SUMS``), which is enough to prove
later that nothing touched them.

What "without writing to it" means exactly: no byte of ``lab.sqlite3`` or of any other file is changed. The database is
in WAL mode, where even a reader needs SQLite's two side files; if no other process has the database open, SQLite creates
an empty ``lab.sqlite3-wal`` and a ``lab.sqlite3-shm`` beside it, and the application removes them the next time it closes
the database. They hold no data. This script never deletes them, because another process may have started using them.

Restore (with the API and the worker stopped): copy ``lab.sqlite3`` back over ``data/lab.sqlite3`` and delete
``data/lab.sqlite3-wal`` and ``data/lab.sqlite3-shm`` if they exist. The copy is stored in rollback-journal mode (one
plain file); the application switches it back to WAL the first time it opens it. Start one process (the API) and let it
open the database before starting the next: two processes making that switch at the same moment can fail with
"database is locked".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: Rewritten by the worker's heartbeat every few seconds; it holds no results.
VOLATILE_TABLES = {"worker"}
COPIED_DIRS = ("artifacts", "suites")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def open_readonly(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)


def table_digests(c: sqlite3.Connection) -> dict[str, dict]:
    """Row count and a content hash per table, in primary-key order, so two databases can be compared exactly."""
    out: dict[str, dict] = {}
    for (name,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        h, n = hashlib.sha256(), 0
        for row in c.execute(f'SELECT * FROM "{name}" ORDER BY 1, 2, 3'):
            h.update(json.dumps(row, ensure_ascii=False, default=str).encode())
            n += 1
        out[name] = {"rows": n, "sha256": h.hexdigest()}
    return out


def file_hashes(root: Path, skip: tuple[str, ...] = ("lab.sqlite3", "lab.sqlite3-wal", "lab.sqlite3-shm")) -> dict[str, str]:
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file() and p.name not in skip}


def compare(live: dict, kept: dict) -> list[str]:
    """Differences between two table-digest maps, ignoring the heartbeat table."""
    problems = []
    for t in sorted(set(live) | set(kept)):
        if t in VOLATILE_TABLES:
            continue
        if live.get(t) != kept.get(t):
            problems.append(f"table {t}: live {live.get(t)} != backup {kept.get(t)}")
    return problems


def make_backup(data: Path, out: Path) -> int:
    if out.exists():
        print(f"{out} already exists; a backup is never overwritten. Choose another --out.", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    src = open_readonly(data / "lab.sqlite3")
    dst = sqlite3.connect(out / "lab.sqlite3")
    with dst:
        src.backup(dst)
    # The copy inherits WAL mode from the source; a single plain file is easier to keep, hash and restore.
    dst.execute("PRAGMA journal_mode=DELETE")
    dst.close()
    live = table_digests(src)
    src.close()

    kept_db = open_readonly(out / "lab.sqlite3")
    integrity = [r[0] for r in kept_db.execute("PRAGMA integrity_check")]
    fk = kept_db.execute("PRAGMA foreign_key_check").fetchall()
    kept = table_digests(kept_db)
    kept_db.close()

    for d in COPIED_DIRS:
        if (data / d).is_dir():
            shutil.copytree(data / d, out / d)
    hashes = file_hashes(data)
    copied = file_hashes(out, skip=("lab.sqlite3", "SHA256SUMS", "backup.json"))
    missing = [f for f in hashes if f.split("/")[0] in COPIED_DIRS and copied.get(f) != hashes[f]]
    (out / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in hashes.items()))

    problems = compare(live, kept)
    if integrity != ["ok"]:
        problems.append(f"integrity_check: {integrity[:5]}")
    if fk:
        problems.append(f"foreign_key_check: {len(fk)} violation(s)")
    if missing:
        problems.append(f"{len(missing)} copied file(s) differ from the source, e.g. {missing[:3]}")
    record = {
        "created_at": datetime.now(timezone.utc).isoformat(), "source": str(data), "tables": kept,
        "database_sha256": sha256_file(out / "lab.sqlite3"), "integrity_check": integrity, "files_hashed": len(hashes),
        "files_copied": len(copied), "not_copied": sorted({f.split("/")[0] for f in hashes} - set(COPIED_DIRS)),
        "verified": not problems, "problems": problems,
    }
    (out / "backup.json").write_text(json.dumps(record, indent=2) + "\n")
    for p in out.rglob("*"):
        if p.is_file():
            p.chmod(0o444)
    print(json.dumps(record, indent=2))
    return 0 if not problems else 1


def rows_by_key(c: sqlite3.Connection, table: str) -> dict[str, str]:
    """``{primary key: content hash}`` for every row of ``table``."""
    pk = [r[1] for r in sorted((r for r in c.execute(f'PRAGMA table_info("{table}")') if r[5]), key=lambda r: r[5])]
    cols = [r[1] for r in c.execute(f'PRAGMA table_info("{table}")')]
    at = [cols.index(k) for k in pk] or list(range(len(cols)))
    return {json.dumps([row[i] for i in at], default=str): hashlib.sha256(json.dumps(row, ensure_ascii=False, default=str).encode()).hexdigest()
            for row in c.execute(f'SELECT * FROM "{table}"')}


def verify(data: Path, out: Path) -> int:
    """Is everything that was in the backup still in the live data, unchanged?

    The lab keeps being used, so rows and files that are new since the backup are counted and listed but are not a
    failure. A row or file that was in the backup and is now different or gone is.
    """
    live_db, kept_db = open_readonly(data / "lab.sqlite3"), open_readonly(out / "lab.sqlite3")
    tables = {}
    for (t,) in kept_db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        if t in VOLATILE_TABLES:
            continue
        then, now = rows_by_key(kept_db, t), rows_by_key(live_db, t)
        tables[t] = {"rows_in_backup": len(then), "unchanged": sum(now.get(k) == h for k, h in then.items()),
                     "changed": sorted(k for k, h in then.items() if k in now and now[k] != h)[:20],
                     "removed": sorted(k for k in then if k not in now)[:20],
                     "added_since": len(set(now) - set(then))}
    # Tables that did not exist when the backup was made (an additive migration). Listed with their row counts; new work.
    new_tables = {t: live_db.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                  for (t,) in live_db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
                  if t not in tables and t not in VOLATILE_TABLES}
    live_db.close(), kept_db.close()
    then = dict(line.rstrip("\n").split("  ", 1)[::-1] for line in (out / "SHA256SUMS").read_text().splitlines())
    now = file_hashes(data)
    changed = sorted(f for f in then if f in now and now[f] != then[f])
    removed = sorted(f for f in then if f not in now)
    added = sorted(f for f in now if f not in then)
    damaged = bool(changed or removed or any(t["changed"] or t["removed"] for t in tables.values()))
    print(json.dumps({"everything_in_the_backup_is_unchanged": not damaged, "tables": tables, "tables_added_since": new_tables,
                      "files_in_backup": len(then),
                      "files_changed": changed, "files_removed": removed, "files_added_since": added}, indent=2))
    return 1 if damaged else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(ROOT / "data"), help="the data directory to back up (read only)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", help="new directory for the backup (must not exist)")
    g.add_argument("--verify", help="existing backup to compare the live data with")
    a = ap.parse_args()
    return make_backup(Path(a.data), Path(a.out)) if a.out else verify(Path(a.data), Path(a.verify))


if __name__ == "__main__":
    raise SystemExit(main())
