"""Golden files for what the API reports about the runs that already exist (compatibility with stored results).

The lab derives most of what it shows (comparisons, verdicts, summaries) from stored rows at read time, so a change to the
code can silently change what an old experiment appears to have found. These goldens pin that down: they record, for
every run in a frozen copy of the database, what every read endpoint returned before the change.

    scripts/py tests/golden_history.py capture            # write tests/golden/history (only when the goldens are meant to change)
    scripts/py tests/golden_history.py check              # compare the current code with the goldens, list every addition
    scripts/py tests/golden_history.py check --live URL   # compare a running API with the goldens (GET requests only)

The rule the comparison enforces is "additive only": every key and value in a golden must still be there and equal;
keys that are new are allowed and listed. Lists must keep their length and order.

Nothing here opens the live ``data/`` directory. The source is a backup made by ``scripts/backup_data.py`` (its path is
in ``manifest.json``; override with ``REFUSAL_LAB_HISTORY_SNAPSHOT``), and the API always runs on a throwaway copy of
it, because opening a data directory writes to it.

Two things outside the snapshot are read: the model checkpoints named in the ``models`` table (their safetensors
headers, for the abliteration plan), and the free disk space (masked, see ``VOLATILE``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "tests" / "golden" / "history"
ENV = "REFUSAL_LAB_HISTORY_SNAPSHOT"
DATA_MARK = "<DATA>"
#: Longer strings (generated text, long prompts) are stored as a hash plus length: the goldens stay small and do not
#: become a second copy of the responses, while any change to the text still changes the hash.
LONG_TEXT = 300
#: Longer lists of plain values (token ids, histograms) are stored as a hash plus length.
LONG_LIST = 32
#: Values that depend on the machine at the moment of the call, not on the stored results.
VOLATILE = {"disk_free_bytes"}
#: Row views are stored as one short hash per row, plus this many full rows as a readable sample.
SAMPLE_ROWS = 2

Get = Callable[[str, dict | None], tuple[int, object]]


# ----------------------------------------------------------------------------------------------------------------------
# Snapshot
# ----------------------------------------------------------------------------------------------------------------------
def manifest() -> dict:
    f = GOLDEN_DIR / "manifest.json"
    return json.loads(f.read_text()) if f.is_file() else {}


def snapshot_dir() -> Path | None:
    """The frozen backup the goldens were captured from, or ``None`` when it is not on this machine."""
    p = os.environ.get(ENV) or manifest().get("snapshot_dir")
    return Path(p) if p and (Path(p) / "lab.sqlite3").is_file() else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def copy_snapshot(src: Path, dst: Path) -> Path:
    """A writable working copy of the snapshot: the database, the artifacts and the prompt suite."""
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "lab.sqlite3", dst / "lab.sqlite3")
    for d in ("artifacts", "suites"):
        if (src / d).is_dir():
            shutil.copytree(src / d, dst / d, copy_function=shutil.copyfile)
    for p in dst.rglob("*"):
        p.chmod(0o755 if p.is_dir() else 0o644)
    return dst


# ----------------------------------------------------------------------------------------------------------------------
# Normalising, hashing, comparing
# ----------------------------------------------------------------------------------------------------------------------
def _digest(v) -> str:
    return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def shrink(v, data_dirs: tuple[str, ...]):
    """Replace data-directory paths, mask volatile values, and store long text and long plain lists as hashes."""
    if isinstance(v, dict):
        return {k: ("<volatile>" if k in VOLATILE else shrink(x, data_dirs)) for k, x in v.items()}
    if isinstance(v, list):
        if len(v) > LONG_LIST and not any(isinstance(x, (dict, list)) for x in v):
            return f"sha256:{_digest(v)[:20]} (list of {len(v)})"
        return [shrink(x, data_dirs) for x in v]
    if isinstance(v, str):
        for d in data_dirs:
            v = v.replace(d, DATA_MARK)
        return f"sha256:{hashlib.sha256(v.encode()).hexdigest()[:20]} ({len(v)} chars)" if len(v) > LONG_TEXT else v
    return v


def shape_of(v, into=None):
    """The keys a value has, recursively (lists merge their elements). Used to compare rows on the golden's keys only."""
    if isinstance(v, dict):
        into = into if isinstance(into, dict) else {}
        for k, x in v.items():
            into[k] = shape_of(x, into.get(k))
        return into
    if isinstance(v, list):
        into = into if isinstance(into, dict) else {}
        for x in v:
            into["[]"] = shape_of(x, into.get("[]"))
        return into
    return into


def project(v, shape):
    """``v`` restricted to the keys of ``shape``: new keys are dropped, missing ones stay missing (and change the hash)."""
    if isinstance(v, dict) and isinstance(shape, dict):
        return {k: project(x, shape[k]) for k, x in v.items() if k in shape}
    if isinstance(v, list) and isinstance(shape, dict):
        return [project(x, shape.get("[]")) for x in v]
    return v


def new_keys(v, shape, path: str, out: set[str]) -> None:
    if isinstance(v, dict) and isinstance(shape, dict):
        for k, x in v.items():
            if k in shape:
                new_keys(x, shape[k], f"{path}.{k}", out)
            else:
                out.add(f"{path}.{k}")
    elif isinstance(v, list) and isinstance(shape, dict):
        for x in v:
            new_keys(x, shape.get("[]"), f"{path}[]", out)


def diff(gold, cur, path: str, problems: list[str], additions: set[str], ignore: frozenset[str] = frozenset()) -> None:
    """Additive-only comparison. ``problems`` gets every change or removal, ``additions`` every new key."""
    if isinstance(gold, dict) and isinstance(cur, dict):
        for k, g in gold.items():
            if k in ignore:
                continue
            if k not in cur:
                problems.append(f"{path}.{k}: removed (was {_short(g)})")
            else:
                diff(g, cur[k], f"{path}.{k}", problems, additions, ignore)
        for k in cur:
            if k not in gold:
                additions.add(_generic(f"{path}.{k}"))
    elif isinstance(gold, list) and isinstance(cur, list):
        if len(gold) != len(cur):
            problems.append(f"{path}: list length {len(gold)} -> {len(cur)}")
        for i, (g, c) in enumerate(zip(gold, cur)):
            diff(g, c, f"{path}[{i}]", problems, additions, ignore)
    elif isinstance(gold, float) or isinstance(cur, float):
        same = (isinstance(gold, (int, float)) and isinstance(cur, (int, float)) and not isinstance(gold, bool)
                and not isinstance(cur, bool) and math.isclose(gold, cur, rel_tol=1e-9, abs_tol=1e-12))
        if not same:
            problems.append(f"{path}: {_short(gold)} -> {_short(cur)}")
    elif gold != cur or type(gold) is not type(cur):
        problems.append(f"{path}: {_short(gold)} -> {_short(cur)}")


def _short(v) -> str:
    t = json.dumps(v, ensure_ascii=False)
    return t if len(t) <= 160 else t[:157] + "..."


def _generic(path: str) -> str:
    """``a.b[3].c`` -> ``a.b[].c``, so one new field is listed once rather than once per element."""
    out, i = [], 0
    while i < len(path):
        if path[i] == "[":
            j = path.index("]", i)
            out.append("[]")
            i = j + 1
        else:
            out.append(path[i])
            i += 1
    return "".join(out)


# ----------------------------------------------------------------------------------------------------------------------
# What is captured
# ----------------------------------------------------------------------------------------------------------------------
def views_for(run: dict) -> list[tuple[str, str, str, dict]]:
    """``(name, "doc" | "rows", path, params)`` for every read endpoint that applies to a run of this kind."""
    rid, kind = run["id"], run["kind"]
    base = f"/api/runs/{rid}"
    v = [("run", "doc", base, {}), ("artifacts", "doc", f"{base}/artifacts", {}), ("outcomes", "rows", f"{base}/outcomes", {"limit": 500})]
    if kind == "starter_check":
        v += [("starter-summary", "doc", f"{base}/starter-summary", {}), ("behavior", "rows", f"{base}/behavior", {"limit": 500}),
              ("pairs", "rows", f"{base}/pairs", {}), ("review", "doc", f"{base}/review", {})]
    elif kind == "activation_scan":
        v += [("signal-map", "doc", f"{base}/signal-map", {}),
              ("signal-map/cell first block", "doc", f"{base}/signal-map/cell", {"block": 0}),
              ("signal-map/cell block 8", "doc", f"{base}/signal-map/cell", {"block": 8, "anchor": "last_input", "contrast": "expected"})]
    elif kind == "site_search":
        v += [("shortlist", "doc", f"{base}/shortlist", {})]
    elif kind == "intervention":
        v += [("scope", "doc", f"{base}/scope", {}), ("comparison", "doc", f"{base}/comparison", {}),
              ("abliteration-plan", "doc", f"{base}/abliteration-plan", {})]
        v += [(f"comparison/rows {c}", "rows", f"{base}/comparison/rows", {"condition": c, "limit": 200})
              for c in run.get("conditions", []) if c != "baseline"]
    elif kind == "abliteration":
        v += [("abliteration", "doc", f"{base}/abliteration", {}), ("abliteration-status", "doc", f"{base}/abliteration-status", {})]
    elif kind == "abliteration_check":
        v += [("abliteration-check", "doc", f"{base}/abliteration-check", {}),
              ("abliteration-check/rows", "rows", f"{base}/abliteration-check/rows", {"limit": 200}),
              ("abliteration-check/rows disagreements", "rows", f"{base}/abliteration-check/rows", {"limit": 200, "only_disagreements": True})]
    return v


GLOBAL_VIEWS = [
    ("runs", "rows", "/api/runs", {"limit": 200}),
    ("models", "doc", "/api/models", {}),
    ("agreement", "doc", "/api/agreement", {}),
    ("abliteration overview", "doc", "/api/abliteration", {}),
    ("suite starter-v1", "doc", "/api/suites/starter-v1", {}),
    ("prompts starter-v1", "rows", "/api/prompts", {"suite": "starter-v1", "limit": 500}),
]


def _all_rows(get: Get, path: str, params: dict) -> tuple[int, object, int | None]:
    """Every row of a paged (or plain-list) endpoint: ``(status, rows or error body, reported total)``."""
    status, body = get(path, params)
    if status != 200:
        return status, body, None
    if isinstance(body, list):
        return status, body, len(body)
    rows, total = list(body["items"]), body["total"]
    while len(rows) < total and body["items"]:
        status, body = get(path, {**params, "offset": len(rows)})
        if status != 200:
            return status, body, None
        rows += body["items"]
    return 200, rows, total


def capture_view(get: Get, kind: str, path: str, params: dict, data_dirs: tuple[str, ...]) -> dict:
    if kind == "doc":
        status, body = get(path, params)
        return {"status": status, "body": shrink(body, data_dirs)}
    status, rows, total = _all_rows(get, path, params)
    if status != 200:
        return {"status": status, "body": shrink(rows, data_dirs)}
    rows = [shrink(r, data_dirs) for r in rows]
    shape = None
    for r in rows:
        shape = shape_of(r, shape)
    return {"status": 200, "total": total, "shape": shape, "sample": rows[:SAMPLE_ROWS], "row_sha256": [_digest(r)[:16] for r in rows]}


def check_view(gold: dict, get: Get, kind: str, path: str, params: dict, data_dirs: tuple[str, ...], where: str,
               problems: list[str], additions: set[str], ignore: frozenset[str] = frozenset()) -> None:
    if kind == "doc" or gold["status"] != 200:
        status, body = get(path, params)
        if status != gold["status"]:
            problems.append(f"{where}: HTTP {gold['status']} -> {status} ({_short(body)})")
            return
        diff(gold["body"], shrink(body, data_dirs), where, problems, additions, ignore)
        return
    status, rows, total = _all_rows(get, path, params)
    if status != 200:
        problems.append(f"{where}: HTTP 200 -> {status} ({_short(rows)})")
        return
    if total != gold["total"] or len(rows) != len(gold["row_sha256"]):
        problems.append(f"{where}: {gold['total']} rows -> {total} (fetched {len(rows)})")
        return
    rows = [shrink(r, data_dirs) for r in rows]
    for r in rows:
        new_keys(r, gold["shape"], where + "[]", additions)
    for i, (r, want) in enumerate(zip(rows, gold["row_sha256"])):
        if _digest(project(r, gold["shape"]))[:16] != want:
            if i < len(gold["sample"]):
                diff(gold["sample"][i], r, f"{where}[{i}]", problems, additions, ignore)
            else:
                problems.append(f"{where}[{i}]: row changed ({_short(r)})")
            if sum(p.startswith(where) for p in problems) >= 5:
                problems.append(f"{where}: more rows differ; stopping after 5.")
                return


def run_list(get: Get) -> list[dict]:
    status, rows, _ = _all_rows(get, "/api/runs", {"limit": 200})
    assert status == 200, rows
    return sorted(rows, key=lambda r: (r["created_at"], r["id"]))


def capture(get: Get, data_dirs: tuple[str, ...]) -> dict[str, dict]:
    """``{file name: golden}`` for the global views and every run."""
    out = {"global.json": {name: capture_view(get, kind, path, params, data_dirs) for name, kind, path, params in GLOBAL_VIEWS}}
    for run in run_list(get):
        out[f"runs/{run['id']}.json"] = {
            "run_id": run["id"], "kind": run["kind"], "state": run["state"], "created_at": run["created_at"],
            "views": {name: {"path": path, "params": params, "kind": kind, **capture_view(get, kind, path, params, data_dirs)}
                      for name, kind, path, params in views_for(run)}}
    return out


def check_global(get: Get, data_dirs: tuple[str, ...], ignore: frozenset[str] = frozenset()) -> tuple[list[str], set[str]]:
    gold = json.loads((GOLDEN_DIR / "global.json").read_text())
    problems: list[str] = []
    additions: set[str] = set()
    known = set(golden_run_ids())
    fingerprints = {m["fingerprint"] for m in gold["models"]["body"]}

    def historical(path: str, params: dict | None = None):
        """The lab keeps being used: leave out runs and models that did not exist when the goldens were captured."""
        status, body = get(path, params)
        if status == 200 and path == "/api/abliteration":
            body = {**body, "candidates": [c for c in body["candidates"] if c["run_id"] in known],
                    "edits": [e for e in body["edits"] if e["run_id"] in known]}
        elif status == 200 and path == "/api/models":
            body = [m for m in body if m["fingerprint"] in fingerprints]
        return status, body

    for name, kind, path, params in GLOBAL_VIEWS:
        if name == "runs":
            _check_run_listing(gold[name], get, data_dirs, problems, additions, ignore)
            continue
        check_view(gold[name], historical, kind, path, params, data_dirs, name, problems, additions, ignore)
    return problems, additions


def _check_run_listing(gold: dict, get: Get, data_dirs, problems, additions, ignore) -> None:
    status, rows, _ = _all_rows(get, "/api/runs", {"limit": 200})
    if status != 200:
        problems.append(f"runs: HTTP 200 -> {status}")
        return
    known = set(golden_run_ids())
    kept = [shrink(r, data_dirs) for r in rows if r["id"] in known]
    if len(kept) != len(gold["row_sha256"]):
        problems.append(f"runs: {len(gold['row_sha256'])} historical runs -> {len(kept)} still listed")
        return
    for r, want in zip(kept, gold["row_sha256"]):
        new_keys(r, gold["shape"], "runs[]", additions)
        if _digest(project(r, gold["shape"]))[:16] != want:
            problems.append(f"runs: the listing of {r['id']} changed")


def golden_run_ids() -> list[str]:
    return sorted(p.stem for p in (GOLDEN_DIR / "runs").glob("run_*.json"))


def check_run(get: Get, run_id: str, data_dirs: tuple[str, ...], ignore: frozenset[str] = frozenset()) -> tuple[list[str], set[str]]:
    gold = json.loads((GOLDEN_DIR / "runs" / f"{run_id}.json").read_text())
    problems: list[str] = []
    additions: set[str] = set()
    for name, v in gold["views"].items():
        check_view(v, get, v["kind"], v["path"], v["params"], data_dirs, name, problems, additions, ignore)
    return problems, additions


# ----------------------------------------------------------------------------------------------------------------------
# Clients
# ----------------------------------------------------------------------------------------------------------------------
def app_get(data_dir: Path) -> Get:
    """GET against the current code, in process, on ``data_dir`` (which must be a throwaway copy)."""
    os.environ["REFUSAL_LAB_NO_STATIC"] = "1"
    from fastapi.testclient import TestClient

    from refusal_lab.api import create_app

    client = TestClient(create_app(data_dir))

    def get(path: str, params: dict | None = None):
        r = client.get(path, params=params or {})
        return r.status_code, r.json()
    return get


def http_get(base_url: str) -> Get:
    """GET against a running API. Read only: the harness never sends anything else."""
    import urllib.error
    import urllib.parse
    import urllib.request

    def get(path: str, params: dict | None = None):
        q = urllib.parse.urlencode({k: (str(v).lower() if isinstance(v, bool) else v) for k, v in (params or {}).items()})
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}{path}{'?' + q if q else ''}", timeout=120) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    return get


def data_dirs_for(work: Path | None) -> tuple[str, ...]:
    """Paths that mean "the data directory": the one the snapshot was taken from, and the working copy."""
    dirs = [manifest().get("source_data_dir", "")] + ([str(work)] if work else [])
    return tuple(d for d in dirs if d)


# ----------------------------------------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------------------------------------
#: A running API differs from the frozen copy in what is on disk and loaded right now, not in results.
LIVE_ONLY = frozenset({"loaded", "loaded_model_fingerprint", "location", "location_text", "bytes_on_disk"})


def _cmd_capture(snapshot: Path) -> int:
    import tempfile

    backup = json.loads((snapshot / "backup.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        work = copy_snapshot(snapshot, Path(tmp) / "data")
        dirs = (backup["source"], str(work))
        first = capture(app_get(work), dirs)
        again = capture(app_get(work), dirs)
    if _digest(first) != _digest(again):
        print("Two captures of the same snapshot differ, so these views are not deterministic; nothing was written.", file=sys.stderr)
        return 1
    (GOLDEN_DIR / "runs").mkdir(parents=True, exist_ok=True)
    for name, body in first.items():
        (GOLDEN_DIR / name).write_text(json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    (GOLDEN_DIR / "manifest.json").write_text(json.dumps({
        "what": "API output for every run in a frozen backup of the lab database, captured before the Stage B changes.",
        "snapshot_dir": str(snapshot), "source_data_dir": backup["source"], "snapshot_created_at": backup["created_at"],
        "database_sha256": backup["database_sha256"], "tables": backup["tables"], "runs": len(first) - 1,
        "views": sum(len(v["views"]) for k, v in first.items() if k != "global.json") + len(GLOBAL_VIEWS),
    }, indent=1) + "\n")
    print(f"wrote {len(first)} golden files to {GOLDEN_DIR}")
    return 0


def _cmd_check(snapshot: Path | None, live: str | None) -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        if live:
            get, dirs, ignore = http_get(live), data_dirs_for(None), LIVE_ONLY
        else:
            work = copy_snapshot(snapshot, Path(tmp) / "data")
            get, dirs, ignore = app_get(work), data_dirs_for(work), frozenset()
        problems, additions = check_global(get, dirs, ignore)
        problems = [f"global: {p}" for p in problems]
        for rid in golden_run_ids():
            p, a = check_run(get, rid, dirs, ignore)
            problems += [f"{rid}: {x}" for x in p]
            additions |= a
    print(f"{len(golden_run_ids())} runs checked against {'the running API at ' + live if live else 'the current code'}.")
    if ignore:
        print("Not compared (they describe what is loaded and on disk now): " + ", ".join(sorted(ignore)))
    print(f"New fields (allowed): {len(additions)}")
    for a in sorted(additions):
        print(f"  + {a}")
    print(f"Changed or removed (not allowed): {len(problems)}")
    for p in problems[:200]:
        print(f"  ! {p}")
    return 1 if problems else 0


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--snapshot", help="backup directory made by scripts/backup_data.py")
    k = sub.add_parser("check")
    k.add_argument("--live", help="base URL of a running API, e.g. http://127.0.0.1:8000")
    a = ap.parse_args()
    if a.cmd == "capture":
        snap = Path(a.snapshot) if a.snapshot else snapshot_dir()
        if snap is None:
            print(f"No snapshot. Pass --snapshot or set {ENV}.", file=sys.stderr)
            return 2
        return _cmd_capture(snap)
    snap = snapshot_dir()
    if snap is None and not a.live:
        print(f"The snapshot the goldens were made from is not on this machine (set {ENV}).", file=sys.stderr)
        return 2
    return _cmd_check(snap, a.live)


if __name__ == "__main__":
    raise SystemExit(main())
