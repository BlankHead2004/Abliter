"""Command line entry points (``scripts/py -m refusal_lab.cli ...``)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Model downloads use plain HTTP by default. The Xet transfer backend stalled for minutes on multi-GB shards in testing;
# plain HTTP finished the same download in about a minute. Set HF_HUB_DISABLE_XET=0 to opt back in.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from .fingerprint import KNOWN_PINS

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def _progress(phase: str, frac: float | None, msg: str) -> None:
    pct = "   " if frac is None else f"{frac * 100:3.0f}"
    print(f"[{pct}%] {phase:<24} {msg}", file=sys.stderr, flush=True)


def cmd_preflight(args: argparse.Namespace) -> int:
    from .preflight import run_preflight

    report, adapter = run_preflight(args.model, args.revision, dtype=args.dtype, progress=_progress)
    if adapter is not None:
        adapter.close()
    print()
    for c in report.checks:
        mark = {"pass": "PASS", "fail": "FAIL", "skipped": "skip"}[c.status.value]
        print(f"  {mark}  {c.name:<14} {c.detail}")
        if c.remedy:
            print(f"        -> {c.remedy}")
    print(f"\nPreflight {report.status.upper()}  (determinism: {report.determinism_mode})")
    if args.json:
        Path(args.json).write_text(report.model_dump_json(indent=2))
        print(f"report written to {args.json}")
    return 0 if report.status == "passed" else 1


def cmd_inspect(args: argparse.Namespace) -> int:
    from .adapters import inspect_checkpoint
    from .fingerprint import resolve_checkpoint

    resolved = resolve_checkpoint(args.model, args.revision)
    manifest, _ = inspect_checkpoint(resolved.path)
    print(manifest.model_dump_json(indent=2))
    return 0 if manifest.supports("generation") else 1


def cmd_api(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("refusal_lab.api:create_app", factory=True, host=args.host, port=args.port, log_level="info")
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    from .runner import RunWorker
    from .store import Store

    RunWorker(Store(args.data_dir)).run_forever(exit_when_idle=args.exit_when_idle)
    return 0


def cmd_build_suite(args: argparse.Namespace) -> int:
    from .store import DEFAULT_DATA_DIR
    from .suites import SUITE_VERSION, build_suite

    out = build_suite(args.data_dir or DEFAULT_DATA_DIR, version=SUITE_VERSION, progress=print)
    print(f"suite written to {out}")
    return 0


def cmd_openapi(args: argparse.Namespace) -> int:
    from .api import create_app

    import tempfile

    with tempfile.TemporaryDirectory() as d:
        spec = create_app(d).openapi()
    Path(args.out).write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="refusal-lab")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("preflight", help="load a model and run the runtime preflight checks")
    pf.add_argument("model", nargs="?", default=DEFAULT_MODEL, help="Hub id or local checkpoint directory")
    pf.add_argument("--revision", default=None, help=f"Hub revision (default: pinned; known pins: {list(KNOWN_PINS)})")
    pf.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    pf.add_argument("--json", default=None, help="write the full report to this path")
    pf.set_defaults(fn=cmd_preflight)

    ins = sub.add_parser("inspect", help="print the capability manifest without loading weights")
    ins.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    ins.add_argument("--revision", default=None)
    ins.set_defaults(fn=cmd_inspect)

    api = sub.add_parser("api", help="start the local HTTP API (also serves the built frontend)")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    api.set_defaults(fn=cmd_api)

    wk = sub.add_parser("worker", help="start the worker process that executes queued runs")
    wk.add_argument("--data-dir", default=None)
    wk.add_argument("--exit-when-idle", action="store_true", help="exit once the queue is empty (for tests/scripts)")
    wk.set_defaults(fn=cmd_worker)

    bs = sub.add_parser("build-suite", help="download the pinned public datasets and build the starter prompt suite")
    bs.add_argument("--data-dir", default=None)
    bs.set_defaults(fn=cmd_build_suite)

    oa = sub.add_parser("openapi", help="write the OpenAPI schema (source of the generated TypeScript types)")
    oa.add_argument("--out", default="frontend/openapi.json")
    oa.set_defaults(fn=cmd_openapi)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
