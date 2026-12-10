"""Build a throwaway lab with one experiment made by the current code, for the Stage B phase 2 browser check.

    scripts/py frontend/e2e/stageB_phase2_tiny_lab.py /tmp/lab-preview2/tiny

The model is the test suite's randomly initialised 4-block network on the CPU and the prompts are the test suite's stand-in
prompts. Its output is noise: the lab exists only so that the page of a run *with* recorded provenance and stored scores can
be opened in a browser. Nothing here is a model evaluation, and nothing is written outside the directory given.
Prints the ids of the runs as JSON.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
os.environ["REFUSAL_LAB_NO_STATIC"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

import conftest  # noqa: E402
from refusal_lab.adapters import QwenAdapter  # noqa: E402
from refusal_lab.api import create_app  # noqa: E402
from refusal_lab.runner import RunWorker  # noqa: E402
from refusal_lab.schemas import PreflightReport  # noqa: E402
from refusal_lab.suites import build_suite  # noqa: E402
from test_signal_scan import load, stop  # noqa: E402
from test_stage4_runs import IV, SEARCH, pick, run_one  # noqa: E402
from test_suites import make_fetch  # noqa: E402


def main(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give a new directory")
    data, model_dir = out / "data", out / "model"
    data.mkdir(parents=True)
    conftest._make_tiny_qwen(model_dir)
    conftest._copy_tokenizer(model_dir)
    adapter = QwenAdapter.load(str(model_dir), dtype="float32", allow_cpu=True)
    build_suite(data, fetch=make_fetch())
    c = TestClient(create_app(data))
    w = RunWorker(c.app.state.store)
    w.start()
    rec = load(w, adapter)
    # What importing a model does in the app: without the record, the existing abliteration-plan request of the page is a 404.
    c.app.state.store.save_model(rec, PreflightReport(model_id=rec.model_id, status="passed", checks=[], model=rec), "run_import")
    try:
        scan = run_one(c, w, {"kind": "activation_scan", "batch_size": 8})
        search = run_one(c, w, {**SEARCH, "scan_run_id": scan["id"], "top_k": 2, "kl_limit": 10.0})
        cand = pick(search, c)
        iv = run_one(c, w, {**IV, "scan_run_id": scan["id"], "anchor": cand["anchor"], "block": cand["block"], "split": "heldout",
                            "shortlist_run_id": search["id"]})
        states = {r["id"]: r["state"] for r in (scan, search, iv)}
        if set(states.values()) != {"succeeded"}:
            raise SystemExit(f"a run did not finish: {states}")
        print(json.dumps({"data": str(data), "scan": scan["id"], "site_search": search["id"], "intervention": iv["id"]}))
    finally:
        stop(w)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
