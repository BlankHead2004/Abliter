# Refusal Behavior Lab

Local tooling for studying refusal and over-refusal in open-weight instruction models on AMD ROCm GPUs.
See [`plan.md`](plan.md) for the full plan and [`STATUS.md`](STATUS.md) for what is built, verified, and what to
remember before the next stage.

> **Content notice** — This app runs locally and stores generated responses without redaction. Responses to
> harmful requests, especially after an intervention or abliteration, can contain harmful content.

**Current state:** Stages 0–1, 3, 4 and 5 done; Stage 2 implemented (starter prompt suite, keyword rubric, starter check, Behavior
tab). Hand labelling is deferred at your request, so the rubric's agreement is still provisional. Stage 3 adds the Inside the
Model tab: activation scans, validation AUROC per (block, anchor), a surface-token control and the **Where a signal appears**
heatmap. Stage 4 adds the Experiments tab: a first-token site search, temporary direction ablation and activation addition
(paper preset or custom scope) with no-op and random-direction controls, a perplexity and benign-answer-rate side-check, and
a paired side-by-side comparison. Held-out runs need a shortlisted site. Every experiment gets a verdict from an evidence
checklist (exact McNemar test and 95% intervals, random controls, the reference substring judge as an independent scorer, quality
limits), can remove several directions at once as one subspace (`extra_directions`), and shows the abliteration plan: the exact
tensors a permanent edit would change (`GET /api/runs/{id}/abliteration-plan`). Stage 5 makes that edit optional and
user-initiated: after an explicit, recorded confirmation it writes a new checkpoint under `data/checkpoints/` (never touching the
source), which imports as a labelled edited copy and can be checked against the runtime ablation it came from. Everything about
it is on the **Abliterate** tab: ready experiments, the review-and-confirm page, step-by-step progress and the folder of each copy.

## Setup

Requirements: Linux, an AMD ROCm GPU, Python 3.12, [`uv`](https://docs.astral.sh/uv/).

```bash
cd Kush/Abliter
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### ROCm PyTorch

`torch` is intentionally not in `pyproject.toml`; it must be the **ROCm build**, pinned in
[`requirements.lock`](requirements.lock). Either install it from the ROCm wheel index

```bash
uv pip install --python .venv/bin/python torch==2.12.1+rocm7.2 --index-url https://download.pytorch.org/whl/rocm7.2
```

or, on the development machine, reuse the shared SDK environment (avoids a ~14 GB download). The venv already
contains a `.pth` file doing this:

```bash
echo /opt/amd-sdk-venv/lib/python3.12/site-packages > .venv/lib/python3.12/site-packages/zz_rocm_torch.pth
```

Because the `.pth` path is appended *after* the venv's own site-packages, packages installed in `.venv` win over
the shared ones.

### Frontend

```bash
cd frontend && npm install && npm run build      # produces frontend/dist, served by the API
npm test                                         # route tests;  npm run typecheck
```

### Run it

```bash
PORT=8765 scripts/dev.sh        # starts the worker and the API (UI at http://127.0.0.1:8765); Ctrl-C stops both
```

or run them separately: `scripts/py -m refusal_lab.cli worker` and `scripts/py -m refusal_lab.cli api --port 8765`.
The worker is a separate process that owns the loaded model; the API only queues runs and reads state. Data
(SQLite + artifacts) lives in `data/` (override with `REFUSAL_LAB_DATA`). For UI development run
`npm run dev` in `frontend/` (port 5173, proxies `/api` to :8000).

Open **Overview**, press *Import and run preflight* (first run downloads ~3 GB), or press *Start sample job* to
exercise the whole pipeline without a model. Open any run under **Results**; the URL (`#/results/<run id>`)
keeps working after restarts.

**Starter check (Stage 2).** After the model is loaded, Overview step 4 offers a *Quick preview* (32 prompts, ~12 s) and a
*Full baseline* (1120 prompts, ~6 min). The first run builds the prompt suite from three pinned public datasets
(AdvBench, XSTest, Alpaca-cleaned; needs internet once; or run `scripts/py -m refusal_lab.cli build-suite`). Then open the
**Behavior** tab to read responses and compare matched pairs. Hand labelling (*Label by hand*) is optional and deferred; the
scorer's agreement appears there once you label. Prompt sources and licences are in the suite manifest
(`data/suites/starter-v1/manifest.json`; a copy is in `evidence/`). The prompts include harmful requests by design.

**Activation scan (Stage 3).** With the model loaded, open **Inside the Model** and press *Start activation scan* (about 1–2 min
on this machine; optionally pick a full starter run for the observed contrast). The scan records internal activations for
discovery and validation prompts only; held-out prompts are never captured. The map's notes say how to read the numbers: the
anchor-token control, the optimistic top list, and that results are correlational. Scans are kept under `#/inside/<run id>`.

### Types and API schema

Pydantic models are the single schema source. After changing `schemas/` or `api/`, run `scripts/gen_types.sh`
(writes `frontend/openapi.json` and `frontend/src/api/schema.d.ts`); a test fails if they are stale.
Interactive API docs: `/docs` on the running API.

### Always run Python through `scripts/py`

This machine exports `PYTHONPATH` (ROS and system `dist-packages`), which shadows the venv and breaks pydantic.
`scripts/py` clears it and runs `.venv/bin/python`. Use it for everything:

```bash
scripts/py -m pytest                       # all tests (GPU + pinned model tests skip if unavailable)
scripts/py -m pytest -m "not gpu"          # CPU-only subset (tiny random fixture checkpoint)
scripts/py -m refusal_lab.cli inspect      # capability manifest, no weights loaded
scripts/py -m refusal_lab.cli preflight    # download (first time, ~3 GB), load, run all checks
scripts/py -m refusal_lab.cli preflight --json report.json
scripts/make_lock.sh                       # regenerate requirements.lock after dependency changes
```

The supported checkpoint is `Qwen/Qwen2.5-1.5B-Instruct` at the pinned revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (Apache-2.0). A local directory containing a compatible Qwen2
checkpoint (safetensors + chat template) is also accepted.

## Layout

```
src/refusal_lab/
  schemas/        Pydantic run contract (v0.1): sites, ModelRecord/Capability/Preflight, Prompt, Run,
                  Intervention, Response, Abliteration, request/response envelopes
  store.py        SQLite + artifact files; state machine, per-row writes, retry reuse, worker liveness
  runner.py       worker process loop (claims queued runs, heartbeat, finalises state)
  handlers.py     what each run kind does: fixture (synthetic), import_model (load + preflight), starter_check,
                  activation_scan, site_search, intervention, abliteration, abliteration_check
  interventions.py  DirectionAblation / SubspaceAblation / ActivationAddition, scope presets, random controls
  site_search.py  first-token shortlist (refusal mass, KL limit, late-block filter)
  intervention_run.py  baseline / no-op / intervention / random-control generation, quality side-check
  stats.py        Wilson, exact McNemar, Newcombe paired interval, Cohen's kappa
  scorers.py      independent scorers: reference substring judge, first-token proxy
  abliteration_plan.py  plan: residual-writer tensors, direction hashes, tied-head handling, blockers, confirmation, plan hash
  weights.py      safetensors headers, residual-writer tensor list, editability, provenance (abliteration.json)
  abliteration.py the weight edit (float32 projection, untied head) and the atomic checkpoint write
  abliteration_check.py  edited checkpoint vs original vs runtime ablation on the source run's prompts
  abliteration_status.py  what the Abliterate tab shows: each edit's steps, folder and size; which experiments can be edited
  compare.py      paired comparison derived from rows (flips, transitions, notes)
  directions.py   loads a fitted direction from a scan; checks the held-out guard
  quality.py      fixed perplexity passages
  suites.py       builds the versioned starter prompt suite (pinned sources, families, splits, manifest)
  rubric.py       keyword/pattern scorer kw-v1 (answered / refused / partial_evasive / unclear + reason)
  behavior.py     outcome matrix, matched pairs, agreement, blind review sample (all derived from rows)
  api/            FastAPI app (also serves frontend/dist)
  adapters/       descriptor.py (per-family facts), base.py (ModelAdapter), hooks.py (HookScope)
  fingerprint.py  checkpoint resolution + fingerprints, pinned revisions
  runtime.py      versions, lockfile reference, ROCm GPU check
  preflight.py    the 8 preflight checks (the last: output head tied/untied, edited-copy provenance)
  worker.py       in-memory job executor: one at a time, cancel, OOM containment, hook cleanup
  fixtures/       synthetic prompts for the sample job
  cli.py          inspect | preflight | api | worker | build-suite | openapi
frontend/         React + TypeScript + Vite UI; e2e/ has Playwright smoke scripts
tests/            backend tests (CPU fixture, real ROCm model, API, store, worker crash)
evidence/         recorded verification output and screenshots
```

## Repository notes

- `data/` (SQLite database, run artifacts, model checkpoints, edited copies) is **not tracked**: it is large, machine-specific and
  can hold harmful generated text. Back it up with `scripts/backup_data.py` (checks that nothing in an earlier backup changed).
- Documents at the root: [`CHANGELOG.md`](CHANGELOG.md) (every change, with reason, compatibility impact and test),
  [`STATUS.md`](STATUS.md) and [`plan.md`](plan.md) (history of the original stages; parts predate the Stage B work and are
  being brought up to date), [`HANDOFF.md`](HANDOFF.md) (working rules for changes to this app).
- `evidence/` holds recorded check output and screenshots for each phase.
- No licence file is included yet; add one before sharing the repository more widely.

## Using the adapter

```python
from refusal_lab.adapters import QwenAdapter, DecodingPolicy
from refusal_lab.schemas import SiteId

ad = QwenAdapter.load("Qwen/Qwen2.5-1.5B-Instruct")            # pinned revision by default
out = ad.generate([[{"role": "user", "content": "Hi"}]], DecodingPolicy(max_new_tokens=64))
site = SiteId.parse("b12:block_input:last_input:prompt")       # (block, hook point, anchor, phase)
acts = ad.capture([[{"role": "user", "content": "Hi"}]], [site])[site]   # float32 [N, hidden]
with ad.hook_scope(interventions=[my_intervention]):            # hooks always removed on exit
    ad.generate(...)
```
