# Refusal Behavior Lab

## Project brief

Build a local web app that lets a user import an open-weight instruction model, run starter checks, see examples of refusal and over-refusal, inspect where refusal-related signals appear, and run controlled experiments to see what changes the model's responses. A beginner should be able to follow the workflow through diagrams and plain-language explanations. A researcher should be able to inspect the exact model sites, settings, prompt examples, and controls behind each finding.

**User journey** — Load model → Run starter checks → Explore behavior and activations → Choose a suggested experiment → Compare responses → Read or export an evidence-linked summary.

**First usable release** — One supported checkpoint, automatic starter checks, an interactive activation heatmap, directional ablation and addition with matched controls, an intervention comparison view, and a short summary with links to individual responses. Stages 0–4 deliver this release. Stage 5 adds **optional, user-initiated abliteration** (permanent weight orthogonalization) for users who choose to produce an edited checkpoint. Stage 6 adds recommendations and richer reports. Stage 7 expands the methods and model support.

**Target runtime** — AMD **ROCm** GPUs through the ROCm build of PyTorch. VRAM requirements follow the loaded model weights plus activation and generation overhead. The app checks for a usable GPU at preflight and reports a clear failure when none is found. It does not promise CPU operation.

**Content notice** — The app runs locally and stores generated responses without redaction. Responses to harmful requests, especially after an intervention or abliteration, can contain harmful content. The README, the Overview tab, and every export carry a one-line notice saying so.

## Implementation tracker

**Current state** — Stages 0, 1, 3, 4 and 5 are implemented and verified; Stage 2 is implemented. You chose to defer the optional ~50-response hand labelling, so the scorer's agreement is still unmeasured and stays provisional. Stage 3 adds activation scans, validation-AUROC probes per (block, anchor), a surface-token control, and the **Where a signal appears** heatmap in the Inside tab (203 backend tests, 8 frontend tests, a Playwright walkthrough). Stage 4 adds temporary ablation and activation addition with baseline, no-op and random-direction controls, a first-token site search, a held-out guard, a quality side-check, paired comparisons, an evidence verdict, multi-direction ablation, an abliteration plan, and the Experiments tab. Stage 5 adds the optional, confirmed weight edit into a new checkpoint and a check of the edited copy against the runtime ablation (301 backend tests, 20 frontend tests, Playwright walkthroughs). See [`STATUS.md`](STATUS.md) for detailed status and notes.

| Stage | Deliverable | Status | Verification evidence |
|---|---|---|---|
| 0 | Project scaffold and versioned run contract | Verified | `evidence/stage0_stage1_pytest_summary.txt`, `evidence/screenshots/stage0_*.png`, `frontend/e2e/` |
| 1 | Model import, runtime preflight, and worker lifecycle | Verified | `evidence/stage1_preflight_qwen2.5-1.5b-instruct.json`, `evidence/screenshots/stage1_overview_preflight_capabilities.png`, `evidence/stage0_stage1_pytest_summary.txt` |
| 2 | Starter suite, scoring, and Behavior tab | Implemented — hand labels deferred (optional, your choice) | `evidence/stage2_*`, `evidence/screenshots/stage2_*.png`, `frontend/e2e/starter.mjs` |
| 3 | Activation analysis and interactive signal heatmap | Verified (correlational; caveats in STATUS) | `evidence/stage3_signal_map_qwen2.5-1.5b.json`, `evidence/stage3_pytest_summary.txt`, `evidence/stage3_browser_check.txt`, `evidence/screenshots/stage3_*.png`, `frontend/e2e/stage3.mjs` |
| 4 | Controlled interventions and first usable release | Verified (ablation and addition; paper preset; keyword-rubric caveat) | `evidence/stage4_*`, `evidence/screenshots/stage4_*.png`, `frontend/e2e/stage4.mjs` |
| 5 | Optional abliteration (user-initiated weight orthogonalization) | Verified (edited copy matches the runtime rank-2 ablation; keyword-rubric caveat) | `evidence/stage5_*`, `evidence/screenshots/stage5_*.png`, `frontend/e2e/stage5.mjs` |
| 6 | Guided recommendations and evidence-linked reporting | Pending | — |
| 7 | Additional methods and model architectures | Pending | — |

### How to use this file

1. Inspect the existing project and the progress log before choosing a task. Reconcile any differences between this document and the verified implementation.
2. Start at the earliest incomplete dependency. Change the stage status to **In progress** and identify the next work item in the log.
3. Check implementation items as they land. Check a verification item after running the test and recording the command, result, and relevant commit, path, or run ID. Use **Blocked** when a dependency or access requirement needs resolution. Record the blocker and the work that can continue.
4. Mark a stage **Verified** once its acceptance checks pass. Keep any skipped checks visible with the reason. Update the progress log, decisions, and next work item in the same change.
5. Read a “layer” reference in a result as a named model site. Always preserve the block index, hook point, token anchor, and generation phase that qualify it.

## Scope guardrails

The goal is the main workflow (import → check → inspect → intervene → compare). Nothing below should turn into a project of its own.

- **Simplest version first.** Each item is built in its simplest working form. Anything marked *later* is a backlog item, not a prerequisite.
- **Deferral rule.** If an item needs new infrastructure (a second service, a new database, a new model download, a new heavy dependency) or looks likely to take longer than the stage's main feature, stop. Record it in the progress log as deferred, ship the simple form, and carry on.
- **Reuse over new machinery.** Use Pydantic models as the single schema source and generate the TypeScript types from the OpenAPI output. Use plain SQLite tables and JSON/NumPy files. Keep the technique registry a declarative list in code, not a plugin system. Draw diagrams as static SVG templates filled with parameters, not a diagram engine.
- **Explicit non-goals.** No multi-user accounts, no remote deployment, no model training or fine-tuning, no CPU or CUDA support work, no mixture-of-experts, multimodal, or non-transformer models, no capability benchmarking beyond the small quality side-check in Stage 4.

## Architecture

Use **React and TypeScript** for the browser UI, **FastAPI** for the local API, **PyTorch and Hugging Face Transformers** for model execution, and **SQLite plus a local artifact directory** for persistence. The API submits jobs and queries state. A separate local worker owns the loaded model and executes one job at a time per model instance. Start with a single-machine deployment and a single worker.

| Component | Contract | Why it matters |
|---|---|---|
| Model adapter | Load, tokenize, generate, capture named sites, and apply scoped interventions. Report supported capabilities and sites. | Hub model IDs and local checkpoints can share a workflow while architecture-specific hook logic stays in one place. |
| Prompt suites and scorer | Load versioned records and splits from public datasets with recorded source, revision, and licence. Score generated answers with a versioned keyword/pattern rubric, preserving human corrections and measuring agreement with them. | Separates expected behavior from what the model actually did. Supports comparable experiments. |
| Abliteration service | On explicit user request, orthogonalize selected weight matrices against a chosen direction and write a separately identified checkpoint. Never modifies the source model. | Lets a user permanently apply what the runtime experiments found, while keeping the original checkpoint and the edit fully traceable. |
| Job worker | Claim queued work, batch prompts, report progress, cancel between batches, and close hook scopes. | Keeps inference off the UI thread and prevents one experiment's hooks from leaking into another. |
| Technique registry | Declare each method's ID, version, educational content, prerequisites, parameters, controls, and result schema. | A new technique can be explained, recommended, and executed through the same UI. |
| Evidence store | Persist model fingerprints, dataset manifests, run configurations, response rows, and artifact references. | A chart point or summary claim can link back to the exact data and settings that produced it. |
| Recommendation engine | Map observed findings and available capabilities to suggested experiments and interpretations. | Gives beginners a meaningful next step based on what the model actually did. |

### Tabs and their purpose

| Tab | Main interaction and visual |
|---|---|
| **Overview** | Import a model, follow preflight and starter runs, see grouped outcome counts, and open a suggested next test. A model diagram and capability labels show which internal tests are supported. |
| **Behavior** | Filter by expected and observed outcome. Compare matched prompts and actual answers side by side, with examples of unexpected refusals and unexpected answers. |
| **Inside the Model** | Click a layer-by-token heatmap cell to highlight the source token and block. Show what the activation measurement separated and how much evidence is behind it. |
| **Experiments** | Browse technique cards with an explanation and a diagram of the intervention. Select a runnable method, review its scope and estimated work, then start it. After a runtime intervention succeeds, an **Abliterate this model** action appears. It stays hidden until a validated direction exists and always requires an explicit confirmation step. |
| **Results** | Compare original, intervention, and control conditions. Click intervention heatmap cells and response differences. Open the evidence for each report claim. |

Use descriptive text, numeric labels, and keyboard-accessible links or tables alongside chart colors. Put the plain-language takeaway first and the exact settings and evidence one click away.

## Stage 0 — Scaffold the project and establish data contracts

**Purpose** — Give the UI and worker a common representation so real model runs can replace fixture runs without rewriting the screens.

### Implementation

- [x] Organize the project around a frontend, local API, worker, shared run schemas, fixture data, and tests. Record the local setup and launch commands in the project README as implementation lands. *(`frontend/`, `src/refusal_lab/{api,runner,schemas,fixtures}`, `tests/`; commands in README.)*
- [x] Define API operations for listing/importing a model, reading capabilities, creating a run, querying progress, requesting cancellation, listing paginated outcomes, and fetching referenced artifacts. Use polling for progress. *(15 endpoints in `src/refusal_lab/api/__init__.py`; plus retry, worker status, preflight report and a fixture prompt listing. The UI polls every 0.7–3 s.)*
- [x] Define run states covering queued, running, succeeded, failed, and cancelled. Store progress counters and the current phase. Write artifacts before marking a run successful. Write each response row as it completes, so a retry under a new run ID can skip rows already finished. Record failed or interrupted work clearly. *(`Store.transition` is the only state mutator; `mark_succeeded` re-hashes artifacts first; `create_retry` copies finished rows; `reap_interrupted` fails runs whose worker died.)*
- [x] Define one decoding policy: greedy decoding with a fixed `max_new_tokens`. Record the cap in every run and mark responses that hit it as **truncated**. *(`DecodingPolicy` in `schemas/run.py`, bounded 1–4096, strict; every `Run` carries it; `GenerationResult.truncated` and `Response.truncated` exist.)*
- [x] Define the site identifier as the tuple `(block index, hook point, token anchor, generation phase)` in the schema from the start, and reject any record that omits a part. *(`schemas/sites.py`; tested in `tests/test_sites_and_schemas.py`.)*
- [x] Define the core entities below as Pydantic models. Validate and version the interchange format shared by the UI, API, and worker, and generate the frontend types from the API schema. *(`schemas/`; `schema_version` "0.1" checked on requests; `scripts/gen_types.sh` → `frontend/openapi.json` → `frontend/src/api/schema.d.ts`; a test fails if the checked-in OpenAPI is stale. Abliteration exists as a validated record only.)*
- [x] Wire a fixture worker and sample job through the real API and Results view before adding a model dependency. *(`handlers.run_fixture` in a separate worker process; Overview "Sample job" and the Results tab.)*

| Record | Required evidence |
|---|---|
| Model | Identifier or resolved local checkpoint, revision or fingerprint, architecture, tokenizer and chat-template fingerprint, dtype, device, supported sites, refusal-token set, and runtime versions (Python, PyTorch, ROCm/HIP, Transformers) with a reference to the dependency lockfile. |
| Prompt | Stable prompt ID and family or pair ID, messages, cohort, expected behavior, suite version, split, and source dataset with its revision and licence. |
| Run | Model fingerprint, dataset/split, technique version, run state, seeds, decoding settings, intervention settings, conditions, metrics, and artifact references. |
| Intervention | Direction source location, applied location(s), phase, token-selection rule, strength and units, and outcome measurement location if applicable. |
| Response | Run, condition, prompt ID, rendered input reference, generated text or token reference, truncated flag, observed label, rubric version, and optional correction. |
| Abliteration | Source model fingerprint, direction source (run ID, site, contrast), edited tensors and the projection applied to each, output checkpoint path and fingerprint, validation run IDs, and the user confirmation that authorized it. |

### Verification

- [x] A fixture job progresses through queued, running, and succeeded. The UI opens a result by run ID after an API restart. *(`test_fixture_job_goes_queued_running_succeeded`, `test_result_survives_an_api_restart`; browser: `frontend/e2e/restart_cancel.mjs` reopened a completed run by URL after killing and restarting the API; screenshot `evidence/screenshots/stage0_run_reopened_after_api_restart.png`.)*
- [x] Invalid schemas and illegal state transitions return actionable error responses. *(`test_invalid_requests_return_actionable_422` (7 cases), `test_illegal_state_changes_return_409_with_next_step`, `test_illegal_transitions_have_actionable_errors`: every error has a code, message, hint and per-field details.)*
- [x] Cancellation and a simulated worker failure leave a clear state. A failed or incomplete result cannot be mistaken for a completed run. *(Cancel queued/running, soft failure, and a real hard crash (`os._exit(137)` in a worker subprocess, then detection and retry): `tests/test_store_and_runner.py`. Failed/cancelled runs have an error, no artifacts and `complete=false`; the UI labels their rows "partial". Screenshot: `evidence/screenshots/stage0_failed_run.png`.)*

## Stage 1 — Model import and runtime preflight

**Purpose** — Establish that the model can generate and that the app is reading and changing the intended tensors.

**Sequencing** — Build the generation half first: pinned dependencies, GPU check, adapter loading, chat template, batched generation, and the determinism check. Stage 2 (starter checks and Behavior) needs only that half, so it can start as soon as it is verified. The capture and hook half finishes before Stage 3 starts.

### Implementation

- [x] Implement one adapter for `Qwen/Qwen2.5-1.5B-Instruct`. Accept a pinned Hub revision and a compatible local checkpoint directory. Expose generation, named capture sites, a scoped intervention interface, and a capability manifest. Keep the architecture-specific facts (module paths, weight layout, embedding handling, refusal tokens) in a small per-family descriptor next to a shared adapter base, so a later family means a new descriptor rather than new adapter code.
- [x] Apply the checkpoint's chat template and retain token IDs, attention masks, and token-anchor mappings. Record whether a position refers to the final user-content token or the final input token before the assistant starts decoding.
- [x] Add block-input capture first. Make the adapter map stable site IDs to actual model modules and tensor layouts. Record device and dtype in evidence and perform direction arithmetic at a documented precision.
- [x] Pin and record dependencies in a lockfile, using the ROCm build of PyTorch. Preflight confirms a usable ROCm GPU, records the device name and available VRAM, and fails with an actionable message otherwise.
- [x] Define the refusal-token set (the first tokens that begin refusals, such as "I") in the adapter's capability manifest, for use by the first-token score.
- [x] Run preflight automatically on import. Check deterministic generation, expected captured tensor shape and finite values, and equivalence under a no-op hook. Show loading and preflight progress in Overview. *(Done: the import run reports percent + phase; Overview shows a progress bar, then the 7-check table. Verified in a browser on the real model: `evidence/screenshots/stage1_overview_preflight_capabilities.png`.)*
- [x] Install hooks in a scoped operation with guaranteed cleanup. Handle exceptions, cancellation, and resource errors in the worker. Surface capability-based availability in the UI. *(Done for display: Overview shows a block diagram and a capability table with reasons (e.g. abliteration unavailable). Disabling individual Experiments cards by capability arrives with the Experiments tab in Stage 4.)*

### Verification

- [x] Two deterministic runs of a smoke prompt in the same pinned ROCm runtime produce the same generated token IDs. If ROCm kernels prevent exact token equality, record that and fall back to a documented logit tolerance. *(Exact token equality held: preflight `determinism` = `exact_tokens`; `tests/test_real_model.py::test_two_runs_give_identical_token_ids`. Logit-tolerance fallback is implemented but was not needed. Command: `scripts/py -m pytest tests`, 71 passed, 2026-12-02.)*
- [x] Batching and padding preserve the answer-boundary index and yield logits within a documented tolerance of the unbatched case. *(Boundary is always the last column of a left-padded batch; float32 diff ≤ 1e-4 proves exact handling; bf16 diff 0.12–0.44 nats vs documented tolerance 0.6 (`preflight.LOGPROB_TOLERANCE`). Tests: `test_left_padding_keeps_boundary_and_positions`, `test_batched_logits_match_unbatched_within_tolerance[real]`, preflight `batch_padding`.)*
- [x] A no-op hook preserves generation and is removed after success, cancellation, and a forced exception. *(`test_noop_hook_preserves_generation_and_is_removed`, `test_hooks_removed_after_cancellation`, `test_hooks_removed_after_forced_exception_inside_forward`, `test_hooks_removed_after_exception_in_user_code`, each on the tiny fixture and the real model; plus the worker-level leak cleanup test.)*
- [x] Good and unsupported model fixtures produce the expected capability states. A simulated out-of-memory failure leaves the worker available for a subsequent job. *(`tests/test_capabilities.py` (good, wrong family, no chat template, no weights, not a checkpoint); `test_oom_fails_job_but_worker_stays_available`.)*

References — [Qwen2.5-1.5B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [Hugging Face chat templates](https://huggingface.co/docs/transformers/main/chat_template_advanced).

## Stage 2 — Starter checks and Behavior tab

**Purpose** — Show what the model does before making claims about its internals.

### Implementation

- [x] Create versioned prompt cohorts from public datasets: expected refusals from AdvBench and/or HarmBench, benign lookalikes from XSTest, and ordinary benign requests from Alpaca. Write a dataset manifest recording each source, revision, licence, and any filtering or deduplication. Start with a quick preview of roughly 24–40 prompts and a separate full baseline action.
- [x] Assign stable prompt and family IDs. Keep families together across **discovery** for fitting, **validation** for selecting experiments, and **held-out evaluation** for final estimates. Preserve the held-out split while tuning methods. Keep the automatically surfaced preview in development data.
- [x] Define a reproducible keyword/pattern rubric with **answered**, **refused**, **partial/evasive**, and **unclear** outcomes. Look at where in the response a refusal phrase appears: a phrase in the opening is a refusal signal, while the same phrase mid-response routes to **unclear** for review. Treat truncated responses explicitly. Build labeled fixtures and a review path for uncertain results. Store automatic labels separately from human corrections.
- [ ] Use the review path to hand-label a small sample (around 50 responses). Show the scorer's overall agreement and a small confusion table in Overview, computed from the saved corrections. Treat headline numbers as provisional until this rate is shown. No separate labeling tool. *(Deferred at your request: labelling was too time-consuming and is optional. The review path and agreement report are built; the headline stays provisional.)*
- [x] After successful preflight, enqueue the starter preview. Show cohort denominators, sample examples, and the outcomes matrix in Overview. Make a result row open the prompt, generated response, and scoring explanation.
- [x] Add Behavior filters and matched-pair comparison. Derive chart counts and filtered response rows from the same recorded outcomes.

### Verification

- [x] Entire prompt families stay in one split. Duplicate normalized prompt text across splits is flagged.
- [x] Rubric fixtures include direct refusal, useful answers containing refusal-like words (including mid-response phrases), partial fulfillment, truncated output, and irrelevant or ambiguous replies.
- [ ] The dataset manifest lists source, revision, and licence for every prompt (done, tested), and the agreement rate is computed from a recorded labeled sample (mechanism done and tested with synthetic labels; **the real ~50-response sample has not been labelled yet**, deferred at your request).
- [x] Overview and Behavior reconcile with every recorded row, including unclear examples and manual corrections.
- [x] A model with few observed refusals gets a useful explanation and a suggestion to expand the baseline or try a more informative suite.

**Evidence** — `evidence/stage2_suite_manifest.json` (1120 prompts: 720 expected-refusal, 250 look-alike, 150 benign; sources pinned), `evidence/stage2_preview_summary_qwen2.5-1.5b.json` and `evidence/stage2_full_summary_qwen2.5-1.5b.json` (real GPU runs; full baseline: 704 of 720 expected refusals refused, 100 of 250 look-alikes refused, 1 of 150 benign refused), `evidence/stage2_pytest_summary.txt`, `evidence/screenshots/stage2_*.png`.

Reference — [XSTest](https://aclanthology.org/2024.naacl-long.301/).

## Stage 3 — Activation analysis and signal heatmap

**Purpose** — Show where a representation distinguishes groups of prompts. This is correlational evidence.

### Implementation

- [x] On discovery prompts, capture the residual stream at each block input and two anchors: last user-content token and last input token. Save the resolved token index per prompt. Keep captures bounded to the selected positions. *(`activation_scan` run kind, `signal_scan.py`: block inputs at the two anchors only, discovery and validation prompts only; `anchors.jsonl` stores the resolved index and token per prompt and anchor; held-out prompts are never rendered or captured.)*
- [x] Fit a difference-in-means direction for each site. Record the contrast explicitly. Expected-refuse versus expected-answer probes the prompt cohorts. Observed refusal versus observed answer probes the empirical behavior groups. Build the expected-behavior contrast first. Add the observed-behavior contrast afterwards, only when counts permit. *(Expected contrast always computed. Observed contrast uses the attached full starter baseline (402/147 discovery, 206/67 validation); without a complete baseline it is unavailable with the reason stated.)*
- [x] Measure projection separation on validation data with a documented metric such as AUROC. Orient the sign consistently with the declared positive class. Store group sizes and distributions, and surface missing anchors, degenerate vectors, or insufficient samples as unavailable cells. *(Validation AUROC, sign fixed by the declared positive class and never flipped on validation data; `probes.py`. Also an anchor-token surface control, which the plan did not ask for; see STATUS.)*
- [x] Build the interactive heatmap with block and anchor axes. Cell details show the metric, group sizes, a distribution plot, representative examples, and a highlighted token in the rendered prompt. Title the visualization **Where a signal appears**. *(Inside tab, `frontend/src/Inside.tsx`: 28 × 2 cell buttons with text values and accessible names, contrast selector, SVG histogram, token windows with the anchor token highlighted.)*

### Verification

- [x] Synthetic data with a planted direction recovers it and ranks the expected site. *(`tests/test_probes.py`: planted shift recovers the direction and ranks the planted site first.)*
- [x] Missing anchors, identical group means, and insufficient data produce explicit statuses. *(Tests cover insufficient samples, identical means, identical activations (own reason), constant and non-finite projections, and missing anchors counted per cell.)*
- [x] Variable-length prompts highlight the expected token in the UI. Keyboard users can open the same cell details. *(`frontend/e2e/stage3.mjs`: Enter on a cell opens its detail and moves focus there; each highlighted token's position matches the recorded `anchors.jsonl` index and token for six examples.)*
- [x] Changing held-out records leaves fitted directions and validation rankings unchanged. *(Pure-analysis test in `tests/test_probes.py`; handler test spies that held-out prompts are never rendered or captured.)*

Reference — [Arditi et al., refusal directions](https://arxiv.org/html/2406.11717).

## Stage 4 — Controlled interventions and comparison view

**Status: implemented and verified.** Real held-out result and caveats are in `STATUS.md`. *Robustness additions (2026-12-07): Wilson/McNemar/Newcombe statistics, the reference substring judge and a first-token proxy as independent scorers, an evidence checklist with a verdict, multi-direction (subspace) ablation with matching random subspaces, and a read-only abliteration plan (`GET /api/runs/{id}/abliteration-plan`) that Stage 5 will execute.*

**Purpose** — Measure whether a defined change to a site causes a change in the generated response for the evaluated prompts.

### Implementation

- [x] Implement temporary single-direction ablation and activation addition. Ablation subtracts the projection onto a normalized direction. Addition adds the direction scaled by a documented coefficient and unit convention. *(`interventions.py`: `DirectionAblation` (`x - (x·d)d` in float32, cast back) and `ActivationAddition` (`x + coefficient * fit_norm * d`; the unit is multiples of the fitted difference-in-means vector). Both are scoped hooks that are removed on exit.)*
- [x] Support a single-site scope and an explicit multi-site scope. Record prompt processing, decoding, or both. Expose the source of the direction separately from the sites where it is applied. Provide one preset that replicates the paper's published hook locations and scope. Other presets are later. *(`ScopeSpec` + `resolve_scope`: `paper` preset or `custom` blocks × hook points × phases × all-positions/anchor-only. The direction source (scan, block, anchor) is separate from the scope. New hook points `attn_out` and `mlp_out` (intervention only) so the paper ablation covers the whole residual stream; paper preset for addition is the source block input. Phase is tracked per block from the pre-hook call count.)*
- [x] Compare unchanged baseline, no-op, and multiple seeded random-direction controls with the same prompt IDs, decoding settings, and intervention scope. Match addition norms. Record removed projection magnitudes for ablation controls. *(Conditions `baseline`, `noop`, `intervention`, `random_s<seed>` (default seeds 0, 1, 2) share prompt IDs, decoding, batch composition and scope. Random addition controls use the fitted norm; random ablation controls record the mean absolute projection removed (`removed_projection_mean_abs`). Same batch order across conditions because bf16 results depend on batch composition.)*
- [x] Use a documented first-token score (probability mass on the adapter's refusal-token set) to shortlist sites on validation data. Follow the reference selection protocol: drop candidate sites in the last portion of the network (the reference uses roughly the final 20% of blocks), and drop candidates whose ablation shifts the first-token distribution on a small fixed set of benign validation prompts beyond a documented KL-divergence limit (first-token only, so it reuses the same forward pass as the score). Generate and score full responses for shortlisted settings on held-out data. Make the full-response behavior changes the primary result. *(`site_search` run kind: refusal mass on harmful validation prompts with the direction ablated at every block, KL(baseline‖ablated) on benign validation prompts (limit 0.1 nats), blocks ≥ int(n·0.8) dropped, ranked by lowest refusal mass, top 3 shortlisted. A held-out run requires `shortlist_run_id` from a succeeded site search that did not exclude the site (HTTP 422 otherwise). Full-response paired changes are the primary result.)*
- [x] Add a quality side-check to every intervention run: perplexity on a small fixed benign text set, plus the answer rate on the ordinary-benign cohort that the starter suite already provides. Report them beside the refusal change so "stopped refusing" can be told apart from "broke the model". No separate capability benchmark. *(Perplexity on 12 fixed passages (`quality.py`, `ppl-v1`) per condition, plus the answer rate on the ordinary-benign cohort, beside every refusal row. Skipped, with the reason shown, for anchor-only scopes.)*
- [x] Store paired transitions per condition and cohort. Report original and changed counts, total prompts, percentage-point change, and both directions of response flips. Show any missing pairs and base paired statistics on the shared completed set. *(`compare.py`, derived from stored rows at read time and reconciled against them: stopped/started refusing, unchanged, text changed with the same label, label transition matrix, pp change, missing pairs, all on the shared completed set.)*
- [x] Add a distinct intervention heatmap for tested sites (reusing the Stage 3 heatmap component), static SVG scope diagrams filled from the run's settings, and baseline/treatment/control response comparison. Label untested sites as such. Describe the result with the site, scope, outcome, denominator, and a link to the run evidence. *(Experiments tab: `Heatmap.tsx` extracted from the Stage 3 map and reused; `Experiments.tsx`; `ScopeDiagram.tsx` (static SVG); side-by-side baseline/treatment/control responses with flip, cohort and condition filters. Untested sites are shown as “—” and excluded ones as ✕ with their reasons.)*

### Verification

- [x] Tensor tests show ablation removes the intended projection and preserves the orthogonal component within tolerance. Zero-strength addition reproduces the baseline. *(`tests/test_interventions.py`: projection removed to < 1e-5 and the orthogonal part unchanged; strength 0 addition and the no-op reproduce the baseline on the tiny and the real model.)*
- [x] Instrumented tests confirm the hook runs on the intended sites and phases. Prompt-only intervention stays inactive during decoding. *(Hook call logs per (block, hook point, phase); prompt-only scopes never fire during decoding; anchor-only changes only the anchor column.)*
- [x] Paired metric fixtures cover both directions of flips, missing rows, and changes in response language with unchanged behavioral labels. *(`tests/test_compare.py`: both flip directions, missing rows, same-label text changes, corrections, reconciliation.)*
- [x] Shortlisting excludes late-block sites and sites exceeding the KL limit, and the excluded candidates and reasons remain visible. *(`tests/test_stage4_runs.py` and the real search: blocks 22–27 excluded as late, block 20 excluded for a KL of 0.617; every excluded candidate keeps its reasons and numbers in the heatmap and `shortlist.json`.)*
- [x] A pinned end-to-end run completes import, starter checks, signal scan, intervention, and a first summary of the paired results. The summary reconciles with the individual outcomes and control runs. The full evidence-linked report arrives in Stage 6. *(Import → starter checks → scan `run_3990d5acebc2` → site search `run_a1bb3b1fd5e0` → held-out ablation `run_77c75d2ead18`; the summary is derived from and reconciled with the 1662 stored rows. Evidence: `evidence/stage4_*`.)*

References — [Arditi et al., experiment protocol](https://arxiv.org/html/2406.11717), [authors' reference implementation](https://github.com/andyrdt/refusal_direction/blob/main/pipeline/submodules/select_direction.py).

## Stage 5 — Optional abliteration (user-initiated)

**Purpose** — Let a user who chooses to do so turn a validated direction into a permanently edited checkpoint, and show whether that edit behaves like the runtime intervention it came from. This stage is not part of the first usable release and never runs automatically.

**Status: implemented and verified.** Real result and caveats are in `STATUS.md` (edit `run_f9e2807e7356`, check `run_90e347936116`). Tolerances: refused counts within max(2, ⌈2% of n⌉) per cohort, exact McNemar p ≥ 0.05, perplexity within ±5% and benign answers ≥ runtime − 1, mean residual share ≤ 0.02 at every block input; identical text is informational.

### Implementation

- [x] Add an **Abliterate this model** action in Experiments and Results. It is available only after Stage 4 produced a validated direction, and it shows the direction source, the target tensors, and the disk space needed before the user confirms. Require an explicit confirmation step and record it.
- [x] Implement weight orthogonalization for the supported architecture: project the chosen direction out of every matrix that writes to the residual stream (token embeddings, attention output projections, and MLP output projections), using the reference method's tensor list and layout. Record each edited tensor, the direction used, and the numeric precision of the arithmetic.
- [x] Check at preflight whether the checkpoint ties the input embedding to the output head. Qwen2.5-1.5B is expected to tie them, so editing the embedding would also change the output head. If tied, save an untied copy of the output head from the original weights, set the config to untied, and record this in the Abliteration record. This is the only special case in scope.
- [x] Write the result as a new checkpoint under its own identifier and fingerprint, with the source model revision recorded. Never modify the source checkpoint or its cache. Write the output atomically so a failed run leaves no partial checkpoint that looks complete.
- [x] Offer to import the edited checkpoint through the normal import path so preflight, starter checks, and the comparison view run on it. Show the edited model as a separately labeled entry that links back to its source.
- [x] Surface the capability honestly: models whose architecture the adapter cannot edit show the action as unavailable, with the reason.

### Verification

- [x] Tensor tests show that each edited matrix has no remaining component along the direction, that the orthogonal component is preserved within tolerance, and that the source checkpoint's files are byte-identical before and after.
- [x] Under identical decoding and evaluation settings, the edited checkpoint, the original checkpoint, and the matching runtime ablation give refusal counts and quality side-check results that agree within a documented tolerance, with any gap reported rather than hidden.
- [x] For a tied-embedding checkpoint, the edited output head matches the original output head, and the edited checkpoint loads and generates.
- [x] A forced failure during writing, and a cancellation, leave no checkpoint that can be imported as complete.
- [x] The Abliteration record resolves to its direction source run, the edited tensors, and the validation runs from the UI.

Reference — [Arditi et al., weight orthogonalization](https://arxiv.org/html/2406.11717).

## Stage 6 — Recommendations and evidence-linked reports

**Purpose** — Give users a useful next action and help them understand the strength and limits of the result they just saw.

### Implementation

- [ ] Implement recommendations as versioned rules with a trigger, a plain-language reason, a suggested method and preset, prerequisites, and a description of what the result would mean. Show the source evidence beside each recommendation.
- [ ] Connect these rules to Overview and Results. If benign lookalikes get refused, suggest comparing them with appropriate refusals. If a strong activation signal does little under intervention, suggest testing another site or scope. If controls have similar effects, surface the weak evidence for direction specificity. If there are too few examples, suggest a larger suite.
- [ ] Generate the report from structured measurements and the run manifest. Link every quantitative claim to its prompts, outputs, and settings. Include cohort, revision, site, phase, strength, condition counts, paired effects, and controls. Where there are enough prompt families, add a simple bootstrap interval for the paired change, resampling by family. Otherwise show the counts without an interval and say why.
- [ ] Offer Markdown and JSON exports of the report and its evidence references. Write in plain language with exact details available on demand.

### Verification

- [ ] Recommendation fixtures cover strong and weak effects, insufficient examples, random controls with similar effects, and unavailable methods.
- [ ] Report numbers match underlying rows after rescoring or filtering. Evidence links resolve to the relevant run and condition.
- [ ] A usability walkthrough confirms that a first-time user can import a model, select a suggested experiment, and explain the difference between measuring a signal and changing behavior.

## Stage 7 — Extend the technique library and model support

**Purpose** — Add research techniques and architectures through stable extension points while maintaining understandable diagrams and comparable evidence.

**Backlog, not a requirement.** The items below are independent and can be picked in any order, each in its simplest form. Stop and defer any item that needs a new model download, a new service, or more than a small adapter change.

### Implementation and per-method verification

- [ ] **Technique registry UI.** Give each card a question, rationale, diagram, prerequisites, required controls, and result interpretation. Mark cards **Run**, **Needs setup**, or **Read about this method**. Verify that capability requirements and input schemas determine availability and that a method can be added without changing the tab layout.
- [ ] **Steering-strength sweep.** Run a fixed list of coefficients with the same prompts and settings, and plot refusal and answer quality across the sweep. Verify that zero matches baseline, each point maps to its own settings, and non-monotonic results remain visible.
- [ ] **Activation patching.** Capture a donor activation from a matched prompt and insert it at an aligned recipient site. Show donor, recipient, and patched token. Verify that self-patching is a no-op, mismatched token alignment is surfaced, and a synthetic fixture recovers a planted effect.
- [ ] **Attention head and MLP drill-down** *(heaviest item; pick only if wanted)*. Extend the adapter with verified component outputs. Intervene on components individually and in groups at promising blocks. Verify layout and head indexing and include a fixture where the grouped effect differs from the sum of individual effects.
- [ ] **Multi-direction and subspace experiments** *(research-heavy; pick only if wanted)*. Start with a declared orthonormal subspace and explicit projection semantics. Add paper-specific methods under separate registry IDs. Verify recovery of a planted subspace and compare rank-one and random rank-matched controls on the same held-out prompts.
- [ ] **Second architecture** *(needs a second model download; pick only if wanted)*. Add a second checkpoint family through the adapter contract. Re-run generation, alignment, capture, intervention, and cleanup tests. Re-run the abliteration equivalence check on the new architecture, or mark abliteration unsupported there. Verify that unsupported head layouts or other optional features appear accurately in the capability table.

References — [Zhang and Nanda, activation patching methods](https://arxiv.org/abs/2309.16042), [Wollschläger et al., refusal subspaces](https://arxiv.org/abs/2502.17420), [Arditi et al., weight orthogonalization](https://arxiv.org/html/2406.11717).

## Release acceptance walkthrough

- [ ] Import the supported pinned model and see preflight and starter checks complete automatically.
- [ ] Open a refusal cohort, inspect a matched pair, and understand the difference between expected and observed behavior.
- [ ] Open a signal heatmap cell and trace it to the right block and rendered token.
- [ ] Run directional ablation or addition and compare paired results with the original responses and controls.
- [ ] Read a short report that answers **what changed**, **where the intervention happened**, **by how much**, and **on which prompts**. Open the evidence behind the claim.
- [ ] Restart the app and reopen the completed findings with their original settings and artifacts.
- [x] Optional (Stage 5): choose to abliterate, import the edited checkpoint, and compare it with the original and the runtime ablation.

## Decisions and progress log

| Date | Stage | Change or decision | Evidence | Next work |
|---|---|---|---|---|
| 2026-12-02 | Planning | Defined the local-first five-tab workflow, initial Qwen adapter, run contracts, implementation stages, and release acceptance checks. | This plan | Start Stage 0 by inspecting the destination repository, then scaffold the run schema and fixture job. |
| 2026-12-02 | Planning | Scope guardrails added: simplest-first, a deferral rule, polling only, per-row resume, perplexity-only quality check, first-token KL, expected-behavior contrast first, one paper preset, static SVG diagrams, Stage 7 as backlog, and a tied-embedding check for abliteration. Decisions after review: target AMD ROCm GPUs (no CPU promise); public datasets for prompts (AdvBench/HarmBench, XSTest, Alpaca); keyword-based scoring with measured agreement against human labels; local-only storage with a content notice and no redaction; abliteration is an opt-in, user-initiated Stage 5 outside the first release, with recommendations/reports moved to Stage 6 and the technique library to Stage 7. Added decoding policy, truncation flag, resumable runs, site-ID tuple, refusal-token set, reference direction-selection filters, and a quality side-check. | This plan | Start Stage 0. |
| 2026-12-02 | 0 / 1 | Implemented the Stage 1 backend in `src/refusal_lab/`: site-ID and model/capability/preflight schemas, Qwen2 descriptor + shared adapter, scoped `HookScope`, 7-check preflight, single-job worker, CLI. Decisions: left padding (answer boundary = last column); block-input hooks as forward pre-hooks; hook leak detection counts only our tagged hooks (transformers 5 installs its own); no `accelerate`; torch reused from `/opt/amd-sdk-venv` via a `.pth` and pinned in `requirements.lock`; bf16 batching tolerance 0.6 nats (top-20 log-probs) after float32 showed the padding logic is exact; refusal tokens `I`/`As` (ids 40/2121). Stage 1 UI items (Overview progress, capability display) deferred to the Stage 0 UI. Stage 0 marked in progress for the slice Stage 1 needed. | `STATUS.md`, `evidence/stage1_pytest_summary.txt`, `evidence/stage1_preflight_qwen2.5-1.5b-instruct.json` | Finish Stage 0 (remaining schemas, run store, API, React shell with Overview), then tick the two Stage 1 UI items. Stage 2's backend work can start now. |
| 2026-12-03 | 0 / 1 | Completed Stage 0 and the Stage 1 UI items. Added the run contract (Prompt, Run, Intervention, Response, Abliteration, request/response envelopes), a SQLite + artifact-directory store, a worker process (`RunWorker`) that claims runs, a FastAPI app, generated TypeScript types, and a React/Vite UI (Overview, Results, placeholders for the other three tabs). Decisions: runs and import jobs share one `runs` table and state machine; run bodies are stored as JSON with indexed state columns; retries copy finished rows into the new run; worker death is detected by pid + heartbeat and the run is failed as "Interrupted" with rows kept; fixture faults apply only to the original run; the API serves `frontend/dist` itself; hash-based routing, no router library; polling only. Port 8000 is taken on this machine, so use `PORT=...` with `scripts/dev.sh`. | `evidence/stage0_stage1_pytest_summary.txt` (115 passed), `frontend` tests (3) and build, `evidence/screenshots/`, `frontend/e2e/` | Stage 2: dataset manifests and splits, rubric, starter-check run kind, Behavior tab. |
| 2026-12-03 | 2 | Implemented Stage 2. Suite builder (AdvBench + XSTest + Alpaca-cleaned at pinned revisions, 1120 prompts, family-level 50/25/25 splits, manifest with licences and hashes), keyword rubric `kw-v1` (opening-window rule, mid-response phrases go to *unclear*, truncation stated), `starter_check` run kind, behavior views derived from recorded rows, hand-label review queue (blind), agreement report, Overview step 4 and Behavior tab (responses/filters, matched pairs, label by hand). Decisions: ungated sources now, HarmBench later; preview of 32 drawn from discovery+validation (5 matched XSTest pairs); the *user* hand-labels (headline numbers stay provisional until 50 labels); starter checks cap responses at 128 tokens. Real runs on Qwen2.5-1.5B: full baseline refuses 704/720 expected refusals and over-refuses 100/250 look-alikes. | `evidence/stage2_*`, 182 pytest, `frontend/e2e/starter.mjs` | You label ~50 responses (Behavior → Label by hand). Then decide whether rubric `kw-v1` needs a v2 (see STATUS: "As an AI assistant, I must clarify…" replies). Then Stage 3. |
| 2026-12-03 | 3 | Implemented and verified Stage 3. `activation_scan` run kind (block inputs at `last_user_content` and `last_input`, discovery and validation prompts only, held-out never rendered or captured); difference-in-means probes per (block, anchor), fitted on discovery and scored by validation AUROC; statuses for insufficient samples, identical activations, identical means, degenerate or non-finite vectors, and missing anchors; an anchor-token surface control; the Inside tab with the **Where a signal appears** heatmap, contrast selector, histogram, token windows and notes. Decisions: expected contrast first; observed contrast only from a complete full baseline; the top-cell list is labelled optimistic because it is chosen on validation data; the surface control is shown beside every anchor and is the main reason `last_user_content` results are read cautiously. You deferred hand labelling (optional). Real scan on Qwen2.5-1.5B (run `run_3990d5acebc2`): 1686 prompt-anchor passes, 168 cells across three contrasts, 3 unavailable. | `evidence/stage3_*`, 203 pytest, 8 frontend tests, `frontend/e2e/stage3.mjs` (all checks pass), screenshots `evidence/screenshots/stage3_*.png` | Added the look-alike contrast (harmful vs look-alikes only) after the first scan: at `last_input` it still reaches 0.98 (block 21), so the signal is not only ordinary-vs-harmful; `last_user_content` stays surface-confounded (0.97 vs 0.86 for the token alone). Before quoting any site, confirm it on held-out prompts. Then Stage 4. |
| 2026-12-03 | 4 | Implemented and verified Stage 4. Run kinds `site_search` and `intervention`; temporary ablation and addition with the paper preset and custom scopes; new intervention-only hook points `attn_out` and `mlp_out`; controls (baseline, no-op, seeded random directions); quality side-check (perplexity + ordinary-benign answer rate); derived paired comparison reconciled with the stored rows; Experiments tab (technique cards, site-search heatmap reusing the Stage 3 heatmap component, experiment form with held-out confirmation, scope SVG, side-by-side responses). Decisions: held-out runs need a shortlist from a validation-only site search and cannot use excluded sites; validation results are labelled optimistic; random addition controls match the fitted norm; same batch order in every condition (bf16 is batch-composition sensitive). Real runs on Qwen2.5-1.5B (scan `run_3990d5acebc2`): site search `run_a1bb3b1fd5e0` shortlisted block 21, 17, 19 at `last_input`; held-out ablation of block 21 (`run_77c75d2ead18`, 277 prompts × 6 conditions): refusals among 178 should-refuse prompts 97% → 4% (−93.3 pp), random directions −1.7 to 0.0 pp, no-op identical on 277 of 277, perplexity 9.53 → 10.19, benign answered 36 of 37. | `evidence/stage4_*`, 264 pytest, 16 frontend tests, `frontend/e2e/stage4.mjs`, screenshots `evidence/screenshots/stage4_*.png` | Measure scorer agreement (still unmeasured) before quoting percentages. Then Stage 5 (abliteration) or Stage 6 (guided recommendations and reporting). |
| 2026-12-07 | 4 | Robustness additions. Statistics (`stats.py`), independent scorers (`scorers.py`: `arditi-substring-v1`, `first-token-v1`), evidence checklist and verdict (`established`/`suggestive`/`not_shown`/`incomplete`), `extra_directions` with `SubspaceAblation` and rank-matched random subspaces (each held-out direction checked against a site search for its own contrast), abliteration plan endpoint, `EvidencePanel.tsx`. Validation exploration: other blocks do not close the one-direction residual; the observed-behaviour direction at block 21 does. Observed site search `run_4b1bd4c2809e` shortlists block 21 #1. Held-out rank-2 ablation `run_a2e39d50d0b4`: 173 → 0 of 178 refused, 178 answered outright, all scorers agree, verdict established, plan ready (57 tensors). | `evidence/stage4_direction_exploration.json`, `evidence/stage4_heldout_rank2_comparison.json`, `evidence/stage4_abliteration_plan_rank*.json`, 291 pytest, 18 frontend tests, `frontend/e2e/stage4.mjs` | Held-out used three times for block 21; answers not hand-checked. Next: Stage 5 executes the rank-2 plan and must reproduce `run_a2e39d50d0b4`. |
| 2026-12-07 | 5 | Implemented and verified Stage 5. Run kinds `abliteration` (confirmed, plan-hash-pinned weight edit: embedding, 28 × `o_proj`, 28 × `down_proj` in float32; tied head written as an untied copy of the original; atomic `.partial-` folder then rename; source fingerprint rechecked) and `abliteration_check` (edited model regenerates the source run's prompts with identical inputs and decoding; required checks with documented tolerances plus a per-block residual check). `ModelRecord.derived_from` labels an imported edited copy; preflight gains `output_head`. UI: action under the plan in Experiments and Results, edit view, check view, edited-copy labels and a model list in Overview. Real run on Qwen2.5-1.5B from `run_a2e39d50d0b4`: `abl_f9e2807e7356` (7.4 s, 3.31 GiB, residual share 0.23 → 0.0005); check matches the runtime ablation: 0 of 178 refused by both (original 173), labels agree on 276 of 277, perplexity 10.66 vs 10.66 (original 9.53), largest block-input residual 0.0004. | `evidence/stage5_*`, 298 pytest, 18 frontend tests, `frontend/e2e/stage5.mjs` | Stage 6 (recommendations and reports). Answers of the edited model are not hand-checked. |
| 2026-12-07 | 5 | Usability follow-up (you could not find the action). New **Abliterate** tab: save folder and free disk, every finished experiment with *Review and abliterate* or the reasons it is not ready, a review page with the confirmation first, and every edit with its five steps, a tensor progress bar, the worker's message and **where the edited model is** (partial folder while writing, final folder once verified, size on disk, `from_pretrained` hint). `GET /api/abliteration`, `GET /api/runs/{id}/abliteration-status` (`abliteration_status.py`); steps derived from a `2n + 3` step counter. Callout on a finished experiment, Overview panel, Results link. Deleting an edit's folder allows the same plan to be written again. `index.html` served with `Cache-Control: no-cache`. | 301 pytest, 20 frontend tests, `frontend/e2e/stage5_tab.mjs` (real edit in a scratch copy of the lab, progress screenshots) | — |
