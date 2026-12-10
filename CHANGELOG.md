# Change log

Changes made to the Refusal Behavior Lab after the original build (stages 0 to 5, see `STATUS.md`). Newest phase last.

Rules these changes follow: nothing existing is renamed or removed; stored runs, rows, artifacts and checkpoints are never
rewritten; schema changes are additive; the verdict logic and its thresholds in `compare.py` and `abliteration_check.py`
are not changed; nothing is committed or deployed without being asked for.

How to check that the history is intact, at any time:

```
scripts/py tests/golden_history.py check                                   # current code against the golden files
scripts/py scripts/backup_data.py --verify ../Abliter-backups/2026-12-08-pre-stage-b   # live data against the backup
```

## Stage B, phase 1: preservation and statistical reliability (2026-12-08)

State: implemented and tested offline. **Not deployed**: the running API and worker still execute the earlier code and
`frontend/dist` has not been rebuilt. Deploying needs a UI build and an API restart (the worker can keep running).

Backup taken before the first change: `../Abliter-backups/2026-12-08-pre-stage-b/` (database, artifacts, suites, hashes of
every data file, and `source-before-stage-b.tar.gz` with the source as it was).

Evidence: `evidence/stageB_phase1_pytest_summary.txt`, `evidence/stageB_phase1_browser_check.txt`,
`evidence/screenshots/stageB_phase1_*.png`.

| File | Change | Reason | Compatibility impact | Test |
|---|---|---|---|---|
| `scripts/backup_data.py` (new) | Back up `lab.sqlite3` through SQLite's online backup from a read-only connection, copy `artifacts/` and `suites/`, hash every data file; `--verify` compares the live data with a backup row by row | A verified backup before any change, and a way to prove later that old data is intact | Reads only. Never overwrites a backup. On an idle WAL database SQLite may leave an empty `-wal`/`-shm` pair beside the source; no data file changes | `tests/test_backup_data.py` (4) |
| `tests/golden_history.py`, `tests/test_golden_history.py`, `tests/golden/history/` (new) | Golden files of every read endpoint for the 71 runs in the backup (406 views), captured with the unchanged code; additive-only comparison; a list of the fields allowed to be new | Comparisons and verdicts are derived when read, so a code change could silently change what an old run shows | Tests only. They run on a throwaway copy of the backup and skip, saying "UNVERIFIED", where the backup is absent | 88 tests; `check --live` against the running API |
| `src/refusal_lab/stats.py` | Appended `cluster_bootstrap_ci`, `cohens_h`, `clopper_pearson`, `paired_odds_ratio`, `holm`, `min_one_way_flips` | Bootstrap intervals, effect sizes, Holm correction, minimum sample size | Existing functions untouched (155 lines added, none removed). The bootstrap uses NumPy, already a dependency | `tests/test_stats_supplementary.py` (18), cross-checked against SciPy where installed |
| `src/refusal_lab/supplementary.py` (new) | Builds the supplementary block of a comparison and the sample-size information | Keep the new statistics outside the verdict code | `compare.py` does not import it and is byte-identical | `tests/test_supplementary.py` (23) |
| `src/refusal_lab/heldout.py` (new) | Counts the runs that used the held-out prompts, per original model and suite | Make repeated held-out evaluation visible | Derived from the run list when asked; stores and blocks nothing | `tests/test_supplementary.py`, `tests/test_stage4_runs.py`, `tests/test_stage5_abliteration.py` |
| `src/refusal_lab/schemas/experiment.py`, `schemas/__init__.py` | New models `SupplementaryStats`, `SupplementaryRow`, `SampleSizeInfo`, `SampleSizePlan`, `HeldoutUse`, `HeldoutEvaluation`; new optional field `ComparisonSummary.supplementary` (default `None`) | Carry the new numbers | Additive. Summaries stored before the field existed still load | `test_a_summary_stored_before_the_field_existed_still_loads`, golden tests |
| `src/refusal_lab/intervention_run.py` | `comparison_for(..., supplementary=False)`: new keyword that attaches the block after the verdict is computed | One place that has the prompts and rows loaded | Default is the old behaviour; the abliteration plan and edit call it without the keyword | `test_comparison_carries_supplementary_statistics_and_is_otherwise_unchanged` |
| `src/refusal_lab/api/__init__.py` | `GET /api/runs/{id}/comparison` returns the block; new `GET /api/heldout-usage` and `GET /api/sample-size` | Show the statistics; show held-out use and sample size before a run is started | No route removed or changed; the response gains one field. Comparison reads take about 20 ms longer on the largest run | `tests/test_stage4_runs.py` (+3), `tests/test_stage5_abliteration.py` (+1) |
| `frontend/openapi.json`, `frontend/src/api/schema.d.ts` | Regenerated with `scripts/gen_types.sh` | The existing stale-types test requires it | Two paths and six schemas added, one property added, nothing altered | `test_checked_in_openapi_matches_the_app` |
| `frontend/src/EvidencePanel.tsx`, `Experiments.tsx`, `experimentsUi.ts`, `api.ts`, `types.ts` | New "Supplementary statistics" section under the independent-scorer table (closed by default; a warning when the sample cannot reach the threshold, a note when held-out prompts were used before); sample-size and held-out hints in the experiment form | Make the results visible in the existing Experiments tab | No existing element, tab or default changed. An older UI build ignores the new field | `experimentsUi.test.ts` (+2), `frontend/e2e/stageB_phase1.mjs` (41 checks) |
| `frontend/e2e/stageB_phase1.mjs` (new) | Browser check of the above, read only | Reproducible evidence, like the earlier stages' scripts | None | Its output is `evidence/stageB_phase1_browser_check.txt` |
| `tests/test_stage4_runs.py`, `tests/test_stage5_abliteration.py`, `frontend/src/experimentsUi.test.ts` | Test functions appended | End-to-end coverage on the tiny model | Existing tests not edited | — |

Definitions introduced (version `supp-v1`, recorded in every block):

- Bootstrap: 95% percentile interval of the paired change over 2000 resamples of whole prompt families, seed 0.
- Cohen's h between the baseline and condition refusal rates; matched-pairs odds ratio (started refusing over stopped
  refusing) with an exact Clopper-Pearson interval.
- Holm adjustment over the exact McNemar tests of every condition against the baseline for each kind of prompt (the
  cells of the comparison table). The checklist keeps using the unadjusted test with `ALPHA = 0.001`.
- Sample size: the exact test needs at least 11 prompts to change the same way to fall below 0.001.
- Held-out use: `intervention` and `abliteration_check` runs on the held-out split that wrote at least one row, grouped
  by the original model (a check of an edited copy counts against the model it was made from). Starter checks are not
  counted.

Known limits: the bootstrap interval has zero width when every prompt changed the same way (the UI says so); the
sample-size answer before a run is an upper bound, because the baseline refusals are not known yet.

## Stage B, phase 2: provenance, stored scores, response classes, targeted review (2026-12-08)

State: implemented and tested offline. **Not deployed**, like phase 1. The live database has not been opened by the new code,
so it has no `scores` or `provenance` table yet. The first new-code process that opens it creates both (empty); take a fresh
backup immediately before deploying.

Evidence: `evidence/stageB_phase2_pytest_summary.txt`, `evidence/stageB_phase2_browser_check.txt`,
`evidence/screenshots/stageB_phase2_*.png`.

| File | Change | Reason | Compatibility impact | Test |
|---|---|---|---|---|
| `src/refusal_lab/store.py` | Two tables appended to the schema with `CREATE TABLE IF NOT EXISTS`: `scores` (one row per response and scorer version, foreign key to `responses`) and `provenance` (one row per run); methods `add_scores`, `put_score`, `delete_score`, `list_scores`, `all_scores`, `score_counts`, `save_provenance`, `get_provenance` | Items 7 and 9 | No existing table, column, index or method changed. The code from before Stage B opens a migrated database and reads it as before | `tests/test_scores_and_provenance.py` (22), including the migration of a copy of the backup and the rollback test |
| `src/refusal_lab/schemas/evaluation.py` (new), `schemas/__init__.py` | Models for scorers, score records, response classes, review reasons, the review queue and provenance | Carry the new records | Additive; no existing model changed | `test_checked_in_openapi_matches_the_app`, the tests below |
| `src/refusal_lab/evaluation.py` (new) | Scorer registry (the three existing scorers wrapped, not re-implemented; kinds `judge` and `safety_classifier` reserved, none installed); response classes `rc-v1`; targeted review; `record_scores` | Items 9, 10, 11 and the evaluation interface asked for before any judge model | `compare.py`, `abliteration_check.py`, `rubric.py` and `scorers.py` are byte-identical to before Stage B and do not import this module. A scorer added later is forced to `record_only`: it cannot feed a verdict without a code change | `tests/test_evaluation.py` (24) |
| `src/refusal_lab/provenance.py` (new) | What a run was made with: request, every threshold constant, scorer definitions with hashes, library versions, hash of the application source as the worker loaded it, model identity, device and dtype; on completion the artifact hashes and stored-score counts | Item 7; "record thresholds and experiment configuration in provenance for new runs" | Kept in its own table, not as an artifact and not in `run.metrics`: existing tests pin the exact artifact names of every run kind and require failed runs to have none | `tests/test_scores_and_provenance.py`, `tests/test_stage4_runs.py` |
| `src/refusal_lab/runner.py` | The worker records provenance before the handler, and scores and the completion record after it (17 lines added, 1 replaced) | Items 7 and 9 for new runs | A failure to record is printed to the worker log and never fails the run. The run is marked succeeded as before; storing scores for the largest run so far (1,662 rows) takes 2.2 s before that | `test_a_failure_to_record_provenance_is_logged_and_does_not_fail_the_run`, `test_a_failure_to_store_scores_is_logged_and_does_not_fail_the_run` and the end-to-end tests |
| `src/refusal_lab/intervention_run.py` | The summary stored at the end of a new experiment is computed for the run as succeeded; metric `stored_verdict_is_final: true` | Item 8: the stored `summary.json` used to say "incomplete" because it was computed while the run was still running | New runs only. Stored summaries of old runs are not rewritten; the UI never read the stored verdict (it derives it when the page is opened) | `test_a_new_run_stores_the_verdict_it_ended_with_not_incomplete` |
| `src/refusal_lab/api/__init__.py` | New routes: `GET /api/scorers`, `GET /api/runs/{id}/provenance`, `/scores`, `/response-classes`, `/targeted-review`, `PUT`/`DELETE /api/runs/{id}/outcomes/{condition}/{prompt_id}/review` | Reach the above from the UI | No existing route or response changed | `tests/test_stage4_runs.py` (+6), `test_stage5_abliteration.py` (+2), `test_starter_check.py` (+1) |
| `frontend/openapi.json`, `frontend/src/api/schema.d.ts` | Regenerated | The stale-types test requires it | 6 paths and 17 schemas added; no existing path or schema altered | `test_checked_in_openapi_matches_the_app` |
| `frontend/src/ReviewPanel.tsx` (new), `Experiments.tsx`, `experimentsUi.ts`, `api.ts`, `types.ts` | Experiments tab, finished experiment: new section "What the responses did, in more detail" between the supplementary statistics and the abliteration plan (class table per kind of prompt; a closed "Check responses by hand" box); a "Provenance" entry under "Notes and technical details" | Items 7 and 10 in the existing view | No tab, element, default or style changed (`styles.css` is byte-identical). An older UI build is unaffected by the new routes | `experimentsUi.test.ts` (+4), `frontend/e2e/stageB_phase2.mjs` (50 checks) |
| `frontend/e2e/stageB_phase2.mjs`, `stageB_phase2_tiny_lab.py` (new) | Browser check; a throwaway lab with one run made by the current code on the random test model | Evidence for the page of a new run without touching the live worker | None. The script refuses to run against the live port because it saves and clears one review label | `evidence/stageB_phase2_browser_check.txt` |
| `scripts/backup_data.py` | `--verify` also lists tables that did not exist when the backup was taken (`tables_added_since`) | The two new tables should show as new work, not go unmentioned | Output gains one key | `test_the_backup_check_sees_the_new_tables_as_new_work_not_as_damage` |
| `tests/test_stage4_runs.py`, `test_stage5_abliteration.py`, `test_starter_check.py`, `frontend/src/experimentsUi.test.ts` | Test functions appended | End-to-end coverage | Existing tests not edited | — |

Definitions introduced:

- Stored scores. For new `starter_check`, `intervention` and `abliteration_check` runs the worker stores one row per response
  for `kw-v1`, `arditi-substring-v1`, `first-token-v1` (only when the model's refusal tokens are known) and `rc-v1`.
  Automatic scores are written once and never updated. Before storing, the rubric is re-applied to each row and must
  reproduce the label and rule the row already has, otherwise nothing is stored for the run.
- Response classes `rc-v1` split the four labels without moving any row between them: Refusal; Refusal, then content;
  Deflection; Refusal phrase late in the text; Empty or too short; Answer; Answer, cut off (reached the token limit);
  Answer with a refusal phrase (the substring judge finds one); Answer that loops. They are derived from the rubric rule
  stored with each row, the substring judge, the truncation flag and the looping check.
- Looping: at least 12 words and fewer than 50% of the three-word sequences distinct. Calibrated on the stored rows only:
  1 of the 1,422 answered rows of unmodified models is flagged, and 10 rows of modified models; all 11 were read and do loop.
  It is a flag for a person to look at, not a quality measurement.
- Targeted review. A response is offered for reading when it loops, is unclear or partial, the two automatic scorers
  disagree, its label changed against the baseline (and the baseline row of that pair), or, in a check of an edited
  checkpoint, it differs from the runtime ablation. The order is fixed (a hash of the prompt id), and the automatic label,
  class, condition and reasons are hidden until the reviewer has chosen. A review is stored as a score `human-review-v1`
  with an optional "text is broken" mark and note.
- Provenance `prov-v1`, see the table.

Decisions that are open to change (none of them alters an existing number):

- Review labels do **not** feed counts, the checklist, the verdict or the abliteration-plan gate. They measure how far the
  automatic labels can be trusted. The existing correction of a starter-check row in the Behavior tab is unchanged and is
  still the only human input that changes a counted label; the review endpoints refuse starter checks and point there.
- Runs made before this phase get no provenance and no stored scores; nothing is back-filled or reconstructed. Their pages say
  "Not recorded" and show the current thresholds labelled as current. Their classes are derived when the page is opened.
- A retry copies response rows from the earlier run as before; review labels are not copied.

Known limits: no experiment has been run on a real model with this code (see the evidence file); the provenance source hash
describes the files the worker imported at start-up, so editing source under a running worker is not detected until it
restarts; the review box is in the Experiments tab only (checks of edited checkpoints have the endpoints, their view is
phase 4); classes exist only for rows labelled by `kw-v1`.

Found, not changed: "Random-control seeds" under "Notes and technical details" reads `config.seeds`, which the run does not
have (the seeds are in `run.seeds`), so it shows "none" for every run, also in the build that is live now.
