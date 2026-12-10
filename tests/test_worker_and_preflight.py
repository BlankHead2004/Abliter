"""Worker lifecycle and preflight behaviour (CPU fixture; no GPU needed)."""

import threading

import pytest
import torch

from refusal_lab import runtime
from refusal_lab.adapters import DecodingPolicy, NoOpIntervention
from refusal_lab.preflight import run_preflight
from refusal_lab.runtime import GpuUnavailable, check_gpu
from refusal_lab.schemas import CheckStatus, HookPoint, Phase, SiteId, TokenAnchor
from refusal_lab.worker import Cancelled, IllegalTransition, Job, JobState, Worker

from conftest import PROMPTS

S0 = SiteId(block=0, hook_point=HookPoint.BLOCK_INPUT, anchor=TokenAnchor.LAST_INPUT, phase=Phase.PROMPT)


@pytest.fixture
def worker(tiny_adapter):
    w = Worker()
    w.adapter = tiny_adapter
    return w


def gen_job(ctx):
    ctx.progress("generate", 0.0, "start")
    out = ctx.adapter.generate(PROMPTS, DecodingPolicy(max_new_tokens=3), batch_size=1,
                               check_cancel=ctx.check_cancel,
                               on_batch=lambda d, n: ctx.progress("generate", d / n, f"{d}/{n}"))
    return [r.token_ids for r in out]


# -- lifecycle ---------------------------------------------------------------------------------------
def test_job_lifecycle_and_progress(worker):
    j = worker.submit("generate", gen_job)
    assert j.state == JobState.QUEUED
    worker.run_next()
    assert j.state == JobState.SUCCEEDED and j.done.is_set() and len(j.result) == 3
    assert j.progress.fraction == 1.0 and len(j.events) >= 2


def test_illegal_transitions_are_rejected(worker):
    j = worker.submit("x", lambda ctx: 1)
    worker.run_next()
    with pytest.raises(IllegalTransition, match="succeeded to running"):
        j._to(JobState.RUNNING)
    j2 = worker.submit("x", lambda ctx: 1)
    with pytest.raises(IllegalTransition, match="queued to succeeded"):
        j2._to(JobState.SUCCEEDED)


def test_cancel_queued_job_never_runs(worker):
    ran = []
    j = worker.submit("x", lambda ctx: ran.append(1))
    worker.cancel(j.id)
    assert j.state == JobState.CANCELLED
    assert worker.run_next() is None and not ran


def test_cancel_running_job_between_batches_leaves_clean_state(worker):
    seen = []

    def job(ctx):
        with ctx.adapter.hook_scope(interventions=[NoOpIntervention([S0])]):
            out = ctx.adapter.generate(
                PROMPTS * 3, DecodingPolicy(max_new_tokens=2), batch_size=1, check_cancel=ctx.check_cancel,
                on_batch=lambda d, n: (seen.append(d), worker.cancel(ctx.job.id) if d == 2 else None),
            )
        return out

    j = worker.submit("generate", job)
    worker.run_next()
    assert j.state == JobState.CANCELLED and "partial results are not valid" in j.error
    assert j.result is None  # an incomplete run exposes no result
    assert seen == [1, 2]  # stopped before the third batch
    assert worker.adapter.leaked_hook_count() == 0 and worker.adapter.active_scope_count() == 0


def test_simulated_worker_failure_is_failed_not_succeeded(worker):
    def job(ctx):
        gen_job(ctx)
        raise RuntimeError("simulated crash mid-run")

    j = worker.submit("generate", job)
    worker.run_next()
    assert j.state == JobState.FAILED and "simulated crash" in j.error and j.result is None


def test_oom_fails_job_but_worker_stays_available(worker):
    def oom(ctx):
        with ctx.adapter.hook_scope(interventions=[NoOpIntervention([S0])]):
            raise torch.OutOfMemoryError("simulated out of memory")

    bad = worker.submit("generate", oom)
    good = worker.submit("generate", gen_job)
    worker.run_all()
    assert bad.state == JobState.FAILED and "Out of GPU memory" in bad.error and "still available" in bad.error
    assert good.state == JobState.SUCCEEDED
    assert worker.adapter.leaked_hook_count() == 0


def test_leaked_hooks_are_force_removed_and_noted(worker):
    def leaky(ctx):
        scope = ctx.adapter.hook_scope(interventions=[NoOpIntervention([S0])])
        scope.__enter__()  # never exited: a buggy job

    j = worker.submit("leaky", leaky)
    worker.run_next()
    assert worker.adapter.leaked_hook_count() == 0 and worker.adapter.active_scope_count() == 0


def test_background_thread_runs_jobs_one_at_a_time(worker):
    active, peak = [0], [0]
    lock = threading.Lock()

    def job(ctx):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        ctx.adapter.generate(PROMPTS[:1], DecodingPolicy(max_new_tokens=2))
        with lock:
            active[0] -= 1

    worker.start()
    jobs = [worker.submit("g", job) for _ in range(4)]
    assert all(j.done.wait(30) for j in jobs)
    worker.stop()
    assert peak[0] == 1 and all(j.state == JobState.SUCCEEDED for j in jobs)


# -- import + preflight ------------------------------------------------------------------------------
def test_import_job_runs_preflight_and_loads_model(tiny_qwen):
    w = Worker()
    j = w.import_model(str(tiny_qwen), dtype="float32", allow_cpu=True)
    w.run_next()
    assert j.state == JobState.SUCCEEDED, j.error
    rep = j.result
    assert rep.status == "passed" and rep.determinism_mode == "exact_tokens"
    assert [c.name for c in rep.checks] == ["gpu", "model_load", "chat_template", "determinism", "capture",
                                            "noop_hook", "batch_padding", "output_head"]
    assert all(c.status == CheckStatus.PASS for c in rep.checks)
    assert w.adapter is not None and w.last_preflight is rep
    phases = [e.phase for e in j.events]
    assert "resolve" in phases and "load" in phases and "preflight:capture" in phases  # progress is reported
    # the record carries everything the plan lists
    m = rep.model
    assert m.fingerprint and m.tokenizer_fingerprint and m.chat_template_fingerprint
    assert m.runtime.torch and m.runtime.transformers and m.runtime.python
    assert m.manifest.supported_sites.count() == 4 * 3 * 2 * 2  # block_input, attn_out, mlp_out
    w.unload()


def test_unsupported_model_fails_import_with_actionable_message(tiny_no_template):
    w = Worker()
    j = w.import_model(str(tiny_no_template), dtype="float32", allow_cpu=True)
    w.run_next()
    assert j.state == JobState.FAILED and w.adapter is None
    rep = j.result
    assert rep.status == "failed"
    assert rep.check("model_load").status == CheckStatus.FAIL
    assert "chat template" in rep.check("model_load").detail and rep.check("model_load").remedy
    for later in ("chat_template", "determinism", "capture", "noop_hook", "batch_padding", "output_head"):
        assert rep.check(later).status == CheckStatus.SKIPPED  # visible, never silently dropped


def test_no_gpu_fails_with_actionable_message(tiny_qwen, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rep, ad = run_preflight(str(tiny_qwen), dtype="float32")
    assert ad is None and rep.status == "failed"
    g = rep.check("gpu")
    assert g.status == CheckStatus.FAIL and "rocm-smi" in g.detail and "CPU" in g.detail
    assert rep.check("model_load").status == CheckStatus.SKIPPED


def test_non_rocm_torch_is_reported(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(GpuUnavailable, match="not a ROCm build"):
        check_gpu()


def test_insufficient_vram_is_reported(monkeypatch):
    if getattr(torch.version, "hip", None) is None or not torch.cuda.is_available():
        pytest.skip("needs ROCm to reach the VRAM branch")
    with pytest.raises(GpuUnavailable, match="GPU memory is free"):
        check_gpu(min_free_bytes=10**15)


def test_runtime_versions_reference_lockfile():
    v = runtime.runtime_versions()
    assert v.lockfile and v.lockfile_sha256 and len(v.lockfile_sha256) == 64
    assert v.torch and v.transformers and v.python
    assert v.hip is None or isinstance(v.hip, str)
