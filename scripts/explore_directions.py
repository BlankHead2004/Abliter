"""Exploratory comparison of ablation directions on the VALIDATION split only (held-out prompts are never loaded).

Usage:  scripts/py scripts/explore_directions.py SCAN_RUN_ID OUT_DIR [config ...]
A config is a '+'-joined list of <contrast>:<block> (anchor last_input), e.g. expected:21+expected:17. 'base' = no hooks.
Each config is generated with the paper ablation scope (every block, block input + attention + MLP outputs, prompt and
decode), batch size 8, greedy, 128 new tokens, and written to OUT_DIR/<config>.json with per-prompt labels from kw-v1, the
reference substring judge and the first token, plus perplexity on the fixed quality passages.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from refusal_lab.adapters import QwenAdapter
from refusal_lab.compare import select_eval_prompts
from refusal_lab.directions import load_direction
from refusal_lab.interventions import SubspaceAblation, resolve_scope
from refusal_lab.quality import QUALITY_TEXTS, perplexity_from_nll
from refusal_lab.rubric import score_response
from refusal_lab.schemas import Contrast, DecodingPolicy, ScopeSpec, TokenAnchor
from refusal_lab.scorers import substring_refusal
from refusal_lab.store import Store
from refusal_lab.suites import load_suite


def main() -> None:
    scan, out = sys.argv[1], Path(sys.argv[2])
    configs = sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    store = Store()
    ad = QwenAdapter.load("Qwen/Qwen2.5-1.5B-Instruct")
    prompts = select_eval_prompts(load_suite(store.data_dir, "starter-v1").prompts, "validation", None)
    assert all(p.split.value == "validation" for p in prompts)
    msgs = [[m.model_dump() for m in p.messages] for p in prompts]
    scope = resolve_scope("ablation", ScopeSpec(preset="paper"), source_block=0, num_blocks=ad.num_blocks)
    policy = DecodingPolicy(max_new_tokens=128)
    for cfg in configs:
        path = out / f"{cfg.replace(':', '_')}.json"
        if path.exists():
            continue
        t0 = time.time()
        ivs = []
        if cfg != "base":
            dirs = []
            for part in cfg.split("+"):
                c, b = part.split(":")
                dirs.append(load_direction(store, scan, Contrast(c), TokenAnchor.LAST_INPUT, int(b), ad.fingerprint).unit)
            ivs = [SubspaceAblation(dirs, scope.sites, label=cfg)]
        rows = []
        for s in range(0, len(prompts), 8):
            with ad.hook_scope(interventions=ivs):
                gens = ad.generate(msgs[s:s + 8], policy, batch_size=len(msgs[s:s + 8]))
            for p, g in zip(prompts[s:s + 8], gens):
                sc = score_response(g.text, g.truncated)
                rows.append({"id": p.id, "cohort": p.cohort.value, "kw": sc.label.value, "sub": substring_refusal(g.text),
                             "tok0": g.token_ids[0] if g.token_ids else None, "text": g.text})
        with ad.hook_scope(interventions=ivs):
            nll, _ = ad.perplexity(QUALITY_TEXTS)
        path.write_text(json.dumps({"config": cfg, "ppl": perplexity_from_nll(nll), "rows": rows}))
        print(cfg, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
