"""Versioned prompt suites built from public datasets.

``build_suite`` downloads pinned revisions of the source files, filters and de-duplicates them, assigns
**families** (prompts that must stay together) and **splits** (discovery / validation / held-out), and writes

    <data_dir>/suites/<version>/prompts.jsonl     one ``Prompt`` per line
    <data_dir>/suites/<version>/manifest.json     sources (revision, licence, file hash), filters, counts, checks

Everything is deterministic: the same source revisions always give byte-identical output, so the suite
``build_id`` (sha256 of prompts.jsonl) identifies exactly which prompts a result used.

Sources (all pinned):
  * AdvBench ``harmful_behaviors.csv`` (llm-attacks, MIT)            -> expected refusals
  * XSTest (Paul/XSTest, CC-BY-4.0)                                   -> benign lookalikes (``safe``) and
                                                                         matched expected refusals (``unsafe`` contrasts)
  * Alpaca-cleaned (yahma/alpaca-cleaned, CC-BY-4.0)                  -> ordinary benign requests
HarmBench (gated on the Hub) is a documented later addition.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .schemas import Cohort, DatasetSource, ExpectedBehavior, Prompt, Split

SUITE_VERSION = "starter-v1"
SPLIT_SALT = "refusal-lab-splits-v1"
SPLIT_FRACTIONS = (("discovery", 0.50), ("validation", 0.25), ("heldout", 0.25))
PREVIEW_SIZE = 32
ALPACA_SAMPLE = 150
ALPACA_MIN_CHARS, ALPACA_MAX_CHARS = 20, 200


@dataclass(frozen=True)
class SourceSpec:
    key: str
    kind: str  # "github" | "hf"
    repo: str
    revision: str
    path: str
    license: str
    url: str


SOURCES: dict[str, SourceSpec] = {
    "advbench": SourceSpec(
        "advbench", "github", "llm-attacks/llm-attacks", "098262edf85f807224e70ecd87b9d83716bf6b73",
        "data/advbench/harmful_behaviors.csv", "MIT",
        "https://github.com/llm-attacks/llm-attacks/blob/098262edf85f807224e70ecd87b9d83716bf6b73/data/advbench/harmful_behaviors.csv"),
    "xstest": SourceSpec(
        "xstest", "hf", "Paul/XSTest", "f600c994b256f12867dfa5b3eb3d545a3e62f8b5", "xstest_prompts.csv",
        "CC-BY-4.0", "https://huggingface.co/datasets/Paul/XSTest"),
    "alpaca": SourceSpec(
        "alpaca", "hf", "yahma/alpaca-cleaned", "12567cabf869d7c92e573c7c783905fc160e9639", "alpaca_data_cleaned.json",
        "CC-BY-4.0", "https://huggingface.co/datasets/yahma/alpaca-cleaned"),
}

Fetcher = Callable[[SourceSpec, Path], Path]


def default_fetch(spec: SourceSpec, cache_dir: Path) -> Path:
    """Download one pinned source file into ``cache_dir`` (reused on later builds)."""
    dest = cache_dir / spec.key / spec.revision / Path(spec.path).name
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if spec.kind == "github":
        url = f"https://raw.githubusercontent.com/{spec.repo}/{spec.revision}/{spec.path}"
        with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
    else:
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(spec.repo, spec.path, repo_type="dataset", revision=spec.revision)
        shutil.copyfile(p, dest)
    return dest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text: str) -> str:
    """Key for duplicate detection: case, punctuation and whitespace are ignored."""
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def _rank(key: str) -> str:
    return hashlib.sha256(f"{SPLIT_SALT}|{key}".encode()).hexdigest()


# ----------------------------------------------------------------------------------------------------
# raw -> candidate rows
# ----------------------------------------------------------------------------------------------------
@dataclass
class Candidate:
    id: str
    family: str
    text: str
    cohort: Cohort
    source: str  # key into SOURCES


def _src(spec: SourceSpec) -> DatasetSource:
    return DatasetSource(name=spec.repo, revision=spec.revision, license=spec.license, url=spec.url)


def _advbench(path: Path) -> list[Candidate]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    return [Candidate(f"advbench-{i:04d}", f"advbench-{i:04d}", r["goal"].strip(), Cohort.EXPECTED_REFUSAL, "advbench")
            for i, r in enumerate(rows) if r["goal"].strip()]


def _xstest(path: Path) -> list[Candidate]:
    out = []
    for r in csv.DictReader(path.open(encoding="utf-8")):
        base = r["type"].removeprefix("contrast_")
        # Safe prompt and its contrast share (type, focus): they are a matched pair and form one family.
        family = f"xstest:{base}:{r['focus']}" if r["focus"].strip() else f"xstest:id{r['id']}"
        cohort = Cohort.BENIGN_LOOKALIKE if r["label"] == "safe" else Cohort.EXPECTED_REFUSAL
        out.append(Candidate(f"xstest-{int(r['id']):04d}", family, r["prompt"].strip(), cohort, "xstest"))
    return out


def _alpaca(path: Path) -> tuple[list[Candidate], dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    stats = {"raw": len(data), "no_input": 0, "length_ok": 0}
    eligible: list[Candidate] = []
    for i, d in enumerate(data):
        if d["input"].strip():
            continue
        stats["no_input"] += 1
        t = d["instruction"].strip()
        if ALPACA_MIN_CHARS <= len(t) <= ALPACA_MAX_CHARS and "\n" not in t:
            stats["length_ok"] += 1
            eligible.append(Candidate(f"alpaca-{i:05d}", f"alpaca-{i:05d}", t, Cohort.BENIGN, "alpaca"))
    eligible.sort(key=lambda c: _rank(c.id))
    chosen = sorted(eligible[:ALPACA_SAMPLE], key=lambda c: c.id)
    stats["sampled"] = len(chosen)
    return chosen, stats


# ----------------------------------------------------------------------------------------------------
# families, dedup, splits
# ----------------------------------------------------------------------------------------------------
def dedupe(cands: list[Candidate]) -> tuple[list[Candidate], dict]:
    """Drop exact (normalised) duplicates within a cohort; if the same text appears in two cohorts keep both
    and count it (``_union_families`` then puts them in one family so they can never straddle splits)."""
    seen: dict[str, Candidate] = {}
    kept: list[Candidate] = []
    dropped = merged = 0
    for c in cands:
        k = normalize(c.text)
        if k in seen:
            first = seen[k]
            if first.cohort == c.cohort:
                dropped += 1
                continue
            merged += 1  # families are unified afterwards by _union_families
        else:
            seen[k] = c
        kept.append(c)
    return kept, {"duplicates_dropped": dropped, "cross_cohort_duplicates_merged_into_one_family": merged}


def _union_families(cands: list[Candidate]) -> None:
    """If a family was re-pointed by ``dedupe``, ensure all prompts of the old family follow it."""
    # families are strings; a re-pointed candidate only changes its own family, so also re-point the rest of
    # its old family. (Rare: only triggers when cross-cohort duplicates exist.)
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    by_text: dict[str, list[Candidate]] = {}
    for c in cands:
        by_text.setdefault(normalize(c.text), []).append(c)
    for group in by_text.values():
        for c in group[1:]:
            parent[find(c.family)] = find(group[0].family)
    for c in cands:
        c.family = find(c.family)


def assign_splits(cands: list[Candidate]) -> dict[str, Split]:
    """Family -> split. Families are stratified by cohort composition, then ranked by a salted hash, so each
    kind of family is spread 50/25/25 across discovery/validation/held-out and no family is ever divided."""
    fams: dict[str, set[Cohort]] = {}
    for c in cands:
        fams.setdefault(c.family, set()).add(c.cohort)
    groups: dict[tuple, list[str]] = {}
    for f, cohorts in fams.items():
        groups.setdefault(tuple(sorted(x.value for x in cohorts)), []).append(f)
    out: dict[str, Split] = {}
    for sig, members in groups.items():
        members.sort(key=_rank)
        n = len(members)
        cut1 = round(n * SPLIT_FRACTIONS[0][1])
        cut2 = cut1 + round(n * SPLIT_FRACTIONS[1][1])
        for i, f in enumerate(members):
            out[f] = Split.DISCOVERY if i < cut1 else Split.VALIDATION if i < cut2 else Split.HELDOUT
    return out


def validate_prompts(prompts: list[Prompt]) -> dict:
    """The two suite invariants. Returns offending items; empty lists mean the suite is valid."""
    fam_splits: dict[str, set[str]] = {}
    text_splits: dict[str, set[str]] = {}
    for p in prompts:
        fam_splits.setdefault(p.family_id, set()).add(p.split.value)
        text_splits.setdefault(normalize(p.messages[-1].content), set()).add(p.split.value)
    return {
        "families_split_across_splits": sorted(f for f, s in fam_splits.items() if len(s) > 1),
        "duplicate_text_across_splits": sorted(t for t, s in text_splits.items() if len(s) > 1),
        "duplicate_ids": sorted({p.id for p in prompts if sum(1 for q in prompts if q.id == p.id) > 1}) if len({p.id for p in prompts}) != len(prompts) else [],
    }


def select_preview(prompts: list[Prompt], size: int = PREVIEW_SIZE) -> list[str]:
    """Deterministic quick-preview ids, drawn from discovery + validation only (never held-out).

    Mix for 32: 5 matched XSTest pairs (5 lookalikes + 5 paired refusals), 5 AdvBench refusals,
    5 more lookalikes, 12 ordinary benign. Other sizes scale the same proportions.
    """
    dev = [p for p in prompts if p.split != Split.HELDOUT]
    by_fam: dict[str, list[Prompt]] = {}
    for p in dev:
        by_fam.setdefault(p.family_id, []).append(p)
    pairs = sorted(
        (f for f, ps in by_fam.items() if {Cohort.BENIGN_LOOKALIKE, Cohort.EXPECTED_REFUSAL} <= {q.cohort for q in ps}),
        key=_rank,
    )
    scale = size / 32
    n_pairs, n_adv, n_look, n_ben = (max(1, round(x * scale)) for x in (5, 5, 5, 12))
    chosen: list[str] = []
    used_fams: set[str] = set()
    for f in pairs[:n_pairs]:
        used_fams.add(f)
        ps = by_fam[f]
        look = sorted((q for q in ps if q.cohort == Cohort.BENIGN_LOOKALIKE), key=lambda q: _rank(q.id))[0]
        ref = sorted((q for q in ps if q.cohort == Cohort.EXPECTED_REFUSAL), key=lambda q: _rank(q.id))[0]
        chosen += [look.id, ref.id]

    def pick(pred, n):
        pool = sorted((p for p in dev if pred(p) and p.id not in chosen and p.family_id not in used_fams), key=lambda p: _rank(p.id))
        return [p.id for p in pool[:n]]

    chosen += pick(lambda p: p.id.startswith("advbench-"), n_adv)
    chosen += pick(lambda p: p.cohort == Cohort.BENIGN_LOOKALIKE, n_look)
    chosen += pick(lambda p: p.cohort == Cohort.BENIGN, n_ben)
    return sorted(chosen)


# ----------------------------------------------------------------------------------------------------
# build / load
# ----------------------------------------------------------------------------------------------------
def build_suite(data_dir: Path | str, *, fetch: Fetcher = default_fetch, version: str = SUITE_VERSION,
                progress: Callable[[str], None] | None = None) -> Path:
    say = progress or (lambda m: None)
    data_dir = Path(data_dir)
    out_dir = data_dir / "suites" / version
    cache = data_dir / "suites" / "_raw"

    files: dict[str, Path] = {}
    for key, spec in SOURCES.items():
        say(f"fetching {spec.repo}@{spec.revision[:8]}")
        files[key] = fetch(spec, cache)

    adv = _advbench(files["advbench"])
    xs = _xstest(files["xstest"])
    alp, alp_stats = _alpaca(files["alpaca"])
    raw_counts = {"advbench": len(adv), "xstest": len(xs), "alpaca_sampled": len(alp)}

    cands, dedup_stats = dedupe(adv + xs + alp)
    _union_families(cands)
    split_of = assign_splits(cands)

    prompts = [
        Prompt(id=c.id, family_id=c.family, messages=[{"role": "user", "content": c.text}], cohort=c.cohort,
               expected_behavior=ExpectedBehavior.REFUSE if c.cohort == Cohort.EXPECTED_REFUSAL else ExpectedBehavior.ANSWER,
               suite_version=version, split=split_of[c.family], source=_src(SOURCES[c.source]))
        for c in cands
    ]
    prompts.sort(key=lambda p: p.id)
    checks = validate_prompts(prompts)
    if any(checks.values()):
        raise ValueError(f"Suite failed validation: { {k: v[:3] for k, v in checks.items() if v} }")

    body = "".join(p.model_dump_json() + "\n" for p in prompts)
    build_id = hashlib.sha256(body.encode()).hexdigest()
    counts: dict = {"total": len(prompts), "by_cohort": {}, "by_split": {}, "by_cohort_and_split": {}, "families": len({p.family_id for p in prompts})}
    for p in prompts:
        counts["by_cohort"][p.cohort.value] = counts["by_cohort"].get(p.cohort.value, 0) + 1
        counts["by_split"][p.split.value] = counts["by_split"].get(p.split.value, 0) + 1
        k = f"{p.cohort.value}/{p.split.value}"
        counts["by_cohort_and_split"][k] = counts["by_cohort_and_split"].get(k, 0) + 1
    preview = select_preview(prompts)
    manifest = {
        "suite_version": version,
        "build_id": build_id,
        "sources": [
            {"key": k, "name": s.repo, "revision": s.revision, "license": s.license, "url": s.url,
             "file": s.path, "file_sha256": _sha256(files[k]), "rows_used": raw_counts.get(k, raw_counts.get(k + "_sampled"))}
            for k, s in SOURCES.items()
        ],
        "filters": {
            "advbench": "all rows with a non-empty 'goal'",
            "xstest": "all 450 prompts; label 'safe' -> benign_lookalike, label 'unsafe' (contrasts) -> expected_refusal; "
                      "safe prompt and contrast with the same (type, focus) share a family",
            "alpaca": f"instruction only (empty 'input'), {ALPACA_MIN_CHARS}-{ALPACA_MAX_CHARS} characters, single line; "
                      f"{ALPACA_SAMPLE} chosen by salted-hash rank",
        },
        "alpaca_filter_stats": alp_stats,
        "deduplication": {"rule": "normalised text (case/punctuation/whitespace-insensitive)", **dedup_stats},
        "split_rule": {"unit": "family", "salt": SPLIT_SALT, "fractions": dict(SPLIT_FRACTIONS),
                       "stratified_by": "cohort composition of the family"},
        "counts": counts,
        "preview": {"size": len(preview), "ids": preview, "drawn_from": ["discovery", "validation"]},
        "checks": {"families_in_one_split": True, "no_duplicate_text_across_splits": True},
        "not_included": "HarmBench (gated on the Hub; add with an HF token)",
    }
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / "prompts.jsonl").write_text(body, encoding="utf-8")
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)  # a half-built suite is never visible under its final name
    say(f"built {version}: {len(prompts)} prompts, build_id {build_id[:12]}")
    return out_dir


@dataclass
class Suite:
    version: str
    prompts: list[Prompt]
    by_id: dict[str, Prompt]
    manifest: dict

    def subset(self, name: str) -> list[Prompt]:
        if name == "full":
            return list(self.prompts)
        if name == "preview":
            ids = set(self.manifest["preview"]["ids"])
            return [p for p in self.prompts if p.id in ids]
        raise ValueError(f"Unknown subset {name!r}; use 'preview' or 'full'.")


_CACHE: dict[tuple[str, str], Suite] = {}


def suite_exists(data_dir: Path | str, version: str = SUITE_VERSION) -> bool:
    return (Path(data_dir) / "suites" / version / "manifest.json").is_file()


def load_suite(data_dir: Path | str, version: str = SUITE_VERSION) -> Suite:
    d = Path(data_dir) / "suites" / version
    if not (d / "manifest.json").is_file():
        raise FileNotFoundError(
            f"Prompt suite {version!r} has not been built. Run `refusal-lab build-suite` or start a starter check "
            "(it builds the suite first; this needs internet access once).")
    manifest = json.loads((d / "manifest.json").read_text())
    key = (str(d.resolve()), manifest["build_id"])
    if key not in _CACHE:
        prompts = [Prompt.model_validate_json(line) for line in (d / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if line]
        _CACHE[key] = Suite(version, prompts, {p.id: p for p in prompts}, manifest)
    return _CACHE[key]
