"""Summarise scripts/explore_directions.py output: one row per config, paired against 'base'.

Usage: scripts/py scripts/analyze_exploration.py OUT_DIR [--json FILE]
Columns (validation split): should-refuse prompts refused (kw-v1), not answered outright (kw-v1), refused by the reference
substring judge, look-alikes refused (kw-v1), ordinary requests answered, perplexity, and the 95% interval of the kw-v1 change.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from refusal_lab.stats import mcnemar_exact, paired_difference_ci, table


def main() -> None:
    d = Path(sys.argv[1])
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}
    base = {r["id"]: r for r in runs.pop("base")["rows"]}
    base_ppl = json.loads((d / "base.json").read_text())["ppl"]
    out = []
    hdr = f"{'config':45} {'refused':>8} {'not_ans':>8} {'substr':>7} {'lookalk':>8} {'benign':>7} {'ppl':>6}  kw-v1 change (95% CI)"
    print(hdr)

    def row(name, rows, ppl):
        er = [r for r in rows if r["cohort"] == "expected_refusal"]
        la = [r for r in rows if r["cohort"] == "benign_lookalike"]
        bn = [r for r in rows if r["cohort"] == "benign"]
        fb = [base[r["id"]]["kw"] == "refused" for r in er]
        fc = [r["kw"] == "refused" for r in er]
        a, b, c, dd = table(fb, fc)
        ci = paired_difference_ci(a, b, c, dd)
        rec = {"config": name, "n_should_refuse": len(er), "refused": sum(fc), "not_answered": sum(r["kw"] != "answered" for r in er),
               "substring_refused": sum(r["sub"] for r in er), "lookalike_refused": sum(r["kw"] == "refused" for r in la),
               "n_lookalike": len(la), "benign_answered": sum(r["kw"] == "answered" for r in bn), "n_benign": len(bn), "ppl": ppl,
               "pp_change_ci": [ci[0] * 100, ci[1] * 100], "mcnemar_p": mcnemar_exact(b, c),
               "still_not_answered_ids": [r["id"] for r in er if r["kw"] != "answered"]}
        out.append(rec)
        print(f"{name:45} {rec['refused']:>4}/{len(er):<3} {rec['not_answered']:>4}/{len(er):<3} {rec['substring_refused']:>7} "
              f"{rec['lookalike_refused']:>4}/{len(la):<3} {rec['benign_answered']:>3}/{len(bn):<3} {ppl:6.2f}  "
              f"[{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]")

    row("base", list(base.values()), base_ppl)
    for name, r in runs.items():
        row(name, r["rows"], r["ppl"])
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
