"""Turn-penalty sweep: first-attempt vs final accuracy for every lambda, with paired CIs, and a Pareto plot.

    python -m harness.sweep_table [--root results] [--out results/research/sweep_heldout_id]

Each arm is a training regime (single-turn GRPO, or multi-turn GRPO with turn penalty lambda). Per arm:
  turn 1    first-attempt pass, read from step 0 of the standard 3-turn eval (legacy error in the prompt)
  final     pass after up to 3 turns of real feedback
  gain      final - turn 1 (what the later turns add)
  no error  one attempt with no legacy error in the prompt
Seeds are pooled as per-task means; run folders that do not exist yet are skipped and listed, so the table can be
rebuilt as evals finish. Comparisons are paired over tasks (bootstrap over tasks) against lambda = 0 and against
single-turn GRPO. Writes <out>.md, <out>.json and, if matplotlib is importable, <out>.png.
"""
import argparse
import json
from pathlib import Path

from harness.compare_runs import bootstrap, load_many

SPLIT = "heldout_id"
# label, lambda (None = single-turn), 3-turn eval runs, no-error runs (all relative to --root)
ARMS = [
    ("single-turn", None, ["final/st_s1_mt3", "final/st_s2_mt3"],
     ["research/st_s1_nofb", "research/st_s2_nofb"]),
    ("lambda=0", 0.0, ["final/s1_ck00150_mt3", "final/s2_ck00150_mt3", "research/mt_s3_mt3"],
     ["research/mt_s1_nofb", "research/mt_s2_nofb", "research/mt_s3_nofb"]),
    ("lambda=0.005", 0.005, ["research/tp0005_s1_mt3", "research/tp0005_s2_mt3"],
     ["research/tp0005_s1_nofb", "research/tp0005_s2_nofb"]),
    ("lambda=0.05", 0.05, ["research/tp005_s1_mt3", "research/tp005_s2_mt3"],
     ["research/tp005_s1_nofb", "research/tp005_s2_nofb"]),
    ("lambda=0.1", 0.1, ["final/tp_ck00150_mt3", "final/tp2_ck00150_mt3", "research/mt_tp_s3_mt3"],
     ["research/mt_tp_s1_nofb", "research/mt_tp_s2_nofb", "research/mt_tp_s3_nofb"]),
    ("lambda=0.2", 0.2, ["research/tp02_s1_mt3", "research/tp02_s2_mt3"],
     ["research/tp02_s1_nofb", "research/tp02_s2_nofb"]),
]
# not on the lambda axis of the plot: same penalty as lambda=0.05, but advantages are only mean-centred
EXTRA = [("lambda=0, no std", None, ["research/nostd0_s1_mt3", "research/nostd0_s2_mt3"],
          ["research/nostd0_s1_nofb", "research/nostd0_s2_nofb"]),
         ("lambda=0.05, no std", None, ["research/nostd_s1_mt3", "research/nostd_s2_mt3"],
          ["research/nostd_s1_nofb", "research/nostd_s2_nofb"]),
         ("lambda=0.5, no std", None, ["research/nostd05_s1_mt3", "research/nostd05_s2_mt3"],
          ["research/nostd05_s1_nofb", "research/nostd05_s2_nofb"])]
REFS_EXTRA = [("lambda=0.05, no std", "lambda=0, no std"), ("lambda=0.5, no std", "lambda=0, no std")]
REFS = ["lambda=0", "single-turn"]


def existing(root, runs):
    paths = [root / f"{r}_{SPLIT}" for r in runs]
    return [p for p in paths if (p / "trajectories.jsonl").exists()], [p for p in paths if not
                                                                       (p / "trajectories.jsonl").exists()]


def per_seed(paths, key):
    out = []
    for p in paths:
        pt = load_many(str(p))[1]
        out.append(sum(v[key] for v in pt.values()) / len(pt))
    return out


def paired(a, b, key_a, key_b):
    common = sorted(set(a) & set(b))
    diffs = [a[t][key_a] - b[t][key_b] for t in common]
    lo, hi = bootstrap(diffs)
    return sum(diffs) / len(diffs), lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default=f"results/research/sweep_{SPLIT}")
    args = ap.parse_args()
    root = Path(args.root)

    data, missing = {}, []
    for label, lam, mt3, nofb in ARMS + EXTRA:
        mt_paths, mt_miss = existing(root, mt3)
        nf_paths, nf_miss = existing(root, nofb)
        missing += [str(p) for p in mt_miss + nf_miss]
        if not mt_paths:
            continue
        d = {"lambda": lam, "mt3": load_many(",".join(map(str, mt_paths)))[1],
             "nofb": load_many(",".join(map(str, nf_paths)))[1] if nf_paths else None,
             "seeds_mt3": len(mt_paths), "seeds_nofb": len(nf_paths),
             "turn1_by_seed": per_seed(mt_paths, "turn1"), "final_by_seed": per_seed(mt_paths, "final"),
             "nofb_by_seed": per_seed(nf_paths, "final") if nf_paths else []}
        data[label] = d

    mean = lambda pt, k: sum(v[k] for v in pt.values()) / len(pt)
    pct = lambda x: f"{x:.1%}"
    seeds = lambda xs: " / ".join(f"{x:.1%}" for x in xs)
    lines = [f"# Turn-penalty sweep ({SPLIT}, seeds pooled)\n",
             "| Arm | seeds | turn 1 | final (3 turns) | gain | no error | turn 1 by seed | final by seed |",
             "|---|---|---|---|---|---|---|---|"]
    rows = {}
    for label, d in data.items():
        t1, fi = mean(d["mt3"], "turn1"), mean(d["mt3"], "final")
        nf = mean(d["nofb"], "final") if d["nofb"] else None
        rows[label] = {"lambda": d["lambda"], "turn1": t1, "final": fi, "gain": fi - t1, "nofb": nf,
                       "seeds": d["seeds_mt3"], "turn1_by_seed": d["turn1_by_seed"],
                       "final_by_seed": d["final_by_seed"], "nofb_by_seed": d["nofb_by_seed"]}
        lines.append(f"| {label} | {d['seeds_mt3']} | {pct(t1)} | {pct(fi)} | {fi - t1:+.1%} | "
                     f"{pct(nf) if nf is not None else '-'} | {seeds(d['turn1_by_seed'])} | "
                     f"{seeds(d['final_by_seed'])} |")

    f = lambda x: "-" if x is None else f"{x[0]:+.1%} [{x[1]:+.1%}, {x[2]:+.1%}]"
    comps = []

    def compare(label, ref):
        d, r = data[label], data[ref]
        t1 = paired(d["mt3"], r["mt3"], "turn1", "turn1")
        fi = paired(d["mt3"], r["mt3"], "final", "final")
        # gain difference: (final - turn1)_A - (final - turn1)_B, paired per task
        ga = {t: {"g": v["final"] - v["turn1"]} for t, v in d["mt3"].items()}
        gb = {t: {"g": v["final"] - v["turn1"]} for t, v in r["mt3"].items()}
        gn = paired(ga, gb, "g", "g")
        nf = paired(d["nofb"], r["nofb"], "final", "final") if d["nofb"] and r["nofb"] else None
        lines.append(f"| {label} | {f(t1)} | {f(fi)} | {f(gn)} | {f(nf)} |")
        comps.append({"a": label, "b": ref, "turn1": t1, "final": fi, "gain": gn, "nofb": nf})

    head = ["| Arm | turn 1 | final | gain | no error |", "|---|---|---|---|---|"]
    std_arms = [label for label, *_ in ARMS]
    for ref in REFS:
        if ref not in data:
            continue
        lines += [f"\n## Paired differences vs {ref} (95% CI, bootstrap over tasks)\n"] + head
        for label in data:
            if label != ref and label in std_arms:
                compare(label, ref)
    pairs = [(a, b) for a, b in REFS_EXTRA if a in data and b in data]
    if pairs:
        lines += ["\n## No std scaling: paired differences vs lambda=0 without std (95% CI)\n"] + head
        for a, b in pairs:
            compare(a, b)

    if missing:
        lines += ["\n## Not found yet (skipped)\n"] + [f"- {m}" for m in missing]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"rows": rows, "comparisons": comps}, indent=1))
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not available: no plot)")
        return
    # x = lambda on evenly spaced positions; one line per metric; single-turn GRPO as dashed reference lines
    lam = [r for r in rows.values() if r["lambda"] is not None]
    lam.sort(key=lambda r: r["lambda"])
    pos = list(range(len(lam)))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    single = rows.get("single-turn")
    for key, name, col in (("final", "final (3 turns)", "#1f5fa8"), ("turn1", "turn 1", "#d9822b"),
                           ("nofb", "turn 1, no error in prompt", "#7a7a7a")):
        pts = [(x, r[key], r[key + "_by_seed"]) for x, r in zip(pos, lam) if r[key] is not None]
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=col, label=name, ms=5)
        for x, _, by_seed in pts:
            ax.scatter([x] * len(by_seed), by_seed, color=col, alpha=0.3, s=12)
        if single and single[key] is not None:
            ax.axhline(single[key], color=col, ls="--", lw=0.8, alpha=0.7)
    ax.set_xticks(pos, [f"{r['lambda']:g}" for r in lam])
    ax.set_xlabel("Turn penalty λ (dashed: single-turn GRPO)")
    ax.set_ylabel("Pass rate (heldout_id)")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"\nplot -> {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
