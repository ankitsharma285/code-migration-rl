"""Is first-attempt ability LOST or DEFERRED after multi-turn RL? Zero-GPU analysis of stored eval runs.

  python -m harness.turn1_analysis --split heldout_id \
      base=base_fb_heldout_id \
      single=st_s1_fb_heldout_id,st_s2_fb_heldout_id \
      multi=s1_ck00150_mt3_heldout_id,s2_ck00150_mt3_heldout_id \
      penalty=tp_ck00150_mt3_heldout_id,tp2_ck00150_mt3_heldout_id \
      --compare multi:single penalty:single multi:penalty --out results/research/turn1_heldout_id.md

Each arm is label=run[,run...] under --root (seeds pooled as per-task means). For every arm, using ONLY each
episode's first attempt (the same prompt in single-turn and multi-turn evaluation, scored on hidden inputs):

1. turn-1 pass@k for k = 1, 2, 4, 8 (Chen et al. estimator per task, averaged over tasks). If the multi-turn
   policy's pass@1 is far below the single-turn policy's but pass@8 is close, correct first attempts are still
   in its distribution, just sampled less often: deferred, not lost.
2. what the first attempts look like: the share that return the legacy code unchanged (AST-equal), the median
   line-level similarity to the legacy code, and the failure reasons. Small, partial edits on turn 1 are the
   signature of effort pushed to later turns.
3. paired differences A - B (--compare A:B) for pass@1 and pass@8 with a 95% bootstrap over tasks.
"""
import argparse
import ast
import difflib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from env.reward import extract_code
from harness.compare_runs import pass_at_k
from harness.evaluate import load_tasks

KS = (1, 2, 4, 8)


def _norm(code):
    try:
        return ast.unparse(ast.parse(code))
    except (SyntaxError, ValueError):
        return None


def load_turn1(run_dir):
    """task_id -> list of (passed, first-attempt code)"""
    out = defaultdict(list)
    for line in open(Path(run_dir, "trajectories.jsonl")):
        e = json.loads(line)
        if not e["steps"]:
            continue
        s = e["steps"][0]
        out[e["task_id"]].append((s["reason"] == "pass", extract_code(s["action"] or "") or "", s["reason"],
                                  s.get("detail") or "", _shown(s.get("prompt") or [])))
    return out


SHOWN = {}     # task_id -> legacy-code feedback shown at turn 1 (filled from every loaded run)


def collect_shown(run_dirs):
    for r in run_dirs:
        for t, samples in load_turn1(r).items():
            for x in samples:
                if x[4] and t not in SHOWN:
                    SHOWN[t] = x[4]


def arm_stats(runs, legacy):
    """Per task: pass@k pooled over runs (mean of each run's estimate) + behavior counts over all samples."""
    loaded = [load_turn1(r) for r in runs]
    common = set.intersection(*(set(l) for l in loaded))
    per_task, unchanged, sims, reasons, n_all, errs = {}, 0, [], Counter(), 0, Counter()
    attrs, left_names, seen, other_attr, attr_shown = Counter(), Counter(), Counter(), Counter(), Counter()
    for t in common:
        per_task[t] = {k: statistics.mean(pass_at_k(len(l[t]), sum(x[0] for x in l[t]), k) for l in loaded)
                       for k in KS}
        leg = _norm(legacy[t])
        for l in loaded:
            for passed, code, reason, detail, shown in l[t]:
                shown = shown or SHOWN.get(t, "")
                n_all += 1
                reasons[reason] += 1
                if reason in ("crash", "warning"):
                    errs[f"{reason}: {_kind(detail)}"] += 1
                if reason in ("crash", "warning"):
                    msg = _message(detail)
                    seen["error already shown in the prompt" if msg and msg in shown else "error NOT shown in the prompt"] += 1
                if reason == "crash" and _kind(detail) == "AttributeError" and not _missing_attr(detail):
                    other_attr[_message(detail)[:90]] += 1
                attr = _missing_attr(detail) if reason == "crash" else None
                if attr:
                    attr_shown[f"left-over name {'IS' if attr in shown else 'is NOT'} in the shown feedback"] += \
                        int((f".{attr}" in legacy[t] or f"np.{attr}" in legacy[t]) and f".{attr}" in code)
                    # left over = the removed name is still used exactly where the legacy code used it
                    left = (f".{attr}" in legacy[t] or f"np.{attr}" in legacy[t]) and f".{attr}" in code
                    attrs["left over from legacy" if left else "new (introduced by the model)"] += 1
                    if left:
                        left_names[attr] += 1
                c = _norm(code)
                if c is not None and c == leg:
                    unchanged += 1
                if c is not None and leg is not None:
                    sims.append(difflib.SequenceMatcher(None, leg.splitlines(), c.splitlines()).ratio())
    return per_task, {"samples": n_all, "unchanged_legacy": unchanged / max(n_all, 1),
                      "median_similarity": statistics.median(sims) if sims else float("nan"),
                      "reasons": dict(reasons.most_common()), "errors": errs,
                      "attrs": attrs, "left_names": left_names, "seen": seen, "other_attr": other_attr,
                      "attr_shown": attr_shown}


_EXC = __import__("re").compile(r"\b([A-Z][A-Za-z]*(?:Error|Warning|Exception))\b")


_ATTR = __import__("re").compile(r"has no attribute '([A-Za-z_][A-Za-z0-9_]*)'"
                                  r"|`(?:np\.)?([A-Za-z_][A-Za-z0-9_]*)` was removed")


def _shown(messages):
    """The legacy-code feedback block shown in the turn-1 prompt ('' if the prompt had none)."""
    user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    key = "with the examples above gives:\n```text\n"
    i = user.find(key)
    return user[i + len(key):user.find("\n```", i + len(key))] if i >= 0 else ""


def _message(detail):
    """'AttributeError: ...' / 'FutureWarning: ...' line of a reward detail, first 70 chars ('' if none)."""
    m = _EXC.search(detail)
    return detail[m.start():m.start() + 70].split("\n")[0] if m else ""


def _missing_attr(detail):
    m = _ATTR.search(detail)
    return (m.group(1) or m.group(2)) if m else None


def _kind(detail):
    """Exception or warning class named in a reward detail string, e.g. 'AttributeError' or 'FutureWarning'."""
    m = _EXC.search(detail)
    return m.group(1) if m else "other"


def bootstrap(diffs, draws=10000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", default="results/final")
    ap.add_argument("--compare", nargs="*", default=[], help="A:B label pairs")
    ap.add_argument("--out")
    ap.add_argument("arms", nargs="+")
    a = ap.parse_args()
    legacy = {t["id"]: t["legacy"] for t in load_tasks(a.split)}
    arms, behav = {}, {}
    collect_shown([f"{a.root}/{r}" for arm in a.arms for r in arm.split("=", 1)[1].split(",")])
    for arm in a.arms:
        label, runs = arm.split("=", 1)
        arms[label], behav[label] = arm_stats([f"{a.root}/{r}" for r in runs.split(",")], legacy)
    lines = [f"# First-attempt analysis: {a.split}", "", "## Turn-1 pass@k (hidden inputs, seeds pooled)", "",
             "| Arm | tasks | " + " | ".join(f"pass@{k}" for k in KS) + " |", "|---|---" + "|---" * len(KS) + "|"]
    for label, pt in arms.items():
        lines.append(f"| {label} | {len(pt)} | " + " | ".join(
            f"{100 * statistics.mean(v[k] for v in pt.values()):.1f}%" for k in KS) + " |")
    lines += ["", "## What the first attempts look like", "",
              "| Arm | samples | legacy returned unchanged | median similarity to legacy | top failure reasons |",
              "|---|---|---|---|---|"]
    for label, b in behav.items():
        fails = {r: c for r, c in b["reasons"].items() if r != "pass"}
        nf = sum(fails.values()) or 1
        top = ", ".join(f"{r} {100 * c / nf:.0f}%" for r, c in list(fails.items())[:3])
        lines.append(f"| {label} | {b['samples']} | {100 * b['unchanged_legacy']:.1f}% | "
                     f"{b['median_similarity']:.2f} | {top} |")
    lines += ["", "## First-attempt failures by exception / warning class (share of all first attempts)", ""]
    for label, b in behav.items():
        n = b["samples"] or 1
        lines.append(f"- **{label}:** " + ", ".join(f"{k} {100 * c / n:.1f}%" for k, c in b["errors"].most_common(6)))
    lines += ["", "## Removed-API crashes ('has no attribute' or NumPy's 'was removed'): left in place, or a new mistake?", "",
              "| Arm | AttributeError crashes (% of first attempts) | left over from legacy | new | most common left-over names |",
              "|---|---|---|---|---|"]
    for label, b in behav.items():
        n, tot = b["samples"] or 1, sum(b["attrs"].values())
        left = b["attrs"]["left over from legacy"]
        names = ", ".join(f"`{k}` {c}" for k, c in b["left_names"].most_common(5))
        lines.append(f"| {label} | {100 * tot / n:.1f}% | {100 * left / n:.1f}% | {100 * (tot - left) / n:.1f}% | {names} |")
    lines += ["", "## Does the first attempt leave a problem the prompt had already shown?", "",
              "The turn-1 prompt shows what the LEGACY code does on the new stack, which is usually only the FIRST error "
              "(execution stops there). A failure whose error was already shown is a problem the model saw and did not "
              "fix; one NOT shown is a problem it would only learn about from the next turn's feedback.", "",
              "| Arm | failed first attempts (crash/warning, % of all) | already shown | not shown | left-over removed name shown / not shown |",
              "|---|---|---|---|---|"]
    for label, b in behav.items():
        n = b["samples"] or 1
        sh, ns = b["seen"]["error already shown in the prompt"], b["seen"]["error NOT shown in the prompt"]
        a_s = b["attr_shown"]["left-over name IS in the shown feedback"]
        a_n = b["attr_shown"]["left-over name is NOT in the shown feedback"]
        lines.append(f"| {label} | {100 * (sh + ns) / n:.1f}% | {100 * sh / n:.1f}% | {100 * ns / n:.1f}% | {a_s} / {a_n} |")
    lines += ["", "Other AttributeError crashes (not a missing attribute), most common messages:"]
    for label, b in behav.items():
        top = "; ".join(f"`{k}` ({c})" for k, c in b["other_attr"].most_common(3))
        lines.append(f"- **{label}:** {top or 'none'}")
    if a.compare:
        lines += ["", "## Paired differences (A - B, points, 95% bootstrap over tasks)", "",
                  "| A | B | tasks | pass@1 | pass@8 |", "|---|---|---|---|---|"]
        for pair in a.compare:
            x, y = pair.split(":")
            common = sorted(set(arms[x]) & set(arms[y]))
            cells = []
            for k in (1, 8):
                d = [arms[x][t][k] - arms[y][t][k] for t in common]
                lo, hi = bootstrap(d)
                cells.append(f"{100 * statistics.mean(d):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
            lines.append(f"| {x} | {y} | {len(common)} | {cells[0]} | {cells[1]} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
