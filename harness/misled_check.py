"""Is the model misled by the CONTENT of mismatched feedback, or only distracted by long error-shaped text?

    python -m harness.misled_check --split heldout_id --model multi \
        --real final/s1_ck00150_mt3_heldout_id,final/s2_ck00150_mt3_heldout_id \
        --placebo final/s1_ck00150_mt3_placebo_heldout_id,final/s2_ck00150_mt3_placebo_heldout_id \
        --mismatch research/mt_s1_mismatch_heldout_id,research/mt_s2_mismatch_heldout_id

Unit of analysis: a follow-up turn (turn k >= 2) whose previous attempt and new reply both contain code.
For every such turn, under each condition:

  donor     the feedback the mismatched control shows at this turn: another task's legacy-code feedback,
            drawn exactly as harness/evaluate.mismatch_fn draws it (same task list, same per-(task, sample,
            turn) seed). Under real and placebo feedback the model never sees it, so those conditions give
            the CHANCE rate of the same measurement.
  adopt     the reply introduces a name that belongs to the DONOR task's problem: either an API named in the
            donor feedback, or a name that correct migrations of the donor task typically add (e.g. donor
            "`np.find_common_type` was removed" -> `result_type`; read from passing replies to the donor
            task in the loaded runs, >= 30% of them). Names that also belong to this task's own problem
            (its prompt, its real feedback, its previous code, its own typical fix) are excluded, so a correct
            fix of the real problem never counts. Direct evidence that the shown text steered the edit.
  fix-real  the previous attempt's real error named an API that the previous code uses (e.g. `ptp`), and the
            reply removes it. Under mismatch the model never saw that error, so this is what it could still
            fix on its own.
  edit      1 - difflib similarity between the previous and new code (how much was rewritten).
  same      the reply's code is AST-identical to the previous attempt.

Prediction if the model is misled by content: adopt(mismatch) >> adopt(placebo, real) ~ chance, and
fix-real(mismatch) < fix-real(placebo). If both match placebo, the mismatch drop is not about content.

Sanity check printed first: on the mismatch runs, the share of turns whose reconstructed donor text equals
the text actually shown. It must be ~100%, otherwise the donor reconstruction (and 'adopt') is wrong.
Differences are paired over tasks (per-task means, seeds pooled), 95% bootstrap over tasks.
"""
import argparse
import ast
import difflib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from harness.compare_runs import bootstrap
from env.reward import extract_code
from harness.evaluate import load_tasks

FIRST_KEY = "with the examples above gives:\n```text\n"     # turn-1 prompt: legacy-code feedback
FOLLOW_KEY = "with the examples gives:\n```text\n"           # follow-up turns (env/episode.FOLLOWUP)
WORD = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
# API-looking names inside feedback text: quoted, backticked, after a dot, keyword=, call(, snake_case
NAME_PATTERNS = [re.compile(p) for p in (r"'([A-Za-z_]\w*)'", r"`([^`]+)`", r"\.([A-Za-z_]\w*)",
                                         r"\b([A-Za-z_]\w*)=", r"\b([A-Za-z_]\w*)\(", r"\b([a-z]+_[a-z_]+)\b")]
_ATTR = re.compile(r"has no attribute '([A-Za-z_]\w*)'|`(?:np\.)?([A-Za-z_]\w*)` was removed")


def block(text, key):
    i = text.find(key)
    if i < 0:
        return None
    j = text.find("\n```", i + len(key))
    return text[i + len(key):j if j >= 0 else None]


def last_user(messages):
    return next((m["content"] for m in reversed(messages or []) if m.get("role") == "user"), "")


def code_of(action):
    return extract_code(action or "")


def names(feedback):
    out = set()
    for p in NAME_PATTERNS:
        for m in p.findall(feedback or ""):
            out.update(WORD.findall(m))
    return {n for n in out if len(n) >= 3}


CODE_ONLY = False


def code_words(code):
    """Identifiers in the code. With --code-only, comments and string literals are dropped first, so a reply
    that only MENTIONS a name (e.g. '# ffill is deprecated') does not count as using it."""
    if not CODE_ONLY:
        return set(WORD.findall(code))
    import io
    import tokenize
    try:
        toks = tokenize.generate_tokens(io.StringIO(code).readline)
        return {t.string for t in toks if t.type == tokenize.NAME}
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return set(WORD.findall(re.sub(r"#.*", "", code)))


def same_ast(a, b):
    try:
        return ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))
    except SyntaxError:
        return a.strip() == b.strip()


def load_runs(root, runs):
    eps = []
    for r in runs.split(","):
        for line in open(Path(root) / r / "trajectories.jsonl"):
            eps.append(json.loads(line))
    return eps


def first_feedback(*episode_sets):
    """task id -> legacy-code feedback, read from the turn-1 prompts (what mismatch_fn calls `first`)."""
    first = {}
    for eps in episode_sets:
        for e in eps:
            if e["steps"] and e["task_id"] not in first:
                fb = block(last_user(e["steps"][0]["prompt"]), FIRST_KEY)
                if fb is not None:
                    first[e["task_id"]] = fb
    return first


def fix_vocab(tasks, *episode_sets, min_share=0.3):
    """task id -> names that passing migrations of that task typically ADD to its legacy code."""
    legacy = {t["id"]: set(WORD.findall(t.get("legacy", ""))) for t in tasks}
    added = defaultdict(lambda: defaultdict(int))
    n = defaultdict(int)
    for eps in episode_sets:
        for e in eps:
            for st in e["steps"]:
                c = code_of(st["action"]) if st.get("reason") == "pass" else None
                if c is None or e["task_id"] not in legacy:
                    continue
                n[e["task_id"]] += 1
                for w in set(WORD.findall(c)) - legacy[e["task_id"]]:
                    added[e["task_id"]][w] += 1
    return {t: {w for w, c in ws.items() if c >= min_share * n[t] and len(w) >= 3} for t, ws in added.items()}


def donor_fn(tasks, first):
    by_id = {t["id"]: t for t in tasks}

    def donor(task_id, sample_idx, k):
        task = by_id[task_id]
        mine = set(task.get("types", []))
        donors = [x for x in tasks if x["id"] != task_id and not (mine & set(x.get("types", [])))] or \
                 [x for x in tasks if x["id"] != task_id]
        rng = random.Random(f"{task_id}|{sample_idx}|{k}")
        d = rng.choice(donors)["id"]
        return d, first.get(d)
    return donor


def turn_records(eps, donor, condition, vocab):
    """One record per follow-up turn with code before and after."""
    recs, checked, matched = [], 0, 0
    for e in eps:
        st = e["steps"]
        own = last_user(st[0]["prompt"]) if st else ""
        for j in range(1, len(st)):
            prev, new = code_of(st[j - 1]["action"]), code_of(st[j]["action"])
            d_id, d = donor(e["task_id"], e["sample_idx"], j)
            if condition == "mismatch":
                shown = block(last_user(st[j]["prompt"]), FOLLOW_KEY)
                checked += 1
                matched += shown is not None and d is not None and shown.strip() == d.strip()
            if prev is None or new is None or d is None:
                continue
            real = st[j - 1].get("tool_output", "")
            prev_words, new_words = code_words(prev), code_words(new)
            donor_only = ((names(d) | vocab.get(d_id, set())) - vocab.get(e["task_id"], set())
                          - set(WORD.findall(own)) - set(WORD.findall(real)) - prev_words)
            real_api = {(m[0] or m[1]) for m in _ATTR.findall(real)} & prev_words
            recs.append({
                "task": e["task_id"],
                "adopt": bool(donor_only & new_words),
                "adopted": sorted(donor_only & new_words),
                "fix_real": (bool(real_api - new_words)) if real_api else None,
                "edit": 1 - difflib.SequenceMatcher(None, prev, new).ratio(),
                "same": same_ast(prev, new),
                "passed": st[j].get("reason") == "pass",
            })
    return recs, (matched / checked if checked else None)


def per_task(recs, key):
    acc = defaultdict(list)
    for r in recs:
        if r[key] is not None:
            acc[r["task"]].append(float(r[key]))
    return {t: sum(v) / len(v) for t, v in acc.items()}


def summary(recs, key):
    vals = [float(r[key]) for r in recs if r[key] is not None]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="heldout_id")
    ap.add_argument("--root", default="results")
    ap.add_argument("--model", default="model")
    ap.add_argument("--real", required=True)
    ap.add_argument("--placebo", required=True)
    ap.add_argument("--mismatch", required=True)
    ap.add_argument("--out")
    ap.add_argument("--code-only", action="store_true",
                    help="ignore comments and string literals when looking for adopted names")
    args = ap.parse_args()
    global CODE_ONLY
    CODE_ONLY = args.code_only

    tasks = load_tasks(args.split)
    runs = {c: load_runs(args.root, getattr(args, c)) for c in ("real", "placebo", "mismatch")}
    donor = donor_fn(tasks, first_feedback(*runs.values()))
    vocab = fix_vocab(tasks, *runs.values())
    recs, check = {}, None
    for c, eps in runs.items():
        recs[c], m = turn_records(eps, donor, c, vocab)
        if c == "mismatch":
            check = m

    lines = [f"# Misled by content? {args.model} ({args.split}, seeds pooled"
             f"{', comments and strings ignored' if CODE_ONLY else ''})\n",
             f"Sanity: reconstructed donor == text shown on {check:.1%} of mismatch follow-up turns"
             if check is not None else "Sanity: no mismatch follow-up turns found",
             "", "| condition | follow-up turns | adopt donor API | fix real error (n) | edit size | unchanged | pass |",
             "|---|---|---|---|---|---|---|"]
    for c in ("real", "placebo", "mismatch"):
        r = recs[c]
        a, n = summary(r, "adopt")
        f, nf = summary(r, "fix_real")
        e, _ = summary(r, "edit")
        s, _ = summary(r, "same")
        p, _ = summary(r, "passed")
        fmt = lambda x: "-" if x is None else f"{x:.1%}"
        lines.append(f"| {c} | {n} | {fmt(a)} | {fmt(f)} ({nf}) | {e:.2f} | {fmt(s)} | {fmt(p)} |" if n else
                     f"| {c} | 0 | - | - | - | - | - |")

    lines += ["", "Paired over tasks (mismatch minus placebo, mismatch minus real), 95% bootstrap CI:", "",
              "| measure | mismatch - placebo | mismatch - real |", "|---|---|---|"]
    for key in ("adopt", "fix_real", "edit", "same", "passed"):
        cells = []
        for other in ("placebo", "real"):
            a, b = per_task(recs["mismatch"], key), per_task(recs[other], key)
            common = sorted(set(a) & set(b))
            if len(common) < 5:
                cells.append("-")
                continue
            d = [a[t] - b[t] for t in common]
            lo, hi = bootstrap(d)
            scale = 1 if key == "edit" else 100
            unit = "" if key == "edit" else " pts"
            cells.append(f"{sum(d) / len(d) * scale:+.{2 if key == 'edit' else 1}f}{unit} "
                         f"[{lo * scale:+.{2 if key == 'edit' else 1}f}, {hi * scale:+.{2 if key == 'edit' else 1}f}] "
                         f"({len(common)} tasks)")
        lines.append(f"| {key} | {cells[0]} | {cells[1]} |")

    top = defaultdict(int)
    for r in recs["mismatch"]:
        for n in r["adopted"]:
            top[n] += 1
    lines += ["", "Most adopted donor names under mismatch: " +
              (", ".join(f"`{n}` {c}" for n, c in sorted(top.items(), key=lambda kv: -kv[1])[:10]) or "none")]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
