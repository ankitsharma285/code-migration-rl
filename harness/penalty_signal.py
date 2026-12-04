"""How much training signal does the turn penalty add? Read from the GRPO training logs, no GPU needed.

    python -m harness.penalty_signal results/mt_s1 results/tp005_s1 results/mt_tp_s1 results/tp02_s1 ...

A group of G rollouts only produces gradient if its rewards differ. Without a penalty, a group where every
rollout passes has identical rewards (all 1.0) and is ignored. With a penalty, the same group has rewards
1, 1-lambda, 1-2*lambda when the passes took different numbers of turns, so it becomes informative; and because
advantages are divided by the group's std, the size of that signal does not depend on lambda (as long as
lambda >> the 1e-4 epsilon). Hence the prediction: every lambda > 0 behaves alike, lambda = 0 is different.

Per run and step window this prints:
  pass         training pass rate
  task-mixed   share of groups with both a pass and a fail (the task signal; same with or without a penalty)
  penalty-only share of groups that are informative ONLY because of the penalty (all pass, different turns)
               = mixed_group_frac - mixed_pass_group_frac
  turns        mean turns per episode
  diluted      share of the TRAINED groups that are penalty-only = penalty-only / (task-mixed + penalty-only).
               Without std scaling these groups carry advantages of only +/- lambda/2, yet their tokens count
               in the token-mean loss, so this is how much of each batch adds little but KL and denominator.
  kl           mean KL to the reference model (as logged)
"""
import json
import sys
from pathlib import Path

WINDOWS = [(1, 50), (51, 100), (101, 150)]


def rows(run):
    out = []
    for line in open(Path(run) / "log.jsonl"):
        r = json.loads(line)
        if "mixed_group_frac" in r and "mixed_pass_group_frac" in r:
            out.append(r)
    return out


def main(runs):
    print(f"{'run':34s} {'steps':>8s} {'pass':>6s} {'task-mixed':>11s} {'penalty-only':>13s} {'diluted':>8s} "
          f"{'turns':>6s} {'kl':>7s}")
    for run in runs:
        rs = rows(run)
        cfg_path = Path(run) / "config.json"
        cfg = json.load(open(cfg_path)) if cfg_path.exists() else {}
        lam = cfg.get("turn_penalty", "?")
        tag = f" (λ={lam}{'' if cfg.get('scale_by_std', True) else ', no std'})"
        for lo, hi in WINDOWS:
            w = [r for r in rs if lo <= r["step"] <= hi]
            if not w:
                continue
            m = lambda k: sum(r[k] for r in w) / len(w)
            pen = sum(r["mixed_group_frac"] - r["mixed_pass_group_frac"] for r in w) / len(w)
            tm = m("mixed_pass_group_frac")
            dil = pen / (tm + pen) if tm + pen > 0 else 0.0
            kl = sum(r.get("kl", 0.0) for r in w) / len(w)
            print(f"{Path(run).name + tag:34s} {f'{lo}-{hi}':>8s} {m('pass_rate'):6.1%} "
                  f"{tm:11.1%} {pen:13.1%} {dil:8.1%} {m('turns_mean'):6.2f} {kl:7.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
