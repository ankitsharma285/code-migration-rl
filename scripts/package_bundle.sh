#!/bin/bash
# Frozen, self-contained results bundle: everything needed to re-derive every reported number WITHOUT a GPU,
# plus the code that produced it, so the bundle stays usable even if the repository or cluster is gone.
#
#   VERSION=v1 bash scripts/package_bundle.sh   -> migraterl_v1_bundle.tar.gz   (MigrateRL v1: Stages 1-9)
#   VERSION=v2 bash scripts/package_bundle.sh   -> migraterl_v2_bundle.tar.gz   (v1 + the multi-turn study)
#
# Inside the tarball (all under migraterl_<version>/):
#   results/...          evaluation runs (stored replies, records, analysis .md/.json) and training logs/configs
#   logs/*.out           Slurm job outputs for the training and eval jobs (job id -> run; vLLM logs excluded)
#   code.tar             `git archive` of the commit the bundle was made from (includes configs, env lock files)
#   MANIFEST.sha256      checksum of every file above
#   BUNDLE_INFO.txt      version, commit, date, file count, how to verify and how to re-derive numbers
# Next to the tarball: <name>.tar.gz.sha256, to check each saved copy:  sha256sum -c <name>.tar.gz.sha256
#
# No model checkpoints (~3 GB each). Machine paths and the account name are scrubbed from a COPY of every
# text file (they appear only in warning/traceback text and run records; no score depends on them).
set -euo pipefail
VERSION=${VERSION:-v2}
USER=${USER:-$(id -un)}
case "$VERSION" in v1|v2) ;; *) echo "VERSION must be v1 or v2" >&2; exit 1 ;; esac
NAME=migraterl_${VERSION}
OUT=${OUT:-${NAME}_bundle.tar.gz}
COMMIT=$(git rev-parse HEAD)
[ -z "$(git status --porcelain -- harness train env scripts configs slurm)" ] || \
  { echo "uncommitted changes in code folders: commit first so code.tar matches the results" >&2; exit 1; }

V1_RUNS="mt_s1 mt_s2 mt_tp_s1 mt_tp_s2 st_s1 st_s2 rft_s1 rft_s2"
V2_RUNS="mt_s3 mt_tp_s3 tp005_s1 tp005_s2 tp02_s1 tp02_s2 tp0005_s1 tp0005_s2 nostd_s1 nostd_s2 \
         nostd0_s1 nostd0_s2 nostd05_s1 nostd05_s2"
RUNS=$V1_RUNS; [ "$VERSION" = v2 ] && RUNS="$V1_RUNS $V2_RUNS"
EVAL_DIRS=results/final; [ "$VERSION" = v2 ] && EVAL_DIRS="results/final results/research"

files=$(
  find $EVAL_DIRS -maxdepth 2 -type f \( -name '*.jsonl' -o -name '*.json' -o -name '*.md' -o -name '*.txt' \) \
       2>/dev/null | sort
  for r in $RUNS; do
    for f in config.json run.json log.jsonl rollouts.jsonl; do [ -f "results/$r/$f" ] && echo "results/$r/$f"; done
  done
  for f in results/profile_tp/profile/top_ops.txt results/profile_tp/profile/profile.json \
           results/rft/sft_data.jsonl results/rft/sft_data.stats.json \
           results/rft2/sft_data.jsonl results/rft2/sft_data.stats.json; do
    [ -f "$f" ] && echo "$f"; done
  if [ -d logs ]; then
    find logs -maxdepth 1 -type f -name '*.out' ! -name 'vllm*' | sort
  fi
  true    # the substitution must not inherit a failed [ -f ] from the last iteration (set -e)
)
[ -n "$files" ] || { echo "no files found: run from the repository root" >&2; exit 1; }

STAGE=$(mktemp -d "${TMPDIR:-$PWD}/.bundle_XXXX")
trap 'rm -rf "$STAGE"' EXIT
ROOT="$STAGE/$NAME"
mkdir -p "$ROOT"
envs/legacy/bin/python - "$ROOT" "$PWD" "$HOME" "$USER" $files <<'PY'
import os, sys
root, repo, home, user, *files = sys.argv[1:]
subs = [(os.path.realpath(repo), "<repo>"), (repo, "<repo>"), (os.path.realpath(home), "<home>"),
        (home, "<home>"), (user, "<user>")]
subs = sorted({(a, b) for a, b in subs if a}, key=lambda x: -len(x[0]))
for f in files:
    text = open(f, encoding="utf-8", errors="surrogateescape").read()
    for a, b in subs:
        text = text.replace(a, b)
    out = os.path.join(root, f)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8", errors="surrogateescape").write(text)
PY
git archive --format=tar -o "$ROOT/code.tar" "$COMMIT"

n=$(echo "$files" | wc -w)
cat > "$ROOT/BUNDLE_INFO.txt" <<EOF
MigrateRL results bundle $VERSION
commit:   $COMMIT
created:  $(date -u +%Y-%m-%dT%H:%MZ)
files:    $n result/log files + code.tar
contents: $( [ "$VERSION" = v1 ] && echo "MigrateRL v1 (single-turn and multi-turn GRPO, RFT, codemod, profiling)" \
            || echo "v1 + multi-turn study (probes, lambda sweep, no-std controls, misled-by-content analysis)")

Verify this copy:   sha256sum -c MANIFEST.sha256          (run inside this folder)
Use the code:       mkdir code && tar xf code.tar -C code  (same commit that produced the results)
Re-derive numbers:  copy results/ into the code folder, set up envs/legacy (setup_task_envs.sh), then e.g.
                    envs/legacy/bin/python -m harness.sweep_table
                    envs/legacy/bin/python -m harness.compare_runs <A runs> <B runs>
                    envs/legacy/bin/python -m harness.turn1_analysis ...
                    envs/legacy/bin/python -m harness.misled_check ...
                    envs/legacy/bin/python -m harness.reproduce <run dir>   (re-scores a run, no GPU)
The paper's appendix has a reproducibility index: each table/figure -> command -> result folders.
Paths and the account name were replaced by <repo>, <home>, <user> in text files.
EOF
# leak check on the scrubbed result files (code.tar is the repository itself and is checked by prepublish_check.sh)
# (grep exits 1 when nothing matches, i.e. when the scrub worked; `|| true` keeps pipefail from aborting)
left=$( { grep -r -a -c -E "\b$USER\b|/lustre/" "$ROOT" --exclude=code.tar || true; } | awk -F: '{s+=$NF} END {print s+0}')
( cd "$ROOT" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256 )
tar czf "$OUT" --owner=0 --group=0 --numeric-owner -C "$STAGE" "$NAME"
sha256sum "$OUT" > "$OUT.sha256"
echo "$OUT: $(du -h "$OUT" | cut -f1), $n files + code.tar, commit ${COMMIT:0:8}"
echo "result lines still mentioning \$USER or /lustre/: $left (should be 0)"
echo "checksum: $(cut -d' ' -f1 "$OUT.sha256")  (saved in $OUT.sha256)"
