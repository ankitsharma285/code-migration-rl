#!/bin/bash
# Research follow-up ("lost or deferred?"): submit every evaluation job that does not exist yet.
#   bash scripts/research_queue.sh train     # the 6 new GRPO runs (penalty sweep + third seeds)
#   bash scripts/research_queue.sh evals     # every eval whose checkpoint exists and whose output does not
#   DRY=1 bash scripts/research_queue.sh evals   # print the sbatch commands only
# Outputs go to results/research/<arm>_<probe>_heldout_id. Rerun `evals` after training finishes.
set -euo pipefail
SPLIT=${SPLIT:-heldout_id}
EXCL=${EXCL:---exclude=evc25,evc42}
sub() { if [ -n "${DRY:-}" ]; then echo "$*"; else eval "$*"; fi; }

if [ "${1:-}" = train ]; then
  for pair in mt_s3:mt_1p5b_s3 mt_tp_s3:mt_1p5b_tp_s3 tp005_s1:mt_1p5b_tp005 tp005_s2:mt_1p5b_tp005_s2 \
              tp02_s1:mt_1p5b_tp02 tp02_s2:mt_1p5b_tp02_s2; do
    out=${pair%%:*}; cfg=${pair##*:}
    [ -d "results/$out" ] && { echo "skip $out (exists)"; continue; }
    sub "CONFIG=configs/$cfg.json OUT=results/$out sbatch $EXCL slurm/train_grpo.sbatch"
  done
  exit 0
fi

# arm label -> model path. base = untrained; every trained arm uses its step-150 checkpoint.
declare -A MODEL=( [base]=Qwen/Qwen2.5-Coder-1.5B-Instruct )
for r in st_s1 st_s2 mt_s1 mt_s2 mt_s3 mt_tp_s1 mt_tp_s2 mt_tp_s3 tp005_s1 tp005_s2 tp02_s1 tp02_s2; do
  MODEL[$r]=results/$r/ckpt-00150
done
NEW="mt_s3 mt_tp_s3 tp005_s1 tp005_s2 tp02_s1 tp02_s2"     # need the standard 3-turn eval too
MAIN="base st_s1 st_s2 mt_s1 mt_s2 mt_s3 mt_tp_s1 mt_tp_s2 mt_tp_s3"   # get the mismatched-feedback control

mkdir -p results/research
for arm in "${!MODEL[@]}"; do
  m=${MODEL[$arm]}
  [ "$m" = "${m#results/}" ] || [ -d "$m" ] || { echo "no checkpoint yet: $arm"; continue; }
  probes="budget nofb"
  [[ " $NEW " == *" $arm "* ]] && probes="$probes mt3"
  [[ " $MAIN " == *" $arm "* ]] && probes="$probes mismatch"
  for p in $probes; do
    out=results/research/${arm}_${p}_$SPLIT
    [ -d "$out" ] && continue
    case $p in
      budget)   env="FEEDBACK=1 BUDGET=1" ;;            # one attempt, budget stated
      nofb)     env="" ;;                               # one attempt, no legacy errors in the prompt
      mt3)      env="FEEDBACK=1 TURNS=3" ;;             # standard 3-turn episode
      mismatch) env="FEEDBACK=1 TURNS=3 MISMATCH=1" ;;  # 3 turns, misleading feedback
    esac
    sub "MODEL=$m TASKS=$SPLIT SAMPLES=8 SEEDS=eval:final $env OUT=$out sbatch $EXCL slurm/eval_model.sbatch"
  done
done
