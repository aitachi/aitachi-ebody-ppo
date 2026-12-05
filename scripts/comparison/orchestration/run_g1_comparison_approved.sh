#!/usr/bin/env bash
set -euo pipefail

root=${G1_EXPERIMENT_ROOT:?set G1_EXPERIMENT_ROOT}
label=${1:?task label}
algo=${2:?algorithm}
case "$label" in
  walk) task=Custom-Walk-Flat-Unitree-G1 ;;
  backward) task=Custom-Backward-Flat-Unitree-G1 ;;
  dance) task=Custom-DanceStepV2-Flat-Unitree-G1 ;;
  getup) task=Custom-GetupGroundedV2-Flat-Unitree-G1 ;;
  *) exit 2 ;;
esac
task=${G1_TASK_OVERRIDE:-$task}

engine="$root/mjlab"
if [[ -d "$root/logs/comparison/runtime/mjlab" ]]; then
  engine="$root/logs/comparison/runtime/mjlab"
fi
if [[ ${G1_FORCE_DISPATCH:-0} != 1 && -f "$root/logs/comparison/dispatch/${algo}_$label" ]]; then
  exit 0
fi
cd "$engine"
export PYTHONPATH="$engine/src"
uv_bin=${G1_UV:-uv}
export PYTHONUNBUFFERED=1 MUJOCO_GL=${MUJOCO_GL:-disable}
out="$root/logs/comparison/${algo}_$label"
mkdir -p "$out"
exec > "$out/run.log" 2>&1
if [[ "$label" == dance || "$label" == getup ]]; then
  review=${G1_REVIEW_PATH:-"$root/logs/refine_$label/visual-pass"}
  printf 'Waiting for the confirmed refinement rollout at %s\n' "$review"
  while [[ ! -s "$review" ]]; do sleep 20; done
fi
date -Is > "$out/started"
if [[ "$algo" == ppo ]]; then
  "$uv_bin" run --project "$root/mjlab" --no-sync python scripts/g1_ppo_experiment.py \
    --task "$task" --output "$out" --num-envs 4096 --iterations 611
else
  "$uv_bin" run --project "$root/mjlab" --no-sync python scripts/g1_offpolicy_experiment.py \
    --task "$task" --algo "$algo" --num-envs 4096 --total-steps 60063744 \
    --log-root "$out/train"
  out_train=("$out"/train/*)
  ln -sfn "${out_train[0]}/final.pt" "$out/final.pt"
fi
date -Is > "$out/trained"

checkpoints=("$out"/model_{150,300,450}.pt "$out/final.pt")
if [[ "$algo" != ppo ]]; then
  shopt -s nullglob
  checkpoints=("${out_train[0]}"/steps_*.pt "$out/final.pt")
fi
mkdir -p "$out/eval"
for ck in "${checkpoints[@]}"; do
  [[ -f "$ck" ]] || continue
  file=${ck##*/}
  case "$file" in
    model_*) iteration=${file#model_}; steps=$(( (${iteration%.pt} + 1) * 98304 )) ;;
    steps_*) steps=${file#steps_}; steps=${steps%.pt} ;;
    final.pt) steps=60063744 ;;
  esac
  "$uv_bin" run --project "$root/mjlab" --no-sync python scripts/g1_evaluate.py --task "$task" --algo "$algo" \
    --checkpoint "$ck" --output "$out/eval/$steps.json"
done
date -Is > "$out/completed"
