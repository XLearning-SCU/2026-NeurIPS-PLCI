#!/usr/bin/env bash
# Run the full table or one dataset / IIR. The caller controls CUDA visibility.
set -euo pipefail
usage() {
  echo "Usage: bash script/run.sh [all|Scene15|LandUse21|Reuters|CCV20|HandWritten] [all|0|0.2|0.5|0.8]" >&2
}
if (( $# > 2 )); then usage; exit 2; fi
case "${1:-all}" in
  all) datasets=(Scene15 LandUse21 Reuters CCV20 HandWritten) ;;
  Scene15|LandUse21|Reuters|CCV20|HandWritten) datasets=("$1") ;;
  -h|--help) usage; exit 0 ;;
  *) usage; exit 2 ;;
esac
case "${2:-all}" in
  all) rates=(0 0.2 0.5 0.8) ;;
  0|0.2|0.5|0.8) rates=("$2") ;;
  *) usage; exit 2 ;;
esac
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for dataset in "${datasets[@]}"; do
  case "$dataset" in
    Scene15) file=Scene_15.mat ;;
    LandUse21) file=LandUse_21.mat ;;
    Reuters) file=Reuters_dim10.mat ;;
    CCV20) file=CCV.mat ;;
    HandWritten) file=HandWritten.mat ;;
  esac
  if [[ ! -f "data/$file" ]]; then
    echo "Missing data/$file. See README.md for the expected inputs." >&2
    exit 1
  fi
done
if [[ -n "${PLCI_OUT:-}" ]]; then
  out="$PLCI_OUT"
  mkdir -p "$out"
else
  mkdir -p results
  out=$(mktemp -d results/table1_XXXXXX)
fi
printf 'Results in %s\n' "$out"
for dataset in "${datasets[@]}"; do
  mkdir -p "$out/$dataset"
  for rate in "${rates[@]}"; do
    dest="$out/$dataset/$rate"
    mkdir "$dest" || { echo "Use a fresh output path for $dest" >&2; exit 1; }
    cmd=(python -u main_train.py
      --config_file "config/$dataset.yaml"
      --train_type Mixture --test_type Mixture --which_model Ours
      --fp_ratio "$rate" --missing_rate "$rate" --incomplete_ratio 0.1
      --missing_loss_weight 0.2 --sparse_topk 3 --sparse_temp 0.5
      --missing_start_epoch 150 --min_missing_conf 0.9
      --shuffle_noisy_view view2 --realign_anchor_view view1
      --output_dir "$dest" --evaluation walk --protocol yaml
      --seed_offset 0 --final_only --num_workers 0 --cached_batches)
    printf '%q ' "${cmd[@]}" > "$dest/command.sh"
    printf '\n' >> "$dest/command.sh"
    "${cmd[@]}" 2>&1 | tee "$dest/training.log"
  done
done
