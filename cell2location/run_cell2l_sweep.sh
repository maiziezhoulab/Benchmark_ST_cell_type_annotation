#!/usr/bin/env bash
# run_cell2l_sweep.sh
# Usage:
#   ./run_cell2l_sweep.sh 0503_M4_S
# Optional env overrides:
#   H5AD=/home/qinh3/ST/data/MERFISH/MERFISH_spinal_cord_resolved_0505.h5ad LABEL_COL="MERFISH cell type annotation" SECTION_COL="Section ID" ./run_cell2l_sweep.sh 0503_M4_S

set -euo pipefail

# ======== CONFIG (override via env) ========
H5AD="${H5AD:-/maiziezhou_lab2/yuling/MERFISH_spinal_cord_resolved_0718.h5ad}"
LABEL_COL="${LABEL_COL:-MERFISH cell type annotation}"
SECTION_COL="${SECTION_COL:-Section ID}"

MAX_EPOCHS_REF="${MAX_EPOCHS_REF:-50}"
MAX_EPOCHS_MAP="${MAX_EPOCHS_MAP:-300}"
N_CELLS_PER_LOCATION="${N_CELLS_PER_LOCATION:-1.0}"
DETECTION_ALPHA="${DETECTION_ALPHA:-50.0}"

PY_SCRIPT="${PY_SCRIPT:-cell2l_pipeline.py}"

# The master ordered list (18 total)
ALL_SLICES=("0503_F5_T" "0503_F5_C" "0503_F5_L" "0503_F5_S"
            "0503_F4_C" "0503_F4_T" "0503_F4_S"
            "0503_F3_C" "0503_F3_L" "0503_F3_T" "0503_F3_S"
            "0503_M5_C" "0503_M5_T" "0503_M5_S"
            "0503_M4_C" "0503_M4_L" "0503_M4_T" "0503_M4_S")

# ======== INPUT ========
if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <TEST_SECTION>"
  exit 1
fi
TEST_SECTION="$1"

# Verify test is in list
found=0
for s in "${ALL_SLICES[@]}"; do
  [[ "$s" == "$TEST_SECTION" ]] && found=1 && break
done
if [[ $found -ne 1 ]]; then
  echo "Error: TEST_SECTION '$TEST_SECTION' not found in ALL_SLICES list."
  exit 1
fi

# Build training pool (all except test)
TRAIN_POOL=()
for s in "${ALL_SLICES[@]}"; do
  [[ "$s" != "$TEST_SECTION" ]] && TRAIN_POOL+=("$s")
done

TOTAL="${#TRAIN_POOL[@]}"
if [[ $TOTAL -lt 1 ]]; then
  echo "Nothing to train on."
  exit 1
fi

# We cap at 17 (because 18 total - 1 test = 17)
MAX_REF=17
if [[ $TOTAL -lt $MAX_REF ]]; then
  MAX_REF=$TOTAL
fi

echo "[INFO] Test slice: $TEST_SECTION"
echo "[INFO] Training pool (${TOTAL}): ${TRAIN_POOL[*]}"
echo "[INFO] Will run i = 1..${MAX_REF}"

for ((i=1; i<=MAX_REF; i++)); do
  # Select the first i from TRAIN_POOL (ordered)
  subset=("${TRAIN_POOL[@]:0:$i}")

  # Comma-separated for the Python flag
  train_csv=$(IFS=','; echo "${subset[*]}")

  # Expressive outdir name: c2l_<TEST>__ref<i>of<MAX>__<slice1+slice2+...>
  train_short=$(IFS='+'; echo "${subset[*]}")
  OUTDIR="c2l_${TEST_SECTION}__ref${i}of${MAX_REF}__${train_short}"

  echo "------------------------------------------------------------"
  echo "[RUN] i=${i}: train (${i}) = ${subset[*]}"
  echo "[RUN] OUTDIR = ${OUTDIR}"
  echo "------------------------------------------------------------"

  python "$PY_SCRIPT" \
    --h5ad "$H5AD" \
    --label_col "$LABEL_COL" \
    --section_col "$SECTION_COL" \
    --train_sections "$train_csv" \
    --test_section "$TEST_SECTION" \
    --outdir "$OUTDIR" \
    --max_epochs_ref "$MAX_EPOCHS_REF" \
    --max_epochs_map "$MAX_EPOCHS_MAP" \
    --n_cells_per_location "$N_CELLS_PER_LOCATION" \
    --detection_alpha "$DETECTION_ALPHA"
done
