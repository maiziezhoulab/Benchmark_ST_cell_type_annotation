#!/usr/bin/env bash
# run_dwls_sweep.sh
# Usage:
#   ./run_dwls_sweep.sh 0503_M4_S
#
# Works with mixed managers:
#   PY_ENV=clustering PY_ENV_TOOL=conda R_ENV=giotto-r44 R_ENV_TOOL=micromamba ./run_dwls_sweep.sh 0503_M4_S

set -euo pipefail

# ---------- CONFIG ----------
H5AD="${H5AD:-/maiziezhou_lab2/yuling/MERFISH_spinal_cord_resolved_0718.h5ad}"
LABEL_COL="${LABEL_COL:-MERFISH cell type annotation}"
SPATIAL_KEY="${SPATIAL_KEY:-spatial}"

PY_REF="${PY_REF:-export_reference_from_h5ad.py}"
PY_CELLS="${PY_CELLS:-export_cells_no_binning.py}"
R_DWLS="${R_DWLS:-run_dwls.R}"

PY_ENV="${PY_ENV:-clustering}"
R_ENV="${R_ENV:-giotto-r44}"
PY_ENV_TOOL="${PY_ENV_TOOL:-}"
R_ENV_TOOL="${R_ENV_TOOL:-}"

ALL_SLICES=("0503_F5_T" "0503_F5_L" "0503_F5_S" "0503_F5_C"
            "0503_F4_T" "0503_F4_S" "0503_F3_C" "0503_F3_L" "0503_F3_T" "0503_F3_S"
            "0503_M5_C" "0503_M5_T" "0503_M5_S"
            "0503_M4_C" "0503_M4_L" "0503_M4_T" "0503_F4_C" "0503_M4_S")

_have() { command -v "$1" >/dev/null 2>&1; }

_detect_tool_for_env() {
  local envname="$1"
  if _have conda && conda run -n "$envname" python - <<<'import sys; sys.exit(0)' >/dev/null 2>&1; then
    echo conda; return
  fi
  if _have micromamba && micromamba run -n "$envname" bash -c 'exit 0' >/dev/null 2>&1; then
    echo micromamba; return
  fi
  echo ""
}

_run_with_tool() {
  local tool="$1"; shift
  local envname="$1"; shift
  case "$tool" in
    conda) conda run -n "$envname" "$@" ;;
    micromamba) micromamba run -n "$envname" "$@" ;;
    *) echo "[ERROR] Unknown env manager for '$envname'" >&2; exit 1 ;;
  esac
}

run_in_env () {
  local envname="$1"; shift
  local hint="$1"; shift
  local tool="$hint"
  if [[ -z "$tool" ]]; then
    tool="$(_detect_tool_for_env "$envname")"
  fi
  if [[ -z "$tool" ]]; then
    echo "[ERROR] Could not detect manager for env '$envname'." >&2
    exit 1
  fi
  _run_with_tool "$tool" "$envname" "$@"
}

# ---------- INPUT ----------
if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <TEST_SECTION>"
  exit 1
fi
TEST="$1"

# Verify test slice
have=0
for s in "${ALL_SLICES[@]}"; do
  [[ "$s" == "$TEST" ]] && have=1 && break
done
if [[ $have -ne 1 ]]; then
  echo "Error: test slice '$TEST' not found."
  exit 1
fi

# Training pool
TRAIN_POOL=()
for s in "${ALL_SLICES[@]}"; do
  [[ "$s" != "$TEST" ]] && TRAIN_POOL+=("$s")
done
TOTAL=${#TRAIN_POOL[@]}
MAX_REF=$(( TOTAL < 17 ? TOTAL : 17 ))

echo "[INFO] Test slice: $TEST"
echo "[INFO] Training pool (${TOTAL}): ${TRAIN_POOL[*]}"
echo "[INFO] Sweep sizes: 1..${MAX_REF}"
echo

# ---------- (1) Export target cells ----------
WORK_DIR="work_cells_${TEST}"
COUNTS_PATH="${WORK_DIR}/giotto_counts.txt"
COORDS_PATH="${WORK_DIR}/giotto_coords.txt"

if [[ -f "$COUNTS_PATH" && -f "$COORDS_PATH" ]]; then
  echo "[SKIP] Target export exists: ${WORK_DIR}"
else
  echo "[STEP] Export target cells: ${TEST} -> ${WORK_DIR}"
  mkdir -p "$WORK_DIR"
  run_in_env "$PY_ENV" "$PY_ENV_TOOL" python "$PY_CELLS" \
    --h5ad "$H5AD" \
    --section "$TEST" \
    --annotation-col "$LABEL_COL" \
    --spatial-key "$SPATIAL_KEY" \
    --outdir "$WORK_DIR"
fi
echo

# ---------- (2) Sweep ----------
for ((i=1; i<=MAX_REF; i++)); do
  subset=( "${TRAIN_POOL[@]:0:$i}" )
  train_join=$(IFS='+'; echo "${subset[*]}")

  REF_DIR="ref_train_${TEST}__ref${i}of${MAX_REF}__${train_join}"
  RES_DIR="results_${TEST}__ref${i}of${MAX_REF}__${train_join}"
  mkdir -p "$REF_DIR" "$RES_DIR"

  REF_MATRIX="${REF_DIR}/ref_sc_matrix.txt"
  REF_LABELS="${REF_DIR}/ref_celltypes.txt"

  echo "------------------------------------------------------------"
  echo "[RUN] i=${i}   train: ${subset[*]}"
  echo "[DIR] REF=${REF_DIR}"
  echo "[DIR] RES=${RES_DIR}"
  echo "------------------------------------------------------------"

  if [[ -f "$REF_MATRIX" && -f "$REF_LABELS" ]]; then
    echo "[SKIP] Reference export exists: ${REF_DIR}"
  else
    run_in_env "$PY_ENV" "$PY_ENV_TOOL" python "$PY_REF" \
      --h5ad "$H5AD" \
      --section ${subset[*]} \
      --annotation-col "$LABEL_COL" \
      --normalize-ref \
      --outdir "$REF_DIR"
  fi

  run_in_env "$R_ENV" "$R_ENV_TOOL" Rscript --vanilla "$R_DWLS" \
    "$COUNTS_PATH" \
    "$COORDS_PATH" \
    "$REF_MATRIX" \
    "$REF_LABELS" \
    "$RES_DIR"

  echo
done

echo "[DONE] DWLS sweep for test slice ${TEST}."
