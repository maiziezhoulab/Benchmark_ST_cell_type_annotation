#!/bin/bash
# Usage: bash run_spotlight.sh 0503_M4_S

# ======== USER CONFIG ========
H5AD_PATH="/maiziezhou_lab2/yuling/MERFISH_spinal_cord_resolved_0718.h5ad"
LABEL_COL="MERFISH cell type annotation"
SECTION_COL="Section ID"
N_HVG=3000
MARKERS_PER_CLUSTER=100
DOWNSAMPLE_PER_LABEL=100
ALL_SLICES=("0503_F5_T" "0503_F5_C" "0503_F5_L" "0503_F5_S" \
            "0503_F4_C" "0503_F4_T" "0503_F4_S" \
            "0503_F3_C" "0503_F3_L" "0503_F3_T" "0503_F3_S" \
            "0503_M5_C" "0503_M5_T" "0503_M5_S" \
            "0503_M4_C" "0503_M4_L" "0503_M4_T" "0503_M4_S")

# ======== CHECK INPUT ========
if [ $# -ne 1 ]; then
    echo "Usage: bash $0 <test_section_name>"
    exit 1
fi

TEST_SECTION=$1

# Remove the test section from the training list
TRAIN_SLICES=()
for s in "${ALL_SLICES[@]}"; do
    if [ "$s" != "$TEST_SECTION" ]; then
        TRAIN_SLICES+=("$s")
    fi
done

# ======== MAIN LOOP ========
TOTAL_TRAIN_SLICES=${#TRAIN_SLICES[@]}

for ((i=1; i<=TOTAL_TRAIN_SLICES; i++)); do
    TRAIN_SET=$(IFS=','; echo "${TRAIN_SLICES[*]:0:$i}")
    OUTDIR="spotlight_results_${TEST_SECTION}_${i}"
    echo "============================================="
    echo "Running SPOTlight with $i training slice(s)..."
    echo "Train sections: $TRAIN_SET"
    echo "Test section:   $TEST_SECTION"
    echo "Output dir:     $OUTDIR"
    echo "============================================="

    Rscript spotlight_train_apply_score.R \
        --h5ad "$H5AD_PATH" \
        --label_col "$LABEL_COL" \
        --section_col "$SECTION_COL" \
        --train_sections "$TRAIN_SET" \
        --test_section "$TEST_SECTION" \
        --n_hvg $N_HVG \
        --markers_per_cluster $MARKERS_PER_CLUSTER \
        --downsample_per_label $DOWNSAMPLE_PER_LABEL \
        --outdir "$OUTDIR"

    echo "Finished run with $i training slices."
    echo
done
