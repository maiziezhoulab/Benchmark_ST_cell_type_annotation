#!/usr/bin/env Rscript
# Seurat label transfer (FindTransferAnchors + TransferData); the predicted label is predicted.id.
#
# The Seurat calls are copied from the original benchmark scripts in Seurat/:
#   seurat_Mouse.r     run_one_series() L74-104: NormalizeData, FindVariableFeatures, ScaleData, RunPCA
#                      on the query and on the reference, FindTransferAnchors(dims = 1:30,
#                      reference.reduction = "pca"), TransferData(refdata = <label>, dims = 1:30)
#   Kidney_Seurat.r, Seurat_HumanLymph.r, Seurat_development.r, Seurat_regeneration.r and
#   Seurat_scNucleus.r make the same calls (the kidney script processes the reference first).
# Every dataset used these calls with Seurat defaults; the parameters are in methods/Seurat.yaml.
# Reads the runner's raw-count inputs and writes pred.csv, probs.csv (prediction.score.<type>) and
# native.csv. The changes against the original scripts are listed in docs/methods/Seurat.md.
.rr <- Sys.getenv("RUNNER_ROOT")
if (!nzchar(.rr)) .rr <- dirname(dirname(normalizePath(sub("^--file=", "",
                                 grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))))
source(file.path(.rr, "common", "io.R"))
source(file.path(.rr, "adapters", "_lib", "adapter_utils.R"))

ctx <- adapter_start("Seurat")
P <- ctx$P
note_spatial_unused(ctx)  # label transfer on expression only

suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
})

inp <- load_inputs(ctx$args$input, shared_only = isTRUE(req(P, "shared_only")))
dims <- seq_len(as.integer(req(P, "dims")))
# k.filter: the Seurat >= 5.0.0 default is NA (no anchor filtering), which reproduces the published MERFISH
# labels. Seurat 4.x used 200; that value reproduces 98.2% of the published kidney labels (docs/methods/Seurat.md)
k_filter <- if (is.null(P$k_filter) || identical(P$k_filter, "NA")) NA else as.numeric(P$k_filter)

## ========= create Seurat object (original make_seurat_from_counts_meta(), without the CSV reading) =========
make_seurat_from_counts_meta <- function(counts_mat, meta_data) {
  obj <- CreateSeuratObject(counts = counts_mat, meta.data = meta_data)
  return(obj)
}

## ========= seurat_Mouse.r run_one_series() L74-104: same preprocessing for query and reference =========
raw <- make_seurat_from_counts_meta(inp$query_counts, inp$query_obs)
raw <- NormalizeData(raw)
raw <- FindVariableFeatures(raw)
raw <- ScaleData(raw)
raw <- RunPCA(raw)

ref <- make_seurat_from_counts_meta(inp$ref_counts, inp$ref_obs)
ref <- NormalizeData(ref)
ref <- FindVariableFeatures(ref)
ref <- ScaleData(ref)
ref <- RunPCA(ref)

anchors <- FindTransferAnchors(
  reference = ref,
  query = raw,
  dims = dims,
  reference.reduction = "pca",
  k.filter = k_filter
)

predictions <- TransferData(
  anchorset = anchors,
  refdata = ref@meta.data[[RUNNER_LABEL_KEY]],
  dims = dims
)

## ========= outputs (replaces write.csv(predictions)) =========
# TransferData returns predicted.id, prediction.score.<make.names(type)> for every type in
# unique(refdata) order, then prediction.score.max. Map the score columns back to the original labels.
types_in_order <- unique(as.character(ref@meta.data[[RUNNER_LABEL_KEY]]))
score_cols <- grep("^prediction\\.score\\.", names(predictions), value = TRUE)
score_cols <- setdiff(score_cols, "prediction.score.max")
if (length(score_cols) != length(types_in_order) ||
    !identical(score_cols, make.names(paste0("prediction.score.", types_in_order), unique = TRUE)))
  stop("unexpected TransferData score columns; cannot map them to reference labels")
S <- as.matrix(predictions[, score_cols, drop = FALSE])
colnames(S) <- types_in_order
rownames(S) <- rownames(predictions)
chk <- argmax_label(S)
n_diff <- sum(chk$label != predictions$predicted.id, na.rm = TRUE)
if (n_diff) runner_log("note: ", n_diff, " cell(s) where argmax(scores) != predicted.id")

pred <- complete_pred(colnames(inp$query_counts), stats::setNames(predictions$predicted.id, rownames(predictions)))
native <- data.frame(cell_id = rownames(predictions), predicted.id = predictions$predicted.id,
                     prediction.score.max = predictions$prediction.score.max,
                     n_types_at_max = chk$n_tied[rownames(predictions)], stringsAsFactors = FALSE)
runner_log(sprintf("anchors: %d; features used: %d", nrow(anchors@anchors), length(anchors@anchor.features)))

write_outputs(ctx$args$out, pred, probs = S, native = native,
              versions = pkg_versions(c("Seurat", "SeuratObject", "Matrix", "irlba", "RcppAnnoy", "future",
                                        "sctransform"), ctx))
