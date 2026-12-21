#!/usr/bin/env Rscript
# SingleR (de.method = "wilcox") on Seurat LogNormalize values. The predicted label is SingleR's
# `labels`, the rule of the published runs except the kidney (which used pruned.labels; variant `pruned`).
# pruned.labels and delta.next are kept in native.csv.
#
# The SingleR calls are copied from the original benchmark scripts in SingleR/:
#   singleR_mouse.r    CreateSeuratObject -> NormalizeData(LogNormalize, 1e4) -> ScaleData for the
#                      reference and the query, as.SingleCellExperiment(assay = "RNA"),
#                      SingleR(test, ref, labels, de.method = "wilcox")
#   SingleR_Kidney.r, humanLymph_SingleR.r, Development_SingleR.r, regeneration_SingleR.r and
#   SingleR_scNucleus.r make the same calls.
# Parameters are in methods/SingleR.yaml. Reads the runner's raw-count inputs and writes pred.csv,
# probs.csv (SingleR scores) and native.csv. The changes against the original scripts are listed in
# docs/methods/SingleR.md.
.rr <- Sys.getenv("RUNNER_ROOT")
if (!nzchar(.rr)) .rr <- dirname(dirname(normalizePath(sub("^--file=", "",
                                 grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))))
source(file.path(.rr, "common", "io.R"))
source(file.path(.rr, "adapters", "_lib", "adapter_utils.R"))

ctx <- adapter_start("SingleR")
P <- ctx$P
note_spatial_unused(ctx)  # SingleR does not use coordinates

suppressPackageStartupMessages({
  library(Seurat)
  library(SingleCellExperiment)
  library(SummarizedExperiment)
  library(SingleR)
})

inp <- load_inputs(ctx$args$input, shared_only = isTRUE(req(P, "shared_only")))
scale_factor <- num_param(P, "scale_factor")
do_scale <- isTRUE(req(P, "scale_data"))
num_threads <- n_workers(P, "num_threads", ctx$args)

## ================= singleR_mouse.r: normalise reference and query =================
RNAseurat <- CreateSeuratObject(counts = inp$ref_counts, meta.data = inp$ref_obs)
RNAseurat_norm <- NormalizeData(
  RNAseurat,
  normalization.method = req(P, "normalization_method"),
  scale.factor = scale_factor
)
# ScaleData is kept from the original scripts. SingleR reads only the logcounts assay, so it does not change
# the labels, but on a large reference it costs most of the time and memory (scale_data: false skips it).
if (do_scale) RNAseurat_norm <- ScaleData(RNAseurat_norm, assay = "RNA")

STseurat <- CreateSeuratObject(counts = inp$query_counts, meta.data = inp$query_obs)
STseurat_norm <- NormalizeData(
  STseurat,
  normalization.method = req(P, "normalization_method"),
  scale.factor = scale_factor)
if (do_scale) STseurat_norm <- ScaleData(STseurat_norm, assay = "RNA")

ref_data <- as.SingleCellExperiment(RNAseurat_norm, assay = "RNA")
merfish_data <- as.SingleCellExperiment(STseurat_norm, assay = "RNA")
rm(RNAseurat, STseurat); invisible(gc())

## ================= singleR_mouse.r: SingleR classification =================
cell_types <- as.character(RNAseurat_norm@meta.data[[RUNNER_LABEL_KEY]])
rm(RNAseurat_norm, STseurat_norm); invisible(gc())
pred_clust <- SingleR(
  test = merfish_data,
  ref = ref_data,
  labels = cell_types,
  de.method = req(P, "de_method"),
  num.threads = num_threads
)

## ================= outputs (replaces write.csv(as.data.frame(pred_clust))) =================
qcells <- colnames(merfish_data)
S <- as.matrix(pred_clust$scores)
rownames(S) <- qcells
lab <- stats::setNames(as.character(pred_clust$labels), qcells)
rule <- req(P, "label_field")
if (!rule %in% c("labels", "pruned.labels")) stop("label_field must be labels or pruned.labels")
pred_src <- if (rule == "labels") lab else stats::setNames(as.character(pred_clust$pruned.labels), qcells)
pred <- complete_pred(colnames(inp$query_counts), pred_src)
native <- data.frame(cell_id = qcells, labels = lab,
                     pruned.labels = as.character(pred_clust$pruned.labels),
                     delta.next = pred_clust$delta.next,
                     max_score = apply(S, 1, max), stringsAsFactors = FALSE)
runner_log(sprintf("SingleR: %d cells, %d common genes, %d pruned (NA) labels", length(qcells),
                   length(intersect(rownames(merfish_data), rownames(ref_data))),
                   sum(is.na(pred_clust$pruned.labels))))

write_outputs(ctx$args$out, pred, probs = S, native = native,
              versions = pkg_versions(c("SingleR", "Seurat", "SeuratObject", "SingleCellExperiment",
                                        "SummarizedExperiment", "scrapper", "beachmat", "BiocParallel",
                                        "BiocNeighbors", "Matrix"), ctx))
