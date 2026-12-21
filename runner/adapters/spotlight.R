#!/usr/bin/env Rscript
# SPOTlight adapter: SPOTlight 1.12.2 (Bioconductor 3.21, R 4.5.1; env spotlight_bioc), the version behind the
# published runs, running the procedure of the original benchmark script with seeds from --seed.
# Marker rule per setting family (variants; the job lists pick them): gene panels (< 1,000 shared genes) use
# top100_markers (the original rule), whole-transcriptome settings use default (the vignette's mean.AUC > 0.8);
# default everywhere is the sensitivity row.
# pred.csv = argmax of the SPOTlight proportions (res$mat; recoded to the reference types when the model was
# trained on source labels, see "Kidney only"); probs.csv = res$mat (summed into the reference types in that
# case; 1.12.2 applies no min_prop cut); cells with no proportion (all-zero / NaN row) -> 'unassigned'.
# native.csv = res_ss (residual sum of squares), n_tied_max, all_zero (+ kidney: the source-label argmax, the
# argmax of the summed proportions, the source-label proportions).
#
# Steps = the original script spotlight_train_apply_score.R (MERFISH; described in SPOTlight/README.md) and its
# kidney version, written with the package vignette's code (doc/SPOTlight_kidney.R, chunk names in brackets):
#   [lognorm]    sce <- logNormCounts(sce)
#   [variance]   genes <- !grepl(regex, rownames(sce)); dec <- modelGeneVar(sce, subset.row = genes);
#                hvg <- getTopHVGs(dec, n = 3000)
#   [downsample] at most n_cells_per_type per type; original rule: sample() only above the cap; BEFORE the
#                markers                                                    (marker_cells, downsample_rule)
#   [mgs]        colLabels(sce) <- labels; mgs <- scoreMarkers(sce, subset.row = genes)
#   [mgs-df]     variant rule (mean.AUC > 0.8, or top 100 by mean.AUC); marker table ordered as the original
#                script's dplyr group_by/arrange (types in C-locale order, genes by decreasing mean.AUC)
#   [SPOTlight]  SPOTlight(x = sce, y = spe, groups, mgs = mgs_df, hvg, weight_id = "mean.AUC",
#                group_id = "cluster", gene_id = "gene") = trainNMF(y = rownames(spe)) + runDeconvolution:
#                scale TRUE, min_prop unused by 1.12.2, threads = blas_threads
# Kidney only (setting overrides in methods/SPOTlight.yaml), as the original kidney script:
#   labels  source_label_key = name: trained on the 26 raw snRNA labels, argmax recoded to the 20 reference types
#           afterwards with label_recode (the same map as the exporter's label_map)
#   genes   shared_only = false + restrict_to_shared_after_selection: size factors, HVGs and markers on the full
#           transcriptome, then HVGs and markers restricted to the genes shared with the query; genes with no
#           counts in the reference or the query are dropped first; drop_zero_query_cells: query cells with no
#           counts are left out of the deconvolution and written 'unassigned'
# Deviations (docs/methods/SPOTlight.md): types without any marker get their top marker_fallback_n markers
# (trainNMF stops otherwise); reference cells with zero counts are dropped (logNormCounts stops); sample() is
# guarded for one-cell types under the vignette draw rule; seed = --seed (original scripts: 1).
# Threads: BLAS and OpenMP are pinned to blas_threads whatever the runner's --threads. SPOTlight() passes
# threads = blas_threads to trainNMF only; runDeconvolution runs with its default threads = 0 (the OpenMP default),
# which omp_set_num_threads(blas_threads) pins. On 1.12.2 the result does not depend on the thread count
# (byte-identical outputs at 1, 2 and 4 threads); the pin fixes the CPU budget.
# Locale: split() orders the types by collation, and that order sets the downsample's RNG stream (and the order of
# the topic profiles). The published runs and every reproduction used R's ICU collation for en_US (the column order
# of the published proportions = ICU order; glibc strcoll orders the MERFISH "M-ex-*" types differently). So the
# adapter sets LC_COLLATE and LC_CTYPE to the `locale` param (en_US.UTF-8) AND the ICU collator
# (icuSetCollate(locale = "en_US")): an R started in the C locale has ICU collation off, and Sys.setlocale() alone
# would give glibc's order. Stops if either fails.
.rr <- Sys.getenv("RUNNER_ROOT")
if (!nzchar(.rr)) .rr <- dirname(dirname(normalizePath(sub("^--file=", "",
                                 grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))))
source(file.path(.rr, "common", "io.R"))
source(file.path(.rr, "adapters", "_lib", "adapter_utils.R"))

ctx <- adapter_start("SPOTlight")
P <- ctx$P
seed <- ctx$args$seed
blas_threads <- as.integer(req(P, "blas_threads"))
if (blas_threads > 0) {   # before any BLAS call
  if (!requireNamespace("RhpcBLASctl", quietly = TRUE))
    stop("blas_threads = ", blas_threads, " needs the R package RhpcBLASctl (or set blas_threads = 0 and ",
         "keep --threads equal across all SPOTlight jobs)", call. = FALSE)
  RhpcBLASctl::blas_set_num_threads(blas_threads)
  RhpcBLASctl::omp_set_num_threads(blas_threads)
  if (RhpcBLASctl::blas_get_num_procs() != blas_threads)
    stop("could not pin the BLAS threads to ", blas_threads, " (BLAS reports ",
         RhpcBLASctl::blas_get_num_procs(), ")", call. = FALSE)
  runner_log("BLAS/OpenMP threads pinned to blas_threads = ", blas_threads, " (runner --threads ",
             ctx$args$threads, ")")
}
note_spatial_unused(ctx)  # SPOTlight's deconvolution uses no coordinates (only its plots do)
locale <- req(P, "locale")   # before anything sorts or reads labels (see the header)
for (lc in c("LC_COLLATE", "LC_CTYPE")) {
  if (!nzchar(suppressWarnings(Sys.setlocale(lc, locale))))
    stop("could not set ", lc, " to '", locale, "' (needed so that a seed reproduces the original run's cells)",
         call. = FALSE)
}
if (!isTRUE(capabilities("ICU")))
  stop("this R has no ICU: the type order (and so the original run's cells for a seed) needs ICU collation", call. = FALSE)
icu_locale <- sub("[.@].*$", "", locale)   # en_US.UTF-8 -> en_US
icuSetCollate(locale = icu_locale)
if (!identical(icuGetCollate("valid"), icu_locale))
  stop("ICU collator not set to '", icu_locale, "' (icuGetCollate('valid') = ", icuGetCollate("valid"), ")", call. = FALSE)
runner_log("locale: LC_COLLATE = ", Sys.getlocale("LC_COLLATE"), ", LC_CTYPE = ", Sys.getlocale("LC_CTYPE"),
           ", ICU collator = ", icuGetCollate("valid"))
marker_cells <- match.arg(req(P, "marker_cells"), c("downsampled", "full"))
downsample_rule <- match.arg(req(P, "downsample_rule"), c("haoran", "vignette"))
shared_only <- isTRUE(req(P, "shared_only"))
restrict <- isTRUE(req(P, "restrict_to_shared_after_selection"))
if (restrict && shared_only)
  stop("restrict_to_shared_after_selection needs shared_only: false (selection on the full transcriptome)")
drop_zero_q <- isTRUE(req(P, "drop_zero_query_cells"))
src_key <- P$source_label_key
if (!is.null(src_key) && !nzchar(src_key)) src_key <- NULL
recode <- unlist(P$label_recode %||% list())

suppressPackageStartupMessages({
  library(SPOTlight)
  library(SingleCellExperiment)
  library(scuttle)
  library(scran)
  library(Matrix)
})

inp <- load_inputs(ctx$args$input, shared_only = shared_only)
query_cells <- colnames(inp$query_counts)
ref_types <- inp$ref_types

sce <- SingleCellExperiment(assays = list(counts = inp$ref_counts))
std_lab <- as.character(inp$ref_obs[colnames(sce), RUNNER_LABEL_KEY])
recode_to_ref <- function(x) {   # identity for source labels that the map does not list
  out <- as.character(x); hit <- !is.na(out) & out %in% names(recode)
  out[hit] <- unname(recode[out[hit]]); out
}
if (!is.null(src_key)) {
  ## kidney: train on the source labels, recode the argmax afterwards; the map must give ref cell_type exactly
  if (!src_key %in% names(inp$ref_obs)) stop("ref_obs.csv has no source_label_key column '", src_key, "'")
  src_lab <- as.character(inp$ref_obs[colnames(sce), src_key])
  bad <- recode_to_ref(src_lab) != std_lab
  if (any(bad)) stop("label_recode does not reproduce ref '", RUNNER_LABEL_KEY, "' for ", sum(bad), " cells, e.g. ",
                     paste(head(unique(paste(src_lab[bad], "->", std_lab[bad])), 5), collapse = "; "))
  sce$cell_type <- src_lab
  runner_log("training labels: '", src_key, "' (", length(unique(src_lab)), " classes), recoded to ",
             length(ref_types), " reference types after the argmax")
} else {
  sce$cell_type <- std_lab
}
spe <- SingleCellExperiment(assays = list(counts = inp$query_counts))  # SPOTlight only needs the counts
rm(inp); invisible(gc())

shared <- intersect(rownames(sce), rownames(spe))
if (restrict) {
  ## kidney gene space: genes with no counts in the reference or in the query are dropped, then the shared set
  n_g0 <- c(ref = sum(Matrix::rowSums(counts(sce)) == 0), query = sum(Matrix::rowSums(counts(spe)) == 0))
  sce <- sce[Matrix::rowSums(counts(sce)) > 0, ]
  spe <- spe[Matrix::rowSums(counts(spe)) > 0, ]
  shared <- intersect(rownames(sce), rownames(spe))
  runner_log("restrict_to_shared_after_selection: genes with no counts dropped (ref ", n_g0[["ref"]], ", query ",
             n_g0[["query"]], "); ", nrow(sce), " reference genes for selection, ", length(shared), " shared")
}
# deviation (all settings; the original kidney script does the same): reference cells with no counts on the
# genes used make logNormCounts() stop ("size factors should be positive"); they carry no information and are dropped
n_zero_ref <- sum(Matrix::colSums(counts(sce)) == 0)
if (n_zero_ref > 0) {
  if (!isTRUE(req(P, "drop_zero_ref_cells"))) stop(n_zero_ref, " reference cells have zero counts on the genes used")
  runner_log("dropping ", n_zero_ref, " reference cell(s) with zero counts on the ", nrow(sce), " genes")
  sce <- sce[, Matrix::colSums(counts(sce)) > 0]
}
# as the original kidney script: query cells with no counts are left out of the deconvolution; they get 'unassigned'
q_zero <- Matrix::colSums(counts(spe)) == 0
if (drop_zero_q && any(q_zero)) {
  runner_log("leaving ", sum(q_zero), " zero-count query cell(s) out of the deconvolution (-> unassigned)")
  spe <- spe[, !q_zero]
}

## [lognorm]
sce <- logNormCounts(sce)

## [variance]
genes <- !grepl(pattern = req(P, "exclude_genes_regex"), x = rownames(sce))
dec <- modelGeneVar(sce, subset.row = genes)
hvg <- getTopHVGs(dec, n = as.integer(req(P, "n_hvg")))
n_hvg_selected <- length(hvg)
if (restrict) hvg <- intersect(hvg, shared)   # as the original kidney script

## [downsample] original script: before the markers (marker_cells = downsampled), sample() only above the cap
## (downsample_rule = haoran; its downsample_by_label()). The vignette: markers first, sample() on every type.
downsample <- function(sce) {
  set.seed(seed)   # again (harmless): the downsample does not depend on anything that drew from the RNG before
  idx <- split(seq(ncol(sce)), sce$cell_type)
  n_cells <- as.integer(req(P, "n_cells_per_type"))
  cs_keep <- lapply(idx, function(i) {
    n <- length(i)
    if (downsample_rule == "haoran")
      return(if (n <= n_cells) i else sample(i, n_cells))
    if (n < n_cells)
      n_cells <- n
    if (n == 1L) return(i)   # guard: sample(i, 1) with a single index would sample from 1:i
    sample(i, n_cells)
  })
  sce[, unlist(cs_keep)]
}
if (marker_cells == "downsampled") {
  sce <- downsample(sce)
  runner_log("downsampled reference (before the markers): ", ncol(sce), " cells")
}

## [mgs]
colLabels(sce) <- colData(sce)$cell_type
mgs <- scoreMarkers(sce, subset.row = genes)

## [mgs-df]
min_auc <- num_param(P, "marker_min_auc")
n_marker_rows_selected <- 0L
mgs_fil <- lapply(names(mgs), function(i) {
  x <- mgs[[i]]
  # Filter and keep relevant marker genes, those with AUC > 0.8
  x <- x[x$mean.AUC > min_auc, ]
  # Sort the genes from highest to lowest weight
  x <- x[order(x$mean.AUC, decreasing = TRUE), ]
  # variant top100_markers (marker_top_n; null in the vignette rule): keep the top n
  if (!is.null(P$marker_top_n)) x <- x[seq_len(min(as.integer(P$marker_top_n), nrow(x))), ]
  n_marker_rows_selected <<- n_marker_rows_selected + nrow(x)
  if (restrict) x <- x[rownames(x) %in% shared, ]   # kidney gene space: restrict after the selection
  # Add gene and cluster id to the dataframe
  x$gene <- rownames(x)
  x$cluster <- rep(i, nrow(x))
  data.frame(x)
})
names(mgs_fil) <- names(mgs)
# deviation: trainNMF() requires every group to have a marker (stopifnot(groups %in% mgs$cluster));
# a type with none left gets its top marker_fallback_n genes by mean.AUC (among the shared genes on the kidney)
fb_n <- as.integer(req(P, "marker_fallback_n"))
no_mk <- names(mgs_fil)[vapply(mgs_fil, nrow, 0L) == 0L]
if (length(no_mk)) {
  if (fb_n <= 0) stop(length(no_mk), " type(s) have no marker with mean.AUC > ", min_auc, ": ",
                      paste(no_mk, collapse = ", "))
  runner_log(length(no_mk), " type(s) without a marker at mean.AUC > ", min_auc, " -> top ", fb_n,
             " by mean.AUC: ", paste(no_mk, collapse = ", "))
  for (i in no_mk) {
    x <- mgs[[i]]
    if (restrict) x <- x[rownames(x) %in% shared, ]
    x <- x[order(x$mean.AUC, decreasing = TRUE), ][seq_len(min(fb_n, nrow(x))), ]
    x$gene <- rownames(x)
    x$cluster <- rep(i, nrow(x))
    mgs_fil[[i]] <- data.frame(x)
  }
}
# row order of the marker table as the original script's dplyr group_by() + arrange(.by_group = TRUE): the types
# in C-locale order (the vignette's rbind follows names(mgs)). It only sets the order of the model genes, i.e. the
# floating-point summation order (without it: max relative res_ss difference 5e-13 on MERFISH k = 17)
mgs_df <- do.call(rbind, mgs_fil[sort(names(mgs_fil), method = "radix")])
runner_log(sprintf("markers: %d rows, %d unique genes, %d types; hvg %d%s", nrow(mgs_df),
                   length(unique(mgs_df$gene)), length(unique(mgs_df$cluster)), length(hvg),
                   if (restrict) sprintf(" (selected %d marker rows and %d HVGs on %d genes, then restricted to %d shared)",
                                         n_marker_rows_selected, n_hvg_selected, nrow(sce), length(shared)) else ""))

## [downsample] (vignette order)
if (marker_cells == "full") {
  sce <- downsample(sce)
  runner_log("downsampled reference: ", ncol(sce), " cells")
}

## [SPOTlight]
res <- SPOTlight(
  x = sce,
  y = spe,
  groups = as.character(sce$cell_type),
  mgs = mgs_df,
  hvg = hvg,
  weight_id = "mean.AUC",
  group_id = "cluster",
  gene_id = "gene",
  scale = isTRUE(req(P, "scale")),
  min_prop = num_param(P, "min_prop"),   # accepted by 1.12.2 but not used (no cut)
  threads = max(blas_threads, 0L),       # passed to trainNMF only (runDeconvolution: 0 = the pinned OpenMP default);
  verbose = TRUE)                        # no effect on the result

## model genes = the rows of the trained W (exact); training cells with no counts on them are kept
## (1.12.2 trains on them without NaN) and counted
mod_genes <- rownames(res$NMF$w)
n_zero_mod <- sum(Matrix::colSums(counts(sce)[mod_genes, , drop = FALSE]) == 0)
if (n_zero_mod > 0)
  runner_log(n_zero_mod, " training cell(s) have zero counts on the ", length(mod_genes), " model genes (kept)")

mat <- as.matrix(res$mat)
stopifnot(nrow(mat) == ncol(spe), all(rownames(mat) %in% query_cells))

## outputs
am <- argmax_label(mat)                      # argmax over the training labels (original scripts: max.col, ties first)
native <- data.frame(cell_id = rownames(mat), res_ss = as.numeric(res$res_ss[rownames(mat)]),
                     n_tied_max = am$n_tied, all_zero = is.na(am$label), stringsAsFactors = FALSE)
if (!is.null(src_key)) {
  lab <- stats::setNames(recode_to_ref(am$label), names(am$label))   # kidney: then recode (NA stays NA)
  src_types <- colnames(mat)
  M <- outer(recode_to_ref(src_types), ref_types, "==") * 1          # source label x reference type
  probs <- mat %*% M; dimnames(probs) <- list(rownames(mat), ref_types)
  probs <- probs[, colSums(M) > 0, drop = FALSE]                     # reference types the model can predict
  am_sum <- argmax_label(probs)
  native$pred_source_label <- unname(am$label)
  native$pred_summed_argmax <- unname(am_sum$label)
  native <- cbind(native, stats::setNames(as.data.frame(mat, check.names = FALSE), paste0("source_prop::", src_types)))
  runner_log(sum(lab != am_sum$label, na.rm = TRUE), " cell(s) where the recoded argmax differs from the argmax of ",
             "the summed proportions (pred.csv = the recoded argmax, as in the original script)")
} else {
  lab <- am$label
  probs <- mat
}
native$zero_count_query_cell <- FALSE
left_out <- setdiff(query_cells, rownames(mat))   # zero-count query cells left out (drop_zero_query_cells)
if (length(left_out)) {
  add <- native[rep(NA_integer_, length(left_out)), , drop = FALSE]
  add$cell_id <- left_out; add$all_zero <- TRUE; add$zero_count_query_cell <- TRUE
  native <- rbind(native, add)
}
pred <- complete_pred(query_cells, lab)
v <- pkg_versions(c("SPOTlight", "scran", "scuttle", "SingleCellExperiment", "sparseMatrixStats", "Rcpp",
                    "RcppEigen", "BiocVersion"), ctx)
v$method <- "SPOTlight"
v$spatial_info_used <- "none (SPOTlight uses coordinates only for plotting)"
v$training_labels <- list(key = src_key %||% RUNNER_LABEL_KEY, n_classes = length(unique(sce$cell_type)),
                          recoded_to_reference_types = !is.null(src_key))
v$markers_fallback_types <- as.list(no_mk)
v$n_marker_rows <- nrow(mgs_df)
v$n_marker_genes <- length(unique(mgs_df$gene))
v$n_hvg_used <- length(hvg)
v$restrict_to_shared_after_selection <- restrict
if (restrict) v$restriction <- list(n_genes_for_selection = nrow(sce), n_shared_genes = length(shared),
                                    n_hvg_selected = n_hvg_selected, n_marker_rows_selected = n_marker_rows_selected)
v$n_reference_cells_dropped_zero_counts <- n_zero_ref
v$n_query_cells_zero_counts <- sum(q_zero)
v$n_query_cells_left_out_zero_counts <- if (drop_zero_q) sum(q_zero) else 0L
v$n_reference_cells_zero_model_genes_kept <- n_zero_mod
v$n_model_genes <- length(mod_genes)
v$marker_cells <- marker_cells
v$downsample_rule <- downsample_rule
v$n_reference_cells_after_downsampling <- ncol(sce)
v$locale <- list(LC_COLLATE = Sys.getlocale("LC_COLLATE"), LC_CTYPE = Sys.getlocale("LC_CTYPE"),
                 ICU_collator = icuGetCollate("valid"))
v$blas_threads <- if (blas_threads > 0) blas_threads else paste0("not pinned (--threads ", ctx$args$threads, ")")
if (blas_threads > 0) v$RhpcBLASctl <- as.character(utils::packageVersion("RhpcBLASctl"))
write_outputs(ctx$args$out, pred, probs = probs, native = native, versions = v)
