#!/usr/bin/env Rscript
# RCTD (spacexr) adapter, doublet mode. Writes pred.csv = first_type for every fitted cell (the rule used
# for the published labels; the reject class is not used), probs.csv = the full-mode weights and
# native.csv = the results_df columns and the doublet weights.
#
# The RCTD calls follow the original scripts in RCTD/:
#   RCTD_MouseSpinal.r      MERFISH: make_reference_from_series() L45-83, plan/options L105-106,
#                           create.RCTD L115-121, run.RCTD L123-126
#   *_createObject.r        query SpatialRNA(coords, counts) (e.g. Kidney_createObject.r L65)
#   kidney_RCTD.r           kidney: create.RCTD L47-53, config L55-57, run.RCTD L65
#   Kidney_createObject.r   kidney: Reference(counts, cell_types, min_UMI = 1) L36
#   development_RCTD.r, scNucleus.r and the lymph-node script: the other datasets (lymph node with
#                           UMI_min_sigma 55 as in the published run; HumanLymph_rctd.r here sets 80)
# The per-setting parameter values are in methods/RCTD.yaml (default_params + setting_overrides, resolved
# by the runner into params.json). Every change against the original code is listed in docs/methods/RCTD.md.
.rr <- Sys.getenv("RUNNER_ROOT")
if (!nzchar(.rr)) .rr <- dirname(dirname(normalizePath(sub("^--file=", "",
                                 grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))))
source(file.path(.rr, "common", "io.R"))
source(file.path(.rr, "adapters", "_lib", "adapter_utils.R"))

ctx <- adapter_start("RCTD")
P <- ctx$P
note_spatial_unused(ctx)  # doublet mode does not use the coordinates

suppressPackageStartupMessages({
  library(spacexr)
  library(Matrix)
  library(future)
})
Sys.setenv("OMP_NUM_THREADS" = "1", "OPENBLAS_NUM_THREADS" = "1", "MKL_NUM_THREADS" = "1")  # as the original scripts (e.g. scNucleus.r L4)

inp <- load_inputs(ctx$args$input, shared_only = isTRUE(req(P, "shared_only")))

CELL_MIN_INSTANCE <- as.integer(req(P, "CELL_MIN_INSTANCE"))
UMI_min <- num_param(P, "UMI_min")
max_cores <- n_workers(P, "max_cores", ctx$args)
ref_min_UMI <- num_param(P, "ref_min_UMI")
doublet_mode <- req(P, "doublet_mode")
if (!identical(doublet_mode, "doublet"))   # checked before fitting, not after run.RCTD
  stop("doublet_mode '", doublet_mode, "' is not supported by this adapter (reported: doublet)")

# spacexr forbids "/" in cell-type names. The original scripts renamed "/" -> "_" (RCTD_MouseSpinal.r
# L69) and never renamed back; here the renaming is reversible and the outputs use the original names.
codec <- label_codec(inp$ref_types, from = "/", to = "_")

## ------------- make_reference_from_series(), RCTD_MouseSpinal.r L45-83 (CSV reading replaced by io.R) -------------
make_reference_from_series <- function(counts_mat, labels, min_UMI = 20, cell_min = CELL_MIN_INSTANCE) {
  cell_types <- labels
  names(cell_types) <- colnames(counts_mat)
  cell_types <- as.factor(cell_types)
  levels(cell_types) <- unname(codec$encode[levels(cell_types)])  # original: gsub("/", "_", levels(.))

  # create Reference
  reference <- Reference(counts_mat, cell_types, min_UMI = min_UMI)

  # filter: each cell type needs at least cell_min cells
  ct_tab <- table(reference@cell_types)
  keep_types <- names(ct_tab[ct_tab >= cell_min])
  if (length(keep_types) == 0)
    stop("all cell types have < ", cell_min, " cells")

  keep_cells <- names(reference@cell_types)[reference@cell_types %in% keep_types]
  reference@counts     <- reference@counts[, keep_cells, drop = FALSE]
  reference@cell_types <- droplevels(factor(reference@cell_types[keep_cells]))
  reference@nUMI       <- reference@nUMI[keep_cells]

  stopifnot(
    ncol(reference@counts) == length(reference@cell_types),
    length(reference@nUMI) == length(reference@cell_types)
  )
  return(reference)
}

## ------------- query SpatialRNA, as in the original *_createObject.r scripts -------------
coords <- query_coords_df(inp)
mSC <- SpatialRNA(coords, inp$query_counts)

## ------------- reference -------------
reference_k <- make_reference_from_series(inp$ref_counts, inp$ref_obs$cell_type,
                                          min_UMI = ref_min_UMI, cell_min = CELL_MIN_INSTANCE)
runner_log(sprintf("Reference: %d cells, %d types (min_UMI=%s, cell_min=%d); query SpatialRNA %d cells",
                   ncol(reference_k@counts), nlevels(reference_k@cell_types), format(ref_min_UMI),
                   CELL_MIN_INSTANCE, ncol(mSC@counts)))

## ------------- create.RCTD + run.RCTD -------------
if (max_cores > 1) set_parallel_port()
myRCTD_k <- create.RCTD(mSC, reference_k, max_cores = max_cores,
                        UMI_min = UMI_min, CELL_MIN_INSTANCE = CELL_MIN_INSTANCE)
if (isTRUE(req(P, "set_config"))) {
  # RCTD/kidney_RCTD.r L55-57 / development_RCTD.r L91-93 / scNucleus.r L88-90
  myRCTD_k@config$UMI_min_sigma <- num_param(P, "config_UMI_min_sigma")
  myRCTD_k@config$UMI_min <- min(myRCTD_k@config$UMI_min, num_param(P, "config_UMI_min_cap"))
  myRCTD_k@config$UMI_max <- num_param(P, "config_UMI_max")
}
runner_log("RCTD config: UMI_min=", myRCTD_k@config$UMI_min, " UMI_min_sigma=", myRCTD_k@config$UMI_min_sigma,
           " UMI_max=", myRCTD_k@config$UMI_max, " max_cores=", myRCTD_k@config$max_cores,
           "; pixels after create.RCTD: ", ncol(myRCTD_k@spatialRNA@counts))
plan(sequential)
options(future.globals.maxSize = 5 * 1024^3)
myRCTD_k <- run.RCTD(myRCTD_k, doublet_mode = doublet_mode)

## ------------- outputs (replaces saveRDS / write.csv of the original scripts) -------------
res <- myRCTD_k@results
cells <- colnames(inp$query_counts)
if (identical(doublet_mode, "doublet")) {
  df <- res$results_df
  barcodes <- rownames(res$weights)
  if (nrow(df) != length(barcodes)) stop("results_df and weights have different numbers of rows")
  # the labels are taken row by row from results_df: its rows must be the weights' barcodes, in order
  # (true in spacexr 2.2.1; checked so that another version cannot shift the labels)
  if (!identical(rownames(df), barcodes)) stop("results_df and weights rows are not the same barcodes in the same order")
  first <- decode_labels(df$first_type, codec)
  second <- decode_labels(df$second_type, codec)
  pred <- complete_pred(cells, stats::setNames(first, barcodes))
  wd <- as.matrix(res$weights_doublet)
  native <- data.frame(
    cell_id = barcodes,
    spot_class = as.character(df$spot_class),
    first_type = first, second_type = second,
    first_class = df$first_class, second_class = df$second_class,
    min_score = df$min_score, singlet_score = df$singlet_score,
    conv_all = df$conv_all, conv_doublet = df$conv_doublet,
    weight_first_type = wd[, "first_type"], weight_second_type = wd[, "second_type"],
    stringsAsFactors = FALSE)
  dropped <- setdiff(cells, barcodes)
  if (length(dropped)) {
    extra <- native[rep(NA_integer_, length(dropped)), , drop = FALSE]
    extra$cell_id <- dropped
    extra$spot_class <- "not_fitted_UMI_filter"
    native <- rbind(native, extra)
  }
} else {
  # full / multi modes are not the published configuration; refused (also checked before fitting)
  stop("doublet_mode '", P$doublet_mode, "' is not supported by this adapter (reported: doublet)")
}
W <- as.matrix(res$weights)
colnames(W) <- decode_labels(colnames(W), codec)
runner_log(sprintf("spot_class: %s", paste(names(table(df$spot_class)), table(df$spot_class), sep = "=", collapse = ", ")))

write_outputs(ctx$args$out, pred, probs = W, native = native,
              versions = pkg_versions(c("spacexr", "Matrix", "future", "doParallel", "foreach", "quadprog"), ctx))
