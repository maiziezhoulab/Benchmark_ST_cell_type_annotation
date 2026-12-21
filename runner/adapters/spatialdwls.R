#!/usr/bin/env Rscript
# SpatialDWLS adapter: Giotto Suite's spatialDWLS (runDWLSDeconv), following Giotto's documented
# workflow (Giotto_website vignettes deconvolution.Rmd and visium_mouse_brain.Rmd, Giotto 4.2.2).
# The earlier custom wrapper described in spatialDWLS/README.md (run_dwls.R) is not used: its DWLS
# solve always failed inside try() and fell back to NNLS.
# pred.csv = argmax of the DWLS proportions; probs.csv = the proportions; cells without a proportion
# (NA: no expression on the signature genes, < 2 signature genes (patch P1), or Giotto's empty-dampening-
# constant failure (patch P4); all-zero: Giotto's single-type-cluster branch) -> 'unassigned'.
# Patches P1-P4 are in _lib/giotto_dwls_patch.R.
# native.csv = leiden_clus (the expression clusters DWLS pools over), n_tied_max, flags.
#
# Documented steps (tutorial code; the changes are listed in docs/methods/SpatialDWLS.md):
#   single-cell reference:  createGiottoObject(raw counts) -> normalizeGiotto()
#     findMarkers_one_vs_all(method = "scran", expression_values = "normalized", cluster_column, min_feats = 3)
#     top_markers <- markers[, head(.SD, 10), by = "cluster"]$feats
#     sign_matrix <- makeSignMatrixDWLSfromMatrix(getExpression(values = "normalized", output = "matrix"),
#                                                 cell_type_vector = labels, sign_gene = top_markers)
#   spatial query:          createGiottoObject(raw counts, spatial_locs) -> normalizeGiotto(scalefactor = 6000)
#     -> addStatistics() -> calculateHVF() -> runPCA() -> createNearestNetwork(dimensions_to_use = 1:10, k = 15)
#     -> doLeidenCluster(resolution = 0.4, n_iterations = 1000)   [here: doLeidenClusterIgraph, no python]
#     -> runDWLSDeconv(sign_matrix = sign_matrix)   (defaults: cluster_column "leiden_clus", n_cell 50, cutoff 2)
# Spatial information: runDWLSDeconv() reads only the expression values and the cluster column; it never
# reads spatial locations or a spatial network. The clusters come from an expression kNN network
# (createNearestNetwork on PCA). So the coordinates have no effect (spatial_mode none == real).
.rr <- Sys.getenv("RUNNER_ROOT")
if (!nzchar(.rr)) .rr <- dirname(dirname(normalizePath(sub("^--file=", "",
                                 grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))))
source(file.path(.rr, "common", "io.R"))
source(file.path(.rr, "adapters", "_lib", "adapter_utils.R"))
source(file.path(.rr, "adapters", "_lib", "giotto_dwls_patch.R"))

ctx <- adapter_start("SpatialDWLS")
P <- ctx$P
seed <- ctx$args$seed
note_spatial_unused(ctx)

options(giotto.use_conda = FALSE, giotto.has_conda = FALSE, giotto.no_python_warn = TRUE,
        giotto.check_version = FALSE, giotto.cores = ctx$args$threads)   # no python (Leiden via igraph), no GitHub check
suppressPackageStartupMessages({
  library(Giotto)
  library(Matrix)
  library(data.table)
})
data.table::setDTthreads(ctx$args$threads)
# Giotto 4.2.2 crashes on 1-gene systems and on an empty dampening constant (P4, Giotto issue #277) and has a
# no-op typo for single-type clusters: minimal patches, installed only after an md5 check of the original
# functions (_lib/giotto_dwls_patch.R; docs/methods/SpatialDWLS.md). patch_giotto: false = Giotto verbatim.
patch_cnt <- install_giotto_dwls_patch(apply = isTRUE(req(P, "patch_giotto")))

inp <- load_inputs(ctx$args$input, shared_only = isTRUE(req(P, "shared_only")))
query_cells <- colnames(inp$query_counts)
xy <- query_coords_df(inp)
work <- getwd()   # the runner's _work dir (removed on success)
instrs <- createGiottoInstructions(save_dir = work, save_plot = FALSE, show_plot = FALSE,
                                   return_plot = FALSE, python_path = NULL)

## ------------------------------------------------------------------ DWLS solver instrumentation
# Counts every call of Giotto's DWLS solvers and every nearPD() rescue of the OLS start, so the run
# proves that the dampened-WLS solve ran (the old wrapper fell back to NNLS without saying so). Giotto's
# solver has no silent fallback: a failing quadprog::solve.QP in solve_dampened_WLSj(), or an OLS start
# that nearPD cannot fix, stops the run.
# One counted exception: patch P4 (empty dampening constant + the NaN error of nearPD/eigen) gives the
# cell Giotto's no-result value and is reported in versions.json giotto_patch.cells_p4_*.
.dw <- new.env(); .dw$wls <- 0L; .dw$optim <- 0L; .dw$nearpd_msgs <- 0L
ns <- asNamespace("Giotto")
suppressMessages({
  trace("solve_dampened_WLSj", where = ns, print = FALSE, tracer = quote(assign("wls", get("wls", envir = .GlobalEnv$.dw) + 1L, envir = .GlobalEnv$.dw)))
  trace("optimize_solveDampenedWLS", where = ns, print = FALSE, tracer = quote(assign("optim", get("optim", envir = .GlobalEnv$.dw) + 1L, envir = .GlobalEnv$.dw)))
})
count_nearpd <- function(expr) withCallingHandlers(expr, message = function(m) {
  if (grepl("nearPD", conditionMessage(m))) .dw$nearpd_msgs <- .dw$nearpd_msgs + 1L
})

## ------------------------------------------------------------------ single-cell reference
t0 <- Sys.time()
giotto_SC <- createGiottoObject(expression = inp$ref_counts, instructions = instrs)
ref_meta <- data.table(cell_ID = colnames(inp$ref_counts),
                       cell_type = as.character(inp$ref_obs[colnames(inp$ref_counts), RUNNER_LABEL_KEY]))
giotto_SC <- addCellMetadata(giotto_SC, new_metadata = ref_meta, by_column = TRUE, column_cell_ID = "cell_ID")
giotto_SC <- normalizeGiotto(giotto_SC)

markers_scran <- findMarkers_one_vs_all(gobject = giotto_SC,
                                        method = "scran",
                                        expression_values = "normalized",
                                        cluster_column = "cell_type",
                                        min_feats = as.integer(req(P, "marker_min_feats")))
n_top <- as.integer(req(P, "markers_per_type"))
top_markers <- markers_scran[, head(.SD, n_top), by = "cluster"]$feats

sign_matrix <- makeSignMatrixDWLSfromMatrix(
  matrix = getExpression(giotto_SC, values = "normalized", output = "matrix"),
  cell_type_vector = pDataDT(giotto_SC)$cell_type,
  sign_gene = top_markers)
runner_log(sprintf("signature: %d genes x %d types (%d marker rows); reference done in %.0fs",
                   nrow(sign_matrix), ncol(sign_matrix), length(top_markers),
                   as.numeric(difftime(Sys.time(), t0, units = "secs"))))
rm(giotto_SC); invisible(gc())

## ------------------------------------------------------------------ spatial query
t1 <- Sys.time()
locs <- data.table(cell_ID = query_cells, sdimx = xy$x, sdimy = xy$y)
g <- createGiottoObject(expression = inp$query_counts, spatial_locs = locs, instructions = instrs)
rm(inp); invisible(gc())
g <- normalizeGiotto(g, scalefactor = num_param(P, "scalefactor"))
g <- addStatistics(g)
if (isTRUE(req(P, "use_hvf"))) {
  g <- calculateHVF(g)
  feats_pca <- "hvf"
} else feats_pca <- NULL
g <- runPCA(g, feats_to_use = feats_pca, set_seed = TRUE, seed_number = seed)
nn_dims <- as.integer(unlist(req(P, "nn_dimensions")))
g <- createNearestNetwork(g, dimensions_to_use = nn_dims, k = as.integer(req(P, "nn_k")))
g <- doLeidenClusterIgraph(g, resolution = num_param(P, "leiden_resolution"),
                           n_iterations = as.integer(req(P, "leiden_n_iterations")),
                           set_seed = TRUE, seed_number = seed)
clus <- pDataDT(g)
runner_log(sprintf("query clustering: %d Leiden clusters (resolution %s) in %.0fs", length(unique(clus$leiden_clus)),
                   P$leiden_resolution, as.numeric(difftime(Sys.time(), t1, units = "secs"))))

t2 <- Sys.time()
g <- count_nearpd(runDWLSDeconv(gobject = g,
                                sign_matrix = sign_matrix,
                                cluster_column = "leiden_clus",
                                n_cell = as.integer(req(P, "n_cell")),
                                cutoff = num_param(P, "cutoff")))
dwls_s <- as.numeric(difftime(Sys.time(), t2, units = "secs"))
runner_log(sprintf("runDWLSDeconv: %.0fs; DWLS solves: optimize_solveDampenedWLS %d calls, solve_dampened_WLSj %d iterations, OLS nearPD rescues %d",
                   dwls_s, .dw$optim, .dw$wls, .dw$nearpd_msgs))
if (.dw$optim == 0L || .dw$wls == 0L) stop("the DWLS solver never ran (0 calls) - refusing to write outputs")

res <- getSpatialEnrichment(g, name = "DWLS", output = "data.table")
mat <- as.matrix(res[, -"cell_ID"])
rownames(mat) <- res$cell_ID
stopifnot(setequal(rownames(mat), query_cells))

## ------------------------------------------------------------------ outputs
am <- argmax_label(mat)
pred <- complete_pred(query_cells, am$label)
cl <- clus$leiden_clus[match(query_cells, clus$cell_ID)]
native <- data.frame(cell_id = query_cells, leiden_clus = cl,
                     n_tied_max = am$n_tied[query_cells],
                     dwls_na = rowSums(!is.finite(mat[query_cells, , drop = FALSE])) == ncol(mat),
                     dwls_all_zero = rowSums(is.finite(mat[query_cells, , drop = FALSE]) & mat[query_cells, , drop = FALSE] > 0) == 0,
                     stringsAsFactors = FALSE)
v <- pkg_versions(c("Giotto", "GiottoClass", "GiottoUtils", "GiottoVisuals", "quadprog", "Rfast", "scran",
                    "igraph", "irlba", "data.table"), ctx)
v$method <- "SpatialDWLS (Giotto runDWLSDeconv)"
v$spatial_info_used <- paste("none: runDWLSDeconv() uses expression and the cluster column only; the clusters",
                             "(leiden_clus) come from an expression kNN network on PCA, not from coordinates")
v$dwls_solver <- list(optimize_solveDampenedWLS_calls = .dw$optim, solve_dampened_WLSj_iterations = .dw$wls,
                      ols_nearPD_rescues = .dw$nearpd_msgs, runDWLSDeconv_seconds = round(dwls_s, 1),
                      silent_fallback = FALSE)
v$giotto_patch <- list(applied = isTRUE(P$patch_giotto),
                       cells_na_lt2_signature_genes = get0("spot_lt2_genes", envir = patch_cnt, ifnotfound = 0L) +
                         get0("cluster_lt2_genes_cells", envir = patch_cnt, ifnotfound = 0L),
                       cells_single_type_cluster_set_to_1 = get0("cluster_single_type_cells", envir = patch_cnt, ifnotfound = 0L),
                       cells_p4_step1_set_to_0 = get0("p4_step1_cells", envir = patch_cnt, ifnotfound = 0L),
                       cells_p4_step2_na = get0("p4_step2_cells", envir = patch_cnt, ifnotfound = 0L))
v$n_leiden_clusters <- length(unique(cl))
v$n_signature_genes <- nrow(sign_matrix)
v$n_cells_na <- sum(native$dwls_na)
v$n_cells_all_zero <- sum(native$dwls_all_zero & !native$dwls_na)
write_outputs(ctx$args$out, pred, probs = mat, native = native, versions = v)
