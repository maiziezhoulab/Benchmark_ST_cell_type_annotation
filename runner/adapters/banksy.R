#!/usr/bin/env Rscript
# BANKSY adapter: reference-free clustering of the query section (the reference is not read).
# Writes pred.csv = the BANKSY cluster ID "cluster_<k>" for the lambda given by pred_lambda (the paper
# reported the column clust_M1_lam0.2_mclust<G>); no probs.csv (BANKSY gives no per-cluster scores);
# native.csv = every clust_* column BANKSY produced (one per lambda) and the size factors.
#
# The BANKSY calls follow the original script BANKSY/MouseSpinal_BANKSY.r (line numbers "L.." below):
#   L56-72 (counts, locations, SpatialExperiment, computeLibraryFactors, normalizeCounts(log = FALSE)),
#   L31-32 (lambda, k_geom), L84-115 (computeBanksy, runBanksyPCA, runBanksyUMAP,
#   clusterBanksy(algo = "mclust", mclust.G), connectClusters). The other scripts in BANKSY/ make the
#   same calls. As in the original multi-seed runs, the seed is set right before computeBanksy.
# Changes (docs/methods/BANKSY.md): standard raw-count inputs, query only; cell and gene IDs are never
# renamed (make.unique suffixes in the original regeneration script broke the join with the truth labels);
# the cluster number or resolution is a parameter (the true K for the oracle variants comes from the job,
# never from the truth file); spatial_mode for the spatial ablation (none -> lambda = 0); standard
# outputs; no peakRAM (the runner measures time and memory).
.rr <- Sys.getenv("RUNNER_ROOT")
if (!nzchar(.rr)) .rr <- dirname(dirname(normalizePath(sub("^--file=", "",
                                 grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))))
source(file.path(.rr, "common", "io.R"))
source(file.path(.rr, "adapters", "_lib", "adapter_utils.R"))
source(file.path(.rr, "adapters", "_lib", "reffree_utils.R"))

ctx <- adapter_start("BANKSY")
P <- ctx$P
seed <- ctx$args$seed

suppressPackageStartupMessages({
  library(Banksy)
  library(SummarizedExperiment)
  library(SpatialExperiment)
  library(scuttle)
})

## ------------------------------------------------------------------ parameters (methods/BANKSY.yaml)
lambda <- as.numeric(unlist(req(P, "lambda")))
pred_lambda <- as.numeric(req(P, "pred_lambda"))
if (P$spatial_mode == "none") {
  # spatial ablation: lambda = 0 is BANKSY's non-spatial model (neighbourhood features get weight 0)
  runner_log("spatial_mode=none: lambda set to 0 (non-spatial BANKSY); pred from lambda 0")
  lambda <- 0
  pred_lambda <- 0
}
if (!pred_lambda %in% lambda) stop("pred_lambda (", pred_lambda, ") must be one of lambda (",
                                    paste(lambda, collapse = ", "), ")")
k_geom <- as.integer(unlist(req(P, "k_geom")))
algo <- req(P, "cluster_algo")
n_clusters <- P$n_clusters
resolution <- P$resolution
# k_rule and cluster_seed are set only by the variants that choose the cluster number by stability
# (kgrid, kstab, fixedK) and by oracle_pm2. Absent: k_rule "single" and clusterBanksy(seed = NULL), BANKSY's
# default, which draws from the global RNG stream seeded by set.seed(seed) below.
#   grid    : one clusterBanksy() call with a vector of Leiden resolutions on the fixed embedding; every
#             grid column goes to native.csv (clust_* as BANKSY names them, plus grid_res<r> = the
#             pred_lambda columns, read by the truth-free selector runner/tools/select_resolution.py)
#   fixed_k : the same grid call, then a bisection on the Leiden resolution over the same embedding towards
#             the K the job passes (--param n_clusters=<K>); the spatial ablation uses it to compare the
#             conditions at the cluster number of the real-coordinates run
#   cluster_seed "run": clusterBanksy(seed = --seed), BANKSY's own argument; it calls set.seed(seed) before
#             every Leiden/mclust call, so a grid column equals a separate clusterBanksy() call at that
#             one resolution on the same embedding
k_rule <- if (is.null(P$k_rule)) "single" else as.character(P$k_rule)
if (!k_rule %in% c("single", "grid", "fixed_k"))
  stop("k_rule must be single, grid or fixed_k (got '", k_rule, "')")
cl_seed <- NULL
if (!is.null(P$cluster_seed)) {
  if (!identical(as.character(P$cluster_seed), "run")) stop("cluster_seed must be null or \"run\"")
  cl_seed <- as.integer(seed)
}
if (k_rule != "single" && algo != "leiden") stop("k_rule ", k_rule, " needs cluster_algo leiden")
if (k_rule != "single" && is.null(cl_seed))
  stop("k_rule ", k_rule, " needs cluster_seed: run (each grid column must equal a separate clusterBanksy call)")
if (k_rule == "single" && !is.null(cl_seed) && algo == "leiden" && is.null(resolution))
  stop("variant kstab needs the selected resolution from the job: --param resolution=<r*> ",
       "(runner/tools/select_resolution.py over the selection seeds)")
fmt_res <- function(r) sub("\\.?0+$", "", sprintf("%.4f", r))   # 0.2 -> "0.2", 1 -> "1" (= select_resolution.py)
if (k_rule == "grid") {
  resolution <- as.numeric(unlist(req(P, "resolution")))
  if (length(resolution) < 2 || anyDuplicated(round(resolution, 6)) || any(resolution <= 0))
    stop("k_rule grid needs a resolution vector of >= 2 distinct positive values (got ",
         paste(resolution, collapse = ","), ")")
  if (!is.null(n_clusters)) stop("k_rule grid is truth-free: it takes no n_clusters")
} else if (k_rule == "fixed_k") {
  if (is.null(n_clusters) || length(unlist(n_clusters)) != 1)
    stop("variant fixedK needs the cluster number from the job: --param n_clusters=<K> ",
         "(the real condition's K of the same seed, R1-M1 primary)")
  n_clusters <- as.integer(unlist(n_clusters))
  resolution <- as.numeric(unlist(req(P, "resolution")))      # the bracketing grid
  fk <- req(P, "fixed_k")                                     # bisection settings (methods/BANKSY.yaml)
} else if (algo == "mclust") {
  if (is.null(n_clusters))
    stop("cluster_algo mclust needs n_clusters (the oracle K is passed by the job, e.g. ",
         "--param n_clusters=<K>; the adapter never reads the truth)")
  n_clusters <- as.integer(n_clusters)
} else if (algo == "leiden") {
  if (is.null(resolution)) stop("cluster_algo leiden needs resolution")
  resolution <- as.numeric(resolution)
} else stop("cluster_algo must be mclust or leiden (got '", algo, "')")
if (k_rule == "single" && !is.null(cl_seed)) {   # kstab / oracle_pm2
  if (algo == "leiden" && !is.null(n_clusters)) stop("variant kstab is truth-free: it takes no n_clusters")
  if (algo == "mclust" && (length(n_clusters) < 3 || length(n_clusters) %% 2 == 0))
    stop("variant oracle_pm2 needs the K window from the job: --param n_clusters=[K-2,K-1,K,K+1,K+2]")
  if (algo == "leiden" && length(resolution) != 1)
    stop("variant kstab takes ONE resolution from the job: --param resolution=<r*> (the selector's r*)")
}

## ------------------------------------------------------------------ inputs (query only)
inp <- load_query_only(ctx$args$input)
query_cells <- colnames(inp$query_counts)
xy <- query_coords_df(inp)

## ------------------------------------------------------------------ BANKSY calls (BANKSY/MouseSpinal_BANKSY.r)
dense_counts <- if (isTRUE(req(P, "dense_counts"))) as.matrix(inp$query_counts) else inp$query_counts  # L56

locations <- data.frame(   # L58-61 (center_x/center_y == obsm['spatial'] == query_spatial)
  sdimx = xy$x,
  sdimy = xy$y
)

se <- SpatialExperiment(   # L66-69
  assay = list(counts = dense_counts),
  spatialCoords = as.matrix(locations)
)
colnames(se) <- query_cells
rm(dense_counts); invisible(gc())

se <- computeLibraryFactors(se)                               # L71
assay(se, "normcounts") <- normalizeCounts(se, log = FALSE)   # L72

t_in <- Sys.time()
set.seed(seed)   # seed set right before the BANKSY calls, as in the original multi-seed runs
runner_log(sprintf("BANKSY: %d cells x %d genes; lambda = %s; k_geom = %s; %s", ncol(se), nrow(se),
                   paste(lambda, collapse = ","), paste(k_geom, collapse = ","),
                   if (k_rule == "fixed_k") paste0("leiden, fixed K = ", n_clusters, " (bisection)") else
                   if (algo == "mclust") paste0("mclust G = ", paste(n_clusters, collapse = ",")) else
                   paste0("leiden resolution = ", paste(resolution, collapse = ","))))

se_banksy <- Banksy::computeBanksy(   # L86-91
  se,
  assay_name = "normcounts",
  compute_agf = isTRUE(req(P, "compute_agf")),
  k_geom = k_geom
)

se_banksy <- Banksy::runBanksyPCA(    # L93-97
  se_banksy,
  use_agf = isTRUE(req(P, "use_agf")),
  lambda = lambda,
  npcs = as.integer(req(P, "npcs"))
)

if (isTRUE(req(P, "run_umap"))) {
  se_banksy <- Banksy::runBanksyUMAP(   # L99-103 (the clustering does not use it; kept so the runtime matches the original)
    se_banksy,
    use_agf = isTRUE(req(P, "use_agf")),
    lambda = lambda,
    npcs = as.integer(req(P, "npcs"))
  )
}
t_embed <- Sys.time()

## ------------------------------------------------------------------ helpers for k_rule grid / fixed_k
lam_str <- function(l) paste0("_lam", l, "_")
# the pred_lambda leiden columns of a clusterBanksy() result, keyed by resolution
leiden_cols_by_res <- function(cd, res_vec) {
  cc <- grep("^clust_", names(cd), value = TRUE)
  cc <- cc[grepl(lam_str(pred_lambda), cc, fixed = TRUE) & grepl("_res[0-9.]+$", cc)]
  r_of <- as.numeric(sub("^.*_res", "", cc))
  out <- vapply(res_vec, function(r) {
    hit <- cc[abs(r_of - r) < 1e-9]
    if (length(hit) != 1) stop("expected one clust_* column for lambda ", pred_lambda, " and resolution ", r,
                               ", found: ", paste(hit, collapse = ", "))
    hit
  }, character(1))
  out
}
n_of <- function(x) length(unique(x[!is.na(x)]))
# one truth-free Leiden evaluation at the pred_lambda embedding (fixed-K bisection): a throw-away copy of
# se_banksy, so the bisection calls add no columns to the object that is written out
k_at <- function(res_vec) {
  tmp <- Banksy::clusterBanksy(se_banksy, use_agf = isTRUE(req(P, "use_agf")), lambda = pred_lambda,
                               npcs = as.integer(req(P, "npcs")), algo = "leiden",
                               k_neighbors = as.integer(req(P, "k_neighbors")), resolution = res_vec,
                               seed = cl_seed)
  cdt <- as.data.frame(colData(tmp))
  cols <- leiden_cols_by_res(cdt, res_vec)
  list(k = vapply(cols, function(cn) n_of(cdt[[cn]]), numeric(1)),
       labels = lapply(cols, function(cn) as.character(cdt[[cn]])))
}

grid_native <- NULL   # grid_res<r> columns (k_rule grid, fixed_k)
fixedk_rec <- NULL
if (k_rule == "fixed_k") {
  # Settings in methods/BANKSY.yaml fixed_k. (1) the grid on the fixed embedding (one call);
  # (2) the lowest grid resolution with exactly K, else bisection inside the first grid bracket
  # K(lo) < K < K(hi) (below the grid: [fixed_k.lo_floor, grid min]; above it: hi doubled up to
  # fixed_k.hi_cap), until K is hit, fixed_k.max_iter steps or a bracket narrower than fixed_k.res_tol
  # (Leiden's K can jump past the target, e.g. 6 -> 8); (3) if K is never hit: the evaluated resolution with
  # |K - target| smallest, ties to the lower resolution. Every evaluation re-seeds (cluster_seed), so K(r) is
  # a function of r.
  ev <- k_at(resolution)
  grid_native <- stats::setNames(ev$labels, paste0("grid_res", vapply(resolution, fmt_res, "")))
  trace <- data.frame(res = resolution, k = as.numeric(ev$k), step = "grid")
  tgt <- n_clusters
  addev <- function(r, step) {
    e <- k_at(r)
    trace <<- rbind(trace, data.frame(res = r, k = as.numeric(e$k), step = step))
    as.numeric(e$k)
  }
  hit <- trace$res[trace$k == tgt]
  r_final <- if (length(hit)) min(hit) else NA_real_
  if (is.na(r_final)) {
    ord <- order(resolution); gr <- resolution[ord]; gk <- as.numeric(ev$k)[ord]; ng <- length(gr)
    lo <- NA_real_; hi <- NA_real_
    if (tgt < gk[1]) {                                   # below the grid: [lo_floor, grid min]
      kf <- addev(as.numeric(fk$lo_floor), "floor")
      if (kf == tgt) r_final <- as.numeric(fk$lo_floor) else if (kf < tgt) { lo <- as.numeric(fk$lo_floor); hi <- gr[1] }
    } else if (tgt > gk[ng]) {                           # above the grid: double hi up to hi_cap
      lo <- gr[ng]
      repeat {
        h <- lo * 2
        if (h > as.numeric(fk$hi_cap) + 1e-9) break
        kh <- addev(h, "expand")
        if (kh == tgt) { r_final <- h; break }
        if (kh > tgt) { hi <- h; break }
        lo <- h
      }
    } else {                                             # inside: the first bracket K(lo) < K < K(hi)
      i <- which(gk[-ng] < tgt & gk[-1] > tgt)[1]
      if (!is.na(i)) { lo <- gr[i]; hi <- gr[i + 1] }
    }
    if (is.na(r_final) && !is.na(lo) && !is.na(hi)) {
      for (it in seq_len(as.integer(fk$max_iter))) {
        if (hi - lo < as.numeric(fk$res_tol)) break        # the bracket is narrower than res_tol: K is not hit here
        mid <- (lo + hi) / 2
        km <- addev(mid, "bisect")
        if (km == tgt) { r_final <- mid; break }
        if (km < tgt) lo <- mid else hi <- mid
      }
    }
    if (is.na(r_final)) {                                # never hit: the closest K, ties to the lower resolution
      d <- abs(trace$k - tgt)
      r_final <- min(trace$res[d == min(d)])
    }
  }
  k_final_eval <- trace$k[which(abs(trace$res - r_final) < 1e-12)[1]]
  fixedk_rec <- list(target = tgt, resolution = r_final, k_at_resolution = k_final_eval,
                     reached = isTRUE(k_final_eval == tgt), n_evaluations = nrow(trace),
                     trace = trace, settings = fk,
                     rule = paste("lowest grid resolution with K, else bisection in the first bracket",
                                  "K(lo) < K < K(hi); if never hit, the closest K (ties: lower resolution)"))
  runner_log(sprintf("fixed K %d: resolution %s gives K %d (%s; %d Leiden evaluations)", tgt,
                     format(r_final, digits = 10), as.integer(k_final_eval),
                     if (fixedk_rec$reached) "reached" else "NOT reached", nrow(trace)))
  resolution <- r_final
}
t_search <- Sys.time()

if (algo == "mclust") {
  se_banksy <- Banksy::clusterBanksy(   # L105-111
    se_banksy,
    use_agf = isTRUE(req(P, "use_agf")),
    lambda = lambda,
    npcs = as.integer(req(P, "npcs")),
    algo = "mclust",
    mclust.G = n_clusters,
    seed = cl_seed                      # NULL (BANKSY's default) except oracle_pm2 (cluster_seed: run)
  )
} else {
  se_banksy <- Banksy::clusterBanksy(   # truth-free alternative to mclust with the true K: BANKSY's Leiden clustering
    se_banksy,
    use_agf = isTRUE(req(P, "use_agf")),
    lambda = lambda,
    npcs = as.integer(req(P, "npcs")),
    algo = "leiden",
    k_neighbors = as.integer(req(P, "k_neighbors")),
    resolution = resolution,            # k_rule grid: the whole grid in this one call
    seed = cl_seed                      # NULL (BANKSY's default) except kgrid, kstab, fixedK (cluster_seed: run)
  )
}
t_cluster <- Sys.time()

if (isTRUE(req(P, "connect_clusters")) && length(lambda) > 1) {   # connectClusters() errors with one clustering
  se_banksy <- Banksy::connectClusters(se_banksy)   # L113
}

## ------------------------------------------------------------------ outputs
cd <- as.data.frame(colData(se_banksy))
clust_cols <- grep("^clust_", names(cd), value = TRUE)
multi_cols <- NULL
if (k_rule == "grid") {
  gcols <- leiden_cols_by_res(cd, resolution)
  pred_res <- if (is.null(P$pred_resolution)) resolution[1] else as.numeric(P$pred_resolution)
  pcol <- gcols[which(abs(resolution - pred_res) < 1e-9)]
  if (length(pcol) != 1) stop("pred_resolution ", pred_res, " is not a grid value")
  grid_native <- stats::setNames(lapply(gcols, function(cn) as.character(cd[[cn]])),
                                 paste0("grid_res", vapply(resolution, fmt_res, "")))
} else if (algo == "mclust" && length(n_clusters) > 1 && !is.null(cl_seed)) {   # oracle_pm2: K-2..K+2, one mclust column each
  multi_cols <- clust_cols[grepl(lam_str(pred_lambda), clust_cols, fixed = TRUE)]
  g_of <- as.integer(sub("^.*_mclust", "", multi_cols))
  multi_cols <- multi_cols[match(n_clusters, g_of)]
  if (anyNA(multi_cols)) stop("expected one mclust column per G for lambda ", pred_lambda)
  pcol <- multi_cols[ceiling(length(multi_cols) / 2)]     # the centre of the window (the job's true K)
} else {
  pcol <- clust_cols[grepl(lam_str(pred_lambda), clust_cols, fixed = TRUE)]
}
if (length(pcol) != 1) stop("expected one clust_* column for lambda ", pred_lambda, ", found: ",
                            paste(clust_cols, collapse = ", "))
if (k_rule == "fixed_k" && n_of(cd[[pcol]]) != fixedk_rec$k_at_resolution)   # same graph + same seed => same K
  stop("fixed K: the final clustering at resolution ", r_final, " gave ", n_of(cd[[pcol]]),
       " clusters, the bisection evaluation ", fixedk_rec$k_at_resolution, " (determinism check)")
runner_log("pred from ", pcol, " (", length(unique(cd[[pcol]])), " clusters); columns: ",
           paste(clust_cols, collapse = ", "))

lab <- stats::setNames(paste0("cluster_", as.character(cd[[pcol]])), query_cells)
lab[is.na(cd[[pcol]])] <- NA_character_
pred <- complete_pred(query_cells, lab)

native <- data.frame(cell_id = query_cells, sizeFactor = cd$sizeFactor, check.names = FALSE,
                     stringsAsFactors = FALSE)
for (cn in clust_cols) native[[cn]] <- as.character(cd[[cn]])
if (!is.null(grid_native)) for (cn in names(grid_native)) native[[cn]] <- grid_native[[cn]]
native$pred_source_column <- pcol
native$label_space <- "reference-free (BANKSY clusters)"

v <- pkg_versions(c("Banksy", "SpatialExperiment", "SummarizedExperiment", "scuttle", "mclust",
                    "leidenAlg", "igraph", "irlba", "uwot"), ctx)
v$method <- "BANKSY"
v$reference_free <- TRUE
v$spatial_info_used <- if (all(lambda == 0)) "none (lambda = 0)" else
  "BANKSY neighbourhood features (k_geom nearest neighbours in query coordinates), weighted by lambda"
v$pred_column <- pcol
v$n_clusters_found <- length(unique(cd[[pcol]]))
v$cluster_choice <- if (algo == "mclust") paste0("mclust G = ", paste(n_clusters, collapse = ","), " (given by the job)") else
  paste0("leiden resolution = ", paste(resolution, collapse = ","), " (truth-free)")
if (k_rule != "single" || !is.null(cl_seed)) {   # kgrid, kstab, fixedK, oracle_pm2 only (other variants add none of these fields)
  v$k_rule <- k_rule
  v$k_source <- P$k_source
  v$cluster_seed <- cl_seed
  v$timings_s <- list(embedding = round(as.numeric(difftime(t_embed, t_in, units = "secs")), 1),
                      k_search = round(as.numeric(difftime(t_search, t_embed, units = "secs")), 1),
                      cluster = round(as.numeric(difftime(t_cluster, t_search, units = "secs")), 1))
  if (k_rule == "grid") {
    v$kgrid <- list(role = "selection run: pred.csv = the pred_resolution column (default the first grid value), NOT a benchmark row; r* comes from runner/tools/select_resolution.py over the selection seeds",
                    grid = resolution, pred_lambda = pred_lambda, pred_resolution = pred_res,
                    columns = unname(gcols), native_columns = names(grid_native),
                    n_clusters = stats::setNames(as.list(vapply(gcols, function(cn) n_of(cd[[cn]]), numeric(1))),
                                                 names(grid_native)))
  }
  if (k_rule == "fixed_k") {
    v$fixed_k <- fixedk_rec
    v$fixed_k$grid_native_columns <- names(grid_native)
    v$k <- list(rule = "fixed_k (bisection on the Leiden resolution)", source = P$k_source,
                target = n_clusters, reached = fixedk_rec$reached)
  }
  if (!is.null(multi_cols)) {
    v$pm2 <- list(role = "prior-knowledge row (true K +- 2): report all columns (mean and range), never the best; pred.csv = the centre column",
                  G = n_clusters, columns = multi_cols,
                  n_clusters = stats::setNames(as.list(vapply(multi_cols, function(cn) n_of(cd[[cn]]), numeric(1))), multi_cols))
  }
}
write_reffree_outputs(ctx$args$out, pred, native = native, versions = v)
