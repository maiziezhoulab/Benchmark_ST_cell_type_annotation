#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(optparse)
  library(zellkonverter)
  library(SingleCellExperiment)
  library(SPOTlight)
  library(scran)
  library(scuttle)
  library(Matrix)
  library(dplyr)
  library(mclust)   # ARI
  library(aricode)  # V-measure
})

# ---------- CLI ----------
opt_list <- list(
  make_option("--h5ad", type="character", help="Path to .h5ad (MERFISH single-cell)"),
  make_option("--label_col", type="character", default="MERFISH cell type annotation",
              help="obs column with ground-truth labels (exact or near-exact name)"),
  make_option("--section_col", type="character", default="Section ID",
              help="obs column naming slice/section IDs (exact or near-exact name)"),
  make_option("--train_sections", type="character",
              help="Comma-separated list of Section IDs used for training"),
  make_option("--test_section", type="character",
              help="Single Section ID held out for evaluation"),
  make_option("--n_hvg", type="integer", default=3000,
              help="Top HVGs to keep (cap at number of genes)"),
  make_option("--markers_per_cluster", type="integer", default=100,
              help="Top marker genes per cluster to seed NMF"),
  make_option("--downsample_per_label", type="integer", default=100,
              help="Max cells per label in training (speed/robustness)"),
  make_option("--outdir", type="character", default="spotlight_results",
              help="Output directory")
)
opt <- parse_args(OptionParser(option_list=opt_list))
if (is.null(opt$h5ad) || is.null(opt$train_sections) || is.null(opt$test_section)) {
  stop("Required: --h5ad, --train_sections, --test_section")
}
dir.create(opt$outdir, showWarnings = FALSE, recursive = TRUE)

# ---------- helpers ----------
resolve_obs_col <- function(sce, requested){
  cols <- colnames(colData(sce))
  if (requested %in% cols) return(requested)
  # Try make.names() form
  req2 <- make.names(requested)
  if (req2 %in% cols) return(req2)
  # Try aggressive normalization
  norm <- function(x) gsub("[^[:alnum:]]", "", tolower(x))
  m <- match(norm(requested), norm(cols))
  if (!is.na(m)) return(cols[m])
  stop(sprintf("Column '%s' not found in obs. Available (head): %s",
               requested, paste(head(cols, 20), collapse=", ")))
}

split_train_test_by_section <- function(sce, section_col, train_ids, test_id) {
  sec <- as.character(colData(sce)[[section_col]])
  is_train <- sec %in% train_ids
  is_test  <- sec == test_id
  list(
    sce_train = sce[, is_train],
    sce_test  = sce[, is_test]
  )
}

# marker table builder (vignette-style: scoreMarkers + mean.AUC)
build_markers_df <- function(sce_train, labels, n_per_cluster=100) {
  colLabels(sce_train) <- labels
  # Optional simple filter to drop ribo/mito symbols
  keep_row <- rep(TRUE, nrow(sce_train))
  # If symbols are standard, you can uncomment:
  # keep_row <- !grepl("^Rp[sl]|^Mt", rownames(sce_train))
  mks <- scran::scoreMarkers(sce_train, subset.row = keep_row)
  # convert to a data.frame with gene/cluster/mean.AUC
  mdf <- lapply(names(mks), function(cl) {
    df <- as.data.frame(mks[[cl]])
    df$gene <- rownames(df)
    df$cluster <- cl
    df
  }) |> dplyr::bind_rows()
  # rank within cluster by mean.AUC, take top n
  mdf <- mdf |>
    group_by(cluster) |>
    arrange(desc(mean.AUC), .by_group = TRUE) |>
    slice_head(n = n_per_cluster) |>
    ungroup()
  # Keep only needed columns; keep original column name "mean.AUC"
  mdf[, c("gene","cluster","mean.AUC")]
}

downsample_by_label <- function(sce, labels, max_per_label=100, seed=1L) {
  set.seed(seed)
  idx <- split(seq_len(ncol(sce)), labels)
  pick <- unlist(lapply(idx, function(i) {
    if (length(i) <= max_per_label) i else sample(i, max_per_label)
  }), use.names = FALSE)
  list(
    sce    = sce[, pick],
    labels = labels[pick]
  )
}

# ---------- 1) Load ----------
message("[1/7] Loading H5AD…")
sce_all <- zellkonverter::readH5AD(opt$h5ad)
# ensure counts available
if (!"counts" %in% assayNames(sce_all)) {
  if ("X" %in% assayNames(sce_all)) {
    assay(sce_all, "counts") <- assay(sce_all, "X")
  } else stop("No 'counts' or 'X' assay found in the H5AD.")
}
# resolve obs columns
lab_col <- resolve_obs_col(sce_all, opt$label_col)
sec_col <- resolve_obs_col(sce_all, opt$section_col)

labels_all <- as.character(colData(sce_all)[[lab_col]])
sections   <- as.character(colData(sce_all)[[sec_col]])

message(sprintf("   Loaded: %d cells × %d genes | labels col = '%s' | section col = '%s'",
                ncol(sce_all), nrow(sce_all), lab_col, sec_col))

# ---------- 2) Train/Test split ----------
train_ids <- strsplit(opt$train_sections, ",", fixed=TRUE)[[1]] |> trimws()
test_id   <- opt$test_section

spl <- split_train_test_by_section(sce_all, sec_col, train_ids, test_id)
sce_train <- spl$sce_train
sce_test  <- spl$sce_test

labels_train <- as.character(colData(sce_train)[[lab_col]])
labels_test  <- as.character(colData(sce_test)[[lab_col]])

if (ncol(sce_train) < 10 || ncol(sce_test) < 10)
  stop("Too few cells after split. Check section names and coverage.")

message(sprintf("   Train cells: %d | Test cells: %d | Genes: %d",
                ncol(sce_train), ncol(sce_test), nrow(sce_train)))

# ---------- 3) Preprocess (logNorm + HVGs) ----------
message("[3/7] Normalizing & selecting HVGs (train only)…")
sce_train <- scuttle::logNormCounts(sce_train)
dec <- scran::modelGeneVar(sce_train)
hvg <- scran::getTopHVGs(dec, n = min(opt$n_hvg, nrow(sce_train)))

# ---------- 4) Downsample training (optional, for speed) ----------
if (opt$downsample_per_label > 0) {
  ds <- downsample_by_label(sce_train, labels_train, max_per_label = opt$downsample_per_label)
  sce_train   <- ds$sce
  labels_train <- ds$labels
  message(sprintf("   After downsampling: %d train cells", ncol(sce_train)))
}

# ---------- 5) Marker genes (vignette approach) ----------
message("[4/7] Computing markers per label (scoreMarkers)…")
mgs_df <- build_markers_df(sce_train, labels_train, n_per_cluster = opt$markers_per_cluster)

# keep only markers present in training genes
mgs_df <- mgs_df[mgs_df$gene %in% rownames(sce_train), , drop=FALSE]

# quick sanity
if (any(is.na(labels_train) | labels_train == "")) {
  keep <- !is.na(labels_train) & labels_train != ""
  labels_train <- labels_train[keep]
  sce_train    <- sce_train[, keep]
}
# every training group must appear in mgs_df$cluster
missing_groups <- setdiff(unique(labels_train), unique(mgs_df$cluster))
if (length(missing_groups)) {
  stop(sprintf("These training labels have no markers in mgs_df: %s",
               paste(missing_groups, collapse=", ")))
}

# ---------- 6) Train NMF on train slices ----------
message("[5/7] Training SPOTlight model on train slices…")
# IMPORTANT: y in trainNMF is a CHARACTER VECTOR of target gene names to intersect.
# We pass rownames of the *test* set so the model is trained on the intersect.
genes_target <- rownames(sce_test)
mod_ls <- SPOTlight::trainNMF(
  x         = sce_train,            # SCE is fine
  y         = genes_target,         # character vector (not a matrix!)
  groups    = as.character(labels_train),
  mgs       = mgs_df,               # data.frame with gene/cluster/mean.AUC
  hvg       = hvg,                  # character vector of HVGs
  gene_id   = "gene",
  group_id  = "cluster",
  weight_id = "mean.AUC",
  scale     = TRUE,
  verbose   = TRUE
)

# Save the reusable model and topic profiles
saveRDS(mod_ls, file = file.path(opt$outdir, "spotlight_model_train.rds"))
topic_profiles <- mod_ls$topic
write.csv(topic_profiles, file.path(opt$outdir, "topic_profiles_train.csv"))

# ---------- 7) Deconvolution on held-out slice ----------
message("[6/7] Running deconvolution on HELD-OUT slice…")
# We pass the test slice as an SCE; runDeconvolution extracts counts internally.
res <- SPOTlight::runDeconvolution(
  x        = sce_test,
  mod      = mod_ls$mod,
  ref      = mod_ls$topic,
  slot     = "counts",
  scale    = TRUE,
  verbose  = TRUE
)

# proportions matrix: rows = samples (cells/spots), cols = cell types
mat <- res$mat
stopifnot(nrow(mat) == ncol(sce_test))

# write proportions for inspection
write.csv(mat, file.path(opt$outdir, "proportions_test_slice.csv"))

# ---------- 8) Evaluation (Accuracy, ARI, V-measure) ----------
message("[7/7] Scoring vs. ground truth (test slice)…")
# Predicted label = argmax over columns (cell types)
pred_lab <- colnames(mat)[max.col(mat, ties.method = "first")]

truth_lab <- labels_test
if (length(truth_lab) != length(pred_lab)) {
  stop("Internal error: truth and pred lengths differ.")
}

# Accuracy (exact match)
acc <- mean(pred_lab == truth_lab)

# ARI (label-free, permutation invariant)
ari <- mclust::adjustedRandIndex(truth_lab, pred_lab)

# V-measure (harmonic mean of homogeneity & completeness)
# --- drop-in replacement for the V-measure line ---
# (keep your accuracy and ARI lines as-is)
v_measure_fallback <- function(labels_true, labels_pred, beta = 1) {
  # Compute V-measure = harmonic mean of homogeneity & completeness
  lt <- factor(labels_true)
  lp <- factor(labels_pred)
  n_ij <- table(lt, lp)
  n <- sum(n_ij)

  H <- function(p) { p <- p[p > 0]; if (!length(p)) return(0); -sum(p * log(p)) }
  p_i <- rowSums(n_ij) / n  # P(C)
  p_j <- colSums(n_ij) / n  # P(K)
  H_C <- H(p_i)
  H_K <- H(p_j)

  # H(C|K) = sum_j P(K=j) * H(P(C|K=j))
  H_C_given_K <- 0
  for (j in seq_along(p_j)) {
    if (p_j[j] > 0) {
      p_c_given_k <- n_ij[, j] / sum(n_ij[, j])
      H_C_given_K <- H_C_given_K + p_j[j] * H(p_c_given_k)
    }
  }
  # H(K|C) = sum_i P(C=i) * H(P(K|C=i))
  H_K_given_C <- 0
  for (i in seq_along(p_i)) {
    if (p_i[i] > 0) {
      p_k_given_c <- n_ij[i, ] / sum(n_ij[i, ])
      H_K_given_C <- H_K_given_C + p_i[i] * H(p_k_given_c)
    }
  }

  hom <- if (H_C == 0) 1 else 1 - H_C_given_K / H_C
  comp <- if (H_K == 0) 1 else 1 - H_K_given_C / H_K
  if (hom == 0 && comp == 0) return(0)
  (1 + beta) * hom * comp / (beta * hom + comp)
}

# Try aricode's function first (name differs by version), otherwise fallback
vm <- tryCatch({
  if ("V_measure" %in% getNamespaceExports("aricode")) {
    aricode::V_measure(truth_lab, pred_lab)
  } else if ("VM" %in% getNamespaceExports("aricode")) {
    aricode::VM(truth_lab, pred_lab)
  } else {
    v_measure_fallback(truth_lab, pred_lab)
  }
}, error = function(e) v_measure_fallback(truth_lab, pred_lab))

metrics <- data.frame(metric=c("accuracy","ARI","V_measure"),
                      value=c(acc, ari, vm))
write.csv(metrics, file.path(opt$outdir, "metrics_test_slice.csv"), row.names = FALSE)

cat(sprintf("\n[METRICS]\n  Accuracy:   %.4f\n  ARI:        %.4f\n  V-measure:  %.4f\n",
            acc, ari, vm))

message("All done. Outputs in: ", normalizePath(opt$outdir))
