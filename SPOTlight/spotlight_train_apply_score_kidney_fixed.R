#!/usr/bin/env Rscript
# SPOTlight adapted for Kidney dataset - FIXED VERSION
# - Uses proper trainNMF() + runDeconvolution() workflow (like lymph)
# - Reference: snRNA_cleaned.h5ad (separate file)
# - Query: Xenium spatial h5ad files (one at a time)
# - No section filtering, direct file loading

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
  make_option("--reference_h5ad", type="character", 
              help="Path to reference snRNA h5ad file"),
  make_option("--query_h5ad", type="character", 
              help="Path to query spatial h5ad file"),
  make_option("--ref_label_col", type="character", default="name",
              help="Reference cell type annotation column"),
  make_option("--query_label_col", type="character", default="celltype_plot",
              help="Query cell type annotation column (for evaluation)"),
  make_option("--n_hvg", type="integer", default=3000,
              help="Top HVGs to keep"),
  make_option("--markers_per_cluster", type="integer", default=100,
              help="Top marker genes per cluster to seed NMF"),
  make_option("--downsample_per_label", type="integer", default=100,
              help="Max cells per label in reference (speed/robustness)"),
  make_option("--outdir", type="character", default="spotlight_results",
              help="Output directory")
)
opt <- parse_args(OptionParser(option_list=opt_list))

if (is.null(opt$reference_h5ad) || is.null(opt$query_h5ad)) {
  stop("Required: --reference_h5ad, --query_h5ad")
}

dir.create(opt$outdir, showWarnings = FALSE, recursive = TRUE)

# ---------- Helpers ----------
resolve_obs_col <- function(sce, requested){
  cols <- colnames(colData(sce))
  if (requested %in% cols) return(requested)
  req2 <- make.names(requested)
  if (req2 %in% cols) return(req2)
  norm <- function(x) gsub("[^[:alnum:]]", "", tolower(x))
  m <- match(norm(requested), norm(cols))
  if (!is.na(m)) return(cols[m])
  stop(sprintf("Column '%s' not found in obs. Available (head): %s",
               requested, paste(head(cols, 20), collapse=", ")))
}

build_markers_df <- function(sce_train, labels, n_per_cluster=100) {
  colLabels(sce_train) <- labels
  keep_row <- rep(TRUE, nrow(sce_train))
  mks <- scran::scoreMarkers(sce_train, subset.row = keep_row)
  mdf <- lapply(names(mks), function(cl) {
    df <- as.data.frame(mks[[cl]])
    df$gene <- rownames(df)
    df$cluster <- cl
    df
  }) |> dplyr::bind_rows()
  mdf <- mdf |>
    group_by(cluster) |>
    arrange(desc(mean.AUC), .by_group = TRUE) |>
    slice_head(n = n_per_cluster) |>
    ungroup()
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

# ---------- 1) Load Reference ----------
message("[1/7] Loading reference from ", opt$reference_h5ad)
sce_ref <- zellkonverter::readH5AD(opt$reference_h5ad)

# Ensure counts
if (!"counts" %in% assayNames(sce_ref)) {
  if ("X" %in% assayNames(sce_ref)) {
    assay(sce_ref, "counts") <- assay(sce_ref, "X")
  } else stop("No 'counts' or 'X' assay found in reference H5AD.")
}

ref_lab_col <- resolve_obs_col(sce_ref, opt$ref_label_col)
labels_ref <- as.character(colData(sce_ref)[[ref_lab_col]])

message(sprintf("   Reference: %d cells × %d genes | label col = '%s'",
                ncol(sce_ref), nrow(sce_ref), ref_lab_col))

# ---------- 2) Load Query ----------
message("[2/7] Loading query from ", opt$query_h5ad)
sce_query <- zellkonverter::readH5AD(opt$query_h5ad, use_hdf5 = FALSE)

# Ensure counts assay exists
if (!"counts" %in% assayNames(sce_query)) {
  main_assay <- assayNames(sce_query)[1]
  message("   Renaming assay '", main_assay, "' to 'counts'")
  assay(sce_query, "counts") <- assay(sce_query, main_assay)
  if (main_assay != "counts") {
    assays(sce_query)[[main_assay]] <- NULL
  }
}

# Check if ground truth exists
has_ground_truth <- opt$query_label_col %in% colnames(colData(sce_query))
if (has_ground_truth) {
  query_lab_col <- resolve_obs_col(sce_query, opt$query_label_col)
  labels_query <- as.character(colData(sce_query)[[query_lab_col]])
  # CRITICAL: Preserve original order and cell names
  names(labels_query) <- colnames(sce_query)
  original_query_cells <- colnames(sce_query)
} else {
  message("   WARNING: Query label column '", opt$query_label_col, 
          "' not found. Skipping accuracy metrics.")
  labels_query <- NULL
  original_query_cells <- colnames(sce_query)
}

message(sprintf("   Query: %d cells × %d genes",
                ncol(sce_query), nrow(sce_query)))

# ---------- 3) Gene intersection ----------
message("[3/7] Intersecting genes...")
common_genes <- intersect(rownames(sce_ref), rownames(sce_query))
if (length(common_genes) < 50) {
  stop("Too few common genes (", length(common_genes), "). Check gene naming.")
}

# FIXED: Don't subset yet - we need all genes for marker finding
message(sprintf("   Common genes: %d", length(common_genes)))

# Filter out genes with zero counts BEFORE intersection
keep_genes_ref <- rowSums(counts(sce_ref)) > 0
keep_genes_query <- rowSums(counts(sce_query)) > 0

sce_ref <- sce_ref[keep_genes_ref, ]
sce_query <- sce_query[keep_genes_query, ]

# Now intersect
common_genes <- intersect(rownames(sce_ref), rownames(sce_query))
message(sprintf("   After filtering: %d common genes", length(common_genes)))

# Filter cells with zero counts
keep_cells_ref <- colSums(counts(sce_ref)) > 0
sce_ref <- sce_ref[, keep_cells_ref]
labels_ref <- labels_ref[keep_cells_ref]

keep_cells_query <- colSums(counts(sce_query)) > 0
sce_query <- sce_query[, keep_cells_query]
if (!is.null(labels_query)) {
  labels_query <- labels_query[colnames(sce_query)]
}

message(sprintf("   After cell filtering: ref %d cells, query %d cells",
                ncol(sce_ref), ncol(sce_query)))

# ---------- 4) Preprocess Reference ----------
message("[4/7] Normalizing & selecting HVGs (reference)...")
sce_ref <- scuttle::logNormCounts(sce_ref)
dec <- scran::modelGeneVar(sce_ref)
hvg <- scran::getTopHVGs(dec, n = min(opt$n_hvg, nrow(sce_ref)))

# FIXED: Filter HVGs to only include common genes
hvg <- intersect(hvg, common_genes)
message(sprintf("   HVGs in common genes: %d", length(hvg)))

# Downsample reference if requested
if (opt$downsample_per_label > 0) {
  ds <- downsample_by_label(sce_ref, labels_ref, max_per_label = opt$downsample_per_label)
  sce_ref <- ds$sce
  labels_ref <- ds$labels
  message(sprintf("   Downsampled reference to %d cells", ncol(sce_ref)))
}

# ---------- 5) Find Markers ----------
message("[5/7] Finding marker genes...")
markers_df <- build_markers_df(sce_ref, labels_ref, n_per_cluster = opt$markers_per_cluster)

# FIXED: Ensure markers are in common genes
markers_df <- markers_df[markers_df$gene %in% common_genes, , drop=FALSE]

message(sprintf("   Markers: %d cell types, %d total marker genes",
                length(unique(markers_df$cluster)), nrow(markers_df)))

# Sanity check
if (any(is.na(labels_ref) | labels_ref == "")) {
  keep <- !is.na(labels_ref) & labels_ref != ""
  labels_ref <- labels_ref[keep]
  sce_ref <- sce_ref[, keep]
}

missing_groups <- setdiff(unique(labels_ref), unique(markers_df$cluster))
if (length(missing_groups)) {
  stop(sprintf("These training labels have no markers: %s",
               paste(missing_groups, collapse=", ")))
}

# ---------- 6) Train NMF Model ----------
# FIXED: Use trainNMF() + runDeconvolution() like the lymph script
message("[6/7] Training SPOTlight NMF model...")

# CRITICAL FIX: trainNMF expects y to be a CHARACTER VECTOR of gene names
# from the target dataset (query), NOT an SCE object
genes_target <- rownames(sce_query)

mod_ls <- SPOTlight::trainNMF(
  x         = sce_ref,              # Training SCE
  y         = genes_target,         # Character vector of query gene names
  groups    = as.character(labels_ref),
  mgs       = markers_df,
  hvg       = hvg,
  gene_id   = "gene",
  group_id  = "cluster",
  weight_id = "mean.AUC",
  scale     = TRUE,
  verbose   = TRUE
)

# Save the model for reuse
saveRDS(mod_ls, file = file.path(opt$outdir, "spotlight_model.rds"))
topic_profiles <- mod_ls$topic
write.csv(topic_profiles, file.path(opt$outdir, "topic_profiles.csv"))

message("   Model training complete")

# ---------- 7) Deconvolve Query ----------
message("[7/7] Running deconvolution on query...")

# CRITICAL FIX: Use runDeconvolution() instead of SPOTlight()
res <- SPOTlight::runDeconvolution(
  x        = sce_query,
  mod      = mod_ls$mod,
  ref      = mod_ls$topic,
  slot     = "counts",
  scale    = TRUE,
  verbose  = TRUE
)

# Extract proportions matrix
props <- res$mat
stopifnot(nrow(props) == ncol(sce_query))

# CRITICAL: props rownames should match sce_query colnames
# Verify alignment
if (!all(rownames(props) == colnames(sce_query))) {
  warning("Proportions rownames don't match sce_query colnames - attempting to align")
  # Try to reorder
  if (all(rownames(props) %in% colnames(sce_query))) {
    props <- props[colnames(sce_query), , drop=FALSE]
  }
}

# Get predictions
pred_labels <- colnames(props)[max.col(props, ties.method = "first")]
names(pred_labels) <- rownames(props)

# Save proportions
write.csv(props, file.path(opt$outdir, "proportions.csv"))
message("   Saved proportions to ", file.path(opt$outdir, "proportions.csv"))

# ---------- 8) Evaluate if ground truth exists ----------
if (!is.null(labels_query)) {
  message("\n=== Evaluating predictions ===")
  
  # Use cells that are in both predictions and ground truth
  common_cells <- intersect(names(pred_labels), names(labels_query))
  
  if (length(common_cells) == 0) {
    message("   WARNING: No common cells between predictions and ground truth")
  } else {
    message(sprintf("   Evaluating on %d cells", length(common_cells)))
    
    y_true <- as.character(labels_query[common_cells])
    y_pred <- as.character(pred_labels[common_cells])
    
    # Remove NAs
    valid_idx <- !is.na(y_true) & !is.na(y_pred)
    y_true <- y_true[valid_idx]
    y_pred <- y_pred[valid_idx]
    
    message(sprintf("   Final comparison: %d cells", length(y_true)))
    
    # Compute metrics
    acc <- mean(y_true == y_pred)
    ari <- mclust::adjustedRandIndex(y_true, y_pred)
    
    # V-measure fallback function
    v_measure_fallback <- function(labels_true, labels_pred, beta = 1) {
      lt <- factor(labels_true)
      lp <- factor(labels_pred)
      n_ij <- table(lt, lp)
      n <- sum(n_ij)
      
      H <- function(p) { p <- p[p > 0]; if (!length(p)) return(0); -sum(p * log(p)) }
      p_i <- rowSums(n_ij) / n
      p_j <- colSums(n_ij) / n
      H_C <- H(p_i)
      H_K <- H(p_j)
      
      H_C_given_K <- 0
      for (j in seq_along(p_j)) {
        if (p_j[j] > 0) {
          p_c_given_k <- n_ij[, j] / sum(n_ij[, j])
          H_C_given_K <- H_C_given_K + p_j[j] * H(p_c_given_k)
        }
      }
      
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
    
    # Try aricode first, fallback to manual
    vm <- tryCatch({
      if ("V_measure" %in% getNamespaceExports("aricode")) {
        aricode::V_measure(y_true, y_pred)
      } else if ("VM" %in% getNamespaceExports("aricode")) {
        aricode::VM(y_true, y_pred)
      } else {
        v_measure_fallback(y_true, y_pred)
      }
    }, error = function(e) v_measure_fallback(y_true, y_pred))
    
    message(sprintf("\n=== Metrics ==="))
    message(sprintf("Accuracy  : %.4f", acc))
    message(sprintf("ARI       : %.4f", ari))
    message(sprintf("V-measure : %.4f", vm))
    
    # Save predictions
    preds_df <- data.frame(
      cell_id = common_cells[valid_idx],
      y_true = y_true,
      y_pred = y_pred,
      stringsAsFactors = FALSE
    )
    write.csv(preds_df, file.path(opt$outdir, "predictions.csv"), row.names = FALSE)
    
    # Save metrics
    metrics <- data.frame(
      metric = c("accuracy", "ARI", "V_measure"),
      value = c(acc, ari, vm)
    )
    write.csv(metrics, file.path(opt$outdir, "metrics.csv"), row.names = FALSE)
    
    # Confusion matrix
    cm <- table(Truth = y_true, Predicted = y_pred)
    write.csv(as.data.frame.matrix(cm), file.path(opt$outdir, "confusion_matrix.csv"))
    
    message("   Saved predictions, metrics, and confusion matrix to ", opt$outdir)
  }
} else {
  # No ground truth - just save predictions
  preds_df <- data.frame(
    cell_id = rownames(props),
    y_pred = pred_labels,
    stringsAsFactors = FALSE
  )
  write.csv(preds_df, file.path(opt$outdir, "predictions.csv"), row.names = FALSE)
  message("   Saved predictions to ", opt$outdir)
}

message("\nDONE. Results in: ", opt$outdir)
