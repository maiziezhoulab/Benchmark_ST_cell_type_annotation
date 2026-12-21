#!/usr/bin/env Rscript

Sys.setenv(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
options(stringsAsFactors = FALSE)

suppressPackageStartupMessages({
  library(data.table)
})

# ---------------- helpers ----------------
safe_numeric_matrix <- function(dt) {
  g <- dt[[1]]
  m <- as.matrix(dt[, -1, with = FALSE]); storage.mode(m) <- "double"
  rownames(m) <- as.character(g)
  # make *column names* pure character too (avoid integer64 vs char mismatch)
  colnames(m) <- as.character(colnames(dt)[-1])
  m
}
collapse_by_rownames <- function(mat) {
  if (is.null(rownames(mat))) stop("matrix must have rownames")
  if (anyDuplicated(rownames(mat))) mat <- rowsum(mat, group = rownames(mat), reorder = TRUE)
  mat
}
headv <- function(x, n=5L) paste(utils::head(x, n), collapse = ", ")
qstats <- function(x) {
  x <- x[is.finite(x)]
  qs <- stats::quantile(x, c(0, .25, .5, .75, .95, .99, 1), names = FALSE)
  sprintf("[min=%.3g Q1=%.3g med=%.3g Q3=%.3g p95=%.3g p99=%.3g max=%.3g]",
          qs[1], qs[2], qs[3], qs[4], qs[5], qs[6], qs[7])
}
cpm <- function(mat, scale=1e4) {
  lib <- colSums(mat); lib[lib==0] <- 1
  t(t(mat)/lib)*scale
}
cpmlog1p <- function(mat, scale=1e4) log1p(cpm(mat, scale))
need_pkg <- function(p) requireNamespace(p, quietly = TRUE)

diag_signature <- function(S, title="S") {
  cat(sprintf("   [diag] %s dims: %d genes x %d CTs\n", title, nrow(S), ncol(S)))
  sv <- try(svd(S, nu=0, nv=0), silent=TRUE)
  if (!inherits(sv, "try-error") && length(sv$d)) {
    mn <- min(sv$d); mx <- max(sv$d); rk <- sum(sv$d > 1e-10)
    cat(sprintf("   [diag] %s: rank≈%d  min(sing)=%.3g  max(sing)=%.3g  cond≈%.3g\n",
                title, rk, mn, mx, if (mn>0) mx/mn else Inf))
  }
  if (ncol(S) > 0) {
    Ct <- crossprod(S)
    ev <- try(eigen(Ct, symmetric=TRUE, only.values=TRUE), silent=TRUE)
    if (!inherits(ev, "try-error")) {
      cat(sprintf("   [diag] t(%s)%s eigen: min=%.3g med=%.3g max=%.3g\n",
                  title, title, min(ev$values), stats::median(ev$values), max(ev$values)))
    }
    zct <- which(colSums(S)==0 | apply(S,2,var) < 1e-12)
    if (length(zct)) cat(sprintf("   [diag] %d CTs zero/near-zero variance\n", length(zct)))
    dup <- which(duplicated(t(round(S, 6))))
    if (length(dup)) cat(sprintf("   [diag] %d CTs exact duplicates @1e-6\n", length(dup)))
  }
}

prune_signature <- function(S, verbose=TRUE) {
  # 0) drop all-zero genes
  g_keep <- which(rowSums(S) != 0)
  if (length(g_keep) < nrow(S) && verbose)
    cat(sprintf("   [prune] drop %d all-zero genes\n", nrow(S)-length(g_keep)))
  S <- S[g_keep, , drop=FALSE]
  # 1) drop zero-var CTs
  keep <- which(colSums(S) != 0 & apply(S,2,var) >= 1e-12)
  if (length(keep) < ncol(S) && verbose)
    cat("   [prune] drop zero-var CTs: ", paste(colnames(S)[setdiff(seq_len(ncol(S)), keep)], collapse=", "), "\n", sep="")
  S1 <- S[, keep, drop=FALSE]
  # 2) drop duplicate CTs
  dup <- duplicated(t(round(S1, 6)))
  if (any(dup) && verbose)
    cat("   [prune] drop duplicate CTs: ", paste(colnames(S1)[dup], collapse=", "), "\n", sep="")
  S2 <- S1[, !dup, drop=FALSE]
  # 3) drop collinear CTs
  if (ncol(S2) > 0) {
    qrS <- qr(S2, LAPACK=TRUE)
    if (qrS$rank < ncol(S2)) {
      keep2 <- qrS$pivot[seq_len(qrS$rank)]
      if (verbose)
        cat("   [prune] drop collinear CTs: ", paste(colnames(S2)[setdiff(seq_len(ncol(S2)), keep2)], collapse=", "), "\n", sep="")
      S2 <- S2[, keep2, drop=FALSE]
    }
  }
  S2
}

dwls_fallback <- function(S, B, damp=1e-3, iter=3, norm2one=TRUE) {
  if (!need_pkg("nnls")) stop("install.packages('nnls') is required for fallback")
  S <- as.matrix(S); B <- as.matrix(B)
  stopifnot(nrow(S) == nrow(B))
  Tn <- ncol(S); N <- ncol(B); G <- nrow(S)
  out <- matrix(0, nrow=Tn, ncol=N, dimnames=list(colnames(S), colnames(B)))
  gvar <- apply(B, 1, var); gvar[!is.finite(gvar) | gvar==0] <- median(gvar[is.finite(gvar) & gvar>0])
  w <- as.numeric(1/sqrt(gvar + damp))                 # length G
  Sw <- S * matrix(w, nrow=G, ncol=Tn)                 # broadcast by rows
  Bw <- B * matrix(w, nrow=G, ncol=N)
  for (j in seq_len(N)) {
    b <- Bw[, j]
    fit <- nnls::nnls(Sw, b); h <- as.numeric(coef(fit))
    if (iter > 1) {
      for (k in 2:iter) {
        resid <- Bw[, j] - Sw %*% h
        w2 <- as.numeric(1/sqrt(abs(resid) + damp))
        Sw <- S * matrix(w2, nrow=G, ncol=Tn)
        Bw[, j] <- B[, j] * w2
        fit2 <- nnls::nnls(Sw, Bw[, j]); h <- as.numeric(coef(fit2))
      }
    }
    if (norm2one && sum(h) > 0) h <- h/sum(h)
    out[, j] <- h
  }
  out
}

sig_from_groups <- function(M, groups) {
  vapply(groups, function(ix) rowMeans(M[, ix, drop=FALSE]), numeric(nrow(M)))
}

# --------------- CLI ---------------
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) {
  stop("Usage: Rscript run_dwls.R counts.txt coords.txt ref_matrix.txt ref_celltypes.txt results_dir")
}
counts_path     <- args[[1]]
coords_path     <- args[[2]]
ref_matrix_path <- args[[3]]
ref_labels_path <- args[[4]]
outdir          <- args[[5]]
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

# --------------- 1) Spots ---------------
cat("[1/8] Reading spot counts & coordinates…\n")
cts_dt <- fread(counts_path, header=TRUE, sep="\t", check.names=FALSE, showProgress=FALSE)
cts    <- safe_numeric_matrix(cts_dt)                       # genes x spots
cts    <- collapse_by_rownames(cts)

coords_dt <- fread(coords_path, header=TRUE, sep="\t", check.names=FALSE, showProgress=FALSE)
stopifnot(all(c("spot","sdimx","sdimy") %in% names(coords_dt)))
coords_df <- as.data.frame(coords_dt); rownames(coords_df) <- coords_df$spot
coords_df <- coords_df[, c("sdimx","sdimy"), drop = FALSE]

common_spots <- intersect(colnames(cts), rownames(coords_df))
if (!length(common_spots)) stop("No overlapping spot IDs between counts and coords.")
cts       <- cts[, common_spots, drop = FALSE]
coords_df <- coords_df[common_spots, , drop = FALSE]
cat(sprintf("   counts: %d genes x %d spots  %s\n", nrow(cts), ncol(cts), qstats(cts)))

# --------------- 2) Reference + labels (ROBUST READ WITH HEADER) ---------------
cat("[2/8] Reading reference (genes x cells) & labels…\n")
ref_dt <- try( fread(ref_matrix_path, header=TRUE, sep="\t", check.names=FALSE, showProgress=FALSE), silent=TRUE )
if (inherits(ref_dt, "try-error")) {
  stop("Failed to read ref_sc_matrix.txt with header=TRUE: ", as.character(ref_dt))
}
# If all or most colnames look like V*, the header was ignored; retry via read.delim
bad_cols <- sum(grepl("^V[0-9]+$", names(ref_dt))) >= max(5, ncol(ref_dt)-1)
if (bad_cols) {
  cat("   [warn] Column names look like 'V*'… re-reading with read.delim(header=TRUE)\n")
  ref_df <- utils::read.delim(ref_matrix_path, header=TRUE, sep="\t", check.names=FALSE, quote="")
  ref_dt <- as.data.table(ref_df)
}
cat("   ref_dt first 5 column names: ", headv(names(ref_dt), 5), "\n", sep="")

ref <- safe_numeric_matrix(ref_dt)                        # genes x cells
ref <- collapse_by_rownames(ref)

# --- labels (support 1-col or 2-col) ---
lab_df <- fread(ref_labels_path, header=FALSE, sep="\t", check.names=FALSE, showProgress=FALSE)
if (ncol(lab_df) == 1L) {
  ref_lab <- as.character(lab_df[[1]])
  if (length(ref_lab) != ncol(ref)) {
    stop(sprintf("ref_celltypes.txt has 1 column but length (%d) != number of cells in ref_matrix.txt (%d)",
                 length(ref_lab), ncol(ref)))
  }
  names(ref_lab) <- colnames(ref)
  cat("   labels file: 1 column (assumed already ordered to ref columns)\n")
} else {
  # col1 = cell_id, col2 = label
  lab_ids <- as.character(lab_df[[1]])
  lab_vals <- as.character(lab_df[[2]])
  lab_map <- setNames(lab_vals, lab_ids)
  # ensure both sides are *character* (avoid integer64 issues)
  ref_col_ids <- as.character(colnames(ref))
  miss <- setdiff(ref_col_ids, names(lab_map))
  if (length(miss)) {
    cat("   DEBUG: first 10 ref column names: ", headv(ref_col_ids, 10), "\n", sep="")
    cat("   DEBUG: first 10 label map keys:   ", headv(names(lab_map), 10), "\n", sep="")
    stop(sprintf("ref_celltypes.txt is missing %d ref cell IDs (example: %s)",
                 length(miss), paste(utils::head(miss, 3), collapse=", ")))
  }
  ref_lab <- lab_map[ref_col_ids]
  cat("   labels file: 2 columns (cell_id, cell_type)\n")
}
u_lab <- unique(ref_lab)
cat(sprintf("   reference: %d genes x %d cells; %d unique labels\n",
            nrow(ref), ncol(ref), length(u_lab)))
lab_tab <- sort(table(ref_lab), decreasing = TRUE)
cat(sprintf("   top labels: %s\n",
            paste(sprintf("%s(%d)", names(lab_tab)[1:min(5, length(lab_tab))],
                          as.integer(lab_tab[1:min(5,length(lab_tab))])), collapse=", ")))

# --------------- 3) Choose transform (CPM vs log1p(CPM)) ---------------
cat("[3/8] Choosing transform (CPM vs log1p(CPM)) by cross-CT variance…\n")
gene_var_cell <- apply(ref, 1, var)
keep_g <- which(is.finite(gene_var_cell) & gene_var_cell > 0)
if (length(keep_g) < nrow(ref)) cat(sprintf("   dropping %d/%d constant genes in reference across cells\n",
                                            nrow(ref)-length(keep_g), nrow(ref)))
ref <- ref[keep_g, , drop=FALSE]

ref_cpm <- cpm(ref); ref_log <- log1p(ref_cpm)
shared  <- intersect(rownames(ref), rownames(cts))
if (length(shared) < 50L) stop("Too few overlapping genes between ref and spots.")
ref_cpm_s <- ref_cpm[shared, , drop=FALSE]
ref_log_s <- ref_log[shared, , drop=FALSE]

idx_by_type <- split(seq_along(ref_lab), ref_lab)
sig_from_groups <- function(M, groups) vapply(groups, function(ix) rowMeans(M[, ix, drop=FALSE]), numeric(nrow(M)))
S_cpm <- sig_from_groups(ref_cpm_s, idx_by_type); rownames(S_cpm) <- rownames(ref_cpm_s)
S_log <- sig_from_groups(ref_log_s, idx_by_type); rownames(S_log) <- rownames(ref_log_s)

gv_cpm <- apply(S_cpm, 1, var); gv_log <- apply(S_log, 1, var)
med_cpm <- stats::median(gv_cpm, na.rm=TRUE); med_log <- stats::median(gv_log, na.rm=TRUE)
nz_cpm  <- sum(gv_cpm > 1e-12);                 nz_log <- sum(gv_log > 1e-12)
cat(sprintf("   CPM signature:   median gene var=%.3g  nonzero-var genes=%d/%d\n", med_cpm, nz_cpm, length(gv_cpm)))
cat(sprintf("   log1p(CPM) sig: median gene var=%.3g  nonzero-var genes=%d/%d\n", med_log, nz_log, length(gv_log)))
use_log <- (nz_log > nz_cpm) || (nz_log == nz_cpm && med_log >= med_cpm)
choice  <- if (use_log) "log1p(CPM)" else "CPM"
cat(sprintf("   -> choosing %s (higher cross-CT variance)\n", choice))

ref_proc <- if (use_log) ref_log else ref_cpm
B_proc   <- if (use_log) log1p(cpm(cts)) else cpm(cts)

# --------------- 4) Align & select HV genes ---------------
cat("[4/8] Selecting shared genes & aligning matrices…\n")
shared2 <- intersect(rownames(ref_proc), rownames(B_proc))
if (length(shared2) < 50L) stop("Too few overlapping genes after transform.")
ref_s <- ref_proc[shared2, , drop=FALSE]
B_s   <- B_proc[shared2, , drop=FALSE]

ref_var <- apply(ref_s, 1, var)
ord     <- order(ref_var, decreasing = TRUE)
sel     <- shared2[ord[seq_len(min(1500L, length(shared2)))]]
ref_s   <- ref_s[sel, , drop=FALSE]
B_s     <- B_s[sel, , drop=FALSE]
stopifnot(identical(rownames(ref_s), rownames(B_s)))
cat(sprintf("   using %d shared HV genes\n", length(sel)))
cat(sprintf("   ref_s stats: %s\n", qstats(ref_s)))
cat(sprintf("   B_s stats:   %s\n", qstats(B_s)))

# --------------- 5) Build signature S ---------------
cat("[5/8] Building signature matrix (mean across cells per type)…\n")
S <- sig_from_groups(ref_s, idx_by_type); S <- as.matrix(S)
rownames(S) <- rownames(ref_s); colnames(S) <- names(idx_by_type)
diag_signature(S, "S(raw)")
if (stats::median(apply(S, 1, var)) < 1e-12) {
  cat("   [note] S is flat; applying per-gene centering across CTs to enhance contrast\n")
  S <- sweep(S, 1, rowMeans(S), "-")
  diag_signature(S, "S(centered)")
}

# --------------- 6) Prune degeneracies ---------------
cat("[6/8] Pruning degeneracies (zero-var, duplicate, collinear)…\n")
prune_signature <- function(S, verbose=TRUE) {
  g_keep <- which(rowSums(S) != 0); if (length(g_keep) < nrow(S) && verbose) cat(sprintf("   [prune] drop %d all-zero genes\n", nrow(S)-length(g_keep))); S <- S[g_keep,,drop=FALSE]
  keep <- which(colSums(S) != 0 & apply(S,2,var) >= 1e-12); if (length(keep) < ncol(S) && verbose) cat("   [prune] drop zero-var CTs: ", paste(colnames(S)[setdiff(seq_len(ncol(S)), keep)], collapse=", "), "\n", sep=""); S1 <- S[,keep,drop=FALSE]
  dup <- duplicated(t(round(S1,6))); if (any(dup) && verbose) cat("   [prune] drop duplicate CTs: ", paste(colnames(S1)[dup], collapse=", "), "\n", sep=""); S2 <- S1[,!dup,drop=FALSE]
  if (ncol(S2) > 0) { qrS <- qr(S2, LAPACK=TRUE); if (qrS$rank < ncol(S2)) { keep2 <- qrS$pivot[seq_len(qrS$rank)]; if (verbose) cat("   [prune] drop collinear CTs: ", paste(colnames(S2)[setdiff(seq_len(ncol(S2)), keep2)], collapse=", "), "\n", sep=""); S2 <- S2[,keep2,drop=FALSE] } }
  S2
}
S_ind <- prune_signature(S, verbose = TRUE)
if (ncol(S_ind) == 0) stop("All cell types were pruned; cannot proceed.")
inter <- intersect(rownames(S_ind), rownames(B_s))
S_ind <- S_ind[inter, , drop = FALSE]
B_t   <- B_s[inter, , drop = FALSE]
stopifnot(identical(rownames(S_ind), rownames(B_t)))
diag_signature(S_ind, "S(pruned)")

# --------------- 7) Solve (DWLS or robust NNLS/WLS) ---------------
cat("[7/8] Solving deconvolution…\n")
props_full <- NULL
if (need_pkg("DWLS")) {
  res <- try(DWLS::solveDampenedWLS(S_ind, B_t), silent = TRUE)
  if (!inherits(res, "try-error")) {
    if (is.null(dim(res))) {
      res <- matrix(res, nrow=ncol(S_ind), ncol=ncol(B_t),
                    dimnames=list(colnames(S_ind), colnames(B_t)))
    }
    props_full <- as.matrix(res)  # CT_kept x spots
  } else {
    cat("   DWLS::solveDampenedWLS failed: ", as.character(res), "\n", sep = "")
  }
} else {
  cat("   (DWLS pkg not present)\n")
}
if (is.null(props_full)) {
  cat("   [fallback] NNLS/WLS (robust)…\n")
  if (!need_pkg("nnls")) install.packages("nnls", repos="https://packagemanager.posit.co/cran/latest")
  props_full <- dwls_fallback(S_ind, B_t, damp=1e-3, iter=3, norm2one=FALSE)
}

props_full[props_full < 0] <- 0
cs <- colSums(props_full); cs[cs==0] <- 1
props <- sweep(props_full, 2, cs, "/")  # CT_kept x spots

cat("[7b/8] Result diagnostics…\n")
cat(sprintf("   props dim (CT_kept x spots): %d x %d\n", nrow(props), ncol(props)))
cat("   first 5 CTs:    ", headv(rownames(props)), "\n", sep = "")
cat("   first 5 spots:  ", headv(colnames(props)), "\n", sep = "")
cat("   col sums ex.:   ", headv(round(colSums(props), 4)), "\n", sep = "")

# --------------- 8) Outputs ---------------
cat("[8/8] Writing outputs…\n")
props_out <- t(props)  # spot x CT_kept
props_dt  <- as.data.table(props_out, keep.rownames = "spot")
fwrite(props_dt, file.path(outdir, "dwls_props.csv"), sep = "\t")
cat("   wrote: ", normalizePath(file.path(outdir, "dwls_props.csv")), "\n", sep = "")

top_ct <- apply(props_out, 1, function(x) { ct <- names(which.max(x)); pr <- max(x); c(type=ct, prop=pr) })
top_df <- data.frame(spot=rownames(props_out), top_type=top_ct["type",], top_prop=as.numeric(top_ct["prop",]), row.names=NULL, check.names=FALSE)
write.table(top_df, file.path(outdir, "dwls_toptype.tsv"), sep="\t", quote=FALSE, row.names=FALSE)
cat("   wrote: ", normalizePath(file.path(outdir, "dwls_toptype.tsv")), "\n", sep = "")

if (requireNamespace("ggplot2", quietly=TRUE)) {
  plot_png <- file.path(outdir, "dwls_toptype.png")
  try({
    library(ggplot2)
    pdat <- cbind(top_df, coords_df[top_df$spot, , drop = FALSE])
    g <- ggplot(pdat, aes(x=sdimx, y=sdimy)) +
      geom_point(aes(color=top_type, alpha=pmin(pmax(top_prop, 0.05),1.0)), size=1.2) +
      guides(alpha="none") + theme_bw() + theme(panel.grid=element_blank()) + coord_equal()
    if (requireNamespace("viridis", quietly=TRUE)) { library(viridis); g <- g + scale_color_viridis_d(option="turbo") }
    ggsave(plot_png, g, width=10, height=8, dpi=200)
    cat("   wrote: ", normalizePath(plot_png), "\n", sep = "")
  }, silent=TRUE)
} else {
  cat("   (skipping plot; install.packages('ggplot2','viridis') to enable)\n")
}

cat("DONE.\n")
