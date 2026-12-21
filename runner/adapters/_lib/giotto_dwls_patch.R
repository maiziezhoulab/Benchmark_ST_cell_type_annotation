# Minimal patches to three internal functions of Giotto 4.2.2 (GitHub drieslab/Giotto@ce7c20c,
# R/spatial_enrichment.R; unchanged in Giotto 4.2.3 / HEAD), used by runDWLSDeconv(). The code below
# is Giotto's own source copied verbatim; every change is marked "# PATCH":
#   P1  a system with < 2 signature genes (cluster level or spot level) crashes Giotto
#       ("t(S) %*% B: non-conformable arguments": ct_exp[g, types] drops to a vector; with one gene
#       find_dampening_constant() / diag() also fail). Those cells get NA (as Giotto already does for
#       cells with zero expression on the signature genes) and are counted.
#   P2  spot_deconvolution(): a cluster with a single enriched type is meant to get proportion 1 for
#       that type (spatialDWLS paper, step 2), but the code says '== 1' (a comparison, no effect), so
#       those cells stay all-zero. Fixed to '<- 1'.
#   P3  a Leiden cluster with one cell drops the cluster matrix to a vector (Rfast::rowMaxs fails):
#       drop = FALSE.
#   P4  find_dampening_constant() returns integer(0) when one of its 100 cross-validation halves has zero
#       cluster-mean expression on every gene (lm coefficients 0, then 0/0 = NaN at every dampening level,
#       which.min() of all-NA). The dampening cap is then never applied: a gene with fitted value 0 gets
#       weight Inf, t(S) W S holds NaN and nearPD()/eigen() stops ("infinite or missing values in 'x'";
#       Giotto issue #277; kidney_Hour12L seed 0). Only this case is caught (empty constant_J and that error
#       text); any other error still stops the run. The cell gets Giotto's own result for a cell it cannot
#       deconvolve: proportions 0 in step 1 (optimize_deconvolute_dwls, as for sum(B) == 0) and NA in step 2
#       (spot_deconvolution). Counted. It uses a calling handler plus a restart (no tryCatch), so every other
#       condition propagates exactly as before. In particular, solve_OLS_internal() re-signals an error with
#       message(cond) before its documented nearPD() rescue of the OLS start; an exiting tryCatch around the
#       solver would intercept that and break the rescue.
# install_giotto_dwls_patch() checks that the installed functions are exactly the 4.2.2 originals
# (md5 of their deparsed code) before replacing them, so a different Giotto version fails loudly.
# The DWLS solver itself (optimize_solveDampenedWLS, solve_dampened_WLSj, solve_OLS_internal,
# find_dampening_constant) is not touched; P4 only wraps the 2 calls of optimize_solveDampenedWLS().
# install_giotto_dwls_patch() returns an environment with the number of cells each patch touched (also in
# options("nbme.dwls_patch_counts")); adapters/spatialdwls.R installs the patch (param patch_giotto) and
# records those counts in versions.json.

.nbme_dwls_count <- function(key, n) {
  cnt <- getOption("nbme.dwls_patch_counts")
  if (is.environment(cnt)) assign(key, get0(key, envir = cnt, inherits = FALSE, ifnotfound = 0L) + n, envir = cnt)
  invisible(NULL)
}

# PATCH P4: Giotto's optimize_solveDampenedWLS(S, B, constant_J), returning NULL (-> the caller's no-result
# value) only for the diagnosed failure: constant_J empty (no dampening cap) and the NaN error of
# nearPD()/eigen(). The calling handler does not unwind and ignores every other condition, so those
# propagate (and the run stops, or Giotto's own handlers act) exactly as without the patch.
.nbme_solve_p4 <- function(S, B, constant_J, key) {
    withRestarts(
        withCallingHandlers(
            optimize_solveDampenedWLS(S, B, constant_J),
            error = function(e) {
                if (length(constant_J) == 0L &&
                    grepl("infinite or missing values", conditionMessage(e), fixed = TRUE))
                    invokeRestart("nbme_p4_no_result")
            }),
        nbme_p4_no_result = function() {
            .nbme_dwls_count(key, 1L)
            NULL
        })
}

GIOTTO_DWLS_ORIG_MD5 <- c(spot_deconvolution = "2be8ca3fa5075c5e95cd91f204874ca1",
                          enrich_deconvolution = "d6eb3d6395c1d63eeb5a538c7fc027c6",
                          optimize_deconvolute_dwls = "bd848ed3c02a36a75f70f56a6bf29f6e")

.fun_md5 <- function(f) {
  tf <- tempfile(); on.exit(unlink(tf))
  writeLines(paste(deparse(f, control = c("keepNA", "keepInteger")), collapse = "\n"), tf)
  unname(tools::md5sum(tf))
}

install_giotto_dwls_patch <- function(apply = TRUE) {
  ns <- asNamespace("Giotto")
  cur <- vapply(names(GIOTTO_DWLS_ORIG_MD5), function(f) .fun_md5(get(f, envir = ns)), "")
  if (!identical(unname(cur), unname(GIOTTO_DWLS_ORIG_MD5)))
    stop("Giotto's spot_deconvolution/enrich_deconvolution/optimize_deconvolute_dwls differ from the 4.2.2 code this patch was ",
         "written for (md5 ", paste(cur, collapse = ", "), "); re-check _lib/giotto_dwls_patch.R")
  cnt <- new.env()
  for (k in c("spot_lt2_genes", "cluster_lt2_genes_cells", "cluster_single_type_cells",
             "p4_step1_cells", "p4_step2_cells")) assign(k, 0L, envir = cnt)
  options(nbme.dwls_patch_counts = cnt)
  if (!apply) return(invisible(cnt))
  f1 <- .nbme_spot_deconvolution; environment(f1) <- ns
  f2 <- .nbme_enrich_deconvolution; environment(f2) <- ns
  f3 <- .nbme_optimize_deconvolute_dwls; environment(f3) <- ns
  f4 <- .nbme_solve_p4; environment(f4) <- ns   # finds Giotto's (traced) optimize_solveDampenedWLS
  # the helpers must be reachable from inside the namespace functions
  assign(".nbme_dwls_count", .nbme_dwls_count, envir = globalenv())
  assign(".nbme_solve_p4", f4, envir = globalenv())
  utils::assignInNamespace("spot_deconvolution", f1, ns = "Giotto")
  utils::assignInNamespace("enrich_deconvolution", f2, ns = "Giotto")
  utils::assignInNamespace("optimize_deconvolute_dwls", f3, ns = "Giotto")
  invisible(cnt)
}

# ---- Giotto 4.2.2 enrich_deconvolution() with PATCH P3
.nbme_enrich_deconvolution <- function(
        expr,
        log_expr,
        cluster_info,
        ct_exp,
        cutoff) {
    ##### generate enrich 0/1 matrix based on expression matrix
    ct_exp <- ct_exp[rowSums(ct_exp) > 0, , drop = FALSE]
    enrich_matrix <- matrix(0, nrow = dim(ct_exp)[1], ncol = dim(ct_exp)[2])
    rowmax_col <- Rfast::rowMaxs(ct_exp)
    for (i in seq_along(rowmax_col)) {
        enrich_matrix[i, rowmax_col[i]] <- 1
    }
    colsum_ct_binary <- colSums(enrich_matrix)
    for (i in seq_along(colsum_ct_binary)) {
        if (colsum_ct_binary[i] <= 2) {
            rank <- rank(-ct_exp[, i])
            enrich_matrix[rank <= 2, i] <- 1
        }
    }
    rownames(enrich_matrix) <- rownames(ct_exp)
    colnames(enrich_matrix) <- colnames(ct_exp)

    ##### page enrich
    enrich_result <- enrich_analysis(log_expr, enrich_matrix)
    ##### initialize dwls matrix
    dwls_results <- matrix(0, nrow = dim(enrich_matrix)[2], ncol = dim(expr)[2])
    rownames(dwls_results) <- colnames(enrich_matrix)
    colnames(dwls_results) <- colnames(expr)
    cluster_sort <- mixedsort(unique(cluster_info))
    cluster_info <- cluster_info
    for (i in seq_along(cluster_sort)) {
        cluster_i_enrich <- enrich_result[
            , which(cluster_info == cluster_sort[i]), drop = FALSE  # PATCH P3 (one-cell cluster)
        ]
        row_i_max <- Rfast::rowMaxs(cluster_i_enrich, value = TRUE)
        ct <- rownames(enrich_result)[which(row_i_max > cutoff)]
        if (length(ct) < 2) {
            sort_rank <- sort(row_i_max, decreasing = TRUE)
            ct <- rownames(enrich_result)[which(row_i_max >= sort_rank[2])]
        }
        ct_gene <- c()
        for (j in seq_along(ct)) {
            sig_gene_j <- rownames(enrich_matrix)[
                which(enrich_matrix[, ct[j]] == 1)
            ]
            ct_gene <- c(ct_gene, sig_gene_j)
        }
        uniq_ct_gene <- intersect(rownames(expr), unique(ct_gene))
        select_sig_exp <- ct_exp[uniq_ct_gene, ct, drop = FALSE]
        cluster_i_cell <- which(cluster_info == cluster_sort[i])
        cluster_cell_exp <- expr[uniq_ct_gene, cluster_i_cell, drop = FALSE]

        cluster_i_dwls <- optimize_deconvolute_dwls(
            cluster_cell_exp, select_sig_exp
        )
        dwls_results[ct, cluster_i_cell] <- cluster_i_dwls
    }
    ##### remove negative values
    for (i in dim(dwls_results)[1]) {
        negtive_index <- which(dwls_results[i, ] < 0)
        dwls_results[i, negtive_index] <- 0
        ####* fixed a typo, with "==" the negative values weren't removed
    }
    return(dwls_results)
}


# ---- Giotto 4.2.2 spot_deconvolution() with PATCH P1-P3
.nbme_spot_deconvolution <- function(
        expr,
        cluster_info,
        ct_exp,
        binary_matrix) {
    ##### generate enrich 0/1 matrix based on expression matrix
    enrich_matrix <- matrix(0, nrow = dim(ct_exp)[1], ncol = dim(ct_exp)[2])
    rowmax_col <- Rfast::rowMaxs(ct_exp)
    for (i in seq_along(rowmax_col)) {
        enrich_matrix[i, rowmax_col[i]] <- 1
    }
    rownames(enrich_matrix) <- rownames(ct_exp)
    colnames(enrich_matrix) <- colnames(ct_exp)

    cluster_sort <- mixedsort(unique(cluster_info))
    #### initialize dwls matrix
    dwls_results <- matrix(0, nrow = dim(ct_exp)[2], ncol = dim(expr)[2])
    rownames(dwls_results) <- colnames(ct_exp)
    colnames(dwls_results) <- colnames(expr)

    for (i in seq_along(cluster_sort)) {
        cluster_i_matrix <- binary_matrix[
            , which(cluster_info == cluster_sort[i]), drop = FALSE  # PATCH P3 (one-cell cluster)
        ]
        row_i_max <- Rfast::rowMaxs(cluster_i_matrix, value = TRUE)
        ct_i <- rownames(cluster_i_matrix)[which(row_i_max == 1)]
        ######## calculate proportion based on binarized deconvolution
        ######## results at first step
        if (length(ct_i) == 1) {
            dwls_results[ct_i[1], which(cluster_info == cluster_sort[i])] <- 1  # PATCH P2 ('==' typo: no-op)
            .nbme_dwls_count("cluster_single_type_cells", sum(cluster_info == cluster_sort[i]))
        } else {
            ct_gene <- c()
            for (j in seq_along(ct_i)) {
                sig_gene_j <- rownames(enrich_matrix)[
                    which(enrich_matrix[, ct_i[j]] == 1)
                ]
                ct_gene <- c(ct_gene, sig_gene_j)
            }
            uniq_ct_gene <- intersect(rownames(expr), unique(ct_gene))
            select_sig_exp <- ct_exp[uniq_ct_gene, ct_i, drop = FALSE]
            cluster_i_cell <- which(cluster_info == cluster_sort[i])
            if (length(uniq_ct_gene) < 2) {  # PATCH P1 (Giotto crashes on a 1-gene system)
                dwls_results[, cluster_i_cell] <- NA
                .nbme_dwls_count("cluster_lt2_genes_cells", length(cluster_i_cell))
                next
            }
            cluster_cell_exp <- expr[uniq_ct_gene, cluster_i_cell, drop = FALSE]
            ###### calculate
            ###### overlap signature with spatial genes
            all_exp <- Matrix::rowMeans(cluster_cell_exp)
            solution_all_exp <- solve_OLS_internal(select_sig_exp, all_exp)
            constant_J <- find_dampening_constant(
                select_sig_exp, all_exp, solution_all_exp
            )
            ###### deconvolution for each spot
            for (k in seq_len(dim(cluster_cell_exp)[2])) {
                B <- Matrix::as.matrix(cluster_cell_exp[, k])
                ct_spot_k <- rownames(cluster_i_matrix)[
                    which(cluster_i_matrix[, k] == 1)
                ]
                if (sum(B) == 0 || length(ct_spot_k) == 0) {
                    ####* must include the case where all genes are 0
                    dwls_results[, colnames(cluster_cell_exp)[k]] <- NA
                    ####* will produce NAs for some spots in the output
                    next ####* no need to look into this spot any more
                }
                if (length(ct_spot_k) == 1) {
                    dwls_results[
                        ct_spot_k[1], colnames(cluster_cell_exp)[k]
                    ] <- 1
                } else {
                    ct_k_gene <- c()
                    for (m in seq_along(ct_spot_k)) {
                        sig_gene_k <- rownames(enrich_matrix)[which(
                            enrich_matrix[, ct_spot_k[m]] == 1
                        )]
                        ct_k_gene <- c(ct_k_gene, sig_gene_k)
                    }
                    uniq_ct_k_gene <- intersect(
                        rownames(ct_exp), unique(ct_k_gene)
                    )
                    S_k <- Matrix::as.matrix(ct_exp[uniq_ct_k_gene, ct_spot_k])
                    if (length(uniq_ct_k_gene) < 2) {  # PATCH P1 (Giotto crashes on a 1-gene system)
                        dwls_results[, colnames(cluster_cell_exp)[k]] <- NA
                        .nbme_dwls_count("spot_lt2_genes", 1L)
                    } else if (sum(B[uniq_ct_k_gene, ]) == 0) {
                        ####* must include the case all genes are 0
                        dwls_results[, colnames(cluster_cell_exp)[k]] <- NA
                        ####* will produce NAs for some spots in the output
                    } else {
                        solDWLS <- .nbme_solve_p4(S_k, B[  # PATCH P4
                            uniq_ct_k_gene,
                        ], constant_J, "p4_step2_cells")
                        if (is.null(solDWLS)) {  # PATCH P4: NA, as for the spots Giotto cannot deconvolve
                            dwls_results[, colnames(cluster_cell_exp)[k]] <- NA
                        } else {
                            dwls_results[
                                names(solDWLS),
                                colnames(cluster_cell_exp)[k]
                            ] <- solDWLS
                        }
                    }
                }
            }
        }
    }
    ##### remove negative values
    for (i in dim(dwls_results)[1]) {
        negtive_index <- which(dwls_results[i, ] < 0)
        dwls_results[i, negtive_index] <- 0
    }
    return(dwls_results)
}


# ---- Giotto 4.2.2 optimize_deconvolute_dwls() (called by enrich_deconvolution, step 1) with PATCH P4
.nbme_optimize_deconvolute_dwls <- function(
        exp,
        Signature) {
    ###### overlap signature with spatial genes
    Genes <- intersect(rownames(Signature), rownames(exp))
    S <- Signature[Genes, ]
    S <- Matrix::as.matrix(S)
    Bulk <- Matrix::as.matrix(exp)
    subBulk <- Bulk[Genes, ]
    allCounts_DWLS <- NULL
    all_exp <- Matrix::rowMeans(exp)

    solution_all_exp <- solve_OLS_internal(S, all_exp[Genes])

    constant_J <- find_dampening_constant(S, all_exp[Genes], solution_all_exp)
    for (j in seq_len(dim(subBulk)[2])) {
        B <- subBulk[, j]
        if (sum(B) > 0) {
            solDWLS <- .nbme_solve_p4(S, B, constant_J, "p4_step1_cells")  # PATCH P4
            if (is.null(solDWLS)) {  # PATCH P4: Giotto's own value for a cell it cannot deconvolve (below)
                solDWLS <- rep(0, ncol(S))
                names(solDWLS) <- colnames(S)
            }
        } else {
            # solDWLS <- rep(0, length(B))  ####*  wrong dimension,
            # causes warnings
            solDWLS <- rep(0, ncol(S)) ####* corrected dim
            # names(solDWLS) <- names(B)  ####*  wrong dim name
            names(solDWLS) <- colnames(S) ####* corrected dim name
        }
        allCounts_DWLS <- cbind(allCounts_DWLS, solDWLS)
    }
    colnames(allCounts_DWLS) <- colnames(exp)
    return(allCounts_DWLS)
}
