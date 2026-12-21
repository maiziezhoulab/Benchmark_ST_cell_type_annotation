#!/usr/bin/env Rscript
# STdeconvolve adapter (reference-free LDA topic model of the query section).
# pred.csv = argmax topic "topic_<k>" (the published evaluation took the argmax of deconProp);
# probs.csv = theta (topic proportions, getBetaTheta perc.filt/betaScale as published), columns
# "topic_<k>"; native.csv = K chosen, perplexities, filtered flag. Cells removed by STdeconvolve's
# filters (cleanCounts min.lib.size; no counts left on the corpus genes) -> 'unassigned'.
#
# Method-calling code copied from the original benchmark scripts in STdeconvolve/:
#   mouse_spinal_STdeconvolve.r L63-112: round(counts), cleanCounts(min.lib.size = 10, min.reads = 0,
#   min.detected = 0), restrictCorpus(removeAbove = 1.0, removeBelow = 0.05, nTopOD = 500),
#   zero-row/column removal, fitLDA(t(as.matrix(corpus)), Ks = 2:9, perc.rare.thresh = 0),
#   optimalModel(opt = "min"), getBetaTheta(perc.filt = 0.05, betaScale = 1000).
#   Identical calls in regeneration_STdeconvolve.r (min.lib.size 10), development_STdeconvolve.r (10),
#   Kidney_STdeconvolve.r and HumanLymph_STdeconvolve.r (min.lib.size 0) -> setting_overrides.
# Changes (docs/methods/STdeconvolve.md): raw-count query via io.R with cell and gene IDs never renamed (the
# regeneration script's make.unique suffixes broke the join with the truth), fitLDA seed = --seed (the original
# scripts used fitLDA's default seed 0), K selection as a parameter (k_select perplexity over ks, or a fixed K
# passed by the job; the adapter never reads the truth), outputs, no peakRAM. Cells removed by the filters are
# kept as 'unassigned' instead of being dropped.
.rr <- Sys.getenv("RUNNER_ROOT")
if (!nzchar(.rr)) .rr <- dirname(dirname(normalizePath(sub("^--file=", "",
                                 grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))))
source(file.path(.rr, "common", "io.R"))
source(file.path(.rr, "adapters", "_lib", "adapter_utils.R"))
source(file.path(.rr, "adapters", "_lib", "reffree_utils.R"))

ctx <- adapter_start("STdeconvolve")
P <- ctx$P
seed <- ctx$args$seed
note_spatial_unused(ctx)  # STdeconvolve uses only the counts (coordinates only for plotting)

suppressPackageStartupMessages({
  library(STdeconvolve)
  library(Matrix)
})

## ------------------------------------------------------------------ parameters (methods/STdeconvolve.yaml)
k_select <- req(P, "k_select")
if (k_select == "perplexity") {
  Ks <- as.integer(unlist(req(P, "ks")))
  opt <- req(P, "opt")               # "min" (published runs) or "kneed"
} else if (k_select == "fixed") {
  if (is.null(P$n_topics))
    stop("k_select fixed needs n_topics (passed by the job, e.g. --param n_topics=<K>; the adapter never reads the truth)")
  Ks <- as.integer(P$n_topics)
  opt <- "min"
} else stop("k_select must be perplexity or fixed (got '", k_select, "')")
lda_ncores <- n_workers(P, "lda_ncores", ctx$args)

## ------------------------------------------------------------------ inputs (query only)
inp <- load_query_only(ctx$args$input)
query_cells <- colnames(inp$query_counts)

## ------------------------------------------------------------------ original code (mouse_spinal_STdeconvolve.r)
cd <- inp$query_counts                    # L63 GetAssayData(per_section, slot = "counts"): genes x cells
if (isTRUE(req(P, "round_counts"))) cd <- round(cd)   # L64 (a no-op on the integer raw counts)

counts <- cleanCounts(                    # L67-73
  counts = cd,
  min.lib.size = num_param(P, "min_lib_size"),
  min.reads = num_param(P, "min_reads"),
  min.detected = num_param(P, "min_detected"),
  verbose = FALSE
)

corpus <- restrictCorpus(                 # L75-82
  counts,
  removeAbove = num_param(P, "remove_above"),
  removeBelow = num_param(P, "remove_below"),
  nTopOD = as.integer(req(P, "n_top_od")),
  plot = FALSE,
  verbose = FALSE
)

## ---- remove empty pixels / genes ----  L84-86 (rows of the genes x pixels corpus are genes)
corpus <- corpus[rowSums(corpus) > 0, ]
corpus <- corpus[, colSums(corpus) > 0]

runner_log("After filtering: ", nrow(corpus), " genes x ", ncol(corpus), " pixels (of ", length(query_cells),
           " query cells); Ks = ", paste(Ks, collapse = ","), "; fitLDA seed = ", seed)

ldas <- fitLDA(                           # L95-101
  t(as.matrix(corpus)),
  Ks = Ks,
  seed = seed,
  perc.rare.thresh = num_param(P, "perc_rare_thresh"),
  ncores = lda_ncores,
  plot = FALSE,
  verbose = FALSE
)

optLDA <- optimalModel(ldas, opt = opt)   # L103

results <- getBetaTheta(                  # L106-110
  optLDA,
  perc.filt = num_param(P, "perc_filt"),
  betaScale = num_param(P, "beta_scale")
)

deconProp <- results$theta                # L112: pixels x topics

## ------------------------------------------------------------------ outputs
K <- ncol(deconProp)
colnames(deconProp) <- paste0("topic_", colnames(deconProp))
theta <- as.matrix(deconProp)
am <- argmax_label(theta)
pred <- complete_pred(query_cells, am$label)

probs <- matrix(NA_real_, nrow = length(query_cells), ncol = K,
                dimnames = list(query_cells, colnames(theta)))
probs[rownames(theta), ] <- theta

perp <- tryCatch(stats::setNames(as.numeric(ldas$perplexities), Ks), error = function(e) NULL)
native <- data.frame(cell_id = query_cells, stringsAsFactors = FALSE)
native$in_corpus <- query_cells %in% rownames(theta)
native$n_tied_max <- NA_integer_
native$n_tied_max[match(rownames(theta), query_cells)] <- am$n_tied
native$K_chosen <- K
native$label_space <- "reference-free (STdeconvolve topics)"

v <- pkg_versions(c("STdeconvolve", "topicmodels", "slam", "Matrix", "BiocParallel"), ctx)
v$method <- "STdeconvolve"
v$reference_free <- TRUE
v$spatial_info_used <- "none (counts only; coordinates are used only for plotting in STdeconvolve)"
v$K_chosen <- K
v$k_select <- if (k_select == "perplexity") paste0("optimalModel(opt = '", opt, "') over Ks = ",
                                                   paste(Ks, collapse = ",")) else paste0("fixed K = ", Ks, " (given by the job)")
if (!is.null(perp)) v$perplexities <- as.list(perp)
v$n_corpus_genes <- nrow(corpus)
v$n_corpus_pixels <- ncol(corpus)
v$n_unassigned_filtered <- sum(!native$in_corpus)
write_reffree_outputs(ctx$args$out, pred, probs = probs, native = native, versions = v)
