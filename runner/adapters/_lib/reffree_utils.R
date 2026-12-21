# Helpers for the reference-free R adapters (BANKSY, STdeconvolve). Sourced after common/io.R and
# _lib/adapter_utils.R. Plumbing only; the method-calling code stays in each adapter.
#
# 1. load_query_only(): the reference-free methods never touch the reference, and the original
#    scripts of the paper did not load one. common/io.R load_inputs() always reads the reference counts
#    (126,578 x 27,133 for the kidney), which would add minutes and GBs to the measured wall time /
#    peak RSS. This reads the query exactly as load_inputs() does (same io.R internals: MTX
#    reader, truth-free check against the reference vocabulary, coord_perm for spatial_mode
#    permuted, raw-count check) and only the reference *labels* (ref_obs.csv) for the truth check.
#    If the io.R internals are not available it falls back to load_inputs(query_only = TRUE) (never the reference).
# 2. write_reffree_outputs(): pred.csv holds cluster / topic IDs ("cluster_<k>", "topic_<k>"),
#    which are not reference types. common/io.R write_outputs() validates against the vocabulary
#    it is given, so the cluster vocabulary is passed explicitly. The runner accepts these labels:
#    the method files set label_space: reference_free, so run.py skips the reference-vocabulary
#    checks.

load_query_only <- function(input_dir) {
  have <- all(vapply(c(".read_part", ".apply_coord_perm", ".check_counts", ".resolve_input",
                       "runner_check_query_no_truth"), exists, TRUE))
  if (!have) {
    runner_log("load_query_only: io.R internals not found; falling back to load_inputs(query_only = TRUE)")
    return(load_inputs(input_dir, query_only = TRUE))
  }
  t0 <- Sys.time()
  query <- .read_part(input_dir, "query")
  ref_obs <- utils::read.csv(.resolve_input(input_dir, file.path("mtx", "ref_obs.csv")),
                             colClasses = "character", check.names = FALSE,
                             na.strings = character(), stringsAsFactors = FALSE)
  if (!RUNNER_LABEL_KEY %in% names(ref_obs)) stop("ref_obs.csv has no '", RUNNER_LABEL_KEY, "' column")
  ref_types <- sort(unique(as.character(ref_obs[[RUNNER_LABEL_KEY]])), method = "radix")
  runner_check_query_no_truth(query$obs, ref_types)
  query <- .apply_coord_perm(query)
  .check_counts(query$counts, "query")
  assign("query_cells", colnames(query$counts), envir = .runner)
  assign("ref_types", ref_types, envir = .runner)
  runner_log(sprintf("load_query_only: query %d genes x %d cells (all query genes; reference not loaded) (%.1fs)",
                     nrow(query$counts), ncol(query$counts),
                     as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  list(query_counts = query$counts, query_obs = query$obs, query_spatial = query$spatial,
       ref_types = ref_types)
}

# natural order of IDs like cluster_2, cluster_10
.natural_order <- function(x) {
  num <- suppressWarnings(as.numeric(sub("^.*_", "", x)))
  if (anyNA(num)) return(sort(x, method = "radix"))
  x[order(num)]
}

write_reffree_outputs <- function(out_dir, pred, probs = NULL, native = NULL, versions = list()) {
  vocab <- unique(as.character(pred$pred_label))
  vocab <- setdiff(vocab, RUNNER_UNASSIGNED)
  if (!is.null(probs)) vocab <- union(vocab, setdiff(colnames(probs), "cell_id"))
  vocab <- .natural_order(vocab)
  versions$label_space <- "reference-free"
  versions$label_vocabulary <- vocab
  write_outputs(out_dir, pred, probs = probs, native = native, versions = versions, ref_types = vocab)
}
