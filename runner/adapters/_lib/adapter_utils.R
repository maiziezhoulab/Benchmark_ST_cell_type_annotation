# Shared helpers for the R method adapters (RCTD, Seurat, SingleR, CARD, SPOTlight, SpatialDWLS, BANKSY, STdeconvolve).
# Sourced after common/io.R. Holds only adapter plumbing (parameter resolution, label codec,
# output assembly, versions); the method-calling code stays in each adapter, taken from the
# original per-method scripts of the paper (see docs/methods/<Method>.md for each change).

`%||%` <- function(a, b) if (is.null(a)) b else a

# ---------------------------------------------------------------------------- start-up
# Parses the CLI, seeds R's RNG from --seed and resolves the effective parameters.
# Preferred: per-setting values as `setting_overrides` in the method file; the runner resolves them
# (default_params < method setting_overrides < variant params < variant setting_overrides < smoke_params
# (and its setting_overrides) < job/CLI; run.py resolve_params, SPEC.md "Parameters and their precedence") and
# params.json then holds the final values (all eight R adapters).
# Still supported for compatibility (no adapter uses it any more): a `family_params` table in params.json,
# keyed by the input manifest's family (else `default`), taken whole, then every other top-level key
# of params.json is set over it.
adapter_start <- function(method) {
  args <- runner_parse_args()
  runner_set_seed(args$seed)
  p <- args$params
  fam <- adapter_family(args$input)
  if (!is.null(p$family_params)) {
    fp <- p$family_params
    eff <- if (!is.null(fp[[fam]])) fp[[fam]] else (fp[["default"]] %||% list())
    for (k in setdiff(names(p), "family_params")) eff[[k]] <- p[[k]]
  } else {
    eff <- p
  }
  sm <- eff$spatial_mode %||% "real"
  if (!sm %in% c("real", "none", "permuted"))
    stop("spatial_mode must be real, none or permuted (got '", sm, "')")
  eff$spatial_mode <- sm
  runner_log(method, " adapter: seed ", args$seed, "; threads ", args$threads, "; family ", fam,
             "; R_LIBS_USER=", Sys.getenv("R_LIBS_USER"))
  runner_log("effective params: ", .compact_json(eff))
  list(args = args, P = eff, family = fam, method = method)
}

adapter_family <- function(input_dir) {
  mp <- file.path(input_dir, "manifest.json")
  if (!file.exists(mp)) return("default")
  m <- runner_read_json(mp)
  f <- m$family
  if (is.null(f) || !nzchar(f)) "default" else as.character(f)
}

.compact_json <- function(x) {
  if (requireNamespace("jsonlite", quietly = TRUE))
    return(as.character(jsonlite::toJSON(x, auto_unbox = TRUE, null = "null")))
  paste(names(x), vapply(x, function(v) paste(format(v), collapse = ","), ""), sep = "=", collapse = "; ")
}

# required parameter (fails loudly instead of falling back to a hidden default)
req <- function(P, key) {
  v <- P[[key]]
  if (is.null(v)) stop("parameter '", key, "' is not set (methods/<Method>.yaml default_params / setting_overrides)")
  v
}

# numeric parameter that may be given as the string "Inf" (JSON has no infinity)
num_param <- function(P, key) {
  v <- req(P, key)
  if (is.character(v)) v <- as.numeric(v)
  v
}

# number of worker cores/threads: the parameter if set, otherwise the runner's --threads
n_workers <- function(P, key, args) {
  v <- P[[key]]
  if (is.null(v) || identical(v, "threads")) as.integer(args$threads) else as.integer(v)
}

# Methods that do not use coordinates: spatial_mode is recorded, has no effect.
note_spatial_unused <- function(ctx) {
  if (ctx$P$spatial_mode != "real")
    runner_log(ctx$method, " does not use spatial coordinates: spatial_mode=", ctx$P$spatial_mode,
               " has no effect on the result")
  invisible(TRUE)
}

# ---------------------------------------------------------------------------- labels
# Reversible label encoding for methods that forbid characters in cell-type names
# (spacexr::Reference forbids "/"). encode: original -> method name; decode: back.
# Uses the replacement of the original scripts ("/" -> "_") unless that would merge two labels.
label_codec <- function(types, from = "/", to = "_") {
  types <- as.character(types)
  enc <- gsub(from, to, types, fixed = TRUE)
  if (anyDuplicated(enc)) {
    alt <- paste0("__", sprintf("%X", utf8ToInt(from)), "__")
    runner_log("label_codec: '", from, "' -> '", to, "' merges labels; using '", alt, "' instead")
    enc <- gsub(from, alt, types, fixed = TRUE)
    if (anyDuplicated(enc)) stop("label_codec: cannot encode labels uniquely")
  }
  changed <- types[types != enc]
  if (length(changed)) runner_log("label_codec: ", length(changed), " label(s) renamed for the method and ",
                                  "mapped back in the outputs (e.g. '", changed[1], "' -> '", enc[types == changed[1]], "')")
  list(encode = stats::setNames(enc, types), decode = stats::setNames(types, enc))
}

decode_labels <- function(x, codec) {
  x <- as.character(x)
  out <- unname(codec$decode[x])
  out[is.na(x)] <- NA_character_
  bad <- !is.na(x) & is.na(out)
  if (any(bad)) stop("decode_labels: unknown method label(s): ", paste(head(unique(x[bad]), 5), collapse = ", "))
  out
}

# ---------------------------------------------------------------------------- outputs
# pred for every query cell: labels named by cell_id; cells the method dropped -> 'unassigned'
complete_pred <- function(query_cells, labels_by_cell) {
  pred <- stats::setNames(rep(RUNNER_UNASSIGNED, length(query_cells)), query_cells)
  labels_by_cell <- labels_by_cell[!is.na(labels_by_cell) & nzchar(labels_by_cell)]
  hit <- intersect(names(labels_by_cell), query_cells)
  pred[hit] <- as.character(labels_by_cell[hit])
  n_miss <- sum(pred == RUNNER_UNASSIGNED)
  if (n_miss) runner_log(n_miss, " query cell(s) without a method result -> '", RUNNER_UNASSIGNED, "'")
  data.frame(cell_id = query_cells, pred_label = unname(pred), stringsAsFactors = FALSE)
}

# argmax over the columns of a score matrix; ties -> first column (same as pandas idxmax on the
# written CSV); rows with no finite positive score -> NA. Returns label + tie count per row.
argmax_label <- function(mat) {
  mat <- as.matrix(mat)
  ok <- rowSums(is.finite(mat)) > 0
  m2 <- mat; m2[!is.finite(m2)] <- -Inf
  idx <- max.col(m2, ties.method = "first")
  lab <- colnames(mat)[idx]
  mx <- m2[cbind(seq_len(nrow(m2)), idx)]
  ok <- ok & mx > 0
  lab[!ok] <- NA_character_
  n_top <- rowSums(m2 == mx)
  list(label = stats::setNames(lab, rownames(mat)), max = stats::setNames(mx, rownames(mat)),
       n_tied = stats::setNames(as.integer(n_top), rownames(mat)))
}

# versions of the packages (and the library each was loaded from), plus the adapter context
pkg_versions <- function(pkgs, ctx = NULL) {
  v <- list()
  for (p in pkgs) {
    v[[p]] <- tryCatch(as.character(utils::packageVersion(p)), error = function(e) NA_character_)
  }
  v$package_paths <- stats::setNames(lapply(pkgs, function(p) tryCatch(dirname(find.package(p)),
                                                                       error = function(e) NA_character_)), pkgs)
  if (!is.null(ctx)) {
    v$adapter <- list(method = ctx$method, family = ctx$family, seed = ctx$args$seed,
                      threads = ctx$args$threads, effective_params = ctx$P,
                      R_LIBS_USER = Sys.getenv("R_LIBS_USER"),
                      blas = tryCatch(extSoftVersion()[["BLAS"]], error = function(e) NA_character_),
                      lapack = tryCatch(La_library(), error = function(e) NA_character_),
                      locale_collate = Sys.getlocale("LC_COLLATE"),
                      lib_md5 = .lib_md5())
  }
  v
}

# md5 of this helper file, kept in versions.json for continuity with older runs. job.json
# runner_snapshot.files_sha256 hashes every snapshot file (adapters, _lib, common) and is the authority.
.lib_md5 <- function() {
  f <- file.path(Sys.getenv("RUNNER_ROOT", "."), "adapters", "_lib", "adapter_utils.R")
  if (!file.exists(f)) return(NA_character_)
  unname(tools::md5sum(f))
}

# query coordinates as the data.frame(x, y) with cell-ID rownames that the original scripts built
query_coords_df <- function(inp) {
  sp <- inp$query_spatial
  if (is.null(sp)) stop("the query has no spatial coordinates")
  cells <- colnames(inp$query_counts)
  data.frame(x = as.numeric(sp[cells, 1]), y = as.numeric(sp[cells, 2]), row.names = cells)
}

# parallel::makeCluster (PSOCK, used by spacexr when max_cores > 1) takes its port from a default drawn
# from R's RNG when the parallel namespace loads; after set.seed(seed) every job with the same seed gets
# the same port, so concurrent jobs collide ("port 11783 cannot be opened"). Choose a free port per
# process and set it as the cluster default (no effect on results).
set_parallel_port <- function() {
  base <- 11000L + (Sys.getpid() %% 20000L)
  port <- base
  for (k in 0:50) {
    cand <- 11000L + ((base - 11000L + 37L * k) %% 20000L)
    ok <- tryCatch({ s <- serverSocket(cand); close(s); TRUE }, error = function(e) FALSE,
                   warning = function(w) FALSE)
    if (ok) { port <- cand; break }
  }
  Sys.setenv(R_PARALLEL_PORT = as.character(port))
  parallel:::setDefaultClusterOptions(port = port)   # internal; the default is fixed at namespace load
  runner_log("PSOCK cluster port ", port)
  invisible(port)
}
