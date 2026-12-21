# R helpers for method adapters (SPEC.md, "Adapter contract"); the R counterpart of common/io.py.
# An R adapter sources this file to read the standard inputs and to write pred.csv / probs.csv / native.csv /
# versions.json in the format the runner checks.
#
# Reads the MTX export of a standard input dir:
#   mtx/{ref,query}_counts.mtx.gz   MatrixMarket coordinate, raw integer counts, genes x cells
#                                   (10x orientation; cells x genes is detected and transposed)
#   mtx/{ref,query}_genes.tsv       one gene per line, no header (first tab field is used)
#   mtx/{ref,query}_cells.tsv       one cell ID per line, no header, same order as the matrix
#   mtx/{ref,query}_obs.csv         header; first column = cell ID (same order), then obs columns;
#                                   ref has 'cell_type'; spatial coords as spatial_x, spatial_y[, spatial_z]
#   shared_genes.txt                one gene per line
# The input dir holds no truth; the evaluation data live outside the input tree.
# Run context from run.py (optional): RUNNER_ADAPTER_START_FILE (time of the first source() of this file),
# RUNNER_SNAPSHOT_SHA256 / RUNNER_ADAPTER_SHA256 / RUNNER_SETTING_OVERRIDES_APPLIED, recorded by
# write_outputs() in versions.json under "runner" (job.json is the authority).
#
# Use from an adapter:
#   .rr <- Sys.getenv("RUNNER_ROOT")
#   if (!nzchar(.rr)) .rr <- dirname(dirname(normalizePath(sub("^--file=", "",
#                        grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))))
#   source(file.path(.rr, "common", "io.R"))
#   args <- runner_parse_args(); runner_set_seed(args$seed)
#   inp  <- load_inputs(args$input, shared_only = TRUE)
#   ...  # inp$ref_counts (dgCMatrix genes x cells), inp$ref_obs, inp$query_counts, inp$query_obs,
#        # inp$ref_types, inp$ref_spatial, inp$query_spatial
#   write_outputs(args$out, pred, probs = probs, versions = list(spacexr = as.character(packageVersion("spacexr"))))
#
# Dependencies: base R + Matrix; jsonlite is used when installed (otherwise JSON is read/written by hand).

local({   # adapter start time for the runner (launcher overhead); the first process to write it wins
  f <- Sys.getenv("RUNNER_ADAPTER_START_FILE")
  if (nzchar(f) && !file.exists(f))
    try(writeLines(sprintf("%.3f %d R", as.numeric(Sys.time()), Sys.getpid()), f), silent = TRUE)
})
suppressPackageStartupMessages(library(Matrix))

RUNNER_LABEL_KEY <- "cell_type"
RUNNER_UNASSIGNED <- "unassigned"
RUNNER_TRUTH_RE <- "(type|truth|label|annot|class|cluster|leiden|louvain|identity|lineage|cell[\\W_]*state)"
RUNNER_SPATIAL_COLS <- list(c("spatial_x", "spatial_y", "spatial_z"), c("x", "y", "z"),
                            c("spatial_0", "spatial_1", "spatial_2"), c("x_centroid", "y_centroid"))
.runner <- new.env()

runner_log <- function(...) {
  cat(sprintf("[%s] %s\n", format(Sys.time(), "%H:%M:%S"), paste0(...)), file = stderr())
  flush(stderr())
}

.has_jsonlite <- function() requireNamespace("jsonlite", quietly = TRUE)

# ----------------------------------------------------------------------------- JSON (fallback)
# Small JSON reader/writer for R libraries without jsonlite. Objects become named lists; arrays of scalars
# become vectors (as jsonlite's simplifyVector does for params.json).
.json_parse <- function(txt) {
  s <- txt; i <- 1L; n <- nchar(s)
  ch <- function() substr(s, i, i)
  ws <- function() { while (i <= n && grepl("[[:space:]]", ch())) i <<- i + 1L }
  val <- function() {
    ws(); c <- ch()
    if (c == "{") {
      i <<- i + 1L; out <- list(); ws()
      if (ch() == "}") { i <<- i + 1L; return(out) }
      repeat {
        ws(); k <- str(); ws(); i <<- i + 1L  # ':'
        out[k] <- list(val()); ws()
        c2 <- ch(); i <<- i + 1L
        if (c2 == "}") break
      }
      return(out)
    }
    if (c == "[") {
      i <<- i + 1L; out <- list(); ws()
      if (ch() == "]") { i <<- i + 1L; return(out) }
      repeat {
        out[[length(out) + 1L]] <- val(); ws()
        c2 <- ch(); i <<- i + 1L
        if (c2 == "]") break
      }
      if (length(out) && all(vapply(out, function(x) is.atomic(x) && length(x) == 1L, TRUE)))
        out <- unlist(out)
      return(out)
    }
    if (c == "\"") return(str())
    if (substr(s, i, i + 3L) == "true") { i <<- i + 4L; return(TRUE) }
    if (substr(s, i, i + 4L) == "false") { i <<- i + 5L; return(FALSE) }
    if (substr(s, i, i + 3L) == "null") { i <<- i + 4L; return(NULL) }
    m <- regmatches(substr(s, i, n), regexpr("^-?[0-9.eE+-]+", substr(s, i, n)))
    i <<- i + nchar(m)
    v <- as.numeric(m)
    if (!grepl("[.eE]", m) && abs(v) < .Machine$integer.max) v <- as.integer(v)
    v
  }
  str <- function() {
    i <<- i + 1L; buf <- character()
    repeat {
      c <- ch()
      if (c == "\\") {
        nx <- substr(s, i + 1L, i + 1L)
        buf <- c(buf, switch(nx, n = "\n", t = "\t", r = "\r", b = "\b", f = "\f", nx)); i <<- i + 2L
      } else if (c == "\"") { i <<- i + 1L; break } else { buf <- c(buf, c); i <<- i + 1L }
    }
    paste(buf, collapse = "")
  }
  val()
}

.json_write <- function(x, indent = 0L) {
  pad <- strrep("  ", indent + 1L); pad0 <- strrep("  ", indent)
  esc <- function(s) paste0("\"", gsub("\t", "\\\\t", gsub("\n", "\\\\n", gsub("\"", "\\\\\"",
                            gsub("\\\\", "\\\\\\\\", s)))), "\"")
  scal <- function(v) {
    if (is.null(v) || (length(v) == 1L && is.na(v))) return("null")
    if (is.logical(v)) return(if (v) "true" else "false")
    if (is.numeric(v)) return(format(v, digits = 15, scientific = FALSE, trim = TRUE))
    esc(as.character(v))
  }
  if (is.null(x)) return("null")
  if (is.list(x)) {
    if (!is.null(names(x)) && length(x)) {
      items <- vapply(seq_along(x), function(k) paste0(pad, esc(names(x)[k]), ": ",
                      .json_write(x[[k]], indent + 1L)), "")
      return(paste0("{\n", paste(items, collapse = ",\n"), "\n", pad0, "}"))
    }
    if (!length(x)) return("[]")
    return(paste0("[", paste(vapply(x, .json_write, "", indent = indent + 1L), collapse = ", "), "]"))
  }
  if (length(x) == 1L && is.null(names(x))) return(scal(x))
  if (!is.null(names(x))) return(.json_write(as.list(x), indent))
  paste0("[", paste(vapply(x, scal, ""), collapse = ", "), "]")
}

runner_read_json <- function(path) {
  txt <- paste(readLines(path, warn = FALSE), collapse = "\n")
  if (.has_jsonlite()) return(jsonlite::fromJSON(txt, simplifyVector = TRUE))
  .json_parse(txt)
}

runner_write_json <- function(x, path) {
  txt <- if (.has_jsonlite()) jsonlite::toJSON(x, auto_unbox = TRUE, pretty = TRUE, null = "null",
                                               na = "null", digits = NA) else .json_write(x)
  writeLines(txt, path)
}

# ----------------------------------------------------------------------------- CLI / seed
runner_parse_args <- function(args = commandArgs(trailingOnly = TRUE)) {
  out <- list(input = NULL, out = NULL, seed = NULL, params = NULL, threads = 1L)
  k <- 1L
  while (k <= length(args)) {
    key <- sub("^--", "", args[k])
    if (!key %in% names(out)) stop("unknown argument ", args[k])
    out[[key]] <- args[k + 1L]; k <- k + 2L
  }
  for (req in c("input", "out", "seed")) if (is.null(out[[req]])) stop("--", req, " is required")
  out$seed <- as.integer(out$seed)
  out$threads <- as.integer(out$threads)
  out$params <- if (is.null(out$params)) list() else runner_read_json(out$params)
  out
}

runner_set_seed <- function(seed) {
  set.seed(seed)
  invisible(seed)
}

# ----------------------------------------------------------------------------- inputs
.resolve_input <- function(input_dir, name) {
  p <- file.path(input_dir, name)
  if (file.exists(p)) return(p)
  mp <- file.path(input_dir, "manifest.json")
  if (file.exists(mp)) {
    e <- runner_read_json(mp)$files[[name]]
    if (!is.null(e$path)) {
      q <- if (grepl("^/", e$path)) e$path else file.path(input_dir, e$path)
      if (file.exists(q)) return(q)
    }
  }
  stop(name, " not found in ", input_dir)
}

.read_ids <- function(path, header_names) {
  x <- readLines(path, warn = FALSE)
  x <- x[nzchar(x)]
  x <- sub("\t.*$", "", x)
  if (length(x) && tolower(x[1]) %in% header_names) attr(x, "maybe_header") <- TRUE
  x
}

.read_mtx <- function(path) {
  con <- file(path, "r")  # file() reads gzip transparently
  on.exit(close(con))
  hdr <- readLines(con, n = 1L)
  if (!grepl("^%%MatrixMarket matrix coordinate", hdr, ignore.case = TRUE))
    stop(path, ": not a MatrixMarket coordinate file")
  field <- tolower(strsplit(hdr, "[[:space:]]+")[[1]][4])
  skip <- 1L
  repeat {
    ln <- readLines(con, n = 1L); skip <- skip + 1L
    if (!startsWith(ln, "%")) break
  }
  dims <- as.numeric(strsplit(trimws(ln), "[[:space:]]+")[[1]])
  close(con); on.exit()
  what <- if (field == "pattern") list(0L, 0L) else list(0L, 0L, 0)
  tr <- scan(path, what = what, skip = skip, quiet = TRUE)
  x <- if (field == "pattern") rep(1, length(tr[[1]])) else tr[[3]]
  Matrix::sparseMatrix(i = tr[[1]], j = tr[[2]], x = x, dims = dims[1:2], repr = "C")
}

.read_part <- function(input_dir, who) {
  f <- function(s) .resolve_input(input_dir, file.path("mtx", paste0(who, s)))
  genes <- .read_ids(f("_genes.tsv"), c("gene", "genes", "gene_symbol", "feature", "var_names"))
  cells <- .read_ids(f("_cells.tsv"), c("cell_id", "cell", "barcode", "barcodes", "obs_names"))
  M <- .read_mtx(f("_counts.mtx.gz"))
  # genes.tsv / cells.tsv may start with a header line: drop it when the list is one longer than the matrix
  fix_header <- function(ids, n) {
    if (length(ids) == n + 1L && isTRUE(attr(ids, "maybe_header"))) ids[-1] else as.vector(ids)
  }
  if (nrow(M) == length(genes) || nrow(M) + 1L == length(genes)) {
    genes <- fix_header(genes, nrow(M)); cells <- fix_header(cells, ncol(M))
  } else {
    genes <- fix_header(genes, ncol(M)); cells <- fix_header(cells, nrow(M))
  }
  if (nrow(M) == length(genes) && ncol(M) == length(cells)) {
    # genes x cells (preferred)
  } else if (nrow(M) == length(cells) && ncol(M) == length(genes)) {
    M <- Matrix::t(M)
  } else {
    stop(who, ": matrix is ", nrow(M), " x ", ncol(M), " but there are ", length(genes),
         " genes and ", length(cells), " cells")
  }
  if (anyDuplicated(genes)) stop(who, ": duplicated gene names")
  if (anyDuplicated(cells)) stop(who, ": duplicated cell IDs (SPEC: globally unique, never make.unique'd)")
  dimnames(M) <- list(genes, cells)
  obs <- utils::read.csv(f("_obs.csv"), colClasses = "character", check.names = FALSE,
                         na.strings = character(), stringsAsFactors = FALSE)
  ids <- obs[[1]]
  obs <- obs[, -1, drop = FALSE]
  if (!identical(ids, cells)) {
    if (setequal(ids, cells) && !anyDuplicated(ids)) obs <- obs[match(cells, ids), , drop = FALSE]
    else stop(who, "_obs.csv cell IDs do not match ", who, "_cells.tsv")
  }
  rownames(obs) <- cells
  # only coordinate columns become numeric; IDs (e.g. 19-digit MERFISH orig_id) and labels stay character
  for (cn in intersect(names(obs), unlist(RUNNER_SPATIAL_COLS))) {
    v <- suppressWarnings(as.numeric(obs[[cn]]))
    if (!anyNA(v[nzchar(obs[[cn]])])) obs[[cn]] <- v
  }
  sp <- NULL
  sfile <- file.path(input_dir, "mtx", paste0(who, "_spatial.csv"))
  if (file.exists(sfile)) {
    s <- utils::read.csv(sfile, check.names = FALSE)
    sp <- as.matrix(s[, -1, drop = FALSE]); rownames(sp) <- s[[1]]; sp <- sp[cells, , drop = FALSE]
  } else {
    for (cand in RUNNER_SPATIAL_COLS) {
      have <- intersect(cand, names(obs))
      if (length(have) >= 2L && all(cand[1:2] %in% have)) {
        sp <- as.matrix(obs[, have, drop = FALSE]); colnames(sp) <- c("x", "y", "z")[seq_along(have)]
        break
      }
    }
  }
  list(counts = M, obs = obs, spatial = sp)
}

runner_check_query_no_truth <- function(query_obs, ref_types = NULL) {
  cols <- names(query_obs)
  bad <- cols[grepl(RUNNER_TRUTH_RE, cols, ignore.case = TRUE, perl = TRUE)]
  if (!is.null(ref_types)) {
    for (cn in setdiff(cols, bad)) {
      v <- query_obs[[cn]]
      if (is.character(v) || is.factor(v)) {
        v <- as.character(v); v <- v[!is.na(v)]
        if (length(v) && length(unique(v)) > 1L && mean(v %in% ref_types) >= 0.5)
          bad <- c(bad, paste0(cn, " (values are reference types)"))
      }
    }
  }
  if (length(bad))
    stop("query carries a truth-like field: ", paste(bad, collapse = ", "),
         ". The query must not contain labels; the truth belongs to the evaluation side (SPEC rule 2).", call. = FALSE)
  invisible(TRUE)
}

.check_counts <- function(M, who, n_check = 2e6) {
  x <- M@x[seq_len(min(length(M@x), n_check))]
  if (any(x < 0)) stop(who, " counts have negative values: not raw counts")
  if (any(x != round(x))) stop(who, " counts have non-integer values: not raw counts")
}

# Permuted-coordinates control of the spatial ablation (see common/io.py apply_coord_perm): the runner writes
# coord_perm.tsv (cell_id, coords_from) when the job has spatial_mode: permuted; cell i gets the
# coordinates of cell coords_from[i]. Identical permutation for Python and R adapters.
.apply_coord_perm <- function(part) {
  f <- Sys.getenv("RUNNER_COORD_PERM")
  if (!nzchar(f)) return(part)
  perm <- utils::read.delim(f, colClasses = "character")
  cells <- colnames(part$counts)
  if (!identical(perm$cell_id, cells)) stop(f, ": cell order does not match the query")
  src <- match(perm$coords_from, cells)
  if (anyNA(src)) stop(f, ": unknown cell IDs in coords_from")
  if (!is.null(part$spatial)) { sp <- part$spatial[src, , drop = FALSE]; rownames(sp) <- cells; part$spatial <- sp }
  for (cn in intersect(names(part$obs), unlist(RUNNER_SPATIAL_COLS))) part$obs[[cn]] <- part$obs[[cn]][src]
  runner_log(paste0("spatial_mode=permuted: query coordinates permuted (", f, ")"))
  part
}

load_inputs <- function(input_dir, shared_only = TRUE, label_key = RUNNER_LABEL_KEY, check_counts = TRUE,
                        query_only = FALSE) {
  t0 <- Sys.time()
  if (query_only) {   # reference-free methods: the reference is never read
    query <- .read_part(input_dir, "query")
    runner_check_query_no_truth(query$obs, NULL)
    query <- .apply_coord_perm(query)
    if (check_counts) .check_counts(query$counts, "query")
    assign("query_cells", colnames(query$counts), envir = .runner)
    assign("ref_types", NULL, envir = .runner)
    assign("query_only", TRUE, envir = .runner)
    runner_log(sprintf("load_inputs(query_only): query %d genes x %d cells (%.1fs)", nrow(query$counts),
                       ncol(query$counts), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    return(list(ref_counts = NULL, ref_obs = NULL, ref_spatial = NULL,
                query_counts = query$counts, query_obs = query$obs, query_spatial = query$spatial,
                ref_types = NULL))
  }
  assign("query_only", FALSE, envir = .runner)
  ref <- .read_part(input_dir, "ref")
  query <- .read_part(input_dir, "query")
  if (!label_key %in% names(ref$obs)) stop("ref_obs.csv has no '", label_key, "' column")
  lab <- ref$obs[[label_key]]
  if (any(is.na(lab) | lab == "")) stop("ref '", label_key, "' has missing labels")
  ref_types <- sort(unique(as.character(lab)), method = "radix")  # C-locale order, same as python sorted()
  if (RUNNER_UNASSIGNED %in% ref_types) stop("'unassigned' is reserved and cannot be a reference type")
  runner_check_query_no_truth(query$obs, ref_types)
  query <- .apply_coord_perm(query)
  if (check_counts) { .check_counts(ref$counts, "ref"); .check_counts(query$counts, "query") }
  if (shared_only) {
    genes <- trimws(readLines(.resolve_input(input_dir, "shared_genes.txt"), warn = FALSE))
    genes <- genes[nzchar(genes)]
    for (w in list(list(ref$counts, "ref"), list(query$counts, "query"))) {
      miss <- setdiff(genes, rownames(w[[1]]))
      if (length(miss)) stop(length(miss), " shared genes missing from ", w[[2]], " (e.g. ",
                             paste(head(miss, 5), collapse = ", "), ")")
    }
    ref$counts <- ref$counts[genes, , drop = FALSE]
    query$counts <- query$counts[genes, , drop = FALSE]
  }
  assign("query_cells", colnames(query$counts), envir = .runner)
  assign("ref_types", ref_types, envir = .runner)
  runner_log(sprintf("load_inputs: ref %d genes x %d cells, query %d x %d, %d types, shared_only=%s (%.1fs)",
                     nrow(ref$counts), ncol(ref$counts), nrow(query$counts), ncol(query$counts),
                     length(ref_types), shared_only, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  list(ref_counts = ref$counts, ref_obs = ref$obs, ref_spatial = ref$spatial,
       query_counts = query$counts, query_obs = query$obs, query_spatial = query$spatial,
       ref_types = ref_types)
}

# ----------------------------------------------------------------------------- outputs
.csv_q <- function(x) {
  x <- as.character(x)
  need <- grepl("[\",\n\r]", x) | grepl("^[[:space:]]|[[:space:]]$", x)
  x[need] <- paste0("\"", gsub("\"", "\"\"", x[need]), "\"")
  x
}

.as_id_frame <- function(x, what, value_name = NULL) {
  if (is.null(dim(x))) {  # named vector
    if (is.null(names(x))) stop(what, ": a vector must be named by cell_id")
    x <- data.frame(cell_id = names(x), v = unname(as.character(x)), stringsAsFactors = FALSE)
    names(x)[2] <- value_name
  } else {
    x <- as.data.frame(x, stringsAsFactors = FALSE, check.names = FALSE)
    if (!"cell_id" %in% names(x)) x <- cbind(cell_id = rownames(x), x, stringsAsFactors = FALSE)
  }
  x$cell_id <- as.character(x$cell_id)
  if (anyDuplicated(x$cell_id)) stop(what, ": duplicated cell_id(s), e.g. ",
                                     paste(head(unique(x$cell_id[duplicated(x$cell_id)]), 5), collapse = ", "))
  x
}

.write_atomic <- function(lines_fun, path) {
  tmp <- paste0(path, ".tmp")
  lines_fun(tmp)
  file.rename(tmp, path)
}

# what the runner told this adapter (versions.json "runner"); job.json is the authority
runner_context <- function() {
  ctx <- list()
  for (kv in list(c("snapshot_sha256", "RUNNER_SNAPSHOT_SHA256"), c("adapter_sha256", "RUNNER_ADAPTER_SHA256"),
                  c("method", "RUNNER_METHOD"))) {
    val <- Sys.getenv(kv[2])
    if (nzchar(val)) ctx[[kv[1]]] <- val
  }
  raw <- Sys.getenv("RUNNER_SETTING_OVERRIDES_APPLIED", unset = NA)
  if (!is.na(raw)) {
    pats <- tryCatch(runner_parse_json_text(raw), error = function(e) raw)
    ctx$setting_overrides_applied <- if (length(pats)) as.list(pats) else list()
  }
  ctx
}

runner_parse_json_text <- function(txt) {
  if (.has_jsonlite()) return(jsonlite::fromJSON(txt, simplifyVector = TRUE))
  .json_parse(txt)
}

# TRUE when the method's labels are clusters/topics (method file `label_space: reference_free`;
# the runner exports RUNNER_LABEL_SPACE): no reference-vocabulary checks on pred/probs.
runner_reference_free <- function() identical(Sys.getenv("RUNNER_LABEL_SPACE", "reference"), "reference_free")

write_outputs <- function(out_dir, pred, probs = NULL, native = NULL, versions = list(),
                          query_cells = NULL, ref_types = NULL) {
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  if (is.null(query_cells)) query_cells <- get0("query_cells", envir = .runner)
  if (is.null(ref_types)) ref_types <- get0("ref_types", envir = .runner)
  reffree <- runner_reference_free() || (is.null(ref_types) && isTRUE(get0("query_only", envir = .runner)))
  if (is.null(query_cells) || (is.null(ref_types) && !reffree))
    stop("write_outputs needs query_cells and ref_types (call load_inputs first or pass them)")
  # pred
  p <- .as_id_frame(pred, "pred", "pred_label")
  if (!"pred_label" %in% names(p)) {
    if (ncol(p) == 2L) names(p)[2] <- "pred_label" else stop("pred needs a 'pred_label' column")
  }
  miss <- setdiff(query_cells, p$cell_id); extra <- setdiff(p$cell_id, query_cells)
  if (length(miss)) stop("pred is missing ", length(miss), "/", length(query_cells), " query cells (e.g. ",
                         paste(head(miss, 5), collapse = ", "), "); write 'unassigned' instead of dropping cells")
  if (length(extra)) stop("pred has ", length(extra), " cell_id(s) not in the query (e.g. ",
                          paste(head(extra, 5), collapse = ", "), "); renamed IDs?")
  lab <- as.character(p$pred_label[match(query_cells, p$cell_id)])
  empty <- is.na(lab) | trimws(lab) == ""
  if (any(empty)) runner_log(sum(empty), " empty labels -> 'unassigned'")
  lab[empty] <- RUNNER_UNASSIGNED
  bad <- if (reffree) character(0) else setdiff(unique(lab), c(ref_types, RUNNER_UNASSIGNED))
  if (length(bad)) stop("pred has ", length(bad), " label(s) outside the reference vocabulary: ",
                        paste(head(bad, 10), collapse = ", "))
  # probs
  if (!is.null(probs)) {
    pr <- .as_id_frame(probs, "probs")
    cols <- setdiff(names(pr), "cell_id")
    extra_cols <- if (reffree) character(0) else setdiff(cols, ref_types)
    if (length(extra_cols)) stop("probs has column(s) that are not reference types: ",
                                 paste(head(extra_cols, 10), collapse = ", "))
    if (length(setdiff(pr$cell_id, query_cells))) stop("probs has cell_id(s) not in the query")
    if (!reffree) cols <- ref_types[ref_types %in% cols]
    idx <- match(query_cells, pr$cell_id)
    if (anyNA(idx)) runner_log(sum(is.na(idx)), " query cells without scores (written as empty)")
    mat <- as.matrix(pr[idx, cols, drop = FALSE])
    storage.mode(mat) <- "double"
    body <- matrix(sprintf("%.6g", mat), nrow = nrow(mat))  # same as python float_format='%.6g'
    body[is.na(mat)] <- ""
    rows <- do.call(paste, c(list(.csv_q(query_cells)), lapply(seq_len(ncol(body)), function(k) body[, k]),
                             sep = ","))
    .write_atomic(function(f) writeLines(c(paste(.csv_q(c("cell_id", cols)), collapse = ","), rows), f),
                  file.path(out_dir, "probs.csv"))
  }
  # native
  if (!is.null(native)) {
    nv <- .as_id_frame(native, "native")
    if (length(setdiff(nv$cell_id, query_cells))) stop("native has cell_id(s) not in the query")
    nv <- nv[match(query_cells, nv$cell_id), , drop = FALSE]
    nv$cell_id <- query_cells
    nv <- nv[, c("cell_id", setdiff(names(nv), "cell_id")), drop = FALSE]
    .write_atomic(function(f) utils::write.csv(nv, f, row.names = FALSE, na = ""), file.path(out_dir, "native.csv"))
  }
  # versions
  v <- list(interpreter = R.version.string, platform = R.version$platform,
            libPaths = .libPaths(), Matrix = as.character(utils::packageVersion("Matrix")))
  if (.has_jsonlite()) v$jsonlite <- as.character(utils::packageVersion("jsonlite"))
  for (k in names(versions)) v[[k]] <- versions[[k]]
  ctx <- runner_context()
  if (length(ctx)) {
    v$runner <- ctx
    if (!is.null(ctx$setting_overrides_applied)) v$setting_overrides_applied <- ctx$setting_overrides_applied
  }
  runner_write_json(v, file.path(out_dir, "versions.json"))
  # pred last: a valid pred.csv means the outputs are complete
  .write_atomic(function(f) writeLines(c("cell_id,pred_label", paste(.csv_q(query_cells), .csv_q(lab), sep = ",")), f),
                file.path(out_dir, "pred.csv"))
  runner_log(sprintf("write_outputs: %d cells, %d unassigned", length(lab), sum(lab == RUNNER_UNASSIGNED)))
  invisible(list(n_cells = length(lab), n_unassigned = sum(lab == RUNNER_UNASSIGNED)))
}
