#!/usr/bin/env Rscript
# Test adapter (_dummy_R): the most frequent reference label for every query cell, using common/io.R
# on the MTX export. probs.csv = the reference type frequencies. Parameters from methods/_dummy_R.yaml.
.rr <- Sys.getenv("RUNNER_ROOT")
if (!nzchar(.rr)) .rr <- dirname(dirname(normalizePath(sub("^--file=", "",
                                 grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))))
source(file.path(.rr, "common", "io.R"))

args <- runner_parse_args()
p <- args$params
runner_set_seed(args$seed)
runner_log("seed ", args$seed, "; threads ", args$threads, "; R_LIBS_USER=", Sys.getenv("R_LIBS_USER"))
shared <- if (is.null(p$shared_only)) TRUE else isTRUE(p$shared_only)
inp <- load_inputs(args$input, shared_only = shared)
if (!is.null(p$hold_s)) Sys.sleep(as.numeric(p$hold_s))

tab <- table(factor(inp$ref_obs$cell_type, levels = inp$ref_types))
freq <- as.numeric(tab) / sum(tab)
names(freq) <- inp$ref_types
top <- sort(names(freq)[freq == max(freq)], method = "radix")[1]
cells <- colnames(inp$query_counts)
pred <- data.frame(cell_id = cells, pred_label = top, stringsAsFactors = FALSE)
probs <- matrix(rep(freq, each = length(cells)), nrow = length(cells),
                dimnames = list(cells, names(freq)))
write_outputs(args$out, pred, probs = probs, versions = list(`_dummy_R` = "1.0"))
