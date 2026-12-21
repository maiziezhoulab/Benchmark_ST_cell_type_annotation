# pool_xenium_export_drawn.R: exports the cells of the drawn sections of one Pool Xenium Seurat object (read-only).
# Writes the integer counts of the 143 shared genes (Xenium assay, counts layer; genes in the order of the
# shared-genes file) as Matrix Market (genes x cells), plus the per-cell metadata (labels and coordinates):
# <outprefix>_counts.mtx.gz, _genes.tsv, _cells.tsv, _obs.csv.gz. Nothing is deduplicated or filtered here;
# pool_build_sources.py applies the duplicate removal, the >= 1 count filter and the map. The sections are the rows
# of pool_xenium_split.csv (pool_split_draw.py) with drawn == 1. Each object loads in about 1.5 min and needs up to
# 27 GB of memory (R 4.4.3, SeuratObject 5.2.0).
# Usage: Rscript pool_xenium_export_drawn.R <rds> <split.csv> <outprefix> <shared_genes.txt> [<sections.txt>]
#   <sections.txt> (optional, for checks only): export these sections instead of the drawn ones.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) >= 4)
f <- args[1]; split_csv <- args[2]; out <- args[3]; genes <- readLines(args[4])
genes <- genes[nzchar(genes)]
suppressPackageStartupMessages({library(SeuratObject); library(Matrix)})
if (length(args) >= 5) {
  secs <- readLines(args[5]); secs <- secs[nzchar(secs)]
  cat("VALIDATION MODE: sections from", args[5], "(not a draw)\n")
} else {
  sp <- read.csv(split_csv, colClasses = "character", check.names = FALSE)
  secs <- sp$full_identity[sp$drawn == "1"]
}
cat("sections requested:", length(secs), "\n")
t0 <- Sys.time()
o <- readRDS(f)
cat("read_s", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))), "cells", ncol(o), "\n")
md <- o[[]]
need <- c("full_identity", "source", "neuron_type", "groups", "x", "y", "animal", "Sex", "anatomy")
miss <- setdiff(need, colnames(md)); if (length(miss)) stop("meta.data lacks: ", paste(miss, collapse = ","))
keep <- md$full_identity %in% secs
cat("cells kept:", sum(keep), "in", length(unique(md$full_identity[keep])), "sections\n")
cnt <- LayerData(o, assay = "Xenium", layer = "counts")
if (!all(genes %in% rownames(cnt))) stop("shared genes missing: ", paste(setdiff(genes, rownames(cnt)), collapse = ","))
sub <- cnt[genes, keep, drop = FALSE]
sub <- as(sub, "CsparseMatrix")
if (length(sub@x) && (any(sub@x < 0) || any(sub@x != round(sub@x)))) stop("non-integer or negative counts")
stopifnot(identical(colnames(sub), rownames(md)[keep]))
mtx <- paste0(out, "_counts.mtx")
writeMM(sub, mtx)
system2("gzip", c("-n", "-f", mtx))
writeLines(rownames(sub), paste0(out, "_genes.tsv"))
writeLines(colnames(sub), paste0(out, "_cells.tsv"))
obs <- data.frame(cell = rownames(md)[keep], md[keep, need], check.names = FALSE)
obs$shared_counts <- as.integer(Matrix::colSums(sub))
write.csv(obs, gzfile(paste0(out, "_obs.csv.gz")), row.names = FALSE)
cat("written", out, "cells", ncol(sub), "genes", nrow(sub), "nnz", length(sub@x), "\n")
cat("EXPORT_DONE", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"), "\n")
