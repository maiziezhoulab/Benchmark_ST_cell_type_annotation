# pool_xenium_shared_counts.R: per-cell table of one Pool Xenium Seurat object (read-only): total counts, counts and
# detected genes on the 143 genes shared with the MERFISH panel, neuron_type, group, section (full_identity) and
# source slide. Writes <outprefix>_cell_shared_counts.csv.gz and <outprefix>_shared_gene_totals.csv.
# pool_split_draw.py reads the per-cell tables of the three objects (glut, gaba, chol).
# Usage: Rscript pool_xenium_shared_counts.R <rds> <outprefix> <shared_genes.txt>
args <- commandArgs(trailingOnly = TRUE); f <- args[1]; out <- args[2]; shared <- readLines(args[3])
suppressPackageStartupMessages({library(SeuratObject); library(Matrix)})
o <- readRDS(f)
cnt <- LayerData(o, assay = "Xenium", layer = "counts")
g <- intersect(shared, rownames(cnt)); cat("shared genes present:", length(g), "\n")
sc <- cnt[g, , drop = FALSE]
df <- data.frame(cell = colnames(cnt), total476 = Matrix::colSums(cnt), shared_counts = Matrix::colSums(sc), shared_genes = Matrix::colSums(sc > 0), neuron_type = as.character(o$neuron_type), groups = as.character(o$groups), full_identity = o$full_identity, source = o$source)
# per-gene total counts on shared genes (platform sensitivity profile)
write.csv(data.frame(gene = g, total = Matrix::rowSums(sc), frac_cells = Matrix::rowMeans(sc > 0)), paste0(out, "_shared_gene_totals.csv"), row.names = FALSE)
data.table_ok <- FALSE
write.csv(df, gzfile(paste0(out, "_cell_shared_counts.csv.gz")), row.names = FALSE)
print(summary(df$shared_counts)); print(quantile(df$shared_counts, c(.01,.05,.1,.25,.5)))
