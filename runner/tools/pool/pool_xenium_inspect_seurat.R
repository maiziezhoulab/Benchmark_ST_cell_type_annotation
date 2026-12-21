# pool_xenium_inspect_seurat.R: read-only inspection of one Pool lab Xenium Seurat object (Glut_Xenium_v26.rds,
# GABA_Xenium_v9.rds or Chol_Xenium_v6.rds): assays, layers, reductions, images, metadata columns and the commands
# stored in the object. Writes <outprefix>_features_<assay>.txt (the gene list of each assay; pool_xenium_evidence.py
# reads <prefix>_features_RNA.txt) and prints the rest.
# Usage: Rscript pool_xenium_inspect_seurat.R <rds> <outprefix> [summary]
# With "summary", also sources pool_xenium_summarise_types.R (per-neuron_type detection and means on the Xenium
# counts). Run with R 4.4.3 (Seurat 5.3.0, SeuratObject 5.2.0) and 4 OMP/BLAS threads; peak memory 18.7 GB (Chol),
# 23.7 GB (GABA) and 26.8 GB (Glut), 2-3 min each. No benchmark method is run and no accuracy is computed.
args <- commandArgs(trailingOnly = TRUE)
f <- args[1]; out <- args[2]
suppressPackageStartupMessages(library(SeuratObject))
t0 <- Sys.time()
o <- readRDS(f)
cat("read_s", as.numeric(difftime(Sys.time(), t0, units = "secs")), "\n")
cat("class", class(o), "\n")
cat("version", as.character(tryCatch(o@version, error=function(e) NA)), "\n")
cat("project", o@project.name, "\n")
cat("ncells", ncol(o), "\n")
cat("active.assay", DefaultAssay(o), "\n")
cat("object.size.GB", format(as.numeric(object.size(o))/1e9, digits=4), "\n")
cat("== assays\n")
for (a in Assays(o)) {
  A <- o[[a]]
  cat("assay", a, "class", class(A), "nfeat", nrow(A), "\n")
  if (inherits(A, "Assay5")) cat("  layers:", paste(Layers(A), collapse=","), "\n") else cat("  slots: counts", paste(dim(A@counts), collapse="x"), "data", paste(dim(A@data), collapse="x"), "scale", paste(dim(A@scale.data), collapse="x"), "\n")
  vf <- tryCatch(VariableFeatures(A), error=function(e) character(0)); cat("  n variable features", length(vf), "\n")
  writeLines(rownames(A), paste0(out, "_features_", a, ".txt"))
  mf <- tryCatch(A[[]], error=function(e) NULL); if (!is.null(mf) && ncol(mf) > 0) { cat("  feature meta cols:", paste(colnames(mf), collapse=","), "\n") }
  kf <- tryCatch(A@key, error=function(e) NA); cat("  key", kf, "\n")
  mi <- tryCatch(A@misc, error=function(e) NULL); if (length(mi)) { cat("  assay misc names:", paste(names(mi), collapse=","), "\n") }
}
cat("== reductions\n")
for (r in Reductions(o)) { R <- o[[r]]; cat("reduction", r, "dims", paste(dim(Embeddings(R)), collapse="x"), "assay.used", R@assay.used, "key", Key(R), "\n"); ml <- tryCatch(R@misc, error=function(e) NULL); if (length(ml)) cat("  misc:", paste(names(ml), collapse=","), "\n") }
cat("== graphs\n"); for (g in Graphs(o)) cat("graph", g, "\n")
cat("== neighbors\n"); print(names(o@neighbors))
cat("== images\n"); for (im in Images(o)) { I <- o[[im]]; cat("image", im, class(I), "\n"); cat("  slots:", paste(slotNames(I), collapse=","), "\n"); if (inherits(I, "FOV")) { cat("  boundaries:", paste(names(I@boundaries), collapse=","), " molecules:", paste(names(I@molecules), collapse=","), "\n") } }
cat("== meta.data columns\n"); print(sapply(o[[]], function(x) class(x)[1]))
cat("== commands\n")
for (cn in names(o@commands)) {
  C <- o@commands[[cn]]
  cat("---", cn, "| time:", format(C@time.stamp), "| assay:", C@assay.used, "\n")
  cat("   call:", paste(deparse(C@call.string), collapse=" "), "\n")
  p <- C@params; pp <- sapply(names(p), function(k) { v <- p[[k]]; if (is.null(v)) "NULL" else if (is.atomic(v) && length(v) <= 12) paste(v, collapse=",") else paste0("<", class(v)[1], " len ", length(v), ">") })
  cat("   params:", paste(names(pp), pp, sep="=", collapse="; "), "\n")
}
cat("== misc\n"); str(o@misc, max.level = 2, list.len = 50)
cat("== tools\n"); str(o@tools, max.level = 2, list.len = 50)
cat("== idents\n"); print(head(sort(table(Idents(o)), decreasing=TRUE), 10)); cat("n idents", length(levels(Idents(o))), "\n")
md <- o[[]]
pc <- grep("predict|score|anchor|transfer|mapping|ref|query|label|cluster|snn|seurat_clusters|res\\.", colnames(md), ignore.case=TRUE, value=TRUE)
cat("== candidate provenance columns:", paste(pc, collapse=","), "\n")
for (c in pc) { v <- md[[c]]; if (is.numeric(v)) print(summary(v)) else cat(c, "n unique", length(unique(v)), "\n") }
if (length(args) >= 3 && args[3] == "summary") source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "pool_xenium_summarise_types.R"))
cat("elapsed_s", as.numeric(difftime(Sys.time(), t0, units = "secs")), "\n")
cat("gc:\n"); print(gc())
