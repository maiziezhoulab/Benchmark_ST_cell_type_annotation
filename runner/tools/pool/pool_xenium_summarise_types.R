# pool_xenium_summarise_types.R: sourced by pool_xenium_inspect_seurat.R (uses its objects `o` and `out`).
# Per-neuron_type and per-group detection fraction and mean log-normalised expression on the Xenium counts layer
# (truth labels only). Writes <out>_types.csv (neuron_type, cell count, most frequent group), _type_detfrac.csv,
# _type_meanlog.csv, _group_detfrac.csv and _type_group.csv; pool_xenium_evidence.py reads _types.csv and
# _group_detfrac.csv.
suppressPackageStartupMessages(library(Matrix))
cnt <- LayerData(o, assay = "Xenium", layer = "counts")
cat("counts class", class(cnt), "dim", dim(cnt), "\n")
cnt <- as(cnt, "CsparseMatrix")
lab <- as.character(o$neuron_type); grp <- as.character(o$groups)
tot <- Matrix::colSums(cnt); med <- median(tot)
cat("counts colSums vs nCount_Xenium equal:", isTRUE(all.equal(as.numeric(tot), as.numeric(o$nCount_Xenium))), " median:", med, "\n")
cat("counts integer:", all(cnt@x == round(cnt@x)), " min nonzero:", min(cnt@x), "\n")
# check whether the RNA assay holds the same counts as the Xenium assay
rc <- LayerData(o, assay = "RNA", layer = "counts"); cat("RNA counts identical to Xenium counts:", identical(dim(rc), dim(cnt)) && isTRUE(all.equal(sum(rc), sum(cnt))), "sum RNA", sum(rc), "sum Xenium", sum(cnt), "\n")
L <- factor(lab)
M <- sparse.model.matrix(~ 0 + L); colnames(M) <- levels(L)
det <- (cnt > 0) * 1
ncell <- Matrix::colSums(M)
frac <- as.matrix(det %*% M) %*% diag(1 / ncell); colnames(frac) <- levels(L)
nrm <- cnt %*% Diagonal(x = med / tot); nrm@x <- log1p(nrm@x)
mexp <- as.matrix(nrm %*% M) %*% diag(1 / ncell); colnames(mexp) <- levels(L)
write.csv(data.frame(neuron_type = levels(L), n = ncell, group = tapply(grp, L, function(v) names(sort(table(v), decreasing = TRUE))[1])), paste0(out, "_types.csv"), row.names = FALSE)
write.csv(round(t(frac), 4), paste0(out, "_type_detfrac.csv"))
write.csv(round(t(mexp), 4), paste0(out, "_type_meanlog.csv"))
# detection fraction per group
G <- factor(grp); MG <- sparse.model.matrix(~ 0 + G); colnames(MG) <- levels(G); ng <- Matrix::colSums(MG)
fg <- as.matrix(det %*% MG) %*% diag(1 / ng); colnames(fg) <- levels(G)
write.csv(round(t(fg), 4), paste0(out, "_group_detfrac.csv"))
# the neuron_type / group pairs that occur
write.csv(as.data.frame(table(neuron_type = lab, groups = grp)) |> subset(Freq > 0), paste0(out, "_type_group.csv"), row.names = FALSE)
cat("summary written\n")
