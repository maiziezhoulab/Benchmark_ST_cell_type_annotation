#!/usr/bin/env Rscript
# CARD adapter: spatially informed deconvolution with a CAR prior on the query coordinates.
# Writes pred.csv = argmax of Proportion_CARD (the rule used for the published labels; ties -> first
# column), probs.csv = Proportion_CARD, native.csv = argmax type, its proportion and the number of ties.
#
# The CARD calls follow the original script CARD/MouseSpinal_CARD.r (the 17-section MERFISH run;
# line numbers "L.." below) L46-77: spatial_count, spatial_location (x, y; cell-ID rownames), sc_count,
# sc_meta (cellType, sampleInfo = "sample1"), createCARDObject(ct.varname = "cellType",
# ct.select = unique(sc_meta$cellType), sample.varname = "sampleInfo", minCountGene = 0,
# minCountSpot = 0), CARD_deconvolution(). The other scripts in CARD/ make the same calls.
# Changes (docs/methods/CARD.md): the reference is exactly ref.h5ad and never contains the query; raw
# counts (some original scripts passed normalised values as counts); the kidney reference pools all six
# time points.
#
# spatial_mode (spatial ablation): real = as published; permuted = query coordinates permuted by the
# runner (common/io.R applies coord_perm.tsv). none is not available: CARD has no argument that switches
# the CAR prior off, and zeroing its kernel W inside CARD_deconvolution makes every proportion NaN,
# so there is no faithful switch-off.
.rr <- Sys.getenv("RUNNER_ROOT")
if (!nzchar(.rr)) .rr <- dirname(dirname(normalizePath(sub("^--file=", "",
                                 grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))))
source(file.path(.rr, "common", "io.R"))
source(file.path(.rr, "adapters", "_lib", "adapter_utils.R"))

ctx <- adapter_start("CARD")
P <- ctx$P

suppressPackageStartupMessages({
  library(CARD)
  library(Matrix)
})

if (P$spatial_mode == "none")
  stop("spatial_mode=none is not available for CARD: no faithful switch-off of its CAR prior ",
       "(zeroed kernel -> all-NaN proportions; see runner/validation/CARD/FIDELITY.md). ",
       "Use spatial_mode=permuted.", call. = FALSE)
if (P$spatial_mode == "permuted") runner_log("spatial_mode=permuted: CARD runs on the permuted query coordinates")

inp <- load_inputs(ctx$args$input, shared_only = isTRUE(req(P, "shared_only")))

## ---- Spatial query (CARD/MouseSpinal_CARD.r L46-54)
spatial_count <- inp$query_counts
spatial_location <- query_coords_df(inp)

## ---- scRNA-seq reference (L56-61). Raw counts here; the original scripts read the data slot, which
## held normalised values for the lymph-node and axolotl datasets.
sc_count <- inp$ref_counts
sc_meta <- inp$ref_obs
names(sc_meta)[names(sc_meta) == RUNNER_LABEL_KEY] <- "cellType"   # rename(cellType = <label>)
sc_meta$sampleInfo <- req(P, "sample_info")

## ---- CARD object (L64-74)
CARD_obj <- createCARDObject(
  sc_count = sc_count,
  sc_meta = sc_meta,
  spatial_count = spatial_count,
  spatial_location = spatial_location,
  ct.varname = "cellType",
  ct.select = unique(sc_meta$cellType),
  sample.varname = "sampleInfo",
  minCountGene = num_param(P, "minCountGene"),
  minCountSpot = num_param(P, "minCountSpot")
)
rm(sc_count, spatial_count); invisible(gc())

## ---- CARD deconvolution (L77)
CARD_obj <- CARD_deconvolution(CARD_object = CARD_obj)

## ---- outputs (replaces write.csv(CARD_obj@Proportion_CARD))
prop <- as.matrix(CARD_obj@Proportion_CARD)
if (length(setdiff(colnames(prop), inp$ref_types)))
  stop("CARD proportions have columns that are not reference types: ",
       paste(head(setdiff(colnames(prop), inp$ref_types)), collapse = ", "))
am <- argmax_label(prop)
pred <- complete_pred(colnames(inp$query_counts), am$label)
native <- data.frame(cell_id = rownames(prop), argmax_type = am$label, max_proportion = am$max,
                     n_types_at_max = am$n_tied, stringsAsFactors = FALSE)
runner_log(sprintf("CARD: %d spots x %d types; optimal phi = %s; %d informative genes",
                   nrow(prop), ncol(prop), format(CARD_obj@info_parameters$phi),
                   nrow(CARD_obj@algorithm_matrix$B)))

write_outputs(ctx$args$out, pred, probs = prop, native = native,
              versions = pkg_versions(c("CARD", "MuSiC", "wrMisc", "fields", "gtools", "RcppArmadillo",
                                        "SingleCellExperiment", "Matrix"), ctx))
