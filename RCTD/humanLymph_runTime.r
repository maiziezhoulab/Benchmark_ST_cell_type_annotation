############################
## Environment & Libraries
############################
library(spacexr)
library(Matrix)
library(future)

# conda activate /home/huy21/anaconda3/envs/bindSC_R
Sys.setenv(
  OMP_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1"
)

gc()

############################/usr/bin/time -v Rscript humanLymph_runTime.r
## Paths
############################
series_base <- "/maiziezhou_lab2/yunfei/Projects/Benchmark_ST_cell_type_annotation_nbme/label_transfer/RCTD/HumanLymph_ref"
refdir_SingleR <- "/maiziezhou_lab2/yunfei/Projects/Benchmark_ST_cell_type_annotation_nbme/label_transfer/RCTD/HumanLymph_input"
savedir <- "/maiziezhou_lab2/yunfei/Projects/Benchmark_ST_cell_type_annotation_nbme/label_transfer/RCTD/HumanLymph_output"

dir.create(savedir, showWarnings = FALSE, recursive = TRUE)

############################
## Load spatial data
############################
mSC <- readRDS(file.path(refdir_SingleR, "SCRaw.rds"))

############################
## Parameters
############################
CELL_MIN_INSTANCE <- 2
UMI_min <- 1
max_cores <- 4

############################
## Reference construction
############################
make_reference_from_series <- function(series_dir, min_UMI = 20, cell_min = CELL_MIN_INSTANCE) {

  counts_df <- read.csv(
    file.path(series_dir, "counts.csv"),
    header = TRUE, row.names = 1,
    colClasses = "character", stringsAsFactors = FALSE
  )

  counts_mat <- t(as.matrix(counts_df))
  storage.mode(counts_mat) <- "integer"

  meta_data <- read.table(
    file.path(series_dir, "meta_data.csv"),
    header = TRUE, row.names = 1, sep = ",",
    colClasses = "character", stringsAsFactors = FALSE
  )

  common_cells <- intersect(colnames(counts_mat), rownames(meta_data))
  if (length(common_cells) == 0)
    stop("No overlapping cells between counts and meta_data")

  counts_mat <- counts_mat[, common_cells, drop = FALSE]
  meta_data  <- meta_data[common_cells, , drop = FALSE]

  if (!"original_clusters" %in% colnames(meta_data))
    stop("meta_data lacks original_clusters")

  cell_types <- as.factor(meta_data$original_clusters)
  names(cell_types) <- rownames(meta_data)
  levels(cell_types) <- gsub("/", "_", levels(cell_types))

  reference <- Reference(counts_mat, cell_types, min_UMI = min_UMI)

  ct_tab <- table(reference@cell_types)
  keep_types <- names(ct_tab[ct_tab >= cell_min])
  if (length(keep_types) == 0)
    stop("All cell types < cell_min")

  keep_cells <- names(reference@cell_types)[reference@cell_types %in% keep_types]
  reference@counts     <- reference@counts[, keep_cells, drop = FALSE]
  reference@cell_types <- droplevels(reference@cell_types[keep_cells])
  reference@nUMI       <- reference@nUMI[keep_cells]

  return(reference)
}

############################
## Benchmark: RCTD
############################
gc(reset = TRUE)

mem_log <- "memory_profile.out"

start_time <- Sys.time()

Rprofmem(mem_log)
  # ---- build reference
  reference_k <- make_reference_from_series(
    series_base,
    min_UMI = 20,
    cell_min = CELL_MIN_INSTANCE
  )
  saveRDS(reference_k, file.path(series_base, "SCRef.rds"))

  # ---- UMI statistics (optional, but kept)
  umi_per_spot <- Matrix::colSums(mSC@counts)
  print(summary(umi_per_spot))
  print(quantile(umi_per_spot, c(0.5, 0.8, 0.9, 0.95)))

  # ---- create RCTD object
  myRCTD_k <- create.RCTD(
    mSC,
    reference_k,
    max_cores = max_cores,
    UMI_min = UMI_min,
    CELL_MIN_INSTANCE = CELL_MIN_INSTANCE
  )

  myRCTD_k@config$UMI_min_sigma <- 55
  myRCTD_k@config$UMI_min <- min(myRCTD_k@config$UMI_min, 20)
  myRCTD_k@config$UMI_max <- Inf

  plan(sequential)
  options(future.globals.maxSize = 5 * 1024^3)

  # ---- run RCTD
  myRCTD_k <- run.RCTD(
    myRCTD_k,
    doublet_mode = "doublet"
  )
Rprofmem(NULL)

end_time <- Sys.time()

runtime_sec <- as.numeric(difftime(end_time, start_time, units = "secs"))

cat("Runtime (sec):", runtime_sec, "\n")
############################
## Peak memory estimation
############################
mem_summary <- summaryRprof(mem_log)

# total memory allocated (bytes)
total_alloc_bytes <- sum(mem_summary$by.total$bytes)

# peak allocation per call (bytes)
peak_alloc_bytes <- max(mem_summary$by.total$bytes)

peak_alloc_MiB <- peak_alloc_bytes / 1024^2

cat("Estimated peak memory (MiB):", peak_alloc_MiB, "\n")
############################
## Save outputs
############################
saveRDS(
  myRCTD_k,
  file.path(savedir, "mSC_RCTD.rds")
)

write.csv(
  myRCTD_k@results[[1]],
  file.path(savedir, "RCTD_HumanLymph.csv"),
  row.names = TRUE
)

if (!is.null(myRCTD_k@results$weights)) {
  dense_weights <- as.matrix(myRCTD_k@results$weights)
  write.csv(
    dense_weights,
    file.path(savedir, "RCTD_weights_all.csv")
  )
}

############################
## Save runtime & memory
############################
runtime_memory_df <- data.frame(
  method = "RCTD",                  
  runtime_sec = runtime_sec,
  peak_memory_MiB = peak_alloc_MiB,
  total_alloc_GiB = total_alloc_bytes / 1024^3
)

write.csv(
  runtime_memory_df,
  file = file.path(savedir, "RCTD_runtime_memory.csv"),
  row.names = FALSE
)
