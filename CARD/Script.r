library(Seurat)
library(SeuratData)
library(ggplot2)
library(cowplot)
library(patchwork)
library(dplyr)
# conda env : conda activate r-gis
#library(SeuratWrappers)
library(CARD)
#library(viridis)
library(zellkonverter)

library(readxl)
library(stringr)
sce <- readH5AD("/maiziezhou_lab2/yuling/MERFISH_spinal_cord_resolved_0718.h5ad")
seurat_obj <- as.Seurat(sce, counts = "X", data = "X") 
# seurat_obj@assays$originalexp$data
unique_Section <- unique(seurat_obj@meta.data$Section.ID)
selected_0503 <- grep("^0503", unique_Section, value = TRUE)
# select sections for analysis
selected_0503_clean <- setdiff(selected_0503, "0503_nan_nan")

# SELECT sections 
selected_0503_1 <- setdiff(selected_0503_clean, "0503_F4_C")
total_data <- subset(seurat_obj, 
                    subset = Section.ID %in% selected_0503_1)
per_section_spatial <- subset(seurat_obj, 
                        subset = Section.ID == '0503_F4_C')   
spatial_count <- per_section_spatial@assays$originalexp$data
#----------- spatial location data must be in the format of data frame 
meta <- per_section_spatial[[]]
centers <- meta[, c("center_x", "center_y"), drop = FALSE]
spatial_location <- cbind(cell_id = rownames(centers),
                 setNames(centers, c("x", "y")))
rownames(spatial_location) <- NULL
spatial_location <- tibble::column_to_rownames(spatial_location, var = "cell_id")
#----------------- single cell data 
sc_count <- total_data@assays$originalexp$data
sc_meta <- total_data@meta.data
sc_meta <- sc_meta %>%
  rename(cellType = MERFISH.cell.type.annotation)
sc_meta$sampleInfo = "sample1"
CARD_obj = createCARDObject(
	sc_count = sc_count,
	sc_meta = sc_meta,
	spatial_count = spatial_count,
	spatial_location = spatial_location,
	ct.varname = "cellType",
	ct.select = unique(sc_meta$cellType),
	sample.varname = "sampleInfo",
	minCountGene = 0,
	minCountSpot = 0)
CARD_obj = CARD_deconvolution(CARD_object = CARD_obj)
write.csv(CARD_obj@Proportion_CARD, "/maiziezhou_lab2/yunfei/Projects/Benchmark_ST_cell_type_annotation_nbme/label_transfer/CARD/0503_F4_C_output/Proportion_0503_F4_C_CARD.csv", quote = FALSE)
#------------------
for (k in 1:17) {
  ids_k <- selected_0503[seq_len(k)]   # first k elements
    total_data <- subset(seurat_obj, 
                    subset = Section.ID %in% ids_k)
	per_section_spatial <- subset(seurat_obj, 
                        subset = Section.ID == '0503_F4_C')   
	spatial_count <- per_section_spatial@assays$originalexp$data
	meta <- per_section_spatial[[]]
	centers <- meta[, c("center_x", "center_y"), drop = FALSE]
	spatial_location <- cbind(cell_id = rownames(centers),
                 setNames(centers, c("x", "y")))
	rownames(spatial_location) <- NULL
	spatial_location <- tibble::column_to_rownames(spatial_location, var = "cell_id")
	sc_count <- total_data@assays$originalexp$data
	sc_meta <- total_data@meta.data
	sc_meta <- sc_meta %>%
  	rename(cellType = MERFISH.cell.type.annotation)
	sc_meta$sampleInfo = "sample1"
	CARD_obj = createCARDObject(
	sc_count = sc_count,
	sc_meta = sc_meta,
	spatial_count = spatial_count,
	spatial_location = spatial_location,
	ct.varname = "cellType",
	ct.select = unique(sc_meta$cellType),
	sample.varname = "sampleInfo",
	minCountGene = 0,
	minCountSpot = 0)
	CARD_obj = CARD_deconvolution(CARD_object = CARD_obj)
	base_out = '/maiziezhou_lab2/yunfei/Projects/Benchmark_ST_cell_type_annotation_nbme/label_transfer/CARD/0503_F4_C_output'
	 # create path 
	series_dir <- file.path(base_out, paste0("series_", k))
  	dir.create(series_dir, showWarnings = FALSE, recursive = TRUE)
  	out_csv_A <- file.path(series_dir, "CARD_predictions.csv")
	write.csv(CARD_obj@Proportion_CARD, file = out_csv_A, quote = FALSE)
}