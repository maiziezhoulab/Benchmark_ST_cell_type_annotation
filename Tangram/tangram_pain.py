import tangram as tg
import scanpy as sc
import numpy as np
import pandas as pd
import os

# Input data
rna_path = '/maiziezhou_lab2/yuling/MERFISH_spinal_cord_resolved_0718.h5ad'
rna = sc.read_h5ad(rna_path)

# Get all slice IDs
unique_section = rna.obs['Section ID'].unique()
selected_0503 = [s for s in unique_section if s.startswith('0503')]
selected_0503_clean = [s for s in selected_0503 if s != "0503_nan_nan"]
selected_0503_1 = [s for s in selected_0503_clean if s != "0503_F4_C"]
# Output base path
outdir = "/maiziezhou_lab2/yunfei/Projects/Benchmark_ST_cell_type_annotation_nbme/label_transfer/Tangram/0503_F4_C_output"
os.makedirs(outdir, exist_ok=True)
query_data = rna[rna.obs['Section ID'] == '0503_F4_C'].copy()
# Loop: first 2, first 3, first 4, ...
for k in range(1, len(selected_0503_1)+1):
    subset_ids = selected_0503_1[:k]

    print(f"\n>>> Running Tangram for first {k} sections: {subset_ids}")

    # Subset total data for these slices
    total_data = rna[rna.obs['Section ID'].isin(subset_ids)].copy()
    print(total_data)
    reference_data = total_data

    # Preprocessing
    sc.pp.normalize_total(query_data)
    sc.pp.log1p(query_data)

    sc.pp.normalize_total(reference_data)
    sc.pp.log1p(reference_data)

    # Trim reference (Tangram is heavy on GPU/CPU memory)
    #reference_data = reference_data[:25000].copy()

    # Harmonize genes
    tg.pp_adatas(reference_data, query_data, genes=None)

    # Run Tangram mapping
    tg_map = tg.map_cells_to_space(
        reference_data,
        query_data,
        density_prior='uniform',
        device='cpu'   # GPU if enough VRAM
    )

    # Project cell type annotation (make sure this obs column exists!)
    tg.project_cell_annotations(
        adata_sp=query_data,
        adata_map=tg_map,
        annotation='MERFISH cell type annotation'
    )

    # Save results
    df = pd.DataFrame(query_data.obsm['tangram_ct_pred'], index=query_data.obs_names)
    outfile = os.path.join(outdir, f"tangram_first{k}_slices.csv")
    df.to_csv(outfile)

    print(f"Saved result: {outfile}")
