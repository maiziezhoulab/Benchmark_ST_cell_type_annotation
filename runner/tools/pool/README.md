# Building the cross-platform source files (MERFISH and Pool Xenium)

The settings in `runner/settings/pool.yaml` and `runner/settings/pool_cardsec.yaml` read two pre-built files,
`merfish_pool_pair.h5ad` and `pool_xenium_pair.h5ad` (dataset keys `merfish_pool_pair` and `pool_xenium_pair`,
see [docs/datasets.md](../../../docs/datasets.md)). The scripts in this folder made them. The data files and the
class map are not part of the repository.

## Inputs

- MERFISH mouse spinal cord: `MERFISH_spinal_cord_resolved_0718.h5ad` from
  [Zenodo 10.5281/zenodo.18039571](https://doi.org/10.5281/zenodo.18039571). Batches 0415 and 0503 are used.
- Xenium mouse spinal cord: the sections are public in the Brain Image Library, "Xenium data of mouse
  rostro-caudal spinal cord", Pool and Cano Gomez (2026), https://doi.org/10.35077/g.1196. The scripts read the
  annotated Seurat objects of the three neuron classes (`Glut_Xenium_v26.rds`, `GABA_Xenium_v9.rds`,
  `Chol_Xenium_v6.rds`, about 19 to 27 GB of memory each when loaded) and their exported metadata
  (`metadata_{glut,GABA,chol}_xenium.csv`). These carry the neuron annotations of Cano-Gomez et al. (2026),
  bioRxiv, https://doi.org/10.64898/2026.06.11.731752, and were provided by the dataset's authors.
- The class map: an expert dictionary (JSON, version 1.2) that links MERFISH neuronal types to Pool groups. It is
  not distributed. `pool_map_builder.py` checks its sha256 (`--expect-sha256`).

For the prepared files or the class map, see the contact in [docs/datasets.md](../../../docs/datasets.md).

## Scripts, in the order they ran

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `pool_xenium_inspect_seurat.R <rds> <dir>/<obj>_xenium summary` (sources `pool_xenium_summarise_types.R`) | one Seurat object | gene list per assay, per-neuron_type and per-group detection tables |
| 2 | `pool_xenium_shared_counts.R <rds> <dir>/<obj> <shared genes>` | one Seurat object | per-cell table: labels, section, slide, counts on the 143 shared genes |
| 3 | `pool_xenium_evidence.py --rdir <dir> --merfish-h5ad ... --pool-metadata-dir ... --out-dir <ev>` | outputs of steps 1-2, MERFISH h5ad, exported metadata | shared-gene list, Pool neuron_type list, section table, MERFISH type list (`label_map_pool_xenium_PROPOSAL.csv`), descriptive tables |
| 4 | `pool_map_builder.py` | dictionary JSON, MERFISH type list, Pool neuron_type list | `label_map_pool_xenium.csv`: 27 L2 classes, 5 L1 classes |
| 5 | `pool_split_draw.py merfish-table` | MERFISH h5ad, shared-gene list | per-cell MERFISH table of batches 0415 and 0503 |
| 6 | `pool_split_draw.py freeze` | map, per-cell tables of step 2, section table, MERFISH table | `pool_xenium_split.csv` (side and drawn flag per section), `pool_xenium_dup_recount.tsv` |
| 7 | `pool_xenium_export_drawn.R <rds> <split.csv> <dir>/<obj> <shared genes>` | one Seurat object, split | counts and metadata of the drawn sections |
| 8 | `pool_build_sources.py` | map, split, recount, exports of step 7, MERFISH h5ad | the two h5ad files, per-section offset tables, `build_report.json` |
| 9 | `make_settings_pool_cardsec.py <pool.yaml> <folder of step 8> <out.yaml>` | `pool.yaml`, offset tables | `pool_cardsec.yaml` (CARD on one query section at a time) |

`<obj>` is `glut`, `gaba` or `chol`. Run each script with `--help` (Python) or read its header (R) for all
options; the defaults are the values used for the paper (at least 1 count on the shared genes, run units with
R2 and R3 joined, side A holding 40% to 60% of the scored cells, draw seed 20260927, grid layout with 1,000 um
gaps). Step 2 needs the 143-gene list that step 3 writes (the sorted intersection of the MERFISH genes and the
Xenium RNA features), and step 3 reads the tables of step 2; on a first run, write that list before step 2.

The R scripts ran with R 4.4.3, Seurat 5.3.0 and SeuratObject 5.2.0; the Python scripts need numpy, pandas,
scipy, h5py, anndata and PyYAML.

## Optional guard

`pool_map_builder.py`, `pool_split_draw.py` and `pool_build_sources.py` read four environment variables. All
unset (the default) means no guard. When `POOL_DATA_ROOT` is set, a run of `pool_split_draw.py freeze` or
`pool_build_sources.py` on inputs under that folder needs `--freeze`, the map in `POOL_FROZEN_DIR` (written there
by `pool_map_builder.py --freeze`), and a file `POOL_PLAN_REGISTRY` that contains the sha256 of the analysis plan
`POOL_PLAN_FILE`. `POOL_FROZEN_DIR` alone makes the scripts refuse to write into that folder without `--freeze`.
Set all four or none.

## Check of these copies

The scripts here differ from the ones that built the files of the paper in comments, in the wording of messages
and notes, and in how paths are given (command-line arguments and the variables above instead of fixed paths).
Rerun from these copies on the same inputs, steps 1 to 9 gave the same outputs: the tables, split and exports
byte for byte, the map apart from the wording of its `note` column (the gzipped
CSV files after decompression), in both h5ad files the same `X`, `obs`, `obs_names`, `var_names` and `obsm`, and
the same settings in `pool_cardsec.yaml` apart from the `description` text.
