# Datasets

The benchmark uses seven public datasets. The runner never gives them to a method directly. The
exporter `runner/inputs/export_inputs.py` first cuts each benchmark setting (one reference and one query) out of
them and writes a standard input folder per setting; the true labels of the query go to a separate folder that
no method can see.

## Sources

The exporter reads one file (or folder) per key of the `datasets:` block. The keys and the expected file names are
listed in `runner/settings/_datasets.yaml`. Put your own paths under `datasets:` in `runner/site.yaml`; a key you
leave out there is taken from `_datasets.yaml`.

| Dataset | Public record | `datasets:` key and file | Counts used | Label used |
|---|---|---|---|---|
| MERFISH mouse spinal cord (Wang et al. 2026). 146,621 cells x 500 genes in six imaging batches; the benchmark uses batch 0503 (18 sections of mice F3, F4, F5, M4, M5; 41,267 cells) and batch 0415 (17 sections of mice F1, F2, M1, M2, M3; 32,462 cells) | [Zenodo 10.5281/zenodo.18039571](https://doi.org/10.5281/zenodo.18039571) | `merfish_0718`: `MERFISH_spinal_cord_resolved_0718.h5ad` | `X` (uint32 integer counts) | `MERFISH cell type annotation` (60 types) |
| Harmonised snRNA-seq atlas of the postnatal mouse spinal cord (Russ et al. 2021), six studies, 52,623 nuclei | [GEO GSE158380](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE158380) | `snrna_atlas`: `obj_integrated_sc_nucleus.h5ad` | `X` (integer counts stored as CSC float64) | `final_cluster_assignment` (84 clusters: 15 non-neuronal, 69 neuronal) |
| Open-ST human metastatic lymph node (Schott et al. 2024), 19 serial sections | [GEO GSE251926](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE251926) | `lymph_openst_3d`: `GSE251926_metastatic_lymph_node_3d.h5ad` | `layers['raw']` (`X` is log-normalised) | `annotation` (includes an `unknown` class for unannotated cells) |
| Xenium mouse kidney, ischaemia-reperfusion injury and repair (Xuanyuan et al. 2025): 12 sections, left and right kidney at Sham, 4 h, 12 h, day 2, day 14 and week 6 | [GEO GSE269719](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE269719) | `kidney_xenium_dir`: a folder with `time_<stage><L or R>.h5ad`, e.g. `time_Hour4L.h5ad` | `raw.X` (int32; `X` is normalised) | `celltype_plot` (20 types) |
| snRNA-seq of the same injury and repair time course (Kirita et al. 2020), pooled over the six time points, 126,578 nuclei | [GEO GSE139107](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139107) | `kidney_snrna_pooled`: `snRNA_cleaned.h5ad` | `layers['counts']` (dense float32 integer counts, equal to its `X`) | `name`, recoded from 26 to 20 types (below) |
| Stereo-seq axolotl telencephalon (Wei et al. 2022, ARTISTA): development stages and 5 days post-injury (DPI) regeneration | [ARTISTA](https://db.cngb.org/stomics/artista) | `axolotl_development`: `Development.h5ad`; `axolotl_regeneration_5dpi`: `5DPIs.h5ad` (three sections of one animal) | `layers['counts']` (`X` is log-normalised) | `Annotation` |
| Xenium mouse spinal cord (Cano Gomez et al. 2026), paired with the MERFISH data for the cross-platform settings | see below | `merfish_pool_pair`, `pool_xenium_pair` | `X` (int32, 143 shared genes) | `L2_class` (27 harmonised neuronal classes) |

### Getting the input files

The data are available from the public records in the table. The exporter expects the h5ad files named in the third
column, with the count layers and label columns given there. These prepared files are not distributed with this
repository. For the prepared files, or for details on how they were made from the public records, contact Yunfei Hu
(hyunfei@wustl.edu). The Methods section of the paper describes each dataset, its annotation and the label
harmonisation.

A few details the exporter relies on:

- MERFISH sections are named `<imaging batch>_<mouse>_<axial level>`, for example `0503_F4_C` (C cervical,
  T thoracic, L lumbar, S sacral). The coordinates are `obsm['spatial']`, equal to obs `center_x`/`center_y`.
- The kidney snRNA-seq names are recoded to the 20 types of the Xenium annotation: MTAL, CTAL1, CTAL2 to TAL;
  DCT-CNT to CNT; EC1, EC2 to EC; PC1, PC2 to PC; NewPT1 to Inj_PT; NewPT2 to FR_PT; Mø and Tcell to Immune.
  This is the same recoding as in the original scripts `Tangram/kidney_Tangram.py` and `SingleR/SingleR_Kidney.r`. The original name stays in
  the reference obs column `name`. At evaluation, predicted DTL-ATL is read as DTL and Per as Per-SMC, and true
  Glom-EC as EC.
- Copies of the kidney Xenium files can differ in size between servers. Every input manifest records the name,
  md5 and size of each source file, so compare them before you mix results exported from two copies.
- The axolotl gene names in the source files are composite strings with spaces, `|` and `_`, which Seurat
  rewrites. The inputs use the unique AMEX IDs of `var['Gene']` instead and keep the original string in
  `var['source_var_name']`.
- `nb_working_copy` is optional: it points to a copy of the original result tables, used only to check that each
  query holds the same cells as the published run. The check is skipped when the path does not exist.

### The cross-platform Xenium data

The settings in `runner/settings/pool.yaml` and `runner/settings/pool_cardsec.yaml` pair the MERFISH data with a
Xenium spinal cord dataset. They read two pre-built files (`merfish_pool_pair`, `pool_xenium_pair`): neurons
only, the 143 genes shared by both panels, integer counts, the 27 harmonised classes in `L2_class`, and
per-section offset coordinates. The scripts that built them are in `runner/tools/pool/` (see its README); the
two files and the class map are not part of this repository (contact as above).

The Xenium sections are public in the Brain Image Library: "Xenium data of mouse rostro-caudal spinal cord", Pool
and Cano Gomez (2026), https://doi.org/10.35077/g.1196. The record holds 16 slides (Runs 1-8, two slides each)
with a 480-gene panel. The neuron annotations come from Cano-Gomez et al. (2026), bioRxiv,
https://doi.org/10.64898/2026.06.11.731752. The 27 classes shared with MERFISH were matched by experts for this
benchmark (see the Methods of the paper).

## From datasets to standard inputs

Each settings file in `runner/settings/` (one per dataset family) says which sections form the reference and the
query, which count layer and which label column to take. The exporter turns every setting into one folder:

```
<inputs_root>/<setting_id>/                  what a method sees
  ref.h5ad    -> ../_shared/refs/<ref_id>/ref.h5ad   (each reference is written once and linked)
  query.h5ad  shared_genes.txt  manifest.json
  mtx/        the same counts as Matrix Market files, for the R adapters
  smoke/      the same files for a small subset (at most 2,000 reference and 500 query cells)
  val.h5ad    only for settings with a labelled validation block (validation_ref:)
<truth_root>/<setting_id>/                   evaluation only
  query_truth.csv  [label_map.json]  truth_manifest.json
```

- Both h5ad files hold raw integer counts in `X` (CSR, int32), whatever layer the source keeps them in. Each
  adapter normalises inside, as its method's documentation prescribes.
- `ref.h5ad` has the reference label in `obs['cell_type']`. `query.h5ad` has no label column and no column
  derived from the annotation (clusters, regions, niches are dropped), only `orig_id`, `section`, a few
  non-annotation fields and `obsm['spatial']`.
- Cell IDs are globally unique. Axolotl IDs, which repeat across sections in the source, get a prefix
  (`regen_rep3_CELL.3`); the original ID is always in `obs['orig_id']`.
- `shared_genes.txt` lists the query genes that are also reference genes; reference-based adapters subset to it.
- `manifest.json` records the md5 and size of every file, the sources by file name, md5 and size, and the checks
  the exporter ran. The runner verifies it before every job.

Build the inputs with the runner environment:

```bash
PY=/path/to/conda/envs/runner/bin/python
$PY runner/inputs/export_inputs.py --list                      # every setting the settings files define
$PY runner/inputs/export_inputs.py --all --dry-run \
    --out-root /path/to/benchmark_work/inputs --truth-root /path/to/benchmark_work/truth
$PY runner/inputs/export_inputs.py --setting kidney_Hour4L \
    --out-root /path/to/benchmark_work/inputs --truth-root /path/to/benchmark_work/truth
$PY runner/inputs/verify_inputs.py --setting kidney_Hour4L --md5 \
    --out-root /path/to/benchmark_work/inputs --truth-root /path/to/benchmark_work/truth
```

Without `--out-root`, the exporter writes to `derived/inputs/` next to `runner/`, so pass the same folders as
`paths.inputs_root` and `paths.truth_root` in `site.yaml`. The export is idempotent: settings that are up to date
are skipped. `verify_inputs.py` re-reads random cells from the source files by a separate code path and checks
the counts, labels, coordinates, the Matrix Market files and the truth isolation. The settings of
`pool_cardsec.yaml` go into their own inputs and truth roots (see [Settings](settings.md#pool_cardsecyaml)).
More detail on the input format is in [`runner/inputs/README.md`](../runner/inputs/README.md).

## Truth isolation

The true labels of the query cells are written to a separate truth folder (`paths.truth_root`), never into the
input folder, and adapters never see that folder. Only evaluation code reads it, through
`runner/common/truth.py`. The source datasets are kept away from the methods too, because their obs columns hold
the truth of every query cell: no input manifest names a source path or a source label column.

The runner enforces this before every job:

- it rejects an input folder that holds a truth file, a truth-derived manifest field, a link into the truth folder
  or a manifest that locates a source dataset, and a query with a label-like column;
- it scans the adapter code it is about to run (`adapters/`, `adapters/_lib/`, `common/` without `truth.py`) for
  truth file names and for the configured dataset paths and file names;
- it rejects job parameters and method `env_vars` that contain a dataset path or the truth root;
- it removes `RUNNER_SITE` from the adapter's environment, and the job record the adapter can read does not name
  `site.yaml` until the adapter has exited.

A rejected job ends with exit code 4 (`REJECTED`) before any run folder is created. These checks stop accidental
access. They are not a sandbox: the adapter runs as the same user, so code that assembles a path from pieces could
still reach the truth folder, so adapter code needs a review for that.
