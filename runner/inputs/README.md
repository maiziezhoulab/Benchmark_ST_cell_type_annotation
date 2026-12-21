# Standard inputs (`<inputs_root>/<setting_id>/`)

Built by `runner/inputs/export_inputs.py` from the family files `runner/settings/<family>.yaml` (`merfish`,
`snrna`, `pool`, `pool_cardsec`, `lymph`, `kidney`, `axolotl`), following the contract in `runner/SPEC.md`
("Standard inputs", "Settings", "Truth isolation"). The input dirs hold no truth and nothing that locates the
labelled source datasets: the exporter writes the query truth, the evaluation label map, every truth-derived field
and the source records (source paths, source label and section columns) to the truth tree `<paths.truth_root>/`,
which only evaluation code reads (`runner/common/truth.py`). `runner/inputs/verify_inputs.py` re-derives random
cells from the source files by an independent code path and checks them, the MTX export and the truth isolation.

The user guide to the datasets is [`docs/datasets.md`](../../docs/datasets.md); the settings and their roles in the
paper are in [`docs/settings.md`](../../docs/settings.md).

## Build

```bash
PY=/path/to/conda/envs/runner/bin/python                           # the runner env (see "Environment")
cd /path/to/Benchmark_ST_cell_type_annotation                      # the folder that holds runner/
OUT="--out-root /path/to/benchmark_work/inputs --truth-root /path/to/benchmark_work/truth"
$PY runner/inputs/export_inputs.py --list                          # the settings the family files define
$PY runner/inputs/export_inputs.py --all --dry-run $OUT            # up to date / truth move / rebuild per setting; writes nothing
$PY runner/inputs/export_inputs.py --all $OUT                      # everything (see pool_cardsec below)
$PY runner/inputs/export_inputs.py --setting kidney_Hour4L $OUT    # one setting (repeatable)
$PY runner/inputs/export_inputs.py --all --family merfish $OUT     # one family (repeatable)
$PY runner/inputs/export_inputs.py --all --smoke-only $OUT         # only the smoke/ subsets (reads only the sampled rows)
$PY runner/inputs/verify_inputs.py [--setting ID] [--md5] [--n 300] [--no-mtx] $OUT   # independent check -> <out-root>/_verify.tsv
```

- Output roots. Without `--out-root` the inputs go to `derived/inputs/` in the folder that holds `runner/`. Give
  the same folder as `paths.inputs_root` in `site.yaml`. `--truth-root DIR` sets the truth tree; its default is
  site.yaml `paths.truth_root` (read by `runner/common/truth.py`, from `$RUNNER_SITE` or `runner/site.yaml`). With
  a non-default `--out-root X` and no `--truth-root`, the truth goes to `X/../truth` if X is named `inputs`, else
  to `X_truth`, so a scratch export never touches the real truth tree.
- `pool_cardsec.yaml` defines the same reference ids as `pool.yaml` and goes into its own roots: export it with
  `--all --family pool_cardsec --out-root <work>/inputs_pool_cardsec --truth-root <work>/truth_pool_cardsec`, and
  the other families with `--family`, because `--all` alone includes it. Runs then pass `--inputs-root
  <work>/inputs_pool_cardsec`.
- Idempotent. Each setting and each shared reference stores a build key (resolved config + the exporter's data id
  `DATA_EXPORTER_ID` + source size/mtime + smoke rule). Up-to-date items are skipped; `--force` rebuilds.
  `DATA_EXPORTER_ID` is pinned to the sha256 of the exporter version whose data files the current one reproduces
  byte for byte, so an edit that changes only the layout (truth location, source records, manifest fields) does
  not rebuild anything. Set it to the new sha256 of `export_inputs.py` whenever an edit can change a data file;
  everything is then rebuilt on the next run.
- Atomic. A setting is written to `<out-root>/.<id>.tmp/`, `manifest.json` last, then swapped in. Its truth is
  written to the truth tree first, `truth_manifest.json` last.
- Source md5s are cached in `<truth_root>/_export_cache/source_md5.json` (keyed by path, size, mtime). The cache
  names the source files, so it is on the evaluation side. Older exporter versions kept it in
  `<out-root>/_cache/`; a real (not `--dry-run`) export reads that file as a fallback, merges it and removes it.
- `<out-root>/_summary.tsv`: one row per built setting (sizes, check status; no truth-derived column).
  `<truth_root>/_summary.tsv`: the truth facts per setting (truth types, reference-absent types, published outputs
  that do not match).

## Layouts of the input tree

The current layout is 3 (`manifest.json` `layout.version: 3`): no evaluation data and no source locator in the
input tree. Earlier versions of the exporter wrote two other layouts, and the exporter migrates both in place:

- Layout 1 kept `query_truth.csv`, `label_map.json`, the manifest's `evaluation` block and the smoke manifest's
  `query_truth_type_counts` inside the input dirs. Migration copies the truth (and label map) to the truth tree
  and writes `truth_manifest.json` with `migrated` (source dir, old manifest md5, time); checks the md5s of the
  copies against the old input manifest (a mismatch fails that setting before its manifest is touched, and the
  export exits 1); rewrites the input `manifest.json` without the evaluation fields, with `layout.migrated`
  (`data_files_unchanged: true`); and after `--grace-s` seconds (default 30) removes the old truth files from the
  input dirs. The wait is there because a runner that read the old manifest just before may still stat them.
- Layout 2 had the truth on the truth side but still named the labelled source datasets: every input manifest
  listed the absolute path of its query's source file (whose obs holds the truth of every query cell), `ref.source`
  gave the label and section columns, and the shared `ref_manifest.json` files (reachable through the `ref.h5ad`
  symlink) and the source-md5 cache held the same paths. A probe adapter that followed
  these paths labelled 1,408 of 1,477 query cells of `dev_s54_s44` correctly. Migration 2 -> 3 touches no data or
  truth file: it adds `source_records` to each `truth_manifest.json` (with a `migrations` entry), then rewrites
  `manifest.json` (`layout.migrated_to_3`). A layout-2 reference gets its `ref_sources.json` first, then its
  `ref_manifest.json` is rewritten; the recomputed source records must equal the stored ones, else the export
  stops. Finally the source-md5 cache is moved out of the inputs root.

New builds and migrations use the same functions (`split_truth`, which calls `split_sources`), so they give the
same input manifest. In layout 3 the adapter-visible manifests keep only:
- `sources`: `{name, md5, size, role}` (the file name, no path; md5 and size for the cross-machine check below);
- `settings_file`: `{sha256}`;
- `ref` without `source`, `query` without `source`, no `dataset_roots_from`.

The rest is in `truth_manifest.json` `source_records` (`sources` with paths, `ref_source`, `query_source`,
`dataset_roots_from`, `settings_file`) and in `<truth_root>/_shared/refs/<ref_id>/ref_sources.json` (`source`,
`sources` with paths).

- `--dry-run` prints per setting `up to date`, `up to date; would move the truth out of N input dir(s)`, `would
  move the source records out of N input manifest(s)` or `WOULD REBUILD`, per reference `would move its source
  records out of ref_manifest.json`, then the totals; it writes nothing.
- A setting whose truth tree is missing or belongs to another `query.h5ad` (md5 in `truth_manifest.json`
  `input.query_h5ad_md5`) is rebuilt from the sources.
- The runner rejects (rc 4) an input dir still in layout 1 or 2, or any input dir with a truth file, a
  truth-derived manifest field, a source locator or a link into the truth root. Re-export it; the exporter
  migrates it.
- Code that reads the truth must use `runner/common/truth.py` (`truth_path(id, smoke=False)`,
  `truth_manifest(id)["evaluation"]`, `label_map_path(id)`).

## Rebuild on another machine

Only the dataset roots change. Put the keys of `runner/settings/_datasets.yaml` under `datasets:` in
`runner/site.yaml` with that machine's paths (site.yaml wins per key; missing keys fall back to
`_datasets.yaml`), then run `--all`. The exporter reads `datasets:` from `runner/site.yaml` itself (not from
`$RUNNER_SITE`), and takes the paths literally: write absolute paths, not `${...}` placeholders. Set
`paths.truth_root` (or pass `--truth-root`) for the truth tree. Keys:

| key | file | used by |
|---|---|---|
| `merfish_0718` | `MERFISH_spinal_cord_resolved_0718.h5ad` | merfish, snrna (query) |
| `snrna_atlas` | `obj_integrated_sc_nucleus.h5ad` | snrna (ref) |
| `kidney_snrna_pooled` | `snRNA_cleaned.h5ad` | kidney (ref) |
| `kidney_xenium_dir` | a folder with the files `time_<tp><side>.h5ad` | kidney (query) |
| `lymph_openst_3d` | `GSE251926_metastatic_lymph_node_3d.h5ad` | lymph |
| `axolotl_development` | `Development.h5ad` | axolotl (dev) |
| `axolotl_regeneration_5dpi` | `5DPIs.h5ad` | axolotl (regen) |
| `merfish_pool_pair`, `pool_xenium_pair` | the pre-built cross-platform pair (`merfish_pool_pair.h5ad`, `pool_xenium_pair.h5ad`) | pool, pool_cardsec |
| `nb_working_copy` | a copy of the published result tables | only the checks against the published outputs (skipped if absent) |

Every manifest records the name, md5 and size of each source file (layout 3: no path). Compare them before
mixing results from two machines: two copies of the kidney Xenium files on different servers differed in size,
so inputs exported from a different copy get different md5s, and `runner/manifest.py verify` catches the
mismatch. The md5s of the 12 Xenium files used for the paper are in `<inputs_root>/kidney_*/manifest.json` ->
`sources` (by file name); the paths they were read from are in `<truth_root>/kidney_*/truth_manifest.json` ->
`source_records.sources`.

Paths inside the input dirs are relative (shared references are relative symlinks), so a whole inputs tree can
also be copied with `rsync -a` / `tar` (keeps the links). In layout 3 it holds no truth and no manifest names a
source file or a source label column, so the setting dirs and `_shared/refs/` can be shipped as they are (a
layout-2 tree must be migrated first, and the runner rejects it anyway). Ship the settings and `_shared/refs/`,
not the whole root: `_logs/`, `_summary.tsv` and `_verify.tsv` are not inputs. A machine that only runs jobs needs
no truth tree.

## Environment

The exporter was run with python 3.11.16, anndata 0.12.19, h5py 3.16.0, numpy 2.4.6, scipy 1.17.1, pandas 2.3.3
and PyYAML 6.0.3. The runner env (`runner/env_runner.yml`) has the same packages and works as well.
`runner/manifest.py` is imported for the manifest format, and `runner/common/truth.py` for the truth root. The h5ad
files were test-read with anndata 0.8.0, 0.9.2 and 0.12; the MTX files with R `Matrix::readMM(gzfile(...))`.

## What a setting directory contains

```
<inputs_root>/<setting_id>/                             (adapter-visible; no truth)
  ref.h5ad  -> ../_shared/refs/<ref_id>/ref.h5ad        (symlink: every reference is written once)
  query.h5ad  shared_genes.txt  manifest.json
  mtx/ ref_{counts.mtx.gz,genes.tsv,cells.tsv,obs.csv} -> shared ref   query_{counts.mtx.gz,genes.tsv,cells.tsv,obs.csv}
  [val.h5ad -> ../_shared/refs/<validation ref_id>/ref.h5ad]   only settings with `validation_ref:` (see below)
  smoke/ the same files for the smoke subset, with its own manifest.json (ref files -> _shared/refs/<ref_id>/smoke/)
<inputs_root>/_shared/refs/<ref_id>/
  ref.h5ad  ref_genes.txt  ref_manifest.json  mtx/ref_*  smoke/ref.h5ad  smoke/mtx/ref_*
<truth_root>/<setting_id>/                              (evaluation side only)
  query_truth.csv  [label_map.json]  truth_manifest.json
  smoke/ the same for the smoke subset
<truth_root>/_shared/refs/<ref_id>/ref_sources.json     the reference's source files (paths) and columns
<truth_root>/_export_cache/source_md5.json              the exporter's source-md5 cache
```

- `X` (both files): raw counts, CSR, dtype int32, sorted indices, no explicit zeros. Taken from the layer the
  source keeps counts in: MERFISH `X` (uint32), atlas `X` (CSC float64), kidney snRNA `layers['counts']` (dense
  float32; identical to its `X`), Xenium `raw.X` (int32; `X` is normalised), lymph node `layers['raw']`, axolotl
  `layers['counts']` (their `X` is log-normalised), the cross-platform pair `X` (int32). Every value is checked to
  be a non-negative integer; the export stops otherwise. Adapters cast to float if the method needs it.
- `ref.h5ad` obs: `cell_type` (the reference label, see "Things adapter authors must know"), `orig_id`, `section`
  (spatial references), plus metadata (MERFISH `Mouse ID`, `Axial level`, `Gender`; atlas `dataset`, `age`,
  `tech`, `orig.ident`, `final_coarse_types`; kidney `name` (label before recoding), `time`, `orig.ident`, `rep`).
  `obsm['spatial']` for spatial references (lymph node also `obsm['spatial_3d_aligned']`).
- `query.h5ad` obs: `orig_id`, `section` (MERFISH also `Mouse ID`, `Axial level`) and nothing else: no truth and
  no annotation-derived column (MERFISH clusters/regions/laminae, kidney `region`/`CN`, axolotl
  `seurat_clusters`/`spatial_leiden*`/`inj_*`/`D_V` are all dropped). `obsm['spatial']`.
- Cell IDs (`obs_names`, `cells.tsv`, `query_truth.csv`): the source obs_names where these are already globally
  unique (MERFISH, atlas, kidney `Hour4L_123`, lymph `19_184`); axolotl IDs (`CELL.<n>`, repeated across sections)
  become `<tag>_<orig_id>`, e.g. `regen_rep3_CELL.3`, `dev_s44_CELL.1`. The original ID is always in
  `obs['orig_id']` (join key for old outputs). Reference and query IDs are disjoint, so concatenating them never
  needs `make.unique`. Never rename them in an adapter.
- `query_truth.csv` (truth tree, not the input dir): `cell_id,truth`, same order as `query.h5ad`; truth = the
  source label, unmapped (MERFISH `MERFISH cell type annotation`, Xenium `celltype_plot`, lymph `annotation` =
  `original_clusters`, axolotl `Annotation`, cross-platform pair `L2_class`). Lymph keeps `unknown`.
- `shared_genes.txt`: query genes (in query order) that are also reference genes.
- `label_map.json` (truth tree; snRNA settings only): the MERFISH class -> atlas clusters map of the original RCTD
  snRNA runs, kept as `runner/settings/maps/snrna_to_merfish_mapping_merged.json` (md5 b2eeb2b2…), for
  evaluation.
- MTX: Matrix Market `coordinate integer general`, genes (rows) x cells (columns) like 10x / Seurat `ReadMtx`; row
  order = `*_genes.tsv`, column order = `*_cells.tsv` (one name per line, no header); `*_obs.csv` = `cell_id` +
  the obs columns above + `x`,`y` when spatial. Deterministic gzip.
- `manifest.json`: the `runner/manifest.py` schema (`schema`, `setting_id`, `created`, `exporter` {script, sha256,
  data_id}, `n`, `sources` [{name, md5, size, role}], `files` {relpath: {md5, size, path?}}; shared files carry
  `path` = where they live), plus provenance: `ref` (ref_id, sections, type counts), `query` (sections, cells, obs
  columns), `checks`, `status`, `warnings`, `build_key`, `settings_file` {sha256}, and `layout` (`version: 3`;
  `migrated` / `migrated_to_3` for migrated dirs). No truth-derived field (no `evaluation`, no truth type counts,
  no `n.query_truth_types`, no label-map source) and no source locator (no source path, no `ref.source` /
  `query.source`, no `dataset_roots_from`, no settings-file path).
- `ref_manifest.json` (shared reference): build key, files, type counts, sections, counts check, smoke subset,
  `sources` [{name, md5, size}], `layout` (version 3). No `source` block and no path.
- `truth_manifest.json` (truth tree): `files` (md5 of `query_truth.csv`, `label_map.json`), `input` (the input dir
  and the md5 of the `query.h5ad` the truth belongs to), `evaluation` (truth type counts, reference-absent types and
  rule, label map / harmonisation / placeholder types), `n.query_truth_types`, the truth checks (below), the
  label-map `sources`, `source_records` (the source files with paths, `ref_source`, `query_source`,
  `dataset_roots_from`, `settings_file`), `migrated` if moved from layout 1, `migrations` (layout 3). The smoke one
  has `smoke.query_truth_type_counts`.
- smoke/: reference at most 2,000 cells stratified by `cell_type` with at least 5 per type where the type has them
  (else all of its cells), query at most 500 cells at random (seed 0). The smoke subset has all genes.

## Labelled validation block (`validation_ref:`)

A setting may name a second shared reference as `validation_ref: <ref_id>` in its family file. The exporter then
builds that reference like any other (`_shared/refs/<ref_id>/`, with `drop_types`, smoke subset and
`ref_sources.json` on the truth side) and links its `ref.h5ad` into the setting as `val.h5ad` (the smoke level
links the reference's smoke subset). Nothing else changes: `ref.h5ad`, `query.h5ad`, `shared_genes.txt` and the
truth are what the same setting without `validation_ref` would get. There is no MTX copy of the block.

- What it is: reference-side labelled data (cells of another labelled section, the schema of `ref.h5ad`, obs
  `cell_type`), for model selection and early stopping only. It is not query truth, not training data, and never a
  query. `load_inputs()` does not read it; an adapter that uses it (only when its variant asks for it) locates it
  with `resolve_input(input_dir, "val.h5ad")` and reads it with anndata.
- Hard export checks (`manifest.json` `checks.validation_block`): IDs unique and disjoint from the reference and
  the query; no section shared with the query; its types within the reference types; its genes = the reference
  genes (same order).
- Manifest: `validation` {file, role, ref_id, shared_dir, description, sections, n_cells, n_types, type_counts,
  build_key}, `n.val_cells`, and the source file role `ref+query+validation`. Its source record (label and section
  columns, selection, `drop_types`) is in `truth_manifest.json` `source_records.validation_source`.
- `verify_inputs.py` re-derives sampled `val.h5ad` cells from the source (counts, label, coordinates, per-section
  counts after `drop_types`), repeats the checks above on both levels, and checks the manifest block.
- Build keys: only a setting with `validation_ref` gets the extra key (`validation_ref_build_key`), so the
  settings without one are not rebuilt (`DATA_EXPORTER_ID` unchanged: no existing data file changes).
- Only user: `lymph_s6v7_s19_nounk` (reference section 6 without `unknown`, `val.h5ad` = section 7 without
  `unknown`, query section 19), used by the foundation models' `*_valblock` variants (train on 6, validate on 7,
  test on 19). Its `ref.h5ad`, query and truth are those of `lymph_s6_s19_nounk`.

## Checks written to the manifests (`checks`)

In the input `manifest.json`:
`ref_/query_counts_integer_nonneg` (dtype, min, max, nnz, zero-count cells/genes); `ref_ids_unique`,
`query_ids_unique`, `ref_query_ids_disjoint`, `query_orig_ids_unique`; `query_no_truth_column` (pass and the query
obs columns only); `query_spatial_present`; `shared_genes` (count and the query genes missing from the
reference); `ref_type_sizes` (types with < 5 / < 2 cells); `reported_outputs_summary` (numbers of files and
matches, query cells, row counts seen).

In `truth_manifest.json` (evaluation side):
`query_no_truth_column` in full (no label column, and no column that predicts the truth with ≥ 95% purity);
`truth_complete`; `reported_outputs`: for every published output file of the same configuration (the files
listed under `reported_outputs:` in the settings files, read from `nb_working_copy`), rows, IDs matching the
query's `orig_id`, missing and extra IDs, status `match` / `subset` / `MISMATCH`; and
`reported_outputs_not_matching`.

The export stops if an ID, count, gene or truth-leak check fails; the other checks are reported
(`status: warnings`).

## Independent check (`verify_inputs.py`)

For each setting (or `--setting ID ...`), with `--n` random cells per side (default 300):
- Manifests: both levels (full and `smoke/`) against their `manifest.json`, by size, or by md5 with `--md5`.
- Truth isolation: no evaluation file, truth-derived field or source locator in either level or in the linked
  shared `ref_manifest.json`, and no configured dataset path in any of them (`manifest.truth_free_problems`). The
  truth tree has `truth_manifest.json`, its files match their md5s, it was exported for this `query.h5ad` (md5),
  and its `source_records.sources` equal the input manifest's `sources` (name, md5, size, role).
- Against the sources, by a different code path from the exporter (anndata `read_elem` for obs, direct h5py row
  reads for counts): counts per gene, the reference label (after the source `label_map`), the query truth, the
  coordinates, and the per-section cell counts of the selection.
- The MTX export (what the R adapters read), against the h5ad (skip with `--no-mtx`):
  - `*_genes.tsv` / `*_cells.tsv` = var_names / obs_names, in order (`io.R`'s `coord_perm` check needs
    `query_cells.tsv` in `query.h5ad` order; checked for `smoke/` too);
  - `*_obs.csv` `cell_id` order, ref `cell_type`, and `x,y` = `obsm['spatial']`;
  - the Matrix Market header (`coordinate integer general`, genes x cells, nnz = lines);
  - the counts of the sampled cells (the whole file is streamed; a shared reference is checked once).
- Also: truth order/IDs = `query.h5ad` (both levels), and `shared_genes.txt` = ref genes ∩ query genes.

It writes `<out-root>/_verify.tsv` (with `--setting`, only those rows are replaced; the others are kept) and exits
1 if anything disagrees. `--out-root` / `--truth-root` check another tree (default: as the exporter). On a test
copy of `dev_s54_s44` it flagged a truth file put back into the input dir, and two swapped lines of
`mtx/query_cells.tsv` (rc 1).

## Settings

96 settings in the families other than `pool_cardsec` (whose 68 per-section settings are listed in
[`docs/settings.md`](../../docs/settings.md)). `n_ref_types` = reference `cell_type` classes; `n_truth_types` =
classes in the query truth; reference-absent = truth types without a reference counterpart and their cells (rule
in `truth_manifest.json` `evaluation.reference_absent`; four or more types are summarised as a count); last
column = published output files of the same configuration whose cell set equals the query (see item 12 below;
`-` = no published output of that configuration). The truth columns are evaluation facts; they are in
`<truth_root>/_summary.tsv`, not in the inputs. `unknown` (lymph node)
and `(unmatched)` (cross-platform pair) are placeholders: those cells stay in the query and are left out of the
scores, so drop `placeholder_types` before any analysis of reference-absent cells.

| setting_id | reference (`_shared/refs/`) | n_ref | n_query | n_shared_genes | n_ref_types | n_truth_types | reference-absent truth | published outputs matching |
|---|---|---:|---:|---:|---:|---:|---|---|
| `merfish_F4C_k17` | `mer0503_excl_F4C` | 34,665 | 6,602 | 500 | 60 | 59 | 0 | 17/17 |
| `merfish_b0415_F3_C` | `mer0415_all` | 32,462 | 5,102 | 500 | 60 | 58 | 0 | - |
| `merfish_b0415_F3_T` | `mer0415_all` | 32,462 | 1,602 | 500 | 60 | 59 | 0 | - |
| `merfish_b0415_F4_C` | `mer0415_all` | 32,462 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_b0415_F4_T` | `mer0415_all` | 32,462 | 1,648 | 500 | 60 | 59 | 0 | - |
| `merfish_b0415_F5_C` | `mer0415_all` | 32,462 | 2,947 | 500 | 60 | 56 | 0 | - |
| `merfish_b0415_F5_T` | `mer0415_all` | 32,462 | 1,927 | 500 | 60 | 57 | 0 | - |
| `merfish_b0415_M4_C` | `mer0415_all` | 32,462 | 3,916 | 500 | 60 | 56 | 0 | - |
| `merfish_b0415_M4_T` | `mer0415_all` | 32,462 | 1,869 | 500 | 60 | 57 | 0 | - |
| `merfish_b0415_M5_C` | `mer0415_all` | 32,462 | 3,871 | 500 | 60 | 58 | 0 | - |
| `merfish_b0415_M5_T` | `mer0415_all` | 32,462 | 1,123 | 500 | 60 | 58 | 0 | - |
| `merfish_lomo_F3_C` | `mer0503_excl_F3` | 31,265 | 5,102 | 500 | 60 | 58 | 0 | - |
| `merfish_lomo_F3_T` | `mer0503_excl_F3` | 31,265 | 1,602 | 500 | 60 | 59 | 0 | - |
| `merfish_lomo_F4_C` | `mer0503_excl_F4` | 32,760 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_lomo_F4_T` | `mer0503_excl_F4` | 32,760 | 1,648 | 500 | 60 | 59 | 0 | - |
| `merfish_lomo_F5_C` | `mer0503_excl_F5` | 33,941 | 2,947 | 500 | 60 | 56 | 0 | - |
| `merfish_lomo_F5_T` | `mer0503_excl_F5` | 33,941 | 1,927 | 500 | 60 | 57 | 0 | - |
| `merfish_lomo_M4_C` | `mer0503_excl_M4` | 31,729 | 3,916 | 500 | 60 | 56 | 0 | - |
| `merfish_lomo_M4_T` | `mer0503_excl_M4` | 31,729 | 1,869 | 500 | 60 | 57 | 0 | - |
| `merfish_lomo_M5_C` | `mer0503_excl_M5` | 35,373 | 3,871 | 500 | 60 | 58 | 0 | - |
| `merfish_lomo_M5_T` | `mer0503_excl_M5` | 35,373 | 1,123 | 500 | 60 | 58 | 0 | - |
| `merfish_lto_F4_C_gammaMN` | `mer0503_excl_F4_minus_gammaMN` | 32,519 | 6,602 | 500 | 59 | 59 | `gamma motoneuron` 34 | - |
| `merfish_lto_F4_C_microglia` | `mer0503_excl_F4_minus_microglia` | 32,357 | 6,602 | 500 | 59 | 59 | `microglia` 118 | - |
| `merfish_lto_F4_C_oligo1` | `mer0503_excl_F4_minus_oligo1` | 31,551 | 6,602 | 500 | 59 | 59 | `oligodendrocyte-1` 126 | - |
| `merfish_series_k1` | `merfish_series_k1__ref` | 1,927 | 6,602 | 500 | 57 | 59 | `VH-in-Chat` 1; `meninges-2` 73; `meninges-3` 7 | - |
| `merfish_series_k2` | `merfish_series_k2__ref` | 4,874 | 6,602 | 500 | 59 | 59 | `VH-in-Chat` 1 | - |
| `merfish_series_k3` | `merfish_series_k3__ref` | 6,173 | 6,602 | 500 | 59 | 59 | `VH-in-Chat` 1 | - |
| `merfish_series_k4` | `merfish_series_k4__ref` | 7,326 | 6,602 | 500 | 59 | 59 | `VH-in-Chat` 1 | - |
| `merfish_series_k5` | `merfish_series_k5__ref` | 9,195 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k6` | `merfish_series_k6__ref` | 13,111 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k7` | `merfish_series_k7__ref` | 15,790 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k8` | `merfish_series_k8__ref` | 16,864 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k9` | `merfish_series_k9__ref` | 18,466 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k10` | `merfish_series_k10__ref` | 23,568 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k11` | `merfish_series_k11__ref` | 25,468 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k12` | `merfish_series_k12__ref` | 26,866 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k13` | `merfish_series_k13__ref` | 27,989 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k14` | `merfish_series_k14__ref` | 31,860 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k15` | `merfish_series_k15__ref` | 32,760 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k16` | `merfish_series_k16__ref` | 34,408 | 6,602 | 500 | 60 | 59 | 0 | - |
| `merfish_series_k17` | `merfish_series_k17__ref` | 34,665 | 6,602 | 500 | 60 | 59 | 0 | - |
| `snrna_F4C` | `atlas_all` | 52,623 | 6,602 | 432 | 84 | 59 | 11 types / 268 cells | 13/13 |
| `snrna_lomo_F3_C` | `atlas_all` | 52,623 | 5,102 | 432 | 84 | 58 | 11 types / 271 cells | - |
| `snrna_lomo_F3_T` | `atlas_all` | 52,623 | 1,602 | 432 | 84 | 59 | 10 types / 127 cells | - |
| `snrna_lomo_F4_C` | `atlas_all` | 52,623 | 6,602 | 432 | 84 | 59 | 11 types / 268 cells | - |
| `snrna_lomo_F4_T` | `atlas_all` | 52,623 | 1,648 | 432 | 84 | 59 | 11 types / 78 cells | - |
| `snrna_lomo_F5_C` | `atlas_all` | 52,623 | 2,947 | 432 | 84 | 56 | 11 types / 145 cells | - |
| `snrna_lomo_F5_T` | `atlas_all` | 52,623 | 1,927 | 432 | 84 | 57 | 10 types / 90 cells | - |
| `snrna_lomo_M4_C` | `atlas_all` | 52,623 | 3,916 | 432 | 84 | 56 | 10 types / 178 cells | - |
| `snrna_lomo_M4_T` | `atlas_all` | 52,623 | 1,869 | 432 | 84 | 57 | 10 types / 117 cells | - |
| `snrna_lomo_M5_C` | `atlas_all` | 52,623 | 3,871 | 432 | 84 | 58 | 11 types / 156 cells | - |
| `snrna_lomo_M5_T` | `atlas_all` | 52,623 | 1,123 | 432 | 84 | 58 | 10 types / 43 cells | - |
| `snrna_ls_F3_L` | `atlas_all` | 52,623 | 1,900 | 432 | 84 | 57 | 11 types / 57 cells | - |
| `snrna_ls_F3_S` | `atlas_all` | 52,623 | 1,398 | 432 | 84 | 52 | 9 types / 84 cells | - |
| `snrna_ls_F4_S` | `atlas_all` | 52,623 | 257 | 432 | 84 | 28 | `DH-in-Npy2r` 1; `MV-ex-Shox2` 5; `beta motoneuron` 1 | - |
| `snrna_ls_F5_L` | `atlas_all` | 52,623 | 1,299 | 432 | 84 | 50 | 8 types / 95 cells | - |
| `snrna_ls_F5_S` | `atlas_all` | 52,623 | 1,153 | 432 | 84 | 49 | 8 types / 82 cells | - |
| `snrna_ls_M4_L` | `atlas_all` | 52,623 | 2,679 | 432 | 84 | 58 | 11 types / 128 cells | - |
| `snrna_ls_M4_S` | `atlas_all` | 52,623 | 1,074 | 432 | 84 | 54 | 10 types / 68 cells | - |
| `snrna_ls_M5_S` | `atlas_all` | 52,623 | 900 | 432 | 84 | 52 | 9 types / 40 cells | - |
| `snrnaadult_F4C` | `atlas_sathyamurthy` | 19,549 | 6,602 | 432 | 82 | 59 | 12 types / 282 cells | - |
| `pool_merA_merB` | `pool_merA` | 8,359 | 15,049 | 143 | 27 | 28 | `(unmatched)` 3,976 | - |
| `pool_merA_xenB` | `pool_merA` | 8,359 | 19,544 | 143 | 27 | 28 | `(unmatched)` 7,409 | - |
| `pool_xenA_merB` | `pool_xenA` | 9,693 | 15,049 | 143 | 27 | 28 | `(unmatched)` 3,976 | - |
| `pool_xenA_xenB` | `pool_xenA` | 9,693 | 19,544 | 143 | 27 | 28 | `(unmatched)` 7,409 | - |
| `lymph_s2_s19_nounk` | `lymph_s2_nounk` | 47,833 | 39,167 | 28,943 | 14 | 15 | `unknown` 5,095 | - |
| `lymph_s4_s19` | `lymph_s4` | 77,868 | 39,167 | 28,943 | 17 | 15 | 0 | - |
| `lymph_s6_s7_nounk` | `lymph_s6_nounk` | 33,394 | 27,542 | 28,943 | 14 | 15 | `unknown` 1,544 | - |
| `lymph_s6_s11_nounk` | `lymph_s6_nounk` | 33,394 | 67,206 | 28,943 | 14 | 15 | `unknown` 6,658 | - |
| `lymph_s6_s19` | `lymph_s6` | 38,555 | 39,167 | 28,943 | 15 | 15 | 0 | 25/25 |
| `lymph_s6_s19_nounk` | `lymph_s6_nounk` | 33,394 | 39,167 | 28,943 | 14 | 15 | `unknown` 5,095 | 25/25 |
| `lymph_s6_s26_nounk` | `lymph_s6_nounk` | 33,394 | 82,583 | 28,943 | 14 | 16 | `Dendritic_cells` 1; `unknown` 8,918 | - |
| `lymph_s6_s36_nounk` | `lymph_s6_nounk` | 33,394 | 40,692 | 28,943 | 14 | 15 | `unknown` 4,909 | - |
| `lymph_s6v7_s19_nounk` | `lymph_s6_nounk` | 33,394 | 39,167 | 28,943 | 14 | 15 | `unknown` 5,095 | 25/25 |
| `lymph_s36_s19_nounk` | `lymph_s36_nounk` | 35,783 | 39,167 | 28,943 | 14 | 15 | `unknown` 5,095 | - |
| `kidney_Day2L` | `kidney_pooled` | 126,578 | 115,165 | 296 | 20 | 20 | 0 | 14/16 |
| `kidney_Day2R` | `kidney_pooled` | 126,578 | 109,245 | 296 | 20 | 20 | 0 | 14/16 |
| `kidney_Day14L` | `kidney_pooled` | 126,578 | 131,182 | 296 | 20 | 20 | 0 | 13/16 |
| `kidney_Day14R` | `kidney_pooled` | 126,578 | 116,408 | 296 | 20 | 20 | 0 | 14/16 |
| `kidney_Hour4L` | `kidney_pooled` | 126,578 | 103,460 | 296 | 20 | 20 | 0 | 14/16 |
| `kidney_Hour4R` | `kidney_pooled` | 126,578 | 114,476 | 296 | 20 | 20 | 0 | 14/16 |
| `kidney_Hour12L` | `kidney_pooled` | 126,578 | 105,779 | 296 | 20 | 20 | 0 | 13/16 |
| `kidney_Hour12R` | `kidney_pooled` | 126,578 | 109,900 | 296 | 20 | 20 | 0 | 14/16 |
| `kidney_ShamL` | `kidney_pooled` | 126,578 | 109,973 | 296 | 20 | 20 | 0 | 13/16 |
| `kidney_ShamR` | `kidney_pooled` | 126,578 | 85,880 | 296 | 20 | 20 | 0 | 13/16 |
| `kidney_Week6L` | `kidney_pooled` | 126,578 | 148,693 | 296 | 20 | 20 | 0 | 14/16 |
| `kidney_Week6R` | `kidney_pooled` | 126,578 | 124,754 | 296 | 20 | 20 | 0 | 14/16 |
| `dev_s44_s54` | `dev_stage44` | 1,477 | 2,929 | 12,704 | 9 | 16 | 8 types / 887 cells | - |
| `dev_s54_s44` | `dev_stage54` | 2,929 | 1,477 | 12,704 | 16 | 9 | `dNBL3` 69 | 17/17 |
| `dev_s57_s44` | `dev_stage57` | 4,410 | 1,477 | 12,704 | 17 | 9 | `dNBL3` 69 | - |
| `regen_lto_rep12_rep3_MCG` | `regen_rep1_rep2_minus_MCG` | 16,063 | 8,372 | 27,184 | 18 | 17 | `MCG` 164; `Oligo` 43; `ntng1IN` 363 | - |
| `regen_lto_rep12_rep3_scgnIN` | `regen_rep1_rep2_minus_scgnIN` | 14,542 | 8,372 | 27,184 | 18 | 17 | `Oligo` 43; `ntng1IN` 363; `scgnIN` 198 | - |
| `regen_lto_rep12_rep3_wntEGC` | `regen_rep1_rep2_minus_wntEGC` | 15,429 | 8,372 | 27,184 | 18 | 17 | `Oligo` 43; `ntng1IN` 363; `wntEGC` 268 | - |
| `regen_rep12_rep3` | `regen_rep1_rep2` | 16,284 | 8,372 | 27,184 | 19 | 17 | `Oligo` 43; `ntng1IN` 363 | 16/19 |
| `regen_rep13_rep2` | `regen_rep1_rep3` | 16,478 | 8,178 | 27,184 | 21 | 17 | 0 | - |
| `regen_rep23_rep1` | `regen_rep2_rep3` | 16,550 | 8,106 | 27,184 | 20 | 19 | `ribEGC` 314 | - |

Sizes: the shared references take 2.5 GB for the MERFISH, snRNA, kidney, lymph section 6 and axolotl settings
(kidney pooled 862 MB, atlas 543 MB, regeneration 361 MB, lymph 210 MB, adult atlas 190 MB, development 134 MB,
MERFISH 27-32 MB each). A setting dir holds 2-7 MB of its own files for MERFISH and snRNA, 67 MB for a kidney
section, 167 MB for the lymph node and 175 MB for regeneration. The whole inputs tree of the 96 settings is about
11 GB. Building 48 settings took about 5 min (peak RSS 2.7 GB); a rerun with nothing to do takes under a second.

## Things adapter authors must know

1. Reference label (`ref.h5ad` obs `cell_type`), as used by the published runs: MERFISH `MERFISH cell type
   annotation` (60 types); snRNA atlas `final_cluster_assignment` (84 clusters; 82 in the adult-only subset);
   kidney `name` recoded to 20 types (MTAL/CTAL1/CTAL2→TAL, DCT-CNT→CNT, EC1/EC2→EC, PC1/PC2→PC, NewPT1→Inj_PT,
   NewPT2→FR_PT, Mø/Tcell→Immune), identical for all 126,578 nuclei to the `celltype` column of the pooled
   RCTD/Seurat reference of the published runs and to the recoding hard-coded in the original scripts
   `Tangram/kidney_Tangram.py` and `SingleR/SingleR_Kidney.r`. The raw 26 `name`s are kept in obs `name`. Lymph
   node `annotation` (= `original_clusters`; includes `unknown`); axolotl `Annotation`; cross-platform pair
   `L2_class` (27 classes, `(unmatched)` dropped from the reference).
2. Predictions must be in the reference vocabulary. Evaluation-time mappings live on the evaluation side
   (`truth_manifest.json` `evaluation`, and `label_map.json`), never in the inputs, and adapters cannot see them:
   snRNA → MERFISH via `label_map.json`; kidney harmonisation (predicted DTL-ATL→DTL, Per→Per-SMC; true
   Glom-EC→EC); lymph `unknown` is a placeholder (true `unknown` cells stay in the query and are excluded from
   scoring; `evaluation.placeholder_types`).
3. Reference-absent truth (listed per setting in `truth_manifest.json` `evaluation.reference_absent`, in
   `<truth_root>/_summary.tsv` and in the table above): development dNBL3 (69 cells) in `dev_s54_s44`;
   regeneration Oligo (43) and ntng1IN (363) in `regen_rep12_rep3`; snRNA settings: the MERFISH classes without an
   atlas counterpart (11 classes / 268 cells for F4_C, leaving 6,334 scored cells; adult-only: 12 / 282 → 6,320,
   because DH-ex-Maf/Slc17a8 has no adult nucleus). MERFISH within-platform settings with the full reference:
   none, every reference has all 60 types (the smallest series references, k = 1 to 4, miss a few). Lymph-node
   `*_nounk` settings: true `unknown` (the placeholder; the reference has no `unknown`), e.g. 5,095 cells of
   section 19, and in `lymph_s6_s26_nounk` also `Dendritic_cells` (1 cell; a real type absent from section 6).
   Drop `placeholder_types` before any analysis of reference-absent cells.
4. Lymph-node `unknown`. The main setting `lymph_s4_s19` uses section 4 as the reference, the section the dataset
   authors annotated de novo, and keeps `unknown` (7,588 of 77,868 cells; 17 labels). The `*_nounk` settings use
   references without the placeholder class (`drop_types: [unknown]`, e.g. `lymph_s6_nounk` = section 6 minus
   its 5,161 `unknown` cells). `lymph_s6_s19` (5,161 `unknown` cells as a reference type) is the configuration of
   the published runs. `unknown` always stays in the query. All settings with query section 19 hold the same
   query data: their `query.h5ad` files differ only in `uns['nbme_inputs']['setting_id']`, and their
   `query_truth.csv` files are identical. For `lymph_s6_s19` and `lymph_s6_s19_nounk` the query MTX files differ
   only in the comment line naming the setting, and the references differ by exactly the 5,161 `unknown` cells.
   The replicate pairs are all `_nounk`: 2 → 19 and 36 → 19 (reference varied), 6 → 7, 11, 26, 36 (query rotated).
5. Cell IDs. Axolotl IDs are prefixed (`regen_rep3_CELL.3`); join old outputs on `obs['orig_id']`. Reading CSVs
   with pandas: numeric MERFISH IDs (`2787445900215100190`) become int64 with `index_col=0` even with `dtype=str`;
   read `pd.read_csv(f, dtype={"cell_id": str})` and then set the index. In R use `colClasses = "character"` /
   `check.names = FALSE`.
6. Axolotl genes are the AMEX IDs of the source `var['Gene']` (source names such as `FZD10 | AMEX60DD000016`
   contain spaces, `|` and `_`, which Seurat rewrites); the original string is in `var['source_var_name']` of the
   h5ad files. Other datasets' gene names have no `_`, `|` or spaces.
7. snRNA gene overlap is the plain symbol intersection used by the published runs: 432 of the 500 MERFISH genes
   (most of the 68 missing are clustered protocadherins). Three are present under older symbols (Ctgf/Ccn2,
   Nov/Ccn3, Fam19a4/Tafa4); `gene_rename` in `settings/snrna.yaml` would add them (not enabled).
8. Coordinates. `obsm['spatial']` = MERFISH `center_x/center_y`, Xenium `x_centroid/y_centroid` (checked equal),
   lymph 2-D Open-ST coordinates, axolotl `obsm['spatial']`, cross-platform pair per-section offset coordinates.
   For the 5-DPI regeneration file that is the layout the published spatial runs used (sections placed side by
   side, rotated), not obs `x_center/y_center`. Multi-section references keep per-section coordinate frames (use
   `obs['section']`).
9. All-zero genes exist in some inputs (e.g. lymph query 520, atlas 785, adult atlas 1,660, kidney pooled 119, a
   few MERFISH query genes); no cell has zero counts. Filter genes in the adapter if the method requires it, as
   its documentation prescribes.
10. Small types: the adult-only atlas has Excit-33 (1 nucleus) and Excit-37 (3); methods with a minimum
   cells-per-type (RCTD `CELL_MIN_INSTANCE`) will drop them. The series references for k = 1 to 9 also have
   types with fewer than 5 cells (listed in each manifest under `checks.ref_type_sizes`). All other references
   have at least 5 cells per type.
11. Duplicated configurations: `snrna_lomo_F4_C` has exactly the inputs of `snrna_F4C` (run it once), and
   `merfish_lomo_F4_C` has the same query as `merfish_F4C_k17` with a different reference.
12. Published outputs vs these queries. Every query has the cell set of the published configuration: MERFISH F4_C
   6,602 (17 of 17 files), snRNA F4_C 6,602 (13 of 13), lymph section 19 39,167 (25 of 25, foundation-model files
   after their known ID layouts), development 1,477 (17 of 17), regeneration 8,372, kidney = the full Xenium
   sections.
13. Kidney source files: the md5s of the files used for the paper are recorded in the kidney manifests
   (`sources`), e.g. `time_Hour4L.h5ad` 471bdf0a…, `snRNA_cleaned.h5ad` a43eb1b1…. Another copy of the files can
   give different md5s; compare before mixing results.
14. Reference-size series: the `series:` block of `settings/merfish.yaml` (an ordered section list and `ks`)
   expands to `merfish_series_k<k>`, with reference = the first k sections of that order
   (`select: {sections: [...], k: k}`; cells kept in that section order).
15. The truth is not yours to read, and neither are the source datasets. Adapters get only the input dir; no
   manifest in it names a source file. The runner rejects any input dir with truth or a source locator in it, and
   any adapter code or job parameter that names the truth, its location, or a configured source dataset (path or
   file name) (SPEC "Truth isolation").
