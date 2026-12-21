# Third-party files shipped with the runner

`runner/data/` holds a few files from other projects that some adapters read at run time. Each file comes from
the source listed below and keeps its original licence.

| Folder | Content | Source | Licence |
|---|---|---|---|
| `runner/data/SpatialID/` | Spatial-ID 1.0.4: the wheel and its unpacked source | Spatial-ID (STOmics) | MIT; the licence text is in `spatialid_1.0.4/LICENSE` |
| `runner/data/SToFM/` | `token_dictionary.pkl`, `gene_name_id_dict.pkl`, `gene_median_dictionary.pkl`, the gene tokenizer files of SToFM | SToFM (PharMolix), https://github.com/PharMolix/SToFM | MIT |
| `runner/data/Nicheformer/` | `gene_map_symbol_to_ensembl.tsv`, a gene symbol to Ensembl ID map for the lymph node genes (16,451 genes), rebuilt for this benchmark | made for this benchmark; used with Nicheformer (Theis lab), https://github.com/theislab/nicheformer | this repository's licence; Nicheformer is BSD-3-Clause |
| `runner/data/scCello/data/token_vocabulary/` | `token_dictionary.pkl`, `gene_median_dictionary.pkl`, `vocab_id2name.csv` | scCello, https://github.com/DeepGraphLearning/scCello | unclear: no licence file in the upstream repository (checked 2026-12-21) |

The scCello adapter checks these three files by md5 and stops if they differ from the pinned values in
`runner/methods/scCello.yaml`.

## Method code that is not included

Four adapters import a method code tree as it was used in the benchmark runs. These trees are not in this
repository; `site.yaml` points to them under `repos:`. Their redistribution terms are unclear. This page will be
updated if they are clarified. GraphST is different: its runs use the official GraphST 1.1.1 code
(`repos.graphst_code`), whose files the adapter checks by sha256 against the PyPI release.

| Method | `site.yaml` key | Code tree (from the method file) | Redistribution |
|---|---|---|---|
| scCello | `repos.sccello_reported` | the scCello code tree of the published runs; the adapter checks its files by sha256 | unclear |
| SToFM | `repos.stofm` | SToFM at 2354d57 with the original scripts' edits, its `geneformer_001` copy and `ckpt/`; checked by sha256 | unclear |
| Spatial-ID | `repos.spatialid_code`, `repos.spatialid_trainer_pyc` | the Spatial-ID tree of the original scripts and its compiled trainer | unclear |
| scGPT | `repos.scgpt` | scgpt 0.2.4 at 0cd3c73 with a `return_attn` patch | unclear |

Software that the methods install from their own sources (conda or pip packages, R packages, model
checkpoints) is not redistributed here. See the method pages for versions and sources.
