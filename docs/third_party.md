# Third-party files shipped with the runner

This page has two tables. The first lists the small files in `runner/data/` that some adapters read at run time:
they are part of this repository, and the table gives the source and licence of each. The second lists the method
code trees as they were run, which are not part of this repository.

| Folder | Content | Source | Licence |
|---|---|---|---|
| `runner/data/SpatialID/` | Spatial-ID 1.0.4: the wheel and its unpacked source | Spatial-ID (STOmics) | MIT; the licence text is in `spatialid_1.0.4/LICENSE` |
| `runner/data/SToFM/` | `token_dictionary.pkl`, `gene_name_id_dict.pkl`, `gene_median_dictionary.pkl`, the gene tokenizer files of SToFM (the Geneformer 0.0.1 dictionaries that the SToFM repository bundles in `geneformer_001/`) | SToFM (PharMolix), https://github.com/PharMolix/SToFM, commit 2354d57 | MIT; the licence text is in `LICENSE` |
| `runner/data/Nicheformer/` | `gene_map_symbol_to_ensembl.tsv`, a gene symbol to Ensembl ID map for the lymph node genes (16,451 genes), rebuilt for this benchmark | made for this benchmark; used with Nicheformer (Theis lab), https://github.com/theislab/nicheformer | this repository's licence; Nicheformer is BSD-3-Clause |
| `runner/data/scCello/data/token_vocabulary/` | `token_dictionary.pkl`, `gene_median_dictionary.pkl`, `vocab_id2name.csv` | scCello, https://github.com/DeepGraphLearning/scCello | unclear: no licence file in the upstream repository (checked 2026-12-21) |

The scCello adapter checks these three files by md5 and stops if they differ from the pinned values in
`runner/methods/scCello.yaml`.

## Method code that is not included

Four adapters import a method code tree as it was used in the benchmark runs. Each tree is upstream code plus
the scripts and edits of the original runs (scCello, SToFM, Spatial-ID) or a `return_attn` patch (scGPT). The
SToFM tree also holds the checkpoint folder `ckpt/`, and the Spatial-ID tree a compiled trainer. Whether these
trees can be redistributed as they were run is unclear, so they are not in this repository; `site.yaml` points
to them under `repos:`. This page will be updated if this is clarified. GraphST is different: its runs use the
official GraphST 1.1.1 code (`repos.graphst_code`), whose files the adapter checks by sha256 against the PyPI
release.

| Method | `site.yaml` key | Code tree (from the method file) | Redistribution |
|---|---|---|---|
| scCello | `repos.sccello_reported` | the scCello code tree of the published runs; the adapter checks its files by sha256 | unclear |
| SToFM | `repos.stofm` | SToFM at 2354d57 with the original scripts' edits, its `geneformer_001` copy and `ckpt/`; checked by sha256 | unclear |
| Spatial-ID | `repos.spatialid_code`, `repos.spatialid_trainer_pyc` | the Spatial-ID tree of the original scripts and its compiled trainer | unclear |
| scGPT | `repos.scgpt` | scgpt 0.2.4 at 0cd3c73 with a `return_attn` patch | unclear |

Software that the methods install from their own sources (conda or pip packages, R packages, model
checkpoints) is not redistributed here. See the method pages for versions and sources.
