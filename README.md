# Benchmarking cell type annotation in spatial transcriptomics

Code for the paper "Benchmarking cell type annotation in spatial transcriptomics: resolving cellular hierarchies,
biological fidelity, and dynamic cell states".

Status: the revised paper is under review; the code in `runner/` is the runner of the revision.

## Repository layout

- `runner/`: the benchmark runner that made the method predictions of the revised paper for the settings it
  defines, with one adapter and one method file per method.
- `docs/`: the documentation of the runner: installation, datasets, running, settings, one page per method, and
  which runs make each figure. Start at [docs/index.md](docs/index.md).
- `Analysis/`: the scripts and notebooks of the figures of the first preprint.
- One folder per method (`BANKSY/`, `CARD/`, ..., `Tangram/`; scANVI is in `scVI/`): the original scripts of the
  published runs, the runs behind the first preprint. Each [method page](docs/methods/index.md) names the
  scripts its adapter follows.
- `support_files/`: an ssGSEA script (`geneEnrichment.R`) and two Reactome pathway-score tables used in
  `Analysis/` (`Figure6b.r`, `Supplemental2.ipynb`).

## Hardware

Linux x86-64 with conda. Ten of the methods need an NVIDIA GPU; on `lymph_s4_s19` Tangram needs about 80 GiB of
GPU memory and the scGPT method file asks for 40 GiB. The largest RAM needs are Tangram on a kidney section
(285-493 GiB) and GraphST on the lymph node (over 200 GiB), both on the CPU. The method pages give the measured
time and memory of each method.

## Datasets

Numbered as in the first preprint:

* [Dataset 1](https://doi.org/10.5281/zenodo.18039571): MERFISH mouse spinal cord
* [Dataset 2](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE158380): snRNA-seq atlas of the mouse spinal cord
* [Dataset 3](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE251926): Open-ST human metastatic lymph node
* [Dataset 4](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE269719): Xenium mouse kidney, injury and repair
* [Dataset 5](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139107): snRNA-seq mouse kidney, injury and repair
* [Dataset 6](https://db.cngb.org/stomics/artista): Stereo-seq axolotl telencephalon (ARTISTA)

The cross-platform settings of the revised paper also use Xenium mouse spinal cord data. Its availability and the
files the runner expects for every dataset are described in [docs/datasets.md](docs/datasets.md).

## The benchmark runner

`runner/run.py` runs one method on one benchmark setting (a reference and a query) with one parameter variant and
one seed. It builds the same standard inputs for every method, keeps the true labels where no method can read them,
starts each method in its own environment through an adapter, measures run time and memory, checks the outputs, and
records the parameters, code, environment and input checksums of every run.

Check the installation first. The test suite runs dummy methods on small synthetic inputs and needs no data
(see [Installation](docs/installation.md#check-the-installation)):

```bash
cd /path/to/Benchmark_ST_cell_type_annotation
conda env create -p /path/to/conda/envs/runner -f runner/env_runner.yml
cp runner/site.example.yaml runner/site.yaml        # then set your paths
export RUNNER_PY=/path/to/conda/envs/runner/bin/python
bash runner/tests/run_tests.sh --no-gpu
```

Quick start on real data. This needs the dataset files ([Datasets](docs/datasets.md)) and the method's
environment ([Installation](docs/installation.md)):

```bash
cd /path/to/Benchmark_ST_cell_type_annotation
PY=/path/to/conda/envs/runner/bin/python
$PY runner/inputs/export_inputs.py --setting kidney_Hour4L --out-root /path/to/benchmark_work/inputs --truth-root /path/to/benchmark_work/truth
$PY runner/run.py --method TACCO --setting kidney_Hour4L --seed 0
```

Documentation:

- [Overview](docs/index.md)
- [Installation](docs/installation.md): the runner environment, method environments, R, checkpoints, `site.yaml`
- [Datasets](docs/datasets.md): data sources, the standard inputs, truth isolation
- [Running the benchmark](docs/running.md): commands, options, job lists, outputs, timing runs, tests
- [Settings](docs/settings.md): every reference -> query setting and its role in the paper
- [Methods](docs/methods/index.md): one page per method
- [Reproducing the figures and tables](docs/reproducibility.md)
- [Third-party files](docs/third_party.md)
- The runner's contract: [runner/README.md](runner/README.md) and [runner/SPEC.md](runner/SPEC.md)

## Methods

| Method | Type | Spatial coordinates | GPU | Page |
|---|---|---|---|---|
| BANKSY | reference-free clustering | Yes | no | [BANKSY](docs/methods/BANKSY.md) |
| CARD | reference-based | Yes | no | [CARD](docs/methods/CARD.md) |
| cell2location | reference-based | No | yes | [cell2location](docs/methods/cell2location.md) |
| DestVI | reference-based | No | yes | [DestVI](docs/methods/DestVI.md) |
| GraphST | reference-based | Yes | yes (lymph node on the CPU) | [GraphST](docs/methods/GraphST.md) |
| Nicheformer | reference-based (foundation model) | No | yes | [Nicheformer](docs/methods/Nicheformer.md) |
| RCTD | reference-based | No | no | [RCTD](docs/methods/RCTD.md) |
| scANVI | reference-based | No | yes | [scANVI](docs/methods/scANVI.md) |
| scCello | reference-based (foundation model) | No | yes | [scCello](docs/methods/scCello.md) |
| scGPT | reference-based (foundation model) | No | yes | [scGPT](docs/methods/scGPT.md) |
| Seurat | reference-based | No | no | [Seurat](docs/methods/Seurat.md) |
| SingleR | reference-based | No | no | [SingleR](docs/methods/SingleR.md) |
| SpaGCN | reference-free clustering | Yes | no | [SpaGCN](docs/methods/SpaGCN.md) |
| SpatialDWLS | reference-based | No | no | [SpatialDWLS](docs/methods/SpatialDWLS.md) |
| Spatial-ID | reference-based | Yes | yes | [Spatial-ID](docs/methods/SpatialID.md) |
| SPOTlight | reference-based | No | no | [SPOTlight](docs/methods/SPOTlight.md) |
| STdeconvolve | reference-free topics | No | no | [STdeconvolve](docs/methods/STdeconvolve.md) |
| SToFM | reference-based (foundation model) | Yes | yes | [SToFM](docs/methods/SToFM.md) |
| TACCO | reference-based | No | no | [TACCO](docs/methods/TACCO.md) |
| Tangram | reference-based | No | yes | [Tangram](docs/methods/Tangram.md) |

The full index, with outputs, environments, seeds and variants, is [docs/methods/index.md](docs/methods/index.md).

## Figures of the first preprint

The scripts and notebooks in `Analysis/` made the figures of the first preprint:

* Main figures: [Figure 2](Analysis/Label_transfer_Figure2.R), [Figure 3](Analysis/Mouse_Figure3.ipynb),
  [Figure 4a](Analysis/Figure4a.r), [Figure 4b](Analysis/Figure4b.ipynb), [Figure 4c](Analysis/Figure4c.r),
  [Figure 5a](Analysis/Figure5a.ipynb), [Figure 5b](Analysis/Figure5b.ipynb),
  [Figure 5c, 5d and 6a](Analysis/Figure5d.ipynb),
  [Figure 6b](Analysis/Figure6b.r), [Figure 6c](Analysis/Figure6C.ipynb), [Figure 7a](Analysis/Figure7a.ipynb),
  [Figure 7b](Analysis/Figure7b.ipynb), [Figure 7c and 7d](Analysis/Figure7c_7d.ipynb),
  [Figure 8](Analysis/Figure8.ipynb), [Figure 9](Analysis/Figure9.ipynb)
* Supplementary figures: [Figure S1](Analysis/Supplemental1.r), [Figure S2](Analysis/Supplemental2.ipynb),
  [Figure S3](Analysis/Supplemental3.ipynb)
* Other files: [MouseMetricsCompute_AndFigure1a.ipynb](Analysis/MouseMetricsCompute_AndFigure1a.ipynb) holds the
  ECS and average silhouette width (ASW) functions and a plot of ECS against reference size;
  [Figure3d_Figure4a.ipynb](Analysis/Figure3d_Figure4a.ipynb) is an earlier copy of `Figure5d.ipynb` with the
  same code.

For the revised paper, [docs/reproducibility.md](docs/reproducibility.md) lists the settings, methods and runs
behind each figure and table.

## Results

The results of the first preprint are on [Zenodo](https://zenodo.org/records/20720105). The input files of the
revised benchmark are described in [docs/datasets.md](docs/datasets.md#getting-the-input-files).

## Cite this work

Y. Zhu, Y. Hu, M. B. Xie, H. Qin, Z. J. Szul, D. M. Young, W. Yuan, Q. Wang, Y. H. Liu, S. Meltzer,
X. M. Zhou. Benchmarking cell type annotation in spatial transcriptomics: resolving cellular hierarchies,
biological fidelity, and dynamic cell states. [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.06.16.732716v1)
(2026).
