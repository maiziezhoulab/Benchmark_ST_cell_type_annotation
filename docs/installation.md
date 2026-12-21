# Installation

The runner itself needs one small Python environment. Each method runs in its own conda environment or R
library, which the runner starts by path. Nothing has to be installed into the runner environment for a method.

Paths, environment folders, R libraries, dataset files and model checkpoints are set in one file,
`runner/site.yaml` (see [site.yaml](#siteyaml) below). The method files in `runner/methods/` refer to them
through placeholders such as `${env_roots.rebuilt_envs}` or `${repos.scgpt}`, so a new machine only needs its
own `site.yaml`.

## The runner environment

Python 3.11 with psutil, PyYAML, numpy, scipy, pandas, h5py and anndata. The same environment runs
`runner/run.py`, the input exporter `runner/inputs/export_inputs.py`, the code store and the test suite.

```bash
# conda (the spec is runner/env_runner.yml)
conda env create -p /path/to/conda/envs/runner -f runner/env_runner.yml

# or pip, with the versions the runner was tested with (runner/requirements.txt)
python3.11 -m venv runner_venv
runner_venv/bin/pip install -r runner/requirements.txt
```

The tested versions are psutil 7.2.2, PyYAML 6.0.3, numpy 2.2.6, scipy 1.17.1, pandas 2.3.3, h5py 3.16.0 and
anndata 0.12.19. The exporter was also run with numpy 2.4.6.

The Python dummy method of the test suite (`runner/methods/_dummy.yaml`) runs in the conda environment
`${env_roots.rebuilt_envs}/runner`. To run the tests, create the runner environment with conda, in the folder you
give as `env_roots.rebuilt_envs`, under the name `runner`.

## Method environments

Each method file names its environment in `env:` (a conda prefix) and its interpreter. The site keys
`env_roots.producer_envs` and `env_roots.rebuilt_envs` are the folders that hold these environments.
`producer_envs` holds the environments of the original benchmark runs, used as they were; `rebuilt_envs` holds
environments that were rebuilt from records of the original ones, or newly built for the runner. One folder for
both is fine.

### Environments with an export in `runner/envs/`

Each export has three files: `<env>.yml` (conda env export), `<env>.explicit.txt` (`conda list --explicit`) and
`<env>.pip.txt` (`pip freeze`). The pip file names the extra index for the torch wheels in its header.

| Environment | Methods | Main versions |
|---|---|---|
| `c2l` | cell2location | cell2location 0.1.5, scvi-tools 1.3.3, pyro-ppl 1.9.1, torch 2.3.1+cu121, lightning 2.5.5 |
| `DestVI` | DestVI, scANVI | Python 3.9, scvi-tools 1.1.6.post2, torch 2.8.0 (CUDA 12.8), scanpy 1.10.3 |
| `env_ST` | SpaGCN (and the GPU dummy of the test suite) | Python 3.8.18, SpaGCN 1.2.7, torch 2.4.1, scanpy 1.9.8, scikit-learn 1.3.2, louvain 0.8.2, numba 0.58.1, igraph 0.11.6 |
| `GraphST` | GraphST | Python 3.8.20, torch 1.13.0+cu117, scanpy 1.9.8, anndata 0.9.2, numpy 1.22.4, scipy 1.10.1, scikit-learn 1.3.2, POT 0.9.5, scikit-misc 0.1.4 |
| `spatialid` | Spatial-ID (`--method SpatialID`) | Python 3.8.20, torch 1.8.0+cu111, torch-geometric 1.7.2 with torch-scatter 2.0.6, torch-sparse 0.6.9, torch-cluster 1.5.9, torch-spline-conv 1.2.1, scanpy 1.9.8, anndata 0.9.2, numpy 1.22.4, pandas 2.0.3, plus the CUDA 11.7 runtime and cuSPARSE libraries |

```bash
# conda part (linux-64), then the pip part without the "@ file://" lines
conda create -p /path/to/conda/envs/GraphST --file runner/envs/GraphST.explicit.txt
grep -v ' @ file://' runner/envs/GraphST.pip.txt > /tmp/GraphST.pip.txt
/path/to/conda/envs/GraphST/bin/pip install -r /tmp/GraphST.pip.txt \
    --extra-index-url https://download.pytorch.org/whl/cu117
```

The pip files of `GraphST`, `env_ST`, `DestVI` and `c2l` contain lines of the form `name @ file:///...`: packages
that conda installed, which `pip freeze` lists with the path of the machine where conda built them. Pip cannot
install from that path, and the conda part already installs these packages, so the `grep` above drops them.
`spatialid.pip.txt` has no such lines.

`<env>.yml` is the less platform-specific form. It also lists the pip packages, so `conda env create -f` needs
the same extra index (for example through `PIP_EXTRA_INDEX_URL`). The Spatial-ID pip file also needs the PyG wheel
page named in its header.

All five live under `env_roots.rebuilt_envs`. The job record stores the sha256 of these export files
(`job.json` `env.exports_sha256`).

### Environments without an export

For these, the method file gives the versions in `env_status`. Build an environment with the same versions and
the name in the first column, in the folder of its site key. The install commands follow the table.

| Environment (site key) | Methods | Versions |
|---|---|---|
| `r-gis` (`producer_envs`) | CARD | conda env with R 4.4.3 and OpenBLAS 0.3.30; the R packages come from `r_libs.r44` (below) |
| `loki_env` (`producer_envs`) | Tangram | Python 3.9.23, tangram_sc 1.0.4, torch 2.3.1 (CUDA 12.1), scanpy 1.10.3 |
| `TACCO_env` (`producer_envs`) | TACCO | tacco 0.4.0.post1, Python 3.13.7 |
| `scGPT` (`producer_envs`) | scGPT | Python 3.9.0, torch 2.1.2 (CUDA 12.1), scanpy 1.10.3, faiss-gpu 1.7.2, without flash-attn 1.x; scgpt 0.2.4 is imported from the code tree at `repos.scgpt` (not installed in the env) |
| `nicheformer_env` (`producer_envs`) | Nicheformer | Python 3.9.25, torch 2.8.0+cu128, pytorch-lightning 2.6.0, the `nicheformer` package installed in editable mode from the code tree at `repos.nicheformer` |
| `SToFM` (`producer_envs`) | SToFM | Python 3.10.19, torch 2.6.0+cu124, transformers 4.57.1, datasets 4.8.5, scanpy 1.11.5, anndata 0.11.4, numpy 2.2.6, scikit-learn 1.7.2 |
| `SToFM_overlay/site-packages` (`rebuilt_envs`) | SToFM | igraph 0.11.9, leidenalg 0.10.2 and texttable 1.7.0, installed with `pip install --no-deps --target`; the adapter appends this folder after the environment's own site-packages and checks its digest (`python_overlay_sha256` in the method file) |
| `scCello` (`rebuilt_envs`) | scCello | Python 3.12.2, torch 2.6.0+cu124, transformers 4.52.4, datasets 3.6.0, wandb 0.20.1 |
| `giotto-r44` (`rebuilt_envs`) | SpatialDWLS | R 4.4.3; Giotto 4.2.2, GiottoClass 0.4.10, GiottoUtils 0.2.5 and GiottoVisuals 0.2.13 installed from GitHub source at commits ce7c20c, fbc47b6, bf4fe69 and 5117780 (later commits of these versions need R 4.5 or newer) |
| `spotlight_bioc` (`rebuilt_envs`) | SPOTlight | conda-forge r-base 4.5.1 with Bioconductor 3.21: SPOTlight 1.12.2, scran 1.36.0, scuttle 1.18.0, SingleCellExperiment 1.30.1 |
| `STdeconvolve` (`rebuilt_envs`) | STdeconvolve | R 4.4.3; STdeconvolve 1.3.2 from GitHub JEFworks-Lab/STdeconvolve at 13b1953 (branch `package`; the last Bioconductor release is 1.8.0), topicmodels 0.2-17, slam, clue and scatterpie from conda-forge; the env also has peakRAM 1.0.2 from CRAN, which the adapter does not use |

The method pages in [methods/](methods/index.md) say for each method whether its environment is the one of the
published runs or a rebuild, and how closely the runner reproduces the published outputs in it.

If an environment sits somewhere else on your machine, set it in `site.yaml` instead of editing the method
file:

```yaml
method_overrides:
  DestVI: {env: /opt/conda/envs/DestVI}
```

#### Install commands for the Python environments

The commands below install the versions the benchmark ran with. These versions were read from the environments
themselves on 2026-12-21 (`pip list`, `conda list`). The commands have not been tested as a fresh install. They
pin the method, PyTorch and the packages that the method code imports; any other dependency gets the version pip
or conda picks. `ENVS` is the folder of the site key in the table (`env_roots.producer_envs` or
`env_roots.rebuilt_envs`). The R environments (`r-gis`, `giotto-r44`, `spotlight_bioc`, `STdeconvolve`) are
under [R](#r).

Tangram (`loki_env`). The PyPI wheel of torch 2.3.1 is the CUDA 12.1 build. scikit-misc provides the
`seurat_v3` gene selection of the original scripts.

```bash
ENVS=/path/to/conda/envs
conda create -p $ENVS/loki_env python=3.9.23
$ENVS/loki_env/bin/python -m pip install torch==2.3.1 tangram-sc==1.0.4 scanpy==1.10.3 anndata==0.10.9 \
    numpy==1.25.0 scipy==1.13.1 pandas==2.2.3 scikit-misc==0.2.0rc1
```

TACCO (`TACCO_env`). All of these come from conda-forge, as in the environment of the runs.

```bash
conda create -p $ENVS/TACCO_env -c conda-forge python=3.13.7 tacco=0.4.0.post1 scanpy=1.11.4 anndata=0.12.2 \
    numpy=2.3.3
```

scGPT (`scGPT`). The PyPI wheel of torch 2.1.2 is the CUDA 12.1 build. scgpt itself is not installed: the adapter
imports it from `repos.scgpt` (see [Code trees and checkpoints](#code-trees-and-checkpoints-of-the-foundation-models)).

```bash
conda create -p $ENVS/scGPT python=3.9.0
$ENVS/scGPT/bin/python -m pip install torch==2.1.2 torchtext==0.16.2 scanpy==1.10.3 anndata==0.10.8 \
    numpy==1.26.4 scipy==1.11.4 pandas==2.3.1 scikit-learn==1.6.1 scikit-misc==0.3.1 faiss-gpu==1.7.2 \
    datasets==2.21.0 ipython==8.18.1
```

Do not install flash-attn 1.x. With it, scgpt builds its `FlashMHA` attention layers, and the adapter stops
because it was checked only with PyTorch's `nn.TransformerEncoderLayer`. The environment of the runs has
flash-attn 2.5.7, which scgpt 0.2.4 does not load: it imports `flash_attn.flash_attention`, a module that exists
only in flash-attn 1.x.

Nicheformer (`nicheformer_env`). The PyPI wheel of torch 2.8.0 is the CUDA 12.8 build. The editable install and
`repos.nicheformer` are the same folder; the adapter puts its `src/` first on the import path and checks that
`nicheformer` is loaded from there. The other pins cover the packages Nicheformer imports and the dependencies in
its `pyproject.toml`, at the versions of the environment of the runs.

```bash
conda create -p $ENVS/nicheformer_env python=3.9.25
git clone https://github.com/theislab/nicheformer.git /path/to/nicheformer   # the folder of repos.nicheformer
git -C /path/to/nicheformer checkout 485cadb
$ENVS/nicheformer_env/bin/python -m pip install torch==2.8.0 torchvision==0.23.0
$ENVS/nicheformer_env/bin/python -m pip install -e /path/to/nicheformer pytorch-lightning==2.6.0 \
    torchmetrics==1.8.2 scanpy==1.10.3 anndata==0.10.9 numpy==1.26.4 pandas==1.5.3 squidpy==1.6.1 \
    pyensembl==2.3.13 merlin-core==23.8.0 merlin-dataloader==23.8.0 dask==2024.1.1 dask-cuda==24.2.0
```

SToFM (`SToFM` and `SToFM_overlay`). torch comes from the PyTorch index for CUDA 12.4. The Geneformer copy in the
SToFM tree (`geneformer_001/`) imports loompy, seaborn and statsmodels. The environment of the runs also holds
geneformer 0.1.0 (Hugging Face `ctheodoris/Geneformer`, commit 7ec90d6); the adapter does not use it, because it
imports `geneformer` from `geneformer_001/`. The environment has no rapids_singlecell or cupy.

```bash
conda create -p $ENVS/SToFM python=3.10.19
$ENVS/SToFM/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
$ENVS/SToFM/bin/python -m pip install transformers==4.57.1 datasets==4.8.5 accelerate==1.11.0 \
    scanpy==1.11.5 anndata==0.11.4 numpy==2.2.6 scikit-learn==1.7.2 loompy==3.0.8 seaborn==0.13.2 \
    statsmodels==0.14.6

# the overlay, with the Python of the SToFM environment
$ENVS/SToFM/bin/python -m pip install --no-deps --target $ENVS/SToFM_overlay/site-packages \
    igraph==0.11.9 leidenalg==0.10.2 texttable==1.7.0
```

Keep igraph and leidenalg out of the environment itself. The adapter appends the overlay after the environment's
site-packages, so a copy in the environment would be loaded instead. The adapter also compares the overlay folder
with `python_overlay_sha256` in the method file and stops on a mismatch. An overlay built at another path has
another digest, because the `bin/igraph` script names the Python it was installed with. The error message prints
the digest of your overlay; after checking the three versions in it, set that digest in `site.yaml`:

```yaml
method_overrides:
  SToFM: {default_params: {python_overlay_sha256: <digest of your overlay>}}
```

scCello (`scCello`). torch comes from the PyTorch index for CUDA 12.4. easydict, hickle, ipdb, rdflib, jinja2,
pyyaml and pytz are imported by the scCello code tree of the published runs (`sccello/src/`).

```bash
conda create -p $ENVS/scCello -c conda-forge python=3.12.2
$ENVS/scCello/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
$ENVS/scCello/bin/python -m pip install transformers==4.52.4 datasets==3.6.0 accelerate==1.7.0 \
    huggingface-hub==0.33.0 wandb==0.20.1 torchmetrics==1.7.3 scanpy==1.11.2 anndata==0.11.4 numpy==1.26.4 \
    scikit-learn==1.9.1 umap-learn==0.5.7 seaborn==0.13.2 easydict==1.13 hickle==5.0.3 ipdb==0.13.13 \
    rdflib==7.1.4 jinja2==3.1.6 pyyaml==6.0.2 pytz==2025.2
```

## R

Eight methods are written in R. They use three kinds of R installation:

| R | Methods | How the runner starts it | Packages |
|---|---|---|---|
| System R 4.5.0 (`rscript` in `site.yaml`) | BANKSY, RCTD, Seurat, SingleR | `Rscript` directly, with `R_LIBS_USER` = `r_libs.r45` | in `r_libs.r45`: Banksy 1.4.0, SpatialExperiment 1.18.1, scuttle 1.18.0, mclust 6.1.2, leidenAlg 1.1.5 (BANKSY); spacexr 2.2.1, future 1.67.0, doParallel 1.0.17, foreach 1.5.2, quadprog 1.5-8 (RCTD; Matrix 1.7-3 comes with R 4.5.0 itself; the published runs used the system OpenBLAS 0.3.20); Seurat 5.3.1, SeuratObject 5.2.0 (Seurat); SingleR 2.10.0, SingleCellExperiment 1.30.1, beachmat 2.24.0, BiocParallel 1.42.2 (SingleR) |
| R 4.4.3 in the conda env `r-gis` | CARD | `conda run` + `Rscript`, with `R_LIBS_USER` = `r_libs.r44` | in `r_libs.r44`: CARD 1.1, MuSiC 1.0.0, wrMisc 1.15.4, SingleCellExperiment 1.28.1, Matrix 1.7-4 |
| R inside a conda env | SpatialDWLS (`giotto-r44`), SPOTlight (`spotlight_bioc`), STdeconvolve (`STdeconvolve`) | `conda run` + `Rscript` | installed in the env itself (`r_libs_user: null`) |

`r_libs.r43` is not used by the current method files. The runner removes `R_HOME`, `R_LIBS`, `R_LIBS_USER` and
`R_PROFILE_USER` from the environment it gives an adapter, then sets `R_LIBS_USER` from the method file, so a
personal R library on your machine does not leak into BANKSY, CARD, RCTD, Seurat or SingleR runs. For the three
methods with `r_libs_user: null`, R falls back to its default personal library if that folder exists (for the
conda R 4.4 that is `~/R/x86_64-conda-linux-gnu-library/4.4`), so keep it absent on a machine that runs these
methods. Each run records its library path (`.libPaths()`) in `versions.json`. The R adapters read the Matrix
Market export of the inputs with the `Matrix` package; `common/io.R` also works without `jsonlite`.

### Install commands for R and the R packages

As for the Python environments, these commands install the versions read from the R libraries and environments
of the runs on 2026-12-21 (`packageVersion()` in R, `conda list`), and they have not been tested as a fresh
install. `BiocManager::install(version = "3.21")` gives the current packages of that Bioconductor release, so
compare the versions with the tables above afterwards (`packageVersion("Banksy")`). `remotes::install_version()`
builds the given CRAN version from source, and `remotes::install_github(..., ref = )` installs the given commit.
`R_LIBS_USER=/nonexistent` keeps the packages of the three conda R environments out of any personal R library, so
they go into the environment's own library.

System R 4.5.0 and `r_libs.r45` (BANKSY, RCTD, Seurat, SingleR). The runs used R 4.5.0 from CRAN's Ubuntu 22.04
repository (package `r-base-core` 4.5.0-1.2204.0) with the system OpenBLAS 0.3.20 (`libopenblas0-pthread`).

```bash
# Ubuntu 22.04, with https://cloud.r-project.org/bin/linux/ubuntu jammy-cran40/ in the apt sources
sudo apt-get install r-base-core=4.5.0-1.2204.0 libopenblas0-pthread

mkdir -p /path/to/R/library-4.5          # the folder of r_libs.r45
R_LIBS_USER=/path/to/R/library-4.5 Rscript --no-init-file -e '
options(repos = c(CRAN = "https://cloud.r-project.org"), Ncpus = 4)
install.packages(c("remotes", "BiocManager"))
cran <- c(mclust = "6.1.2", leidenAlg = "1.1.5", future = "1.67.0", doParallel = "1.0.17", foreach = "1.5.2",
          quadprog = "1.5-8", SeuratObject = "5.2.0", Seurat = "5.3.1")
for (p in names(cran)) remotes::install_version(p, version = cran[[p]], upgrade = "never")
BiocManager::install(version = "3.21", ask = FALSE, update = FALSE)
BiocManager::install(c("Banksy", "SpatialExperiment", "scuttle", "SingleR", "SingleCellExperiment",
                       "beachmat", "BiocParallel"), ask = FALSE, update = FALSE)
remotes::install_github("dmcable/spacexr", ref = "698d5b0", upgrade = "never")'
```

`r-gis` and `r_libs.r44` (CARD). CARD imports sf, which needs GDAL, GEOS and PROJ; `r-sf` from conda-forge brings
them. The library of the runs also holds MuSiC 1.0.0, whose version each run records; CARD 1.1 does not import it.

```bash
conda create -p $ENVS/r-gis -c conda-forge r-base=4.4.3 libopenblas=0.3.30 r-sf compilers
mkdir -p /path/to/R/library-4.4          # the folder of r_libs.r44
R_LIBS_USER=/path/to/R/library-4.4 conda run -p $ENVS/r-gis Rscript --no-init-file -e '
options(repos = c(CRAN = "https://cloud.r-project.org"), Ncpus = 4)
install.packages(c("remotes", "BiocManager"))
BiocManager::install(version = "3.20", ask = FALSE, update = FALSE)
options(repos = BiocManager::repositories())
remotes::install_version("Matrix", version = "1.7-4", upgrade = "never")
remotes::install_version("wrMisc", version = "1.15.4", upgrade = "never")
BiocManager::install("SingleCellExperiment", ask = FALSE, update = FALSE)
remotes::install_github("xuranw/MuSiC", ref = "f21fe67", upgrade = "never")
remotes::install_github("YMa-lab/CARD", ref = "2d64b91", upgrade = "never")'
```

`giotto-r44` (SpatialDWLS). Install the four Giotto modules in this order and at these commits. The environment of
the runs got them as GitHub source tarballs of the same commits, installed with `R CMD INSTALL`. At run time the
adapter replaces three Giotto functions with patched copies (`adapters/_lib/giotto_dwls_patch.R`); it first
compares the md5 of their deparsed code with that of Giotto 4.2.2 and stops if they differ.

```bash
conda create -p $ENVS/giotto-r44 -c conda-forge -c bioconda r-base=4.4.3 compilers r-remotes r-matrix=1.7_4 \
    r-data.table=1.17.8 r-igraph=2.1.4 r-terra=1.8_70 r-reticulate=1.43.0 r-quadprog=1.5_8 r-rfast=2.1.5.2 \
    bioconductor-scran=1.34.0 bioconductor-biocparallel=1.40.0 bioconductor-biocsingular=1.22.0 \
    bioconductor-bluster=1.16.0 bioconductor-sparsematrixstats=1.18.0
R_LIBS_USER=/nonexistent conda run -p $ENVS/giotto-r44 Rscript --no-init-file -e '
options(repos = c(CRAN = "https://cloud.r-project.org"), Ncpus = 4)
remotes::install_version("colorRamp2", version = "0.1.1", upgrade = "never")
for (x in c("GiottoUtils@bf4fe69", "GiottoClass@fbc47b6", "GiottoVisuals@5117780", "Giotto@ce7c20c"))
  remotes::install_github(paste0("drieslab/", x), upgrade = "never")'
```

`spotlight_bioc` (SPOTlight). Conda-forge only, then Bioconductor 3.21 from source into the environment's
library, as for the environment of the runs. XVector needs zlib to build. The adapter uses RhpcBLASctl to set the
BLAS thread count.

```bash
conda create -p $ENVS/spotlight_bioc -c conda-forge --override-channels r-base=4.5.1 r-biocmanager=1.30.27 \
    r-matrix=1.7_6 r-rhpcblasctl=0.23_42 compilers make pkg-config zlib
R_LIBS_USER=/nonexistent conda run -p $ENVS/spotlight_bioc Rscript --no-init-file -e '
BiocManager::install(version = "3.21", ask = FALSE, update = FALSE)
BiocManager::install(c("SPOTlight", "SingleCellExperiment", "scuttle", "scran"), ask = FALSE, update = FALSE)'
```

`STdeconvolve` (STdeconvolve).

```bash
conda create -p $ENVS/STdeconvolve -c conda-forge -c bioconda r-base=4.4.3 compilers r-remotes r-matrix=1.7_4 \
    r-topicmodels=0.2_17 r-slam=0.1_56 r-clue=0.3_68 r-scatterpie=0.2.6 r-mgcv r-ggplot2 r-viridis r-reshape2 \
    bioconductor-biocparallel=1.40.0 bioconductor-fgsea=1.32.2
R_LIBS_USER=/nonexistent conda run -p $ENVS/STdeconvolve Rscript --no-init-file -e '
remotes::install_github("JEFworks-Lab/STdeconvolve", ref = "13b1953", upgrade = "never")'
```

## Code trees and checkpoints of the foundation models

Six adapters import method code from a folder outside their environment (GraphST, Nicheformer, scCello, scGPT,
Spatial-ID, SToFM), and the four foundation models need pretrained weights. The `repos:` block of `site.yaml`
points to these folders, and the adapters use them read-only. Checkpoints and model data files are checked against
md5 values in the method files, and the GraphST, scCello, SToFM and Spatial-ID code trees file by file against
sha256 values. A mismatch stops the job before training starts. The scGPT and Nicheformer code trees are not
pinned.

| Key | What it must point to | Where it comes from |
|---|---|---|
| `repos.scgpt` | the scGPT code tree: scgpt 0.2.4 at commit 0cd3c73 with a small `return_attn` patch | base: https://github.com/bowang-lab/scGPT; the patched tree is not included (see [Third-party files](third_party.md)) |
| `repos.scgpt_model_dir` | the whole-human checkpoint folder with `best_model.pt`, `vocab.json` and `args.json` (md5-pinned) | the "whole-human" link in the scGPT README |
| `repos.nicheformer` | the theislab/nicheformer repository (commit 485cadb) with the pretraining weights saved as `data/nicheformer.ckpt`, and `data/model_means/` (`model.h5ad` with the model's 20,310-gene order, and the technology means); all md5-pinned | https://github.com/theislab/nicheformer; the weights from the Mendeley Data link in its README |
| `repos.stofm` | the SToFM code tree of the original runs (PharMolix/SToFM at commit 2354d57 with the edits of the original benchmark scripts), including its `geneformer_001/` copy of Geneformer 0.0.1 and the checkpoint folder `ckpt/` | base: https://github.com/PharMolix/SToFM, checkpoint from the Google Drive link in its README; the tree as run is not included (see [Third-party files](third_party.md)) |
| `repos.sccello_reported` | the scCello code tree of the published runs (8 modules, two training scripts and two JSON configurations are sha256-pinned) | base: https://github.com/DeepGraphLearning/scCello; the tree as run is not included (see [Third-party files](third_party.md)) |
| `repos.sccello` | not read by the current method files | |
| `repos.graphst_code` | a folder that holds the `GraphST/` package with the files of GraphST 1.1.1 (the pins equal the PyPI release); the adapter imports it from there | https://github.com/JinmiaoChenLab/GraphST or the PyPI release 1.1.1 |
| `repos.graphst_repo` | the locally modified GraphST tree of the published runs; only the `modified_code_check` variant uses it, which is a check and not a benchmark configuration | not distributed |
| `repos.spatialid_code` | the Spatial-ID code tree of the original runs: the `spatialid` package at STOmics/SpatialID commit 8cda5b2 (released as 1.0.4) with small edits, plus the custom stage-2 trainer `spatial_train.py` | base: https://github.com/STOmics/SpatialID; the tree as run is not included (see [Third-party files](third_party.md)) |
| `repos.spatialid_trainer_pyc` | the compiled stage-2 trainer `cell_type_annotation_model.pyc` (Python 3.8 bytecode) that the MERFISH runs used | not included (see [Third-party files](third_party.md)) |

The scCello checkpoint needs no key: the adapter downloads `katarinayuan/scCello-zeroshot` from Hugging Face at
revision e59304e5f49d661b7bd142e9b926737e34ae222d into each run's work folder, so the compute node needs
internet access. To use a local copy (44 MB) instead:

```yaml
method_overrides:
  scCello: {default_params: {checkpoint_dir: /path/to/scCello-zeroshot}}
```

The SToFM gene dictionaries, the scCello token vocabulary, the Nicheformer gene map and the official Spatial-ID
1.0.4 wheel are shipped in `runner/data/` (see [Third-party files](third_party.md)). The GraphST code is not
bundled because its licence is AGPL-3.0. The method pages describe each tree in more detail. The
scCello, SToFM and Spatial-ID code trees of the published runs, the scGPT tree with its `return_attn` patch and the
compiled Spatial-ID trainer are not in this repository; the adapters need them at the `repos.*` paths above.

## site.yaml

Copy the template and replace every `/path/to/...`:

```bash
cp runner/site.example.yaml runner/site.yaml
```

Keep the file at `runner/site.yaml`. `run.py` also accepts `--site FILE` or `$RUNNER_SITE`, but the input
exporter reads the `datasets:` block only from `runner/site.yaml`.

In any value, `${key.sub}` refers to another key of the file, `${env:VAR}` to an environment variable,
`${runner_root}` to the `runner/` folder and `${user}` to the current user name. Placeholders may be nested.

| Key | Meaning |
|---|---|
| `site_name` | a label for the machine; the runner does not read it |
| `work_root` | a helper for the paths below (used only through `${work_root}`) |
| `paths.inputs_root` | the exported inputs, one folder per setting; `run.py` reads them from here (pass the same folder to the exporter as `--out-root`) |
| `paths.reruns_root` | the run folders, `<setting>/<method>/<variant>/seed_<s>/` |
| `paths.reruns_smoke_root` | the run folders of `--smoke` runs |
| `paths.truth_root` | the true labels of the query cells, written by the exporter and read only by evaluation code (`runner/common/truth.py`); a machine that only runs jobs can leave it out |
| `paths.code_store_root` | the store of the exact code each run executed (default `<inputs_root>/../code_store`) |
| `conda_exe` | the conda executable that starts the conda environments (`conda run -p <env>`); default: `conda` on the `PATH` |
| `rscript` | `Rscript` of R 4.5, for BANKSY, RCTD, Seurat and SingleR |
| `env_roots.producer_envs` | folder of the environments of the original runs (CARD, Nicheformer, scGPT, SToFM, TACCO, Tangram) |
| `env_roots.rebuilt_envs` | folder of the rebuilt and new environments (cell2location, DestVI/scANVI, GraphST, scCello, SpaGCN, SpatialDWLS, Spatial-ID, SPOTlight, STdeconvolve, the SToFM overlay, the runner) |
| `env_roots.extra_envs` | not used by the current method files |
| `r_libs.r45` | R 4.5 library for BANKSY, RCTD, Seurat and SingleR |
| `r_libs.r44` | R 4.4 library for CARD |
| `r_libs.r43` | not used by the current method files |
| `datasets.*` | the source datasets, read only by the exporter (see [Datasets](datasets.md)); the keys are those of `runner/settings/_datasets.yaml` |
| `repos.*` | code trees and checkpoints (table above) |
| `gpus` | the GPUs a job list may use when `--gpus` is not given (nvidia-smi indices) |
| `default_gpu` | the GPU of a single GPU job without `--gpu` |
| `default_threads` | thread count when neither the command line, the job list nor the method file sets one (runner default 8) |
| `poll_interval_s` | how often the monitor samples memory and GPU use (seconds) |
| `default_job_mem_gb` | the RAM assumed for a method whose file has no `resources.mem_gb` (16 GB) |
| `numba_cache_dir` | the `NUMBA_CACHE_DIR` every job gets; `null` gives each run its own cache inside its work folder |
| `timing.max_load`, `timing.require_pinned_cpus`, `timing.idle_cpu_max_pct` | limits of the clean-timing verdict in `runtime.json` (see [Running](running.md#timing-runs)); `max_load: null` means physical cores minus the job's threads, `idle_cpu_max_pct` defaults to 10 |
| `method_overrides` | per-machine changes merged over `runner/methods/<name>.yaml`, for example another env path or the scCello `checkpoint_dir` |

## Keep code and checkpoints out of the dataset folders

The runner refuses a job whose resolved parameters or `env_vars` contain any path listed under `datasets:`
(in `site.yaml` or in `runner/settings/_datasets.yaml`), the file name of a listed dataset file, or the truth
root. This keeps the labelled source data away from the methods (see [Datasets](datasets.md#truth-isolation)).
The only exception is a dataset path that contains the runner folder itself (`dataset_literals` in `run.py`).

The `repos.*` paths end up in the job parameters of GraphST, Nicheformer, scCello, scGPT, Spatial-ID and SToFM.
So do not put a code tree or a checkpoint inside a folder that is listed under `datasets:`. This was checked on
2026-12-21: with such a layout, GraphST, scCello and Spatial-ID jobs are rejected before they start (exit code 4,
`REJECTED`). Move the trees out of that folder.

## Check the installation

```bash
export RUNNER_PY=/path/to/conda/envs/runner/bin/python
bash runner/tests/run_tests.sh --no-gpu      # CPU sections only
bash runner/tests/run_tests.sh --gpus 0      # with one GPU; two GPUs add the two-GPU job-list test
```

The suite runs dummy methods on small synthetic inputs and needs no real data. See
[Running](running.md#test-suite) for what it covers.
