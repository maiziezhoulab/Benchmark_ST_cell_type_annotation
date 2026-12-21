# Benchmarking cell type annotation in spatial transcriptomics

This benchmark compares 20 cell type annotation methods on spatial transcriptomics data: reference-based
methods, which transfer labels from an annotated single-cell or spatial reference, three reference-free methods
(clustering and topic models), and four foundation models. The methods run on mouse spinal cord (MERFISH, Xenium
and a single-nucleus RNA-seq atlas), a human metastatic lymph node (Open-ST), mouse kidneys during injury and
repair (Xenium with a single-nucleus reference) and the axolotl telencephalon during development and regeneration
(Stereo-seq). The paper scores the predictions with classification and clustering metrics and with downstream
analyses of marker genes and pathways.

The predictions of the revised paper for the settings in `runner/settings/` were made by one runner,
`runner/run.py`, with one adapter and one method file per method. [Reproducing the figures and
tables](reproducibility.md) names the parts of the paper that the runner does not produce. The runner builds the same
inputs for every method, keeps the true labels where no method can read them, starts each method in its own
software environment, measures run time and memory, checks the outputs, and records enough about each run
(parameters, code, environment, input checksums) to repeat it.

## Terms

- The paper: the revised manuscript, which is under review. Figure and table numbers on these pages follow it.
- The first preprint: the earlier version of the paper on bioRxiv (see [Citation](#citation)).
- Original scripts: the per-method benchmark scripts that each method page compares its adapter with (section
  "Relation to the original scripts"); copies are in the method folders at the repository root (for example
  `BANKSY/`, `scGPT/`). Original runs are runs made with these scripts.
- Published runs: the original runs behind the first preprint.
- Reruns: the runs made with `runner/run.py` for the revised paper. The revision means the revised paper and its
  reruns.

## Pages

- [Installation](installation.md): the runner environment, one environment per method, R, model checkpoints, and
  `site.yaml`.
- [Datasets](datasets.md): the data sources, how the standard inputs are built, and how the true labels are kept
  away from the methods.
- [Running the benchmark](running.md): commands, options, job lists, outputs, timing runs and the test suite.
- [Settings](settings.md): every reference -> query setting and its role in the paper.
- [Methods](methods/index.md): one page per method, with its parameters, variants and the differences from the
  original scripts.
- [Reproducing the figures and tables](reproducibility.md): which settings, methods and runs make each figure.
- [Third-party files](third_party.md): files from other projects that ship with the runner.

## Citation

Y. Zhu, Y. Hu, M. B. Xie, H. Qin, Z. J. Szul, D. M. Young, W. Yuan, Q. Wang, Y. H. Liu, S. Meltzer,
X. M. Zhou. Benchmarking cell type annotation in spatial transcriptomics: resolving cellular hierarchies,
biological fidelity, and dynamic cell states. [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.06.16.732716v1)
(2026).
