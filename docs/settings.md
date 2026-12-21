# Settings

A setting is one reference and one query cut out of the datasets. Each file in `runner/settings/` defines the
settings of one dataset family. The exporter turns each setting into an input folder (see
[Datasets](datasets.md)), and `--setting <id>` picks it at run time. `export_inputs.py --list` prints every
setting id.

The tables below give the setting id, the reference and the query in plain words, the cell counts of the exported
inputs (reference / query), and the role of the setting in the revised paper, taken from
[Reproducing the figures and tables](reproducibility.md). "Not in the figure index" means that the setting is
defined and runnable, but no figure or table listed there uses it. The `description:`
fields of the settings files are copied into the input manifests as text. A few other text values keep labels
from the records of the original runs (the `eval` notes of the lymph and pool settings, the `k_source` values of
BANKSY and SpaGCN, GraphST's note on excluded settings): the runner copies them into input build keys or
`params.json`, so they were not changed.

## merfish.yaml

MERFISH reference and query on the full 500-gene panel, all 60 cell types. The query sections of batch 0503 and
their cell counts:

| Mouse | Cervical (C) | Thoracic (T) | Lumbar (L) | Sacral (S) |
|---|---:|---:|---:|---:|
| F3 | 5,102 | 1,602 | 1,900 | 1,398 |
| F4 | 6,602 | 1,648 | | 257 |
| F5 | 2,947 | 1,927 | 1,299 | 1,153 |
| M4 | 3,916 | 1,869 | 2,679 | 1,074 |
| M5 | 3,871 | 1,123 | | 900 |

| Setting id | Reference -> query | Cells | Role | Figure |
|---|---|---|---|---|
| `merfish_F4C_k17` | the other 17 batch-0503 sections (including F4_T and F4_S of the query mouse) -> section 0503_F4_C | 34,665 / 6,602 | main (MERFISH within batch) | Figs. 2, 4 |
| `merfish_series_k1` ... `merfish_series_k17` | the first k sections of one fixed order -> 0503_F4_C (below) | 1,927 to 34,665 / 6,602 | main (reference size) | Fig. 3a, 3b |
| `merfish_lomo_<mouse>_<C or T>` (10: mice F3, F4, F5, M4, M5) | all batch-0503 sections of the other four mice -> the cervical or thoracic section of the left-out mouse | 31,265 to 35,373 / 1,123 to 6,602 | not in the figure index | |
| `merfish_b0415_<mouse>_<C or T>` (10) | the 17 sections of batch 0415 (mice F1, F2, M1, M2, M3) -> the same ten queries | 32,462 / 1,123 to 6,602 | not in the figure index | |
| `merfish_lto_F4_C_microglia` | the `merfish_lomo_F4_C` reference without microglia (a distinct lineage) -> 0503_F4_C, 118 query cells of the held-out type | 32,357 / 6,602 | not in the figure index | |
| `merfish_lto_F4_C_oligo1` | the same reference without oligodendrocyte-1, oligodendrocyte-2 kept (a close sibling) -> 0503_F4_C, 126 held-out cells | 31,551 / 6,602 | not in the figure index | |
| `merfish_lto_F4_C_gammaMN` | the same reference without gamma motoneurons, alpha motoneurons kept (a rare subtype) -> 0503_F4_C, 34 held-out cells | 32,519 / 6,602 | not in the figure index | |

The leave-one-mouse-out references hold 31,265 (without F3), 32,760 (F4), 33,941 (F5), 31,729 (M4) and 35,373
(M5) cells.

The reference-size series adds sections mouse by mouse, in the order F5, M4, F3, M5 and last the query mouse F4,
each mouse in the axial order T, C, L, S (M5 and F4 have no L section, and F4_C is the query). The references
hold 1,927; 4,874; 6,173; 7,326; 9,195; 13,111; 15,790; 16,864; 18,466; 23,568; 25,468; 26,866; 27,989; 31,860;
32,760; 34,408 and 34,665 cells for k = 1 to 17. k = 15 holds the cells of the `merfish_lomo_F4_C` reference and
k = 17 those of `merfish_F4C_k17`, in the series order. The first series had k = 1, 2, 4, 8, 12, 15, 16 and 17;
the other sizes were added so that every k from 1 to 17 is covered. Fig. 3 uses all 17 sizes.

## snrna.yaml

The harmonised snRNA-seq spinal cord atlas as reference (cluster labels `final_cluster_assignment`) and MERFISH
batch-0503 sections as queries, on the 432 genes the atlas shares with the MERFISH panel. Predictions are atlas
clusters. The evaluation maps them to MERFISH classes with `runner/settings/maps/snrna_to_merfish_mapping_merged.json`
(MERFISH class -> atlas clusters); query cells whose MERFISH class has no atlas counterpart are reference-absent
and left out of the scores.

The snRNA-seq -> MERFISH setting of the paper uses neurons only (10,815 query cells, Table 2) and is not defined in
`runner/settings/`.

| Setting id | Reference -> query | Cells | Role | Figure |
|---|---|---|---|---|
| `snrna_lomo_<mouse>_<C or T>` (10) | the whole atlas (six studies, 84 clusters) -> one cervical or thoracic section of batch 0503 | 52,623 / 1,123 to 6,602 | not in the figure index | |
| `snrna_ls_<mouse>_<L or S>` (8: F3_L, F3_S, F4_S, F5_L, F5_S, M4_L, M4_S, M5_S) | the whole atlas -> one lumbar or sacral section of batch 0503 | 52,623 / 257 to 2,679 | not in the figure index | |
| `snrna_F4C` | the whole atlas -> 0503_F4_C, the configuration of the published runs (same inputs as `snrna_lomo_F4_C`) | 52,623 / 6,602 | not in the figure index | |
| `snrnaadult_F4C` | the adult-only part of the atlas (the Sathyamurthy et al. nuclei, 82 clusters) -> 0503_F4_C | 19,549 / 6,602 | not in the figure index | |

## pool.yaml

The cross-platform spinal cord pair: MERFISH and a Xenium spinal cord dataset, both restricted to neurons, to the
143 genes shared by the two panels and to 27 harmonised neuronal classes. Side A of each platform is the
reference and side B the query. MERFISH side A is batch 0415 (five mice) and side B the 18 sections of batch 0503.
Query cells of types that have no match on the other platform keep the placeholder label `(unmatched)`; they stay in
the query and are left out of the scores (3,976 MERFISH and 7,409 Xenium query cells). Because of the gene panel
and the neuron filter, these settings are not comparable with the 500-gene MERFISH settings above. Each query holds
all sections of its side at once, with per-section coordinate offsets. The data source is described in
[Datasets](datasets.md#the-cross-platform-xenium-data).

| Setting id | Reference -> query | Cells | Role | Figure |
|---|---|---|---|---|
| `pool_merA_merB` | MERFISH batch 0415 -> MERFISH batch 0503 (18 sections) | 8,359 / 15,049 | not in the figure index | |
| `pool_xenA_merB` | Xenium side A -> MERFISH batch 0503 (18 sections) | 9,693 / 15,049 | not in the figure index | |
| `pool_merA_xenB` | MERFISH batch 0415 -> Xenium side B | 8,359 / 19,544 | not in the figure index | |
| `pool_xenA_xenB` | Xenium side A -> Xenium side B, the within-platform baseline of `pool_merA_xenB` (same query) | 9,693 / 19,544 | not in the figure index | |

## pool_cardsec.yaml

The same four pairs, split into one setting per query section: 68 settings named
`poolcs_<pair>__<query section>`, with `<pair>` one of `merA_merB` (18 sections), `xenA_merB` (18), `merA_xenB`
(16) and `xenA_xenB` (16). Each one is its pooled counterpart restricted to a single query section, with the same
reference. Example: `poolcs_merA_merB__0503_F3_C` is MERFISH batch 0415 -> section 0503_F3_C (8,359 / 1,846 cells).

The per-section settings were made for CARD. CARD sets the width of its spatial kernel from the extent of the
whole query (10% of the largest coordinate range), so on a query of many sections it would smooth across sections.
Other methods can run them too. The `poolcs_merA_merB__*` and `poolcs_xenA_merB__*` settings (18 each) are the
cross-batch and Xenium -> MERFISH settings of Figs. 2 and 3c and of the section-level supplementary figures.

The file defines the same reference ids as `pool.yaml`, and its header asks for its own inputs and truth roots.
`export_inputs.py --all` includes it, so export the other families with `--family` and this one separately:

```bash
$PY runner/inputs/export_inputs.py --all --family pool_cardsec \
    --out-root /path/to/benchmark_work/inputs_pool_cardsec --truth-root /path/to/benchmark_work/truth_pool_cardsec
$PY runner/run.py --method CARD --setting poolcs_merA_merB__0503_F3_C --seed 0 \
    --inputs-root /path/to/benchmark_work/inputs_pool_cardsec
```

## lymph.yaml

Open-ST human metastatic lymph node, query section 19 in every setting except the replicate pairs that rotate the
query. The label `unknown` marks unannotated cells. In every setting the query keeps its `unknown` cells, and they
are left out of the scores. Settings named `*_nounk` drop `unknown` from the reference. In `lymph_s4_s19` the
reference keeps it, and a predicted `unknown` counts as an error.

| Setting id | Reference -> query | Cells | Role | Figure |
|---|---|---|---|---|
| `lymph_s4_s19` | section 4, the section the dataset authors annotated de novo (17 labels, including 7,588 `unknown` cells, which stay in the reference) -> section 19 | 77,868 / 39,167 | main | Figs. 2, 5, 6, 7 |
| `lymph_s2_s19_nounk` | section 2 without `unknown` -> section 19 | 47,833 / 39,167 | not in the figure index | |
| `lymph_s36_s19_nounk` | section 36 without `unknown` -> section 19 | 35,783 / 39,167 | not in the figure index | |
| `lymph_s6_s7_nounk` | section 6 without `unknown` -> section 7 | 33,394 / 27,542 | not in the figure index | |
| `lymph_s6_s11_nounk` | section 6 without `unknown` -> section 11 | 33,394 / 67,206 | not in the figure index | |
| `lymph_s6_s26_nounk` | section 6 without `unknown` -> section 26 | 33,394 / 82,583 | not in the figure index | |
| `lymph_s6_s36_nounk` | section 6 without `unknown` -> section 36 | 33,394 / 40,692 | not in the figure index | |
| `lymph_s6_s19` | section 6 with `unknown` as a reference type -> section 19, the configuration of the published runs | 38,555 / 39,167 | not in the figure index | |
| `lymph_s6_s19_nounk` | section 6 without `unknown` -> section 19 | 33,394 / 39,167 | not in the figure index | |
| `lymph_s6v7_s19_nounk` | as `lymph_s6_s19_nounk`, plus section 7 without `unknown` as a labelled validation block (`val.h5ad`, 25,998 cells) for model selection | 33,394 / 39,167 | not in the figure index; used by the foundation models' `*_valblock` variants (see the method pages) | |

## kidney.yaml

Mouse kidney ischaemia-reperfusion injury and repair. Every setting uses the same reference: the snRNA-seq data of
all six time points pooled (126,578 nuclei, 20 types after recoding; see [Datasets](datasets.md)). The query is
one Xenium section. Settings `kidney_<stage><L or R>`, with stage Sham, Hour4, Hour12, Day2, Day14 or Week6 and
L or R the left or right kidney (12 settings, all main; Figs. 2 and 8). Query cells per section:

| Stage | Left (L) | Right (R) |
|---|---:|---:|
| Sham | 109,973 | 85,880 |
| Hour4 | 103,460 | 114,476 |
| Hour12 | 105,779 | 109,900 |
| Day2 | 115,165 | 109,245 |
| Day14 | 131,182 | 116,408 |
| Week6 | 148,693 | 124,754 |

The reference and query share 296 genes.

## axolotl.yaml

Stereo-seq axolotl telencephalon. The development settings use one section per stage, each from a different
animal. The three 5-DPI regeneration sections (rep1, rep2, rep3) come from one animal.

| Setting id | Reference -> query | Cells | Role | Figure |
|---|---|---|---|---|
| `dev_s54_s44` | stage 54 -> stage 44 | 2,929 / 1,477 | main (axolotl development) | Figs. 2, 9b, 9c |
| `dev_s44_s54` | stage 44 -> stage 54, the reverse direction: eight stage-54 types (887 cells) are absent from the reference | 1,477 / 2,929 | main (axolotl development) | Figs. 2, 9d-i |
| `dev_s57_s44` | stage 57 -> stage 44, a larger stage gap | 4,410 / 1,477 | not in the figure index | |
| `regen_rep12_rep3` | 5-DPI rep1 + rep2 -> rep3 | 16,284 / 8,372 | main (axolotl regeneration) | Figs. 2, 9a |
| `regen_rep13_rep2` | rep1 + rep3 -> rep2 | 16,478 / 8,178 | main (regeneration fold); also supplementary | Fig. 2 |
| `regen_rep23_rep1` | rep2 + rep3 -> rep1 | 16,550 / 8,106 | main (regeneration fold); also supplementary | Fig. 2 |
| `regen_lto_rep12_rep3_MCG` | the `regen_rep12_rep3` reference without MCG (a distinct lineage) -> rep3, 164 held-out cells | 16,063 / 8,372 | not in the figure index | |
| `regen_lto_rep12_rep3_wntEGC` | the same reference without wntEGC, with sfrpEGC, ribEGC and reaEGC kept (a close sibling) -> rep3, 268 held-out cells | 15,429 / 8,372 | not in the figure index | |
| `regen_lto_rep12_rep3_scgnIN` | the same reference without scgnIN, other interneurons kept -> rep3, 198 held-out cells | 14,542 / 8,372 | not in the figure index | |

In the regeneration query rep3, 406 cells (Oligo 43, ntng1IN 363) belong to types absent from the rep1 + rep2
reference. In the leave-types-out settings they are not counted as negatives.

## Other files

- `_datasets.yaml`: the `datasets:` keys and their placeholder paths (see [Datasets](datasets.md)). It is not a
  family file.
- `maps/snrna_to_merfish_mapping_merged.json`: the MERFISH class -> atlas cluster map of the snRNA settings, copied
  into each snRNA setting's truth folder as `label_map.json`.
