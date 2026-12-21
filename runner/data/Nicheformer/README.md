# runner/data/Nicheformer

Data files that the Nicheformer adapter (`adapters/nicheformer.py`) reads at run time. They are outside
`adapters/`, so they are not part of the per-run code snapshot; the adapter checks the file against the md5
pinned in `methods/Nicheformer.yaml` instead.

- `gene_map_symbol_to_ensembl.tsv` (md5 4f36142051b3249538dfd73ae2c450e9, pinned as `gene_map_md5` in
  `methods/Nicheformer.yaml`): the gene symbol to Ensembl ID map (from mygene) used by the published Nicheformer
  runs. It was reconstructed offline by matching the raw-count columns of the tokenisation input of those runs (a
  Xenium-format h5ad of the lymph node data) to the `lymph_s6_s19` inputs: 16,451 genes, every symbol and every
  Ensembl ID unique, none ambiguous. Run dirs made with an earlier version of the runner record an older location
  of this file in `job.json`.
