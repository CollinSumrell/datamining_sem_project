# Classification

## Commands

```bash
.\venv\Scripts\activate
pip install -r requirements.txt
python make_cancer_genes.py
python classify_tumors.py
python plot_umap.py output/features/cancer_genes_matrix.csv
python plot_umap.py output/features/frequent_genes_no_hypermutated_matrix.csv --measure cosine
```

## Results

This branch writes 20 files, in three folders.

`python make_cancer_genes.py` writes to `output/features/`:
- `frequent_genes_no_hypermutated_matrix.csv`
- `cancer_genes_matrix.csv`

`python classify_tumors.py` writes four tables for each matrix, under `output/classification/`:
- `all_genes/metrics.csv`
- `all_genes/per_class.csv`
- `all_genes/confusion.csv`
- `all_genes/predictions.csv`
- `frequent_genes_no_hypermutated/metrics.csv`
- `frequent_genes_no_hypermutated/per_class.csv`
- `frequent_genes_no_hypermutated/confusion.csv`
- `frequent_genes_no_hypermutated/predictions.csv`
- `cancer_genes/metrics.csv`
- `cancer_genes/per_class.csv`
- `cancer_genes/confusion.csv`
- `cancer_genes/predictions.csv`

The two UMAP commands write to `output/results/`. Each run saves `embeddings.csv` plus four figures:
- `cancer_genes/embeddings.csv`
- `cancer_genes/figures/umap_2d_cohort.png`
- `cancer_genes/figures/umap_2d_burden.png`
- `cancer_genes/figures/umap_3d_cohort.png`
- `cancer_genes/figures/umap_3d_burden.png`
- `frequent_genes_no_hypermutated_cosine/embeddings.csv`
- `frequent_genes_no_hypermutated_cosine/figures/umap_2d_cohort.png`
- `frequent_genes_no_hypermutated_cosine/figures/umap_2d_burden.png`
- `frequent_genes_no_hypermutated_cosine/figures/umap_3d_cohort.png`
- `frequent_genes_no_hypermutated_cosine/figures/umap_3d_burden.png`
