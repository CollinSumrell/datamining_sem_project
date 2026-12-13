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

The warnings under UMAP are from the library's defaults. They did not change the saved plots.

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

## Summary of Results

The matrix counts match Checkpoint 2, the baselines behave the way they should, and both UMAP jobs wrote their figures.

### Matrices

At the 2000-gene cutoff you get 69 hypermutated tumors: 18 COAD, 0 LUAD, 1 PRAD, 50 UCEC. Removing them leaves 2029 tumors, and the frequent-gene filter leaves 5314 genes. The cancer-gene matrix keeps all 2098 tumors and 1219 genes. The 29 missing list genes are mostly histone and immunoglobulin symbols that are not in this mutation matrix.

### Classifiers

Each block ends with the table worth quoting.

| Matrix                          | Majority | Burden only | Logistic regression | Random forest |
|---------------------------------|---------:|------------:|--------------------:|--------------:|
| All genes                       |    0.268 |       0.470 |               0.857 |         0.858 |
| Frequent genes, no hypermutated |    0.277 |       0.506 |               0.862 |         0.853 |
| Cancer genes                    |    0.268 |       0.470 |               0.831 |         0.836 |

Majority accuracy equals the LUAD share, and its confusion matrix is a single filled column. Balanced accuracy is 0.25 because only one of the four types is ever predicted. That is the right floor.

Burden-only accuracy is about 0.47–0.51. It mostly works by recognizing PRAD: recall is about 0.95, because prostate tumors carry fewer mutations. On the all-gene and cancer-gene matrices it almost never calls COAD. On the frequent-gene matrix it never calls UCEC at all, because the high-burden UCEC tumors were the ones removed. Gene identity is doing the rest of the work: logistic regression and the random forest land at about 0.83–0.86 accuracy, and macro F1 stays in line with accuracy, so all four types are recovered. PRAD recall stays high, and COAD and UCEC come back with F1 around 0.82–0.89. The recurring mix-up is LUAD predicted as PRAD.

The three matrices agree. Dropping rare genes and hypermutated tumors does not create the result, and the 1219 cancer genes keep almost all of the signal that the full 19,288-gene matrix has. The frequent-gene scores are a little optimistic because that gene list was chosen with the cohort labels. The all-gene and cancer-gene runs were not.

### UMAP

The figures are in `output/results/cancer_genes/figures/` and `output/results/frequent_genes_no_hypermutated_cosine/figures/`. Use the 2D cohort and burden plots.

On the cancer-gene Jaccard plot, the four types occupy different sides of one cloud: COAD along the bottom, PRAD to the right, UCEC along the upper arm, LUAD through the middle. Two tumors sit far away at the upper left and stretch the axes; those are isolated points, and the rest of the cloud is the real layout. The burden coloring puts the higher counts on that UCEC arm, so mutation count still shapes part of the picture.

The IDF-cosine plot spreads the same tumors out. LUAD forms a group on the left, UCEC gathers at the top, and PRAD sits toward the lower right. COAD is the most mixed. The burden plot runs from high counts on the left and top to low counts at the lower right, the same direction as the type split. So this embedding shows type structure, and that structure still follows mutation burden.

Together, a supervised model can call the cancer type from which genes are mutated, well beyond mutation count. The 2D layouts show that separation as regions with overlap, still lined up with burden.
