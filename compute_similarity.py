import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUTPUT_DIR = "output"
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TOP_N_GENES = 10
DEFAULT_MATRIX = os.path.join(OUTPUT_DIR, "combined_matrix.csv")
GENE_LENGTHS = os.path.join(OUTPUT_DIR, "features", "gene_lengths.csv")
MIN_CDS_LENGTH = 300
MEASURES = ["jaccard", "cosine"]

def load_data(matrix_path=DEFAULT_MATRIX):
    # for loading the data from csv into a df
    X = pd.read_csv(matrix_path, index_col=0)
    labels = pd.read_csv(os.path.join(OUTPUT_DIR, "sample_labels.csv"), index_col="sample")
    cohorts = labels.loc[X.index, "cohort"]
    return X, cohorts

def summarize_cohorts(X, cohorts, order):
    # basic counts (mutation burden)
    burden = X.sum(axis=1)
    rows = []
    for c in order:
        in_cohort = cohorts == c
        b = burden[in_cohort]
        rows.append({
            "cohort": c,
            "tumors": len(b),
            "genes_mutated_in_any_tumor": int((X[in_cohort].sum(axis=0) > 0).sum()),
            "median_genes_per_tumor": b.median(),
            "mean_genes_per_tumor": round(b.mean(), 1),
            "max_genes_per_tumor": b.max(),
            "tumors_with_no_mutations": int((b ==0).sum()),
        })
    return pd.DataFrame(rows), burden

def top_genes(X, cohorts, order):
    # TOP_N_GENES in each cohort. takes in X (pandas dataframe with rows as samples
    # and columns as genes), cohorts (pandas series with one entry per tumor; basically
    # a dict of which sample belongs to COAD/LUAD/PRAD/UCEC in the order of the samples in X),
    # and order which is a list of the 4 cancer types that tells which order to process in

    # returns a dataframe with 40 rows (4 cohorts x 10 genes) and 4 columns (cohort e.g. COAD, rank 1-10 within
    # that cohort, gene name, and fraction of tumors mutated (share of that cohort's tumros with that gene mutated 
    # as a decimal 0-1))
    rows = []
    for c in order:
        sub = X[cohorts == c]
        frac = (sub > 0).mean(axis=0)
        frac = frac.sort_values(ascending=False, kind="mergesort")
        for rank, (gene, value) in enumerate(frac.head(TOP_N_GENES).items(), start=1):
            rows.append({
                "cohort": c,
                "rank": rank,
                "gene": gene,
                "fraction_mutated": round(float(value), 4),})
    return pd.DataFrame(rows, columns=["cohort", "rank", "gene", "fraction_mutated"])


def jaccard_matrix(X, weights=None):
    # jaccard similarity matrix for every pair of tumors
    # weights (optional): one num per gene in same order as X cols
    A = X.to_numpy(dtype=np.float32)
    if weights is None:
        w = np.ones(A.shape[1], dtype=np.float32)
    else:
        w = np.asarray(weights, dtype=np.float32)
    shared = (A * w) @ A.T
    counts = A @ w
    union = counts[:, None] + counts[None, :] - shared
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = shared / union
    np.fill_diagonal(sim, np.nan)
    return sim

def length_weights(genes):
    lengths = pd.read_csv(GENE_LENGTHS, index_col="gene")["cds_length"]
    lengths = lengths.reindex(genes)
    lengths = lengths.fillna(lengths.median())
    lengths = lengths.clip(lower=MIN_CDS_LENGTH)
    return 1 / lengths.to_numpy()

def idf_weights(X):
    n_tumors = X.shape[0]
    tumors_with_gene = X.to_numpy().sum(axis=0)
    w = np.zeros(X.shape[1])
    mutated = tumors_with_gene > 0
    w[mutated] = np.log(n_tumors / tumors_with_gene[mutated])
    return w

def cosine_vectors(X, weights=None):
    w = idf_weights(X)
    if weights is not None:
        w = w * np.asarray(weights)
    V = X.to_numpy(dtype=np.float32) * w.astype(np.float32)
    norms = np.linalg.norm(V, axis=1)
    V[norms > 0] /= norms[norms > 0, None]
    return V

def cosine_matrix(X, weights=None):
    V = cosine_vectors(X, weights)
    sim = V @ V.T
    empty = ~V.any(axis=1)
    sim[empty[:, None] & empty[None, :]] = np.nan
    np.fill_diagonal(sim, np.nan)
    return sim

def similarity_matrix(X, measure="jaccard", weights=None):
    if measure == "jaccard":
        return jaccard_matrix(X, weights)
    elif measure == "cosine":
        return cosine_matrix(X, weights)
    else:
        raise ValueError(f"Unknown similarity measure: {measure}")

def parse_run_args(argv):
    args = list(argv)
    weighted = "--weighted" in args
    if weighted:
        args.remove("--weighted")
    measure = "jaccard"
    if "--measure" in args:
        i = args.index("--measure")
        if i + 1 >= len(args) or args[i + 1] not in MEASURES:
            raise SystemExit(f"--measure must be followed by one of {MEASURES}")
        measure = args[i + 1]
        del args[i:i + 2]
    if args:
        matrix_path = args[0]
        name = os.path.basename(matrix_path).replace("_matrix.csv", "")
    else:
        matrix_path = DEFAULT_MATRIX
        name = "all_genes"
    if weighted:
        name += "_length_weighted"
    if measure != "jaccard":
        name += f"_{measure}"
    return matrix_path, name, weighted, measure

def similarity_by_cohort(sim, labels, order):
    # mean similarity for every pair of cohorts
    table = pd.DataFrame(index=order, columns=order, dtype=float)
    for a in order:
        for b in order:
            block = sim[np.ix_(labels == a, labels == b)]
            table.loc[a, b] = np.nanmean(block)
    return table

def within_between_values(sim, labels, c):
    # takes in sim, the similarity 2D matrix from jaccard_matrix, labels (a 1D
    # numpy array of 2098 strings giving each cancer type as a string in the same
    # order as sim), and c (once cancer type as a string, e.g. "COAD")

    # returns two 1D numpy arrays:
    # within, whihc holds the similarity of every pair of two different tumors that
    # are both type c. counts each pair once (include (i,j) but not (j,i)), leave out
    # each tumor compared with itself, drop any NaN.
    # between holds the similarity of every pair where one tumor is type c and the other
    # is not. 
    # order of values doesnt matter, just a helper for within_vs_between and plot_within_between
    labels = np.asarray(labels)
    is_c = labels == c
    idx = np.flatnonzero(is_c)
    block = sim[np.ix_(idx, idx)]
    within = block[np.triu_indices(len(idx), k=1)]
    between = sim[np.ix_(idx, np.flatnonzero(~is_c))].ravel()
    return within[~np.isnan(within)], between[~np.isnan(between)]
 

def within_vs_between(sim, labels, order):
    # sim, labels, and order defined as above.
    # outputs a DataFrame with 5 rows, once per cancer type in order and then an ALL row
    # four cols: cohort, which will notate COAD, LUAD, PRAD, UCEC, or ALL
    # mean_within, an average of that cohort's within vals (so the mean of the within array
    # returned by within_between_values(sim, labels, c))
    # mean_between, same as mean_within but for between
    # within_minus_between, which is just mean_within minus mean_between for that cohort
    rows = []
    all_within, all_between = [], []
 
    for c in order:
        within, between = within_between_values(sim, labels, c)
        all_within.append(within)
        all_between.append(between)
        rows.append({
            "cohort": c,
            "mean_within": within.mean(),
            "mean_between": between.mean(),})
    rows.append({
        "cohort": "ALL",
        "mean_within": np.concatenate(all_within).mean(),
        "mean_between": np.concatenate(all_between).mean(),})
    summary = pd.DataFrame(rows)
    summary["within_minus_between"] = summary["mean_within"] - summary["mean_between"]
    return summary.round(4)

def plot_burden(burden, cohorts, order, fig_dir=FIG_DIR):
    plt.figure(figsize=(6, 4))
    plt.boxplot([burden[cohorts == c] for c in order])
    plt.yscale("symlog", linthresh=1)  
    plt.xticks(range(1, len(order) + 1), order)
    plt.ylabel("Genes mutated per tumor")
    plt.title("Mutation burden by cancer type")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "mutation_burden.png"), dpi=300)
    plt.close()

 

def plot_heatmap(table, fig_dir=FIG_DIR, measure="jaccard"):
    plt.figure(figsize=(5,4))
    plt.imshow(table.to_numpy(), cmap="Blues")
    plt.colorbar(label=f"Mean {measure.capitalize()} similarity")
    plt.xticks(range(len(table)), table.columns)
    plt.yticks(range(len(table)), table.index)
    halfway = table.to_numpy().max() / 2
    for i in range(len(table)):
        for j in range(len(table)):
            value = table.iloc[i, j]
            color = "white" if value > halfway else "black"
            plt.text(j, i, f"{value:.4f}", ha="center", va="center", fontsize=9, color=color)
    plt.title("Mean similarity between cancer types")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "similarity_heatmap.png"), dpi=300)
    plt.close()

def plot_within_between(sim, labels, order, fig_dir=FIG_DIR, measure="jaccard"):
    summary = within_vs_between(sim, labels, order)
    rows = summary[summary.cohort != "ALL"]
    x = np.arange(len(rows))
    plt.figure(figsize=(6, 4))
    plt.bar(x - 0.2, rows["mean_within"], 0.4, label="Within cohort")
    plt.bar(x + 0.2, rows["mean_between"], 0.4, label="Between cohorts")
    plt.xticks(x, rows["cohort"])
    plt.ylabel(f"Mean {measure.capitalize()} similarity")
    plt.title(f"Within- vs between-cohort tumor similarity ({measure})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "within_vs_between.png"), dpi=300)
    plt.close()

def main():
    matrix_path, name, weighted, measure = parse_run_args(sys.argv[1:])
    if name != "all_genes":
        results_dir = os.path.join(OUTPUT_DIR, "results", name)
        fig_dir = os.path.join(results_dir, "figures")
    else:
        results_dir = OUTPUT_DIR
        fig_dir = FIG_DIR
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    X, cohorts = load_data(matrix_path)
    order = list(cohorts.unique())
    labels = cohorts.to_numpy()
    print(f"Loaded {X.shape[0]} samples and {X.shape[1]} genes from {len(order)} cohorts")

    stats, burden = summarize_cohorts(X, cohorts, order)
    stats.to_csv(os.path.join(results_dir, "cohort_stats.csv"), index=False)
    print("\nDescriptive stats:\n", stats.to_string(index=False))

    top_genes(X, cohorts, order).to_csv(os.path.join(results_dir, "top_genes.csv"), index=False)

    weights = length_weights(X.columns) if weighted else None
    print(f"Measure: {measure}")
    sim = similarity_matrix(X, measure, weights)

    # Save similarities and matching sample labels for the permutation test.
    np.savez_compressed(
        os.path.join(results_dir, "pairwise_similarity.npz"),
        similarity=sim,
        samples=X.index.to_numpy(dtype=str),
        cohorts=cohorts.to_numpy(dtype=str))

    table = similarity_by_cohort(sim, labels, order)
    table.round(4).to_csv(os.path.join(results_dir, "similarity_by_cohort.csv"))
    print("\nMean similarty by cohort pair:\n", table.round(4).to_string())

    summary = within_vs_between(sim, labels, order)
    summary.to_csv(os.path.join(results_dir, "within_vs_between.csv"), index=False)
    print("\nWithin vs between:\n", summary.to_string(index=False))

    plot_burden(burden, cohorts, order, fig_dir)
    plot_heatmap(table, fig_dir, measure)
    plot_within_between(sim, labels, order, fig_dir, measure)
    print(f"\nfigs saved to {fig_dir}/")

if __name__ == "__main__":
    main()

