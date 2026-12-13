import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from compute_similarity import OUTPUT_DIR, jaccard_matrix, load_data

MEASURES = ["jaccard", "cosine"]
DIMS = [2, 3]
RANDOM_STATE = 0
MEASURE_LABEL = {"jaccard": "Jaccard", "cosine": "IDF cosine"}


def parse_args(argv):
    # matrix path, and optionally --measure jaccard or cosine.
    # cosine here is IDF-weighted. the folder name gets a _cosine suffix
    args = list(argv)
    measure = "jaccard"
    if "--measure" in args:
        i = args.index("--measure")
        if i + 1 >= len(args) or args[i + 1] not in MEASURES:
            raise SystemExit(f"--measure must be followed by one of {MEASURES}")
        measure = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1:
        raise SystemExit("usage: python plot_umap.py <matrix.csv> [--measure jaccard|cosine]")
    matrix_path = args[0]
    name = os.path.basename(matrix_path).replace("_matrix.csv", "")
    if measure != "jaccard":
        name += f"_{measure}"
    return matrix_path, name, measure

def idf_weights(X):
    # log(n tumors / n tumors with the gene). genes mutated in nobody get weight 0
    n_tumors = X.shape[0]
    tumors_with_gene = np.asarray(X.sum(axis=0), dtype=np.float64)
    w = np.zeros(X.shape[1], dtype=np.float64)
    mutated = tumors_with_gene > 0
    w[mutated] = np.log(n_tumors / tumors_with_gene[mutated])
    return w

def cosine_similarity(X):
    # IDF-weighted cosine. empty tumors are left as zero vectors.
    # both-empty pairs and the diagonal are set to nan, same as cosine_matrix
    w = idf_weights(X)
    V = X.to_numpy(dtype=np.float64) * w
    norms = np.linalg.norm(V, axis=1)
    nonzero = norms > 0
    V[nonzero] /= norms[nonzero, None]
    sim = V @ V.T
    empty = ~nonzero
    sim[empty[:, None] & empty[None, :]] = np.nan
    np.fill_diagonal(sim, np.nan)
    return sim

def distance_matrix(X, measure):
    # UMAP wants a distance. similarity nan (empty pairs, diagonal) becomes distance 0
    if measure == "jaccard":
        sim = jaccard_matrix(X)
    elif measure == "cosine":
        sim = cosine_similarity(X)
    else:
        raise ValueError(f"unknown measure {measure}")
    dist = np.nan_to_num(1.0 - sim.astype(np.float64), nan=0.0)
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    np.clip(dist, 0.0, None, out=dist)
    return dist

def fit_umap(dist, n_dims):
    import umap
    print(f"  umap {n_dims}d: fitting...", flush=True)
    return umap.UMAP(
        n_components=n_dims,
        metric="precomputed",
        random_state=RANDOM_STATE,
    ).fit_transform(dist)

def plot_cohort(coords, labels, order, n_dims, path, measure):
    fig = plt.figure(figsize=(6, 5) if n_dims == 2 else (7, 6))
    ax = fig.add_subplot(projection="3d") if n_dims == 3 else fig.add_subplot()
    cmap = plt.get_cmap("tab10")
    for i, cohort in enumerate(order):
        mask = labels == cohort
        pts = [coords[mask, d] for d in range(n_dims)]
        ax.scatter(*pts, s=8, alpha=0.75, color=cmap(i % 10), label=cohort, linewidths=0)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    if n_dims == 3:
        ax.set_zlabel("dim 3")
    ax.set_title(f"UMAP ({MEASURE_LABEL[measure]}) by cancer type")
    ax.legend(markerscale=2, fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

def plot_burden(coords, burden, n_dims, path, measure):
    fig = plt.figure(figsize=(6, 5) if n_dims == 2 else (7, 6))
    ax = fig.add_subplot(projection="3d") if n_dims == 3 else fig.add_subplot()
    color = np.asarray(burden, dtype=float) + 1
    norm = LogNorm(vmin=color.min(), vmax=color.max()) if color.max() > color.min() else None
    pts = [coords[:, d] for d in range(n_dims)]
    sc = ax.scatter(*pts, c=color, s=8, alpha=0.75, cmap="viridis", norm=norm, linewidths=0)
    fig.colorbar(sc, ax=ax, shrink=0.75, label="Genes mutated + 1")
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    if n_dims == 3:
        ax.set_zlabel("dim 3")
    ax.set_title(f"UMAP ({MEASURE_LABEL[measure]}) by mutation burden")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

def main():
    matrix_path, name, measure = parse_args(sys.argv[1:])
    if not os.path.exists(matrix_path):
        print(f"Matrix not found: {matrix_path}")
        print("Run python mutation_matrices.py and python make_cancer_genes.py first.")
        return
    try:
        import umap
    except ImportError:
        print("umap-learn is not installed. Run: pip install -r requirements.txt")
        return
    if not hasattr(umap, "UMAP"):
        print("umap-learn is not installed. Run: pip install -r requirements.txt")
        return

    results_dir = os.path.join(OUTPUT_DIR, "results", name)
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    X, cohorts = load_data(matrix_path)
    order = list(cohorts.unique())
    labels = cohorts.to_numpy()
    print(f"Loaded {X.shape[0]} samples and {X.shape[1]} genes ({name})")
    print(f"Measure: {MEASURE_LABEL[measure]}")

    print("Computing distance")
    dist = distance_matrix(X, measure)
    burden = X.sum(axis=1).to_numpy()

    rows = []
    fitted = {}
    for n_dims in DIMS:
        coords = fit_umap(dist, n_dims)
        fitted[n_dims] = coords
        rows.append(pd.DataFrame({
            "sample": X.index,
            "method": "umap",
            "n_dims": n_dims,
            "dim1": coords[:, 0],
            "dim2": coords[:, 1],
            "dim3": coords[:, 2] if n_dims == 3 else np.nan,
        }))
    cache = os.path.join(results_dir, "embeddings.csv")
    pd.concat(rows, ignore_index=True).to_csv(cache, index=False)
    print(f"Embeddings saved to {cache}")

    for n_dims, coords in fitted.items():
        plot_cohort(
            coords, labels, order, n_dims,
            os.path.join(fig_dir, f"umap_{n_dims}d_cohort.png"), measure)
        plot_burden(
            coords, burden, n_dims,
            os.path.join(fig_dir, f"umap_{n_dims}d_burden.png"), measure)
        print(f"  umap {n_dims}d: cohort and burden figures")
    print(f"\nfigs saved to {fig_dir}/")

if __name__ == "__main__":
    main()
