"""Plot clustering agreement from saved evaluation results.

Run from the project folder:
    python plot_cluster_evaluation.py

Reads evaluation/metrics.csv for the six clustering configurations.
Saves PNG and SVG figures to output/figures/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CLUSTERING_DIR = Path("output/clustering")
OUTPUT_DIR = Path("output/figures")

CONFIGURATIONS = {
    "all_genes": "Jaccard\nAll genes",
    "no_hypermutated_length_weighted": "Length-weighted Jaccard\nNo hypermutated tumors",
    "frequent_genes_no_hypermutated": "Jaccard\nFrequent genes, no hypermutated tumors",
    "all_genes_cosine": "IDF cosine\nAll genes",
    "oncokb_nonzero": "Jaccard\nCancer genes",
    "oncokb_nonzero_cosine": "IDF cosine\nCancer genes",
}


def load_results():
    """Select the highest-ARI full-coverage runs at k=4 and across k=2–8."""
    rows = []

    for folder, label in CONFIGURATIONS.items():
        metrics = pd.read_csv(CLUSTERING_DIR / folder / "evaluation/metrics.csv")

        # Keep runs with an explicit k that assigned every retained tumor.
        runs = metrics[
            metrics["params"].str.fullmatch(r"k=[2-8]", na=False)
            & (metrics["n_evaluated"] == metrics["n_samples"])
            & (metrics["n_noise"] == 0)
        ].copy()

        runs["k"] = runs["params"].str.removeprefix("k=").astype(int)
        runs = runs.dropna(subset=["ARI"])
        k4_runs = runs[runs["k"] == 4]

        if runs.empty or k4_runs.empty:
            raise ValueError(f"Missing valid clustering results for {folder}.")

        k4 = k4_runs.loc[k4_runs["ARI"].idxmax()]
        best = runs.loc[runs["ARI"].idxmax()]

        rows.append({
            "configuration": folder,
            "label": label,
            "n_samples": int(best["n_samples"]),
            "k4_method": k4["method"],
            "k4_ARI": k4["ARI"],
            "best_method": best["method"],
            "best_k": int(best["k"]),
            "best_ARI": best["ARI"],
        })

    return pd.DataFrame(rows)


def main():
    results = load_results()
    positions = np.arange(len(results))
    bar_height = 0.34

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.barh(positions - bar_height / 2, results["k4_ARI"], height=bar_height, color="#8DB7C8", label="Best method at k=4")
    ax.barh(positions + bar_height / 2, results["best_ARI"], height=bar_height, color="#35546F", label="Best method across k=2–8")

    for position, row in results.iterrows():
        ax.text(row["k4_ARI"] + 0.004, position - bar_height / 2, f'{row["k4_ARI"]:.3f}', va="center", fontsize=11)
        ax.text(row["best_ARI"] + 0.004, position + bar_height / 2, f'{row["best_ARI"]:.3f} (k={row["best_k"]})', va="center", fontsize=11)

    ax.set_yticks(positions, results["label"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(0.35, results["best_ARI"].max() + 0.10))
    ax.set_xlabel("Adjusted Rand Index (ARI)", fontsize=13)
    ax.set_title("Cancer-type agreement across representations", fontsize=17, pad=45)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)
    ax.tick_params(axis="y", length=0, labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5EAED")

    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)

    fig.subplots_adjust(left=0.36, right=0.97, top=0.82, bottom=0.12)
    fig.text(0.665, 0.025, "Highest observed ARI; all retained tumors assigned. DBSCAN excluded.", ha="center", fontsize=10)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "clustering_ari_comparison"

    fig.savefig(output_path.with_suffix(".png"), dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), facecolor="white", bbox_inches="tight")
    plt.close(fig)

    print(results.drop(columns="label").to_string(index=False))
    print(f"\nFigures saved to {output_path.resolve()}.png and .svg")


if __name__ == "__main__":
    main()