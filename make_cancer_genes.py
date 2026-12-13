import os
import pandas as pd
from compute_similarity import OUTPUT_DIR, load_data

FEATURE_DIR = os.path.join(OUTPUT_DIR, "features")
GENE_LIST = "cancer_genes.tsv"
MATRIX_PATH = os.path.join(OUTPUT_DIR, "combined_matrix.csv")

# same cutoffs as make_feature_sets.py
MIN_FRACTION = 0.02
HYPERMUTATED_CUTOFF = 2000
CANDIDATE_CUTOFFS = [250, 500, 1000, 2000]


def read_cancer_genes(path):
    # OncoKB cancer gene list. columns used here are the Hugo symbol,
    # the source flags, and comma-separated old names
    return pd.read_csv(path, sep="\t", dtype=str)

def match_genes(columns, table):
    # keep a matrix column when its name is a current symbol or an old alias.
    # returns the columns to keep, how many matched each way, and list genes
    # that never appear in the matrix
    symbols = set(table["Hugo Symbol"].dropna())
    alias_of = {}
    for symbol, raw in zip(table["Hugo Symbol"], table["Gene Aliases"]):
        if pd.isna(raw):
            continue
        for alias in str(raw).split(","):
            alias = alias.strip()
            if alias and alias not in symbols:
                alias_of[alias] = symbol

    keep = []
    n_symbol = 0
    n_alias = 0
    matched = set()
    for gene in columns:
        if gene in symbols:
            keep.append(gene)
            n_symbol += 1
            matched.add(gene)
        elif gene in alias_of:
            keep.append(gene)
            n_alias += 1
            matched.add(alias_of[gene])
    missing = sorted(symbols - matched)
    return keep, n_symbol, n_alias, missing

def frequent_genes(X, cohorts):
    # genes mutated in more than MIN_FRACTION of tumors in at least one cohort
    keep = pd.Series(False, index=X.columns)
    for c in cohorts.unique():
        frac = X[cohorts == c].mean(axis=0)
        keep = keep | (frac > MIN_FRACTION)
    return X.loc[:, keep]

def remove_hypermutated(X, burden):
    # keep tumors under the cutoff, then drop genes that are now all zero
    kept = X[burden < HYPERMUTATED_CUTOFF]
    return kept.loc[:, kept.sum(axis=0) > 0]

def print_cutoff_counts(burden, cohorts):
    rows = []
    for cutoff in CANDIDATE_CUTOFFS:
        row = {"cutoff": cutoff}
        for c in cohorts.unique():
            row[c] = int((burden[cohorts == c] > cutoff).sum())
        row["total"] = int((burden > cutoff).sum())
        rows.append(row)
    print("\nTumors flagged as hypermutated at each candidate cutoff:")
    print(pd.DataFrame(rows).to_string(index=False))

def save(matrix, name):
    path = os.path.join(FEATURE_DIR, f"{name}_matrix.csv")
    matrix.to_csv(path)
    print(f"{name} matrix saved to {path} with {matrix.shape[0]} samples and {matrix.shape[1]} genes")

def main():
    if not os.path.exists(MATRIX_PATH):
        print(f"Matrix not found: {MATRIX_PATH}")
        print("Run python mutation_matrices.py first.")
        return
    if not os.path.exists(GENE_LIST):
        print(f"Missing {GENE_LIST}")
        return

    os.makedirs(FEATURE_DIR, exist_ok=True)
    X, cohorts = load_data(MATRIX_PATH)
    burden = X.sum(axis=1)
    print(f"Loaded {X.shape[0]} tumors x {X.shape[1]} genes")

    print_cutoff_counts(burden, cohorts)
    flagged = int((burden > HYPERMUTATED_CUTOFF).sum())
    print(f"\nUsing cutoff of {HYPERMUTATED_CUTOFF} genes, {flagged} tumors flagged as hypermutated")

    no_hyper = remove_hypermutated(X, burden)
    frequent = frequent_genes(no_hyper, cohorts.loc[no_hyper.index])
    save(frequent, "frequent_genes_no_hypermutated")

    table = read_cancer_genes(GENE_LIST)
    keep, n_symbol, n_alias, missing = match_genes(X.columns, table)
    print(f"\nCancer gene list: {len(table)} genes in {GENE_LIST}")
    print(f"Matched {n_symbol} matrix genes by current symbol and {n_alias} by an old alias")
    print(f"{len(missing)} list genes are not in the matrix")
    if missing:
        print("Examples not in the matrix:", missing[:15])

    cancer = X.loc[:, keep]
    nonzero = cancer.loc[:, cancer.sum(axis=0) > 0]
    dropped = cancer.shape[1] - nonzero.shape[1]
    if dropped:
        print(f"Dropped {dropped} cancer genes that are never mutated in these tumors")
    save(nonzero, "cancer_genes")

if __name__ == "__main__":
    main()
