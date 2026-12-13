import os
import json
import urllib.request
import urllib.error
import pandas as pd
from compute_similarity import load_data, OUTPUT_DIR
from make_feature_sets import remove_hypermutated, HYPERMUTATED_CUTOFF

DATA_DIR = "data"
FEATURE_DIR = os.path.join(OUTPUT_DIR, "features")

# same list as https://www.oncokb.org/cancer-genes
# if the download fails with a certificate error:
#   curl -o data/oncokb_cancer_gene_list.json https://www.oncokb.org/api/v1/utils/cancerGeneList
GENE_LIST_URL = "https://www.oncokb.org/api/v1/utils/cancerGeneList"
GENE_LIST_PATH = os.path.join(DATA_DIR, "oncokb_cancer_gene_list.json")

ANNOTATED_ONLY = False  # True keeps only OncoKB-curated genes
USE_ALIASES = True      # match retired symbols like MLL -> KMT2A


def load_gene_list():
    if not os.path.exists(GENE_LIST_PATH):
        os.makedirs(DATA_DIR, exist_ok=True)
        print(f"downloading gene list from {GENE_LIST_URL}")
        try:
            urllib.request.urlretrieve(GENE_LIST_URL, GENE_LIST_PATH)
        except urllib.error.URLError as err:
            if os.path.exists(GENE_LIST_PATH):
                os.remove(GENE_LIST_PATH)
            raise SystemExit(
                f"\ncould not download the gene list: {err.reason}\n"
                "download it with curl instead, then rerun this script:\n"
                f"  curl -o {GENE_LIST_PATH} {GENE_LIST_URL}\n")
    with open(GENE_LIST_PATH) as f:
        genes = json.load(f)
    if ANNOTATED_ONLY:
        genes = [g for g in genes if g.get("oncokbAnnotated")]
    print(f"OncoKB list: {len(genes)} genes (ANNOTATED_ONLY={ANNOTATED_ONLY})")
    return genes


def build_symbol_map(genes):
    canonical = {g["hugoSymbol"] for g in genes}
    mapping = {s: s for s in canonical}
    if not USE_ALIASES:
        return mapping, canonical

    alias_targets = {}
    for g in genes:
        for alias in g.get("geneAliases") or []:
            if alias not in canonical:
                alias_targets.setdefault(alias, set()).add(g["hugoSymbol"])
    ambiguous = 0
    for alias, targets in alias_targets.items():
        if len(targets) == 1:
            mapping[alias] = next(iter(targets))
        else:
            ambiguous += 1
    print(f"alias map: {len(mapping) - len(canonical)} usable, {ambiguous} ambiguous and skipped")
    return mapping, canonical


def filter_matrix(X, mapping):
    keep = [g for g in X.columns if g in mapping]
    filtered = X.loc[:, keep].rename(columns=mapping)
    if filtered.columns.duplicated().any():
        # old and new symbol were both columns
        print(f"merging {int(filtered.columns.duplicated().sum())} duplicate columns created by alias renaming")
        filtered = filtered.T.groupby(level=0).max().T
    return filtered[sorted(filtered.columns)].astype(int)


def match_report(X, filtered, canonical):
    matched = len(filtered.columns)
    return pd.DataFrame([
        {"statistic": "oncokb_genes_in_list", "value": len(canonical)},
        {"statistic": "oncokb_genes_mutated_in_our_data", "value": matched},
        {"statistic": "oncokb_genes_never_mutated_in_our_data", "value": len(canonical) - matched},
        {"statistic": "our_genes_before_filter", "value": X.shape[1]},
        {"statistic": "our_genes_after_filter", "value": matched},
        {"statistic": "our_genes_dropped", "value": X.shape[1] - matched},
    ])


def empty_tumor_report(X, filtered, cohorts):
    before = X.sum(axis=1)
    after = filtered.sum(axis=1)
    rows = []
    for c in sorted(cohorts.unique()):
        in_cohort = cohorts == c
        rows.append({
            "cohort": c,
            "tumors": int(in_cohort.sum()),
            "empty_before_filter": int((before[in_cohort] == 0).sum()),
            "empty_after_filter": int((after[in_cohort] == 0).sum()),
            "median_genes_before": float(before[in_cohort].median()),
            "median_genes_after": float(after[in_cohort].median()),
        })
    return pd.DataFrame(rows)


def drop_empty(matrix):
    matrix = matrix[matrix.sum(axis=1) > 0]
    return matrix.loc[:, matrix.sum(axis=0) > 0]


def save(matrix, name):
    path = os.path.join(FEATURE_DIR, f"{name}_matrix.csv")
    matrix.to_csv(path)
    print(f"{name}: {matrix.shape[0]} tumors x {matrix.shape[1]} genes saved to {path}")


def main():
    os.makedirs(FEATURE_DIR, exist_ok=True)

    X, cohorts = load_data()
    print(f"Loaded {X.shape[0]} tumors x {X.shape[1]} genes")

    genes = load_gene_list()
    mapping, canonical = build_symbol_map(genes)
    filtered = filter_matrix(X, mapping)

    matches = match_report(X, filtered, canonical)
    matches.to_csv(os.path.join(FEATURE_DIR, "oncokb_match_report.csv"), index=False)
    print("\nGene matching:\n", matches.to_string(index=False))

    empties = empty_tumor_report(X, filtered, cohorts)
    empties.to_csv(os.path.join(FEATURE_DIR, "oncokb_empty_tumors.csv"), index=False)
    print("\nTumors left with no mutations:\n", empties.to_string(index=False))

    # all tumors kept, for the stats only. empty rows would distort similarity
    # and clustering, so those use the nonzero version
    save(filtered, "oncokb")

    nonzero = drop_empty(filtered)
    print(f"\ndropped {filtered.shape[0] - nonzero.shape[0]} tumors with no cancer-gene mutations")
    save(nonzero, "oncokb_nonzero")

    # hypermutation is judged on the full burden; 2000 genes makes no sense
    # against the filtered matrix
    no_hyper = drop_empty(remove_hypermutated(filtered, X.sum(axis=1)))
    print(f"hypermutated cutoff {HYPERMUTATED_CUTOFF} applied to unfiltered burden")
    save(no_hyper, "oncokb_no_hypermutated")


if __name__ == "__main__":
    main()
