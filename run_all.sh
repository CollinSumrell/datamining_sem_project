#!/usr/bin/env bash

# first time: chmod +x run_all.sh
#
# needs in data/: the four cbioportal study folders (google doc links)
# only for RUN_WEIGHTED=1:
#   gencode.v50.pc_transcripts.fa.gz (https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/gencode.v50.pc_transcripts.fa.gz)
#   hgnc_complete_set.txt (https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt)
# if the oncokb download fails with a certificate error:
#   curl -o data/oncokb_cancer_gene_list.json https://www.oncokb.org/api/v1/utils/cancerGeneList

set -e
cd "$(dirname "$0")"

if [ -f venv/bin/activate ]; then
    source venv/bin/activate
fi

RUN_WEIGHTED=1
MEASURES=(jaccard cosine)

# "" means the full combined matrix
FEATURE_SETS=(
    ""
    "output/features/frequent_genes_matrix.csv"
    "output/features/no_hypermutated_matrix.csv"
    "output/features/frequent_genes_no_hypermutated_matrix.csv"
    "output/features/oncokb_nonzero_matrix.csv"
    "output/features/oncokb_no_hypermutated_matrix.csv"
)
WEIGHTED_SETS=(
    ""
    "output/features/no_hypermutated_matrix.csv"
)
CLUSTER_SETS=(
    ""
    "output/features/frequent_genes_no_hypermutated_matrix.csv"
    "output/features/oncokb_nonzero_matrix.csv"
    "output/features/oncokb_no_hypermutated_matrix.csv"
)
WEIGHTED_CLUSTER_SETS=(
    "output/features/no_hypermutated_matrix.csv"
)
# the fast test reuses saved scores, which is only valid when gene selection
# ignores the cancer labels. frequent-gene selection doesn't, so those sets
# use permutation_test_frequent.py instead
FAST_PERM_SETS=(
    ""
    "output/features/no_hypermutated_matrix.csv"
    "output/features/oncokb_nonzero_matrix.csv"
    "output/features/oncokb_no_hypermutated_matrix.csv"
)
FAST_PERM_WEIGHTED_SETS=(
    ""
    "output/features/no_hypermutated_matrix.csv"
)
LABEL_DEPENDENT_SETS=(
    "output/combined_matrix.csv"
    "output/features/no_hypermutated_matrix.csv"
)
FREQUENT_PERMUTATIONS=499

step() {
    echo
    echo "=================================================="
    echo "  $1"
    echo "=================================================="
}

# must match parse_run_args in compute_similarity.py
run_name() {
    local name
    if [ -z "$1" ]; then
        name="all_genes"
    else
        name=$(basename "$1" _matrix.csv)
    fi
    if [ "$3" = "weighted" ]; then
        name="${name}_length_weighted"
    fi
    if [ "$2" != "jaccard" ]; then
        name="${name}_${2}"
    fi
    echo "$name"
}

similarity_dir() {
    local name
    name=$(run_name "$1" "$2" "$3")
    if [ "$name" = "all_genes" ]; then
        echo "output"
    else
        echo "output/results/$name"
    fi
}

cluster_dir() {
    echo "output/clustering/$(run_name "$1" "$2" "$3")"
}

label() {
    echo "${1:-all genes} ($2${3:+, length weighted})"
}

step "Checking input data"
for study in coadread luad prad ucec; do
    file="data/${study}_tcga_pan_can_atlas_2018/data_mutations.txt"
    if [ ! -f "$file" ]; then
        echo "Missing $file"
        exit 1
    fi
done
if [ "$RUN_WEIGHTED" = "1" ]; then
    missing_lengths=0
    if ! ls data/gencode.*.pc_transcripts.fa.gz > /dev/null 2>&1; then
        echo "Missing data/gencode.vNN.pc_transcripts.fa.gz"
        missing_lengths=1
    fi
    if [ ! -f data/hgnc_complete_set.txt ]; then
        echo "Missing data/hgnc_complete_set.txt"
        missing_lengths=1
    fi
    if [ "$missing_lengths" = "1" ]; then
        echo "*** skipping length-weighted runs (set RUN_WEIGHTED=0 to silence this) ***"
        RUN_WEIGHTED=0
    fi
fi
echo "All required input files found"

step "1. Building mutation matrices"
python mutation_matrices.py

step "2. Building feature sets"
python make_feature_sets.py

step "3. Building OncoKB feature sets"
python make_oncokb_set.py

if [ "$RUN_WEIGHTED" = "1" ]; then
    step "4. Getting gene lengths"
    python make_gene_lengths.py
fi

for measure in "${MEASURES[@]}"; do
    for matrix in "${FEATURE_SETS[@]}"; do
        step "5. Similarity: $(label "$matrix" "$measure")"
        python compute_similarity.py $matrix --measure "$measure"
    done
    if [ "$RUN_WEIGHTED" = "1" ]; then
        for matrix in "${WEIGHTED_SETS[@]}"; do
            step "5. Similarity: $(label "$matrix" "$measure" weighted)"
            python compute_similarity.py $matrix --weighted --measure "$measure"
        done
    fi
done

for measure in "${MEASURES[@]}"; do
    for matrix in "${CLUSTER_SETS[@]}"; do
        step "6. Clustering: $(label "$matrix" "$measure")"
        python cluster_tumors.py $matrix --measure "$measure"
    done
    if [ "$RUN_WEIGHTED" = "1" ]; then
        for matrix in "${WEIGHTED_CLUSTER_SETS[@]}"; do
            step "6. Clustering: $(label "$matrix" "$measure" weighted)"
            python cluster_tumors.py $matrix --weighted --measure "$measure"
        done
    fi
done

for measure in "${MEASURES[@]}"; do
    for matrix in "${FAST_PERM_SETS[@]}"; do
        step "7. Permutation test: $(label "$matrix" "$measure")"
        python permutation_test.py "$(similarity_dir "$matrix" "$measure" "")/pairwise_similarity.npz"
    done
    if [ "$RUN_WEIGHTED" = "1" ]; then
        for matrix in "${FAST_PERM_WEIGHTED_SETS[@]}"; do
            step "7. Permutation test: $(label "$matrix" "$measure" weighted)"
            python permutation_test.py "$(similarity_dir "$matrix" "$measure" weighted)/pairwise_similarity.npz"
        done
    fi
done

# slow: gene selection is redone on every shuffle
for measure in "${MEASURES[@]}"; do
    for matrix in "${LABEL_DEPENDENT_SETS[@]}"; do
        step "7. Permutation test, frequent genes: $(label "$matrix" "$measure")"
        python permutation_test_frequent.py "$matrix" --permutations "$FREQUENT_PERMUTATIONS" --measure "$measure"
    done
done

for measure in "${MEASURES[@]}"; do
    for matrix in "${CLUSTER_SETS[@]}"; do
        step "8. Evaluation: $(label "$matrix" "$measure")"
        python evaluate_clusters.py "$(cluster_dir "$matrix" "$measure" "")"
    done
    if [ "$RUN_WEIGHTED" = "1" ]; then
        for matrix in "${WEIGHTED_CLUSTER_SETS[@]}"; do
            step "8. Evaluation: $(label "$matrix" "$measure" weighted)"
            python evaluate_clusters.py "$(cluster_dir "$matrix" "$measure" weighted)"
        done
    fi
done

# python visualize.py

step "Done"
echo "OncoKB gene matching:  output/features/oncokb_match_report.csv"
echo "Tumors left empty:     output/features/oncokb_empty_tumors.csv"
echo "Similarity results:    output/ (all genes) and output/results/<feature set>/"
echo "Clustering results:    output/clustering/<feature set>/"
