import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from compute_similarity import OUTPUT_DIR, load_data

CLASS_DIR = os.path.join(OUTPUT_DIR, "classification")
N_SPLITS = 5
RANDOM_STATE = 0
# trees in the random forest. this sample size does not need more than this
N_ESTIMATORS = 200
LOGISTIC_MAX_ITER = 2000

# frequent_genes_no_hypermutated was selected with cohort labels, so those
# scores are a little optimistic. the cancer-gene list does not use the labels.
DEFAULT_MATRICES = [
    os.path.join(OUTPUT_DIR, "combined_matrix.csv"),
    os.path.join(OUTPUT_DIR, "features", "frequent_genes_no_hypermutated_matrix.csv"),
    os.path.join(OUTPUT_DIR, "features", "cancer_genes_matrix.csv"),
]
MODELS = ["majority", "burden", "logistic_regression", "random_forest"]


def matrix_name(path):
    # combined_matrix.csv is the all-gene matrix. other files already carry their name
    base = os.path.basename(path)
    if base == "combined_matrix.csv":
        return "all_genes"
    return base.replace("_matrix.csv", "")

def fit_predict(model_name, X, y, train, test):
    # one fold. majority ignores the genes. burden uses only the row sum.
    # the other two models see the full 0/1 matrix
    y_train = y[train]
    if model_name == "majority":
        values, counts = np.unique(y_train, return_counts=True)
        guess = values[int(np.argmax(counts))]
        return np.full(len(test), guess)

    if model_name == "burden":
        burden = X.sum(axis=1).reshape(-1, 1)
        model = LogisticRegression(max_iter=LOGISTIC_MAX_ITER, random_state=RANDOM_STATE)
        model.fit(burden[train], y_train)
        return model.predict(burden[test])

    if model_name == "logistic_regression":
        model = LogisticRegression(max_iter=LOGISTIC_MAX_ITER, random_state=RANDOM_STATE)
        model.fit(X[train], y_train)
        return model.predict(X[test])

    if model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X[train], y_train)
        return model.predict(X[test])

    raise ValueError(f"unknown model {model_name}")

def cross_validate(model_name, X, y):
    # out-of-fold predictions. every tumor is tested once
    folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    pred = np.empty(len(y), dtype=object)
    for fold, (train, test) in enumerate(folds.split(X, y), start=1):
        print(f"  {model_name} fold {fold}/{N_SPLITS}", flush=True)
        pred[test] = fit_predict(model_name, X, y, train, test)
    return pred

def score_predictions(model_name, y, pred, order):
    # one overall row, one row per cohort, and the confusion counts
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=order, average=None, zero_division=0)
    overall = {
        "model": model_name,
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro", labels=order, zero_division=0)), 4),
    }
    per_class = pd.DataFrame({
        "model": model_name,
        "cohort": order,
        "precision": np.round(precision, 4),
        "recall": np.round(recall, 4),
        "f1": np.round(f1, 4),
        "support": support.astype(int),
    })
    counts = confusion_matrix(y, pred, labels=order)
    rows = []
    for i, true_cohort in enumerate(order):
        for j, predicted_cohort in enumerate(order):
            rows.append({
                "model": model_name,
                "true_cohort": true_cohort,
                "predicted_cohort": predicted_cohort,
                "count": int(counts[i, j]),
            })
    wide = pd.DataFrame(counts, index=order, columns=order)
    return overall, per_class, pd.DataFrame(rows), wide

def run(path):
    name = matrix_name(path)
    out_dir = os.path.join(CLASS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    X_df, cohorts = load_data(path)
    order = list(cohorts.unique())
    y = cohorts.to_numpy()
    X = X_df.to_numpy(dtype=np.float64)
    counts = pd.Series(y).value_counts()
    largest = counts.idxmax()

    print(f"\n{name}: {X.shape[0]} samples, {X.shape[1]} genes")
    print(counts.reindex(order).to_string())
    print(f"Largest cohort is {largest} ({int(counts[largest])}/{len(y)} = {counts[largest] / len(y):.4f})")
    print(f"{N_SPLITS}-fold stratified cross-validation")
    print("burden is the number of mutated genes in this matrix, not a separate all-gene count")

    predictions = {"sample": X_df.index, "cohort": y}
    overall_rows = []
    per_class_rows = []
    confusion_rows = []
    for model_name in MODELS:
        pred = cross_validate(model_name, X, y)
        predictions[model_name] = pred
        overall, per_class, confusion, wide = score_predictions(model_name, y, pred, order)
        overall_rows.append(overall)
        per_class_rows.append(per_class)
        confusion_rows.append(confusion)
        print(f"\n{model_name}: accuracy {overall['accuracy']:.4f}, "
              f"balanced accuracy {overall['balanced_accuracy']:.4f}, "
              f"macro F1 {overall['macro_f1']:.4f}")
        print(per_class.to_string(index=False))
        print(f"\n{model_name} confusion (rows are true, columns are predicted):")
        print(wide.to_string())

    metrics = pd.DataFrame(overall_rows)
    per_class = pd.concat(per_class_rows, ignore_index=True)
    confusion = pd.concat(confusion_rows, ignore_index=True)
    metrics.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    per_class.to_csv(os.path.join(out_dir, "per_class.csv"), index=False)
    confusion.to_csv(os.path.join(out_dir, "confusion.csv"), index=False)
    pd.DataFrame(predictions).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    print("\nMetrics:\n", metrics.to_string(index=False))
    print(f"\nResults saved to {out_dir}/")

def main():
    if len(sys.argv) > 1:
        paths = sys.argv[1:]
    else:
        paths = DEFAULT_MATRICES
    for path in paths:
        if not os.path.exists(path):
            print(f"Matrix not found: {path}")
            print("Run python mutation_matrices.py and python make_cancer_genes.py first.")
            continue
        run(path)

if __name__ == "__main__":
    main()
