"""
Leakage-aware evaluation for the EGFR (CHEMBL203) pipeline.

Run from the project folder (next to train_model.py):
    python evaluate_scaffold.py

It reuses the exact features from train_model.py (scaled RDKit descriptors +
2048-bit Morgan fingerprints) and compares, for two baselines and your two models:

  1. Random stratified 80/20 split   (what train_model.py does today)
  2. Scaffold 80/20 split            (whole Bemis-Murcko scaffold groups stay together)
  3. Scaffold 5-fold GroupKFold      (mean +/- std across folds)

Each is run twice: on the full CSV, and with the ~30 handwritten negatives from
fetch_data.py removed. Nothing in models/ is overwritten. Results are also saved
to scaffold_eval_results.json.
"""

import json
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from train_model import DATA_PATH, extract_features_from_smiles

# Handwritten inactive entries from get_curated_egfr_fallback_dataset() in fetch_data.py
from fetch_data import get_curated_egfr_fallback_dataset
HANDWRITTEN_NEGATIVES = {r["molecule_chembl_id"] for r in get_curated_egfr_fallback_dataset()}

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def make_models():
    # Same hyperparameters as train_model.py, plus two baselines.
    return {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression (baseline)": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=18, min_samples_split=4,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.08, max_depth=5, random_state=42,
        ),
    }


def score(y_true, prob, pred):
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }
    if len(set(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
        out["pr_auc"] = float(average_precision_score(y_true, prob))
    else:  # a fold with only one class cannot give AUC
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def fit_eval(desc, fp, y, train_idx, test_idx):
    # Scaler is fit on the training descriptors only (as in train_model.py).
    scaler = StandardScaler().fit(desc[train_idx])
    X_train = np.hstack([scaler.transform(desc[train_idx]), fp[train_idx]])
    X_test = np.hstack([scaler.transform(desc[test_idx]), fp[test_idx]])

    results = {}
    for name, model in make_models().items():
        model.fit(X_train, y[train_idx])
        prob = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
        res = score(y[test_idx], prob, pred)
        res["confusion_matrix"] = confusion_matrix(y[test_idx], pred, labels=[0, 1]).tolist()
        results[name] = res
    return results


def scaffold_split(scaffolds, train_frac=0.8):
    groups = defaultdict(list)
    for i, s in enumerate(scaffolds):
        groups[s].append(i)
    ordered = sorted(groups.values(), key=len, reverse=True)
    n_train = int(train_frac * len(scaffolds))
    train, test = [], []
    for g in ordered:
        (train if len(train) + len(g) <= n_train else test).extend(g)
    return np.array(train), np.array(test)


def single_table(results):
    rows = {n: {m: r[m] for m in METRICS} for n, r in results.items()}
    return pd.DataFrame(rows).T.round(3).to_string()


def cv_scaffold(desc, fp, y, groups, n_splits=5):
    per_model = defaultdict(list)
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(desc, y, groups):
        for name, res in fit_eval(desc, fp, y, train_idx, test_idx).items():
            per_model[name].append(res)
    summary = {}
    for name, fold_results in per_model.items():
        summary[name] = {}
        for m in METRICS:
            vals = np.array([r[m] for r in fold_results], dtype=float)
            summary[name][m] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals))}
    return summary


def cv_table(summary):
    rows = {
        n: {m: f"{v[m]['mean']:.3f} +/- {v[m]['std']:.3f}" for m in METRICS}
        for n, v in summary.items()
    }
    return pd.DataFrame(rows).T.to_string()


def main():
    df_all = pd.read_csv(DATA_PATH)
    all_results = {}

    for exclude in (False, True):
        label = "WITHOUT handwritten negatives" if exclude else "FULL dataset"
        df = df_all.copy()
        if exclude:
            if "molecule_chembl_id" not in df.columns:
                print("No molecule_chembl_id column; cannot exclude handwritten rows.")
                continue
            df = df[~df["molecule_chembl_id"].isin(HANDWRITTEN_NEGATIVES)].reset_index(drop=True)

        desc, fp, valid = extract_features_from_smiles(df["canonical_smiles"].tolist())
        df = df.iloc[valid].reset_index(drop=True)
        y = df["class"].values.astype(int)
        scaffolds = [
            MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s))
            for s in df["canonical_smiles"]
        ]
        groups = pd.factorize(pd.Series(scaffolds))[0]

        print("\n" + "=" * 78)
        print(f"{label}: {len(y)} compounds | Active={int((y == 1).sum())} "
              f"Inactive={int((y == 0).sum())} | unique scaffolds={len(set(scaffolds))}")
        print("=" * 78)

        idx = np.arange(len(y))

        tr, te = train_test_split(idx, test_size=0.20, random_state=42, stratify=y)
        random_res = fit_eval(desc, fp, y, tr, te)
        print(f"\n[1] Random stratified split (test n={len(te)}) -- current train_model.py")
        print(single_table(random_res))

        tr, te = scaffold_split(scaffolds)
        scaffold_res = fit_eval(desc, fp, y, tr, te)
        print(f"\n[2] Scaffold split (train n={len(tr)}, test n={len(te)})")
        print(single_table(scaffold_res))
        for name in ("Random Forest", "Gradient Boosting"):
            print(f"    confusion matrix [[TN, FP], [FN, TP]] {name}: "
                  f"{scaffold_res[name]['confusion_matrix']}")

        cv_res = cv_scaffold(desc, fp, y, groups, n_splits=5)
        print("\n[3] Scaffold 5-fold GroupKFold (mean +/- std)")
        print(cv_table(cv_res))

        all_results[label] = {
            "n_compounds": int(len(y)),
            "random_split": random_res,
            "scaffold_split": scaffold_res,
            "scaffold_5fold": cv_res,
        }

    with open("scaffold_eval_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved scaffold_eval_results.json")


if __name__ == "__main__":
    main()
