"""
Standardize the EGFR dataset in place (a backup copy is made first).

For every compound this keeps the largest fragment (drops salts and counter-ions),
neutralizes charges, and re-canonicalizes the SMILES. Rows that become duplicates
(for example the same parent drug as a free base and as a hydrochloride salt) are merged.
If duplicates disagree on Active/Inactive, the whole group is dropped.

Save as DrugDiscoveryAI/standardize_dataset.py and run from the repository root:
    python DrugDiscoveryAI/standardize_dataset.py
Then re-run train_model.py, evaluate_scaffold.py and the tests.
"""

import os
import shutil
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from chem_engine import standardize_smiles  # noqa: E402

CSV = os.path.join(HERE, "data", "egfr_chembl203_bioactivity.csv")
BACKUP = os.path.join(HERE, "data", "egfr_chembl203_bioactivity_before_standardization.csv")


def main():
    df = pd.read_csv(CSV)
    n_start = len(df)
    n_salts = int(df["canonical_smiles"].str.contains(r"\.", regex=True).sum())

    if not os.path.exists(BACKUP):
        shutil.copy(CSV, BACKUP)
        print(f"Backup written to {BACKUP}")

    df["canonical_smiles"] = df["canonical_smiles"].apply(standardize_smiles)
    n_invalid = int(df["canonical_smiles"].isna().sum())
    df = df.dropna(subset=["canonical_smiles"])

    # Groups of identical parent structures whose labels disagree are ambiguous: drop them.
    label_count = df.groupby("canonical_smiles")["class"].nunique()
    conflicting = set(label_count[label_count > 1].index)
    n_conflict_rows = int(df["canonical_smiles"].isin(conflicting).sum())
    df = df[~df["canonical_smiles"].isin(conflicting)]

    # Remaining duplicates agree on the label: keep the most potent measurement.
    n_before_dedup = len(df)
    if "pIC50" in df.columns:
        df = df.sort_values("pIC50", ascending=False)
    df = df.drop_duplicates(subset="canonical_smiles", keep="first").reset_index(drop=True)
    n_duplicates = n_before_dedup - len(df)

    df.to_csv(CSV, index=False)

    print(f"Rows at start:                         {n_start}")
    print(f"Rows with a '.' (salt / fragments):    {n_salts}")
    print(f"Rows removed, SMILES failed to parse:  {n_invalid}")
    print(f"Rows removed, conflicting labels:      {n_conflict_rows}")
    print(f"Rows removed, duplicate parent:        {n_duplicates}")
    print(f"Rows at end:                           {len(df)}")
    print(f"Class counts (1=Active, 0=Inactive):   {df['class'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
