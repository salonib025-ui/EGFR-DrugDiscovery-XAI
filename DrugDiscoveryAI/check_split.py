import numpy as np, pandas as pd
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

df = pd.read_csv("DrugDiscoveryAI/data/egfr_chembl203_bioactivity.csv")
mols = [Chem.MolFromSmiles(s) for s in df.canonical_smiles]
keep = [m is not None for m in mols]
df = df[keep].reset_index(drop=True); mols = [m for m in mols if m]

X = np.array([list(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)) for m in mols])
y = df["class"].values

# scaffold split: whole scaffold groups go to train or test
groups = defaultdict(list)
for i, m in enumerate(mols):
    groups[MurckoScaffold.MurckoScaffoldSmiles(mol=m)].append(i)
sets = sorted(groups.values(), key=len, reverse=True)
train, test = [], []
for g in sets:
    (train if len(train) < 0.8 * len(df) else test).extend(g)

for name, clf in [("RandomForest", RandomForestClassifier(300, random_state=0)),
                  ("LogReg baseline", LogisticRegression(max_iter=2000))]:
    clf.fit(X[train], y[train])
    p = clf.predict_proba(X[test])[:, 1]
    print(name, "ROC-AUC", round(roc_auc_score(y[test], p), 3),
          "PR-AUC", round(average_precision_score(y[test], p), 3))