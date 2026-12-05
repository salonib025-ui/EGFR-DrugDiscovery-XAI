from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from similarity_engine import APPROVED_EGFR_DRUGS

for d in APPROVED_EGFR_DRUGS:
    m = Chem.MolFromSmiles(d["smiles"])
    f = CalcMolFormula(m) if m else "INVALID"
    print(f"{d['name']:26} stored={d['formula']:16} computed={f:16} {'OK' if f == d['formula'] else 'MISMATCH'}")