"""
Unit tests for chem_engine.py and similarity_engine.py.

Save as DrugDiscoveryAI/tests/test_chem_engine.py, then from the repository root run:
    pip install pytest
    python -m pytest DrugDiscoveryAI/tests -v

Until the osimertinib and dacomitinib SMILES in similarity_engine.py are corrected,
test_reference_drug_formulas is expected to fail for those two drugs.
"""

import os
import sys

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chem_engine import (  # noqa: E402
    DESCRIPTOR_NAMES,
    calculate_descriptors,
    compute_morgan_fingerprint,
    evaluate_drug_likeness,
    generate_3d_conformer_block,
    validate_smiles,
)
from similarity_engine import APPROVED_EGFR_DRUGS, EGFRSimilarityEngine  # noqa: E402

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
LONG_ALKANE = "C" * 40  # heavy, greasy and flexible: breaks several rules on purpose


def mol_of(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return mol


# ---------- SMILES validation ----------

def test_validate_smiles_accepts_valid_input():
    ok, mol, canonical = validate_smiles("  " + ASPIRIN + "  ")
    assert ok and mol is not None
    assert Chem.MolFromSmiles(canonical) is not None


@pytest.mark.parametrize("bad", ["", "   ", "not_a_smiles", None])
def test_validate_smiles_rejects_bad_input(bad):
    ok, mol, message = validate_smiles(bad)
    assert not ok
    assert mol is None
    assert isinstance(message, str) and message


# ---------- Descriptors ----------

def test_descriptor_names_and_count():
    assert len(DESCRIPTOR_NAMES) == 10
    desc = calculate_descriptors(mol_of(ASPIRIN))
    assert set(DESCRIPTOR_NAMES) <= set(desc)


def test_descriptor_values_for_aspirin():
    desc = calculate_descriptors(mol_of(ASPIRIN))
    assert desc["MolWt"] == pytest.approx(180.159, abs=0.01)
    assert desc["NumHDonors"] == 1
    assert desc["HeavyAtomCount"] == 13
    assert 0.0 < desc["QED"] < 1.0


def test_descriptors_of_none_is_empty():
    assert calculate_descriptors(None) == {}


# ---------- Fingerprints ----------

def test_morgan_fingerprint_shape_and_determinism():
    mol = mol_of(ASPIRIN)
    fp1, _ = compute_morgan_fingerprint(mol)
    fp2, _ = compute_morgan_fingerprint(mol)
    assert fp1.shape == (2048,)
    assert fp1.sum() > 0
    assert np.array_equal(fp1, fp2)


def test_bitinfo_keys_are_exactly_the_on_bits():
    # The SHAP atom highlighting relies on this: every active bit must map to atoms.
    fp, bit_info = compute_morgan_fingerprint(mol_of(ASPIRIN), return_bitinfo=True)
    assert set(bit_info) == set(np.flatnonzero(fp).tolist())


def test_bitinfo_does_not_change_the_fingerprint():
    mol = mol_of(ASPIRIN)
    fp_plain, _ = compute_morgan_fingerprint(mol)
    fp_info, _ = compute_morgan_fingerprint(mol, return_bitinfo=True)
    assert np.array_equal(fp_plain, fp_info)


# ---------- Lipinski / Veber ----------

def test_aspirin_passes_both_rule_sets():
    result = evaluate_drug_likeness(mol_of(ASPIRIN))
    assert result["lipinski"]["violations_count"] == 0
    assert result["lipinski"]["status"] == "Pass"
    assert result["veber"]["status"] == "Pass"


def test_large_flexible_molecule_fails_both_rule_sets():
    result = evaluate_drug_likeness(mol_of(LONG_ALKANE))
    assert result["lipinski"]["violations_count"] >= 2
    assert result["lipinski"]["status"] == "Fail"
    assert result["veber"]["status"] == "Fail"


def test_drug_likeness_of_none_reports_error():
    assert "error" in evaluate_drug_likeness(None)


# ---------- 3D conformer ----------

def test_3d_conformer_for_valid_molecule():
    ok, mol_block, pdb_block = generate_3d_conformer_block(mol_of(ASPIRIN))
    assert ok
    assert "V2000" in mol_block
    assert "ATOM" in pdb_block or "HETATM" in pdb_block


def test_3d_conformer_for_none_fails_cleanly():
    ok, _, _ = generate_3d_conformer_block(None)
    assert not ok


# ---------- Reference drugs (similarity_engine.py) ----------

@pytest.mark.parametrize("drug", APPROVED_EGFR_DRUGS, ids=[d["name"] for d in APPROVED_EGFR_DRUGS])
def test_reference_drug_formulas(drug):
    mol = Chem.MolFromSmiles(drug["smiles"])
    assert mol is not None, f"{drug['name']} SMILES does not parse"
    assert CalcMolFormula(mol) == drug["formula"]


def test_all_reference_drugs_load():
    engine = EGFRSimilarityEngine()
    assert len(engine.reference_drugs) == len(APPROVED_EGFR_DRUGS)


@pytest.mark.parametrize("drug", APPROVED_EGFR_DRUGS, ids=[d["name"] for d in APPROVED_EGFR_DRUGS])
def test_each_drug_is_its_own_nearest_neighbour(drug):
    engine = EGFRSimilarityEngine()
    top = engine.search_similar_drugs(mol_of(drug["smiles"]), top_k=1)[0]
    assert top["name"] == drug["name"]
    assert top["similarity"] == pytest.approx(1.0)


def test_similarity_search_handles_none():
    assert EGFRSimilarityEngine().search_similar_drugs(None) == []