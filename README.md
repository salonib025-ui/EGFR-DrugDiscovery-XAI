# 🧬 Explainable AI-Based Drug Discovery Assistant for Early Molecular Screening
### Target: Human EGFR (*Epidermal Growth Factor Receptor* / ChEMBL ID: CHEMBL203) Virtual Screening

An end-to-end, interpretable machine-learning app that predicts whether a compound is likely to be an **EGFR** kinase inhibitor (Active: IC50 ≤ 1,000 nM, Inactive: IC50 ≥ 10,000 nM), explains each prediction with **SHAP** and atom-level highlighting, checks **Lipinski & Veber** drug-likeness, compares compounds with approved EGFR inhibitors using **Tanimoto similarity**, includes a local **Ollama** chemoinformatics tutor, and generates **PDF screening reports**.

> This is a computational prioritisation tool. Predictions have not been experimentally validated and are not a substitute for lab testing.

## 📸 Screenshots
 |Overview | Molecular screening |
 | :---: | :---: |
 | ![Overview](docs/overview.png) | ![Molecular screening](docs/molecular_screening.png) |

| SHAP explanation | Drug-likeliness |
| :---: | :---: |
| ![SHAP atom-level highlighting](docs/explainable_ai.png) | ![Drug-likeness radar](docs/drug_likeliness.png) |

| Model performance | Screening reports |
| :---: | :---: |
| ![Similarity search](docs/model_performance.png) | ![Similarity search](docs/screening_reports.png) |

---

## 🌟 Key Capabilities

1. **SMILES Processing & 2D/3D Molecular Visualization**:
   - SMILES validation, sanitization, and canonicalization via RDKit.
   - 2D structure diagram generation.
   - Interactive 3D conformer generation using ETKDGv3 and MMFF94 force-field minimization, rendered with Py3Dmol.

2. **Dual-Model Virtual Screening**:
   - **Random Forest** and **Gradient Boosting** classifiers on 2048-bit Morgan (ECFP4) fingerprints plus standardized RDKit descriptors.
   - The descriptor scaler is fit on training data only.
   - Evaluated with scaffold-grouped cross-validation against logistic regression and majority-class baselines (see [Model Performance](#-model-performance)).

3. **Explainable AI (SHAP) with Atom-Level Highlighting**:
   - `TreeExplainer` decomposes each prediction into per-feature contributions.
   - SHAP values of active Morgan fingerprint bits are mapped back to atoms with RDKit `bitInfo`, and the atoms are coloured on the 2D structure:
     - 🟢 **Green**: atoms in fragments that push the model toward *Active*.
     - 🔴 **Red**: atoms in fragments that push the model toward *Inactive*.
   - The highlighting explains the **model's** behaviour. It is a heuristic projection of fingerprint-bit contributions onto atoms and does not show physical binding interactions.

4. **Oral Drug-Likeness Scorecard**:
   - **Lipinski's Rule of Five**: Molecular Weight (≤ 500 Da), LogP (≤ 5), HBD (≤ 5), HBA (≤ 10).
   - **Veber's Rule**: Rotatable Bonds (≤ 10), TPSA (≤ 140 Å²).
   - Plotly radar chart comparing query properties to the drug-like limits.

5. **Approved EGFR Inhibitor Similarity Search**:
   - Morgan fingerprint (ECFP4) Tanimoto similarity against:
     - **Gefitinib** (1st gen), **Erlotinib** (1st gen)
     - **Afatinib** (2nd gen, covalent), **Dacomitinib** (2nd gen, pan-HER)
     - **Osimertinib** (3rd gen, mutant-selective), **Lapatinib** (dual EGFR/HER2)

6. **Local Ollama Chemoinformatics Tutor**:
   - Uses local models (`gemma3:1b`, `phi4-mini`) for conversational explanations of results.

7. **PDF Screening Report**:
   - ReportLab report with structure diagrams, predictions, predicted-probability meters, drug-likeness scorecards, SHAP feature rankings, and similarity tables.

8. **Herbarium Alpinum Design System**:
   - Adapted from the *Herbarium Alpinum, The Edelweiss Folio* design language (`https://ui.oiloil.org/works/herbarium/live/index.html`).
   - Centralized semantic tokens in `design_tokens.py`.
   - Persistent 8-section navigation:
     `01 / Overview` · `02 / Molecular Screening` · `03 / Explainable AI` · `04 / Drug-Likeness` · `05 / Similarity Search` · `06 / Model Performance` · `07 / Screening Reports` · `08 / Methodology`.

---

## 📁 Project Architecture

```
.streamlit/
└── config.toml             # Streamlit theme configuration
DrugDiscoveryAI/
├── app.py                  # Streamlit web application (8 sections)
├── design_tokens.py        # Semantic design tokens & Plotly theme builder
├── chem_engine.py          # RDKit engine (2D SVG, 3D conformer, descriptors, fingerprints)
├── fetch_data.py           # ChEMBL REST API data download & preprocessing
├── train_model.py          # Training pipeline (Random Forest & Gradient Boosting)
├── evaluate_scaffold.py    # Scaffold split / scaffold 5-fold evaluation with baselines
├── standardize_dataset.py  # One-off cleanup: largest fragment, neutralize, merge duplicates
├── ai_model.py             # Inference wrapper
├── explainability.py       # SHAP TreeExplainer & atom-level highlight mapper
├── similarity_engine.py    # Approved EGFR inhibitor Tanimoto similarity
├── chatbot.py              # Local Ollama chemoinformatics tutor
├── report_generator.py     # ReportLab PDF generator
├── tests/
│   └── test_chem_engine.py # pytest unit tests (chemistry utilities, reference drugs)
├── data/
│   └── egfr_chembl203_bioactivity.csv   # Processed EGFR ChEMBL dataset (862 compounds)
├── models/
│   ├── rf_model.pkl        # Serialized Random Forest
│   ├── gb_model.pkl        # Serialized Gradient Boosting
│   ├── scaler.pkl          # Descriptor scaler
│   ├── background_samples.pkl # Background data for the SHAP explainer
│   └── model_meta.json     # Metrics from the random-split run
└── requirements.txt        # Python dependencies
```

---

## ⚙️ Setup

Requires Python 3.10+ (developed on 3.11). Trained model files (`*.pkl`) are not stored in the repository; they are created by the training script.

```
git clone https://github.com/<your-username>/EGFR-DrugDiscovery-XAI.git
cd EGFR-DrugDiscovery-XAI
python -m venv .venv
.venv\Scripts\activate
pip install -r DrugDiscoveryAI/requirements.txt
python DrugDiscoveryAI/train_model.py
```

The chemistry tutor needs [Ollama](https://ollama.com) installed locally with a model such as `gemma3:1b` pulled. Everything else works without it.

---

## 🚀 How to Run the Application

| Launcher | Description |
| :--- | :--- |
| **[`run_part1.bat`](run_part1.bat)** | **Part 1:** Molecular profiling, 3D conformers, Lipinski/Veber rules, EGFR target overview, and the Ollama tutor. |
| **[`run_final_app.bat`](run_final_app.bat)** *(or `run_app.bat`)* | **Full platform:** ML virtual screening, SHAP explainability, similarity search, Ollama tutor, and PDF reports. |

To reproduce the model and evaluation (from the repository root):

```
python DrugDiscoveryAI/standardize_dataset.py   # only if the CSV was not produced by the updated fetch_data.py
python DrugDiscoveryAI/train_model.py
python DrugDiscoveryAI/evaluate_scaffold.py
python -m pytest DrugDiscoveryAI/tests -v
```

`fetch_data.py` re-downloads the data from ChEMBL. ChEMBL is updated over time, so re-running it can change the dataset and the results.

---

## 🗂️ Data

- **Source:** ChEMBL REST API, target `CHEMBL203`, `IC50` measurements in nM (up to 1,200 records retrieved, so a subset of the EGFR data in ChEMBL).
- **Labels:** Active = IC50 ≤ 1,000 nM (pIC50 ≥ 6); Inactive = IC50 ≥ 10,000 nM (pIC50 ≤ 5). Compounds in between are excluded, so this is a **binary** classifier.
- **Standardization:** each SMILES is reduced to its largest fragment and neutralized (56 of the original rows contained salts or counter-ions), then compounds with the same parent structure are merged, keeping the most potent measurement (3 duplicates merged; none had conflicting labels).
- **Final dataset:** **862 compounds** (461 Active, 401 Inactive, 252 unique Bemis-Murcko scaffolds).

---

## 📈 Model Performance

### Scaffold-grouped 5-fold cross-validation (mean ± std)

Compounds sharing a Bemis-Murcko scaffold are kept in the same fold, so models are tested on chemical families they have not seen.

| Model | ROC-AUC | PR-AUC | Accuracy | F1 |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest | 0.956 ± 0.009 | 0.958 ± 0.025 | 0.889 ± 0.025 | 0.885 ± 0.048 |
| Gradient Boosting | 0.951 ± 0.014 | 0.952 ± 0.029 | 0.876 ± 0.009 | 0.878 ± 0.033 |
| Logistic Regression (baseline) | 0.945 ± 0.021 | 0.939 ± 0.044 | 0.883 ± 0.026 | 0.883 ± 0.043 |
| Majority-class (baseline) | 0.500 | 0.535 ± 0.120 | 0.535 ± 0.120 | 0.689 ± 0.104 |

### Random stratified 80/20 split (n = 173 test compounds)

This is the split used by `train_model.py` and saved in `models/model_meta.json`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.902 | 0.922 | 0.892 | 0.907 | 0.971 |
| Gradient Boosting | 0.908 | 0.923 | 0.903 | 0.913 | 0.960 |

A single small test set is noisy and can reward near-duplicate analogs, so the scaffold cross-validation results above are the ones to rely on.

### Limitations

- **Model differences are small.** Random Forest has the highest cross-validated ROC-AUC, but logistic regression is within about 0.01, which is inside the fold-to-fold variation, so the ensembles show no clear advantage over the simple baseline.
- **The task is easier than real screening.** Compounds between 1,000 and 10,000 nM are removed, which leaves a gap between the classes.
- **Scaffold splitting reduces but does not eliminate leakage** between close analogs.
- **Small dataset** (862 compounds from a subset of ChEMBL), with wild-type and mutant EGFR assays not separated.
- **3D conformers** are a single force-field-minimized conformer, not a binding pose.
- **Drug-likeness:** a Lipinski "Pass" allows one violation, and the oral-likeness score is a heuristic, not a measured bioavailability.
- **No experimental validation.**

---

## 🎨 Design System: Herbarium Alpinum

- Near-black surfaces (`#000000`, `#080e0a`), card panels (`#101811`), muted borders (`#35402f`), pale chalk text (`#e6e9d9`), and chartreuse (`#99ff00`) interactive actions.
- Semantic tokens in `design_tokens.py`, designed for WCAG 2.2 AA contrast.
