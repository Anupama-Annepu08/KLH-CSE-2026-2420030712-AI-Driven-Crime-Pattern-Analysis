# GARUDA AI
## Explainable Crime-Pattern Analysis and Public-Safety Intelligence

GARUDA AI is an ongoing research project exploring machine-learning and analytical signals for next-day crime-pattern analysis. The system combines model predictions with temporal, anomaly, and spatial signals, with an emphasis on evaluation and model interpretability.

> **Research status:** Research paper in progress. It has **not** been submitted to a conference or journal.

## Research question

Can a hybrid analytical pipeline combine machine-learning predictions with temporal, anomaly, and spatial evidence to identify next-day high-risk crime patterns, and how do these signals affect precision, sensitivity, specificity, and robustness?

## Current pipeline

1. **Data preparation:** engineer beat/date-level observations from Chicago crime records.
2. **Temporal evaluation:** use chronological train/test partitions rather than random row splits.
3. **Model comparison:** evaluate Logistic Regression, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, and an MLP neural network.
4. **Signal construction:** derive temporal, Isolation Forest anomaly, and DBSCAN-based spatial signals.
5. **Hybrid consensus:** combine the model score and analytical signals using a configurable weighted consensus layer.
6. **Ablation experiments:** compare eight signal configurations across five random seeds.
7. **Explainability and serving:** investigate model behaviour with feature-importance/SHAP analysis and expose outputs through a FastAPI backend and dashboard.

## Current experimental snapshot

The committed eight-model comparison artifact records **22,194 engineered observations**, with **17,755 training rows** and **4,439 test rows**. These figures describe the saved comparison run in this repository.

Selected values from `results/garuda_8_model_comparison.csv`:

| Model/configuration | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5084 | 0.4052 | 0.5525 | 0.4802 | 0.4675 | 0.5286 |
| Random Forest | 0.5418 | 0.4096 | 0.3922 | 0.6377 | 0.4007 | 0.5165 |
| XGBoost | 0.5109 | 0.4053 | 0.5392 | 0.4928 | 0.4628 | 0.5287 |
| MLP Neural Network | 0.5377 | 0.4108 | 0.4221 | 0.6118 | 0.4164 | 0.5213 |
| GARUDA Hybrid | 0.5956 | 0.4265 | 0.1021 | 0.9120 | 0.1647 | 0.5263 |

**Interpretation:** The saved hybrid configuration has higher accuracy and specificity in this comparison, but very low sensitivity. It therefore misses many positive cases at the saved threshold. Its ROC-AUC is close to the baseline models. Accuracy alone is not sufficient for this imbalanced classification task, and these results do not establish that the hybrid is uniformly better.

The spatial-corrected five-seed ablation summary is also committed under `results/`. In that saved run, E1 (ML only) records ROC-AUC of 0.5488 ± 0.0030, while E8 (all four signals) records 0.5417 ± 0.0012. This is a reason to investigate the contribution of each signal rather than assume that adding signals always improves performance.

## Repository guide

| Path | Contents |
|---|---|
| `src/` | Feature engineering, model training, consensus, temporal signals, and explainability |
| `dashboard/` | Dashboard and model-comparison code |
| `api/` | API components |
| `frontend/` | Front-end application |
| `data/` | Data-related files and placeholders |
| `models/` | Model artifacts |
| `results/` | Saved model comparisons, ablations, metrics, and visualizations |
| `results_spatial_corrected/` | Corrected spatial-analysis outputs |
| `reports/` and `docs/` | Research and project documentation |
| `tests/` | Tests |
| `requirements.txt` | Python dependencies |
| `garuda_strict_evaluation_runner.py` | Strict target-date evaluation runner |

## Reproducing the work

Create a Python virtual environment and install the pinned dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

The strict evaluation runner is located at the project root:

```bash
python garuda_strict_evaluation_runner.py
```

It writes new outputs under `results/strict_v1/` rather than overwriting the historical result files. Confirm that the required source data and engineered-data inputs are present at the paths expected by the scripts before running it.

## Limitations and responsible use

- Current saved ROC-AUC values are close to 0.5, indicating limited ranking performance in the archived experiment.
- The saved hybrid threshold produces low sensitivity; threshold selection and calibration need further investigation.
- The target is imbalanced, so accuracy must be considered alongside precision, sensitivity, specificity, F1, PR-AUC, MCC, and calibration.
- The strict evaluation runner documents an assumption that beat-level median coordinates are attached from raw rows across the dataset. This geographic-metadata assumption must be examined before claiming fully inductive spatial validation.
- Temporal target construction, leakage controls, threshold selection, calibration, and robustness need continued scrutiny.
- Crime datasets can reflect reporting and enforcement biases. This work is for research and exploratory analysis only; it must not be used to profile individuals or make consequential decisions about people.

## Research status and next steps

GARUDA AI is under active development and the research paper is in progress, not submitted. Next steps include checking target-date and spatial-metadata assumptions, improving sensitivity while controlling false positives, documenting uncertainty and bias, and strengthening repeatable evaluation.

