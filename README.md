# RetailGrowth Intelligence

**Evidence-led customer analytics, repeat-purchase prediction, retention intelligence, and product insights for e-commerce.**

[![CI](https://github.com/Harshithpatali/retailgrowth-intelligence/actions/workflows/ci.yml/badge.svg?branch=flagship-analytics)](https://github.com/Harshithpatali/retailgrowth-intelligence/actions/workflows/ci.yml)
[![Analytics pipeline](https://github.com/Harshithpatali/retailgrowth-intelligence/actions/workflows/pipeline.yml/badge.svg?branch=flagship-analytics)](https://github.com/Harshithpatali/retailgrowth-intelligence/actions/workflows/pipeline.yml)

**Live dashboard:** https://retailgrowth-intelligence.streamlit.app/  
**Source repository:** https://github.com/Harshithpatali/retailgrowth-intelligence  
**Dataset:** [UCI Online Retail II](https://doi.org/10.24432/C5CG6D)

---

## 1. Project overview

RetailGrowth Intelligence is an applied data-science research project built on the UCI Online Retail II transaction dataset. It develops and validates customer analytics methods under explicit temporal, leakage, and currency constraints.

Core research themes:

- Historical customer feature construction without future information
- Rolling-origin evaluation with matured 90-day labels
- Repeat-purchase ranking and probability quality
- **Split conformal prediction sets with finite-sample coverage diagnostics**
- Probabilistic purchase-frequency modelling (BG/NBD)
- Survival and cohort retention analysis
- Feature drift monitoring as a scientific screening tool

The project also ships a thin FastAPI + Streamlit layer so research outputs can be explored interactively. The primary artefacts are the methodology, executed notebooks, and the temporal evaluation reports—not the serving infrastructure.

This is a research and decision-support application. It is not a causal marketing attribution system or a production financial forecasting service.

## 2. Live application

Open the [RetailGrowth Intelligence dashboard](https://retailgrowth-intelligence.streamlit.app/) to explore published analytics.

| Workspace | What it provides |
| --- | --- |
| **Executive overview** | KPIs, monthly trends, country activity, segment profiles |
| **Customer intelligence** | Searchable customer explorer with features and labels |
| **Retention & CLV** | BG/NBD diagnostics, Kaplan–Meier survival, cohort retention |
| **Models & monitoring** | Temporal benchmarks, conformal coverage, drift diagnostics |
| **Data quality** | Quality audit and validation indicators |

## 3. Dataset

**UCI Online Retail II** (2009–2011). Monetary amounts remain in source units; no FX conversion is performed. Cross-country monetary ranking is deliberately avoided.

## 4. Pipeline (research path)

```text
UCI workbook → quality audit → clean transactions
        → temporal customer snapshots (matured labels)
        → EDA / segmentation / product affinity
        → rolling-origin model evaluation + conformal sets
        → BG/NBD, survival, cohorts, monitoring
        → reports + curated datasets
```

Run locally:

```bash
pip install -r requirements.txt && pip install -e .
pytest -q
python -m retailgrowth.pipeline
```

## 5. Customer features & targets

Features use only history on or before each cut-off. Target = at least one invoice in the following 90 days (`repeat_purchase_90d`).

Raw monetary values and customer IDs are excluded from classifier inputs; within-country monetary percentile is used instead.

## 6. Temporal model evaluation

Six 90-day-spaced snapshots yield up to five test origins. A training row is admitted only after its full 90-day outcome horizon has matured.

**Models:** Logistic Regression, HistGradientBoosting, LightGBM and XGBoost, evaluated against a training-fold prevalence probability baseline. A recency-only ranking heuristic is reported separately and is not treated as a calibrated probability.

**Metrics:** Average Precision, ROC-AUC, Brier score, Brier skill versus training-fold prevalence, expected calibration error (ECE), ten-bin reliability diagnostics and average-precision lift over test-fold prevalence.

**Uncertainty:** mean / SD / descriptive 95% Student-t interval across temporal origins (origins may be dependent).

### Latest reproducible benchmark run

<small>Full pipeline execution: 21 December 2026 · five temporal test origins · UCI Online Retail II snapshot.</small>

| Model | Average precision | ROC-AUC | Brier | Brier skill | ECE | AP lift |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.7273 | 0.7828 | 0.1975 | 0.1983 | 0.1182 | 1.9144× |
| HistGradientBoosting | 0.7228 | 0.7737 | 0.2027 | 0.1780 | 0.1178 | 1.9024× |
| LightGBM | 0.7276 | 0.7773 | 0.1998 | 0.1894 | 0.1134 | 1.9157× |
| XGBoost | 0.7297 | 0.7808 | 0.1984 | 0.1950 | 0.1147 | 1.9213× |

XGBoost had the highest observed AP in this run (0.7297), narrowly ahead of logistic regression (0.7273). Temporal-origin intervals overlap, so this is not evidence of a statistically meaningful winner. The workflow artifact contains fold-level metrics and uncertainty intervals. These historical-dataset results are not a guarantee of future production performance.

## 7. Conformal prediction intervals (sets)

Split (inductive) conformal prediction supplies **finite-sample, distribution-free marginal coverage** for prediction sets.

Within each matured training window:

1. Fit the classifier on an earlier proper-training subset.
2. Compute nonconformity scores on a later calibration subset:  
   `s = 1 − p̂(y | x)`
3. Form the finite-sample corrected quantile at level `1 − α`.
4. For a test point emit  
   `Γ(x) = { y ∈ {0,1} : 1 − p̂(y|x) ≤ q }`

Default `α = 0.10` (nominal 90% coverage).

Reported diagnostics (per origin and aggregated):

- Empirical coverage
- Average set size
- Singleton / empty / doubleton rates
- Class-conditional coverage

Coverage is **marginal** and relies on approximate exchangeability between calibration and test points. Strong temporal shift can degrade realised coverage; conformal results are therefore an uncertainty layer on top of the point-prediction benchmarks, not a replacement for them.

Outputs: `reports/conformal_prediction.json` and the `conformal` block inside `reports/rolling_backtest.json`.

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for assumptions and limitations.

## 7A. Calibration and probability quality

Brier skill is calculated as `1 − model Brier / prevalence-baseline Brier`, where the reference prediction is the positive-class prevalence in that fold's training data. Positive values outperform the constant prevalence predictor. Average-precision lift uses the held-out fold's prevalence as its no-skill reference. ECE is the row-weighted absolute calibration gap across ten fixed-width probability bins. Recency-only scores are ranking signals and are excluded from probability calibration metrics.

The pipeline generates `reports/RESULTS.md` from current outputs. Historical notebook results are not relabelled as v0.2.0 metrics; rerun the pipeline to generate release-specific results.

## 8. CLV, survival, cohorts & monitoring

- **BG/NBD** purchase-frequency model with explicit calibration/holdout and holdout MAE/RMSE. Gamma-Gamma is withheld when multiple countries are pooled.
- **Kaplan–Meier** purchase-active survival with right-censoring; operational 90-day inactivity definition.
- **Monthly cohort retention** matrix and age-profile baseline.
- **PSI** feature-drift screening with business interpretation (not an automatic retraining trigger).

## 9. Interpretation safeguards

- Source currency is unverified; do not compare monetary values across countries.
- BG/NBD estimates purchase occasions, not profit.
- SHAP is attribution, not causation.
- Conformal coverage is marginal, not conditional on a segment.
- Transaction data are observational; no campaign lift claims.

## 10. Source

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. CC BY 4.0.

## 11. Engineering note

A read-only FastAPI service and Streamlit client exist so research outputs can be browsed. Deployment and storage details live in [docs/PRODUCTION_RUNBOOK.md](docs/PRODUCTION_RUNBOOK.md). They are secondary to the methodological work.
