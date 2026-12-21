# Model card — RetailGrowth Intelligence v0.2.0

## Summary

RetailGrowth Intelligence is a portfolio research system for descriptive retail analytics and 90-day repeat-purchase prediction. It provides logistic regression, HistGradientBoosting, LightGBM and XGBoost benchmarks, prevalence and recency baselines, calibration diagnostics, split-conformal prediction sets, customer purchase-frequency diagnostics, survival analysis, cohort retention and feature monitoring.

## Intended use

- Explore customer purchase behaviour and segments.
- Compare repeat-purchase ranking and probability models using temporal validation.
- Inspect calibration and performance relative to a training-fold prevalence baseline.
- Inspect conformal prediction-set coverage and uncertainty.
- Support analyst investigation of retention patterns and customer activity.

## Out-of-scope use

- Automated customer eligibility, credit, employment, insurance or other high-impact decisions.
- Causal campaign attribution or claims that an intervention will cause a purchase.
- Revenue, profit or CLV claims from BG/NBD purchase-frequency predictions alone.
- Cross-country monetary comparison without verified currency conversion.
- Treating a model score or conformal set as a guaranteed customer outcome.

## Data and target

The pipeline uses UCI Online Retail II transaction records. Customer features are constructed at temporal cutoffs; the binary target indicates at least one purchase during the following 90 days. Customer IDs, cutoff/horizon timestamps, future targets and raw monetary amounts are excluded from model features. Missing customer identifiers are excluded from customer-level modelling.

## Models and baselines

- Logistic regression with median imputation and standardisation.
- HistGradientBoosting with median imputation.
- LightGBM and XGBoost with fixed random seeds, LightGBM row subsampling enabled, and no class weighting/positive-class scaling in benchmark configurations.
- Training-fold prevalence DummyClassifier as a constant probability baseline.
- Recency-only ranking heuristic, explicitly not treated as a probability model.
- Split-conformal prediction sets for logistic regression and HistGradientBoosting.

## Evaluation

Evaluation uses rolling temporal origins. A training snapshot is eligible only after its complete 90-day outcome horizon matures by the test cutoff. Metrics include average precision, ROC-AUC, Brier score, Brier skill versus training-fold prevalence, expected calibration error and average-precision lift versus test prevalence. Mean, standard deviation and descriptive 95% Student-t intervals are reported across origins.

Decision-focused validation adds paired fold comparisons, segment/country slices, intervention-capacity sensitivity and a conservative review-only model-selection gate. Eligibility is not automatic deployment approval.

The current release does not hard-code benchmark numbers in this model card. Run the full pipeline to generate version-specific metrics in reports/RESULTS.md. Do not reuse historical v0.1 notebook figures as v0.2.0 model results.

## Calibration and conformal uncertainty

ECE uses ten fixed-width probability bins on held-out temporal test predictions. Brier skill compares model Brier loss with the loss of a constant prediction equal to training-fold event prevalence. Positive Brier skill indicates lower Brier loss than this reference.

Split conformal prediction uses a proper-training/calibration split within each matured training window, nonconformity score 1 - p(y|x), and a finite-sample corrected quantile. The nominal default coverage is 90%. Coverage is marginal and relies on approximate exchangeability; temporal shift can reduce realised coverage. Conformal prediction sets are an uncertainty layer, not a replacement for probability quality or temporal validation.

## Explainability

SHAP feature attributions are generated for a reproducible sample of up to 200 test rows where optional dependencies and fitted models permit. Attributions are not causal explanations.

## Limitations and risks

- The data is historical and may not represent current customers or market conditions.
- Temporal origins may share customers; uncertainty intervals are descriptive.
- The 90-day target and inactivity threshold are operational definitions.
- Currency is not verified. Monetary values are source units.
- BG/NBD estimates purchase frequency, not profit.
- Gamma-Gamma requires assumptions and currency grouping to be suitable.
- PSI is a drift screen, not a direct measure of model degradation.
- Conformal guarantees are marginal and rely on approximate exchangeability.
- Performance may vary with package versions, available data and usable temporal folds.

## Operational monitoring

Track source quality, feature distributions, model metrics by temporal origin, conformal coverage, API health/latency and pipeline execution failures. Re-evaluate models on newly matured outcomes before retraining or making operational decisions.
