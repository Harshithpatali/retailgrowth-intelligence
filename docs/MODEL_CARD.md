# Model card — RetailGrowth Intelligence v0.2.0

## Summary

RetailGrowth Intelligence is a portfolio research system for descriptive retail analytics and 90-day repeat-purchase prediction. It provides logistic regression, HistGradientBoosting, LightGBM and XGBoost benchmarks, simple baselines, calibration diagnostics, customer purchase-frequency diagnostics, survival analysis, cohort retention and feature monitoring.

## Intended use

- Explore customer purchase behaviour and segments.
- Compare repeat-purchase ranking and probability models using temporal validation.
- Inspect probability calibration and performance relative to a prevalence baseline.
- Support analyst investigation of retention patterns and customer activity.

## Out-of-scope use

- Automated customer eligibility, credit, employment, insurance or other high-impact decisions.
- Causal campaign attribution or claims that an intervention will cause a purchase.
- Revenue, profit or CLV claims from BG/NBD purchase-frequency predictions alone.
- Cross-country monetary comparison without verified currency conversion.
- Treating a model score as a guaranteed customer outcome.

## Data

The pipeline uses UCI Online Retail II transaction records. Customer features are constructed at temporal cutoffs; the binary target indicates at least one purchase during the following 90 days. Customer IDs, cutoff/horizon timestamps, future targets and raw monetary amounts are excluded from model features. Missing customer identifiers are excluded from customer-level modelling.

## Models and baselines

- Logistic regression with median imputation and standardisation.
- HistGradientBoosting with median imputation.
- LightGBM and XGBoost with fixed random seeds and no class weighting/positive-class scaling in the benchmark configuration.
- Training-fold prevalence DummyClassifier as a constant probability baseline.
- Recency-only ranking heuristic, explicitly not treated as a probability model.

## Evaluation

Evaluation uses rolling temporal origins. A training snapshot is eligible only after its complete 90-day outcome horizon matures by the test cutoff. Metrics include average precision, ROC-AUC, Brier score, Brier skill versus training-fold prevalence, expected calibration error and average-precision lift over test prevalence. Mean, standard deviation and descriptive 95% Student-t intervals are reported across origins.

The current release does not hard-code benchmark numbers in this model card. Run the full pipeline to generate the version-specific results in `reports/RESULTS.md`. Do not reuse historical v0.1 notebook figures as v0.2.0 model results.

## Calibration

ECE uses ten fixed-width probability bins on held-out temporal test predictions. Brier skill compares model Brier loss with the loss of a constant prediction equal to the training-fold event prevalence. A positive Brier skill indicates lower Brier loss than this reference. The recency-only score is not calibrated and is excluded from probability calibration comparisons.

## Explainability

SHAP feature attributions are generated for a reproducible sample of up to 200 test rows where the optional dependencies and fitted model permit. Attributions are not causal explanations.

## Limitations and risks

- The data is historical and may not represent current customers or market conditions.
- Temporal origins may share customers; uncertainty intervals are descriptive.
- The 90-day target and inactivity threshold are operational definitions.
- Currency is not verified. Monetary values are source units.
- BG/NBD estimates purchase frequency, not profit.
- Gamma-Gamma requires assumptions and currency grouping to be suitable.
- PSI is a drift screen, not a direct measure of model degradation.
- Performance may vary with package versions, available data and usable temporal folds.

## Operational monitoring

Track source quality, feature distributions, model metrics by temporal origin, API health/latency and pipeline execution failures. Re-evaluate models on newly matured outcomes before retraining or making operational decisions.
