# Methodology and validation safeguards

## Data and monetary interpretation

The source is UCI Online Retail II. Monetary values remain in the source's units because the input does not provide a verified currency field. Report market-level monetary measures separately; do not aggregate or rank monetary amounts across countries as if they shared a currency.

## Temporal target construction

For each cutoff, features use transactions on or before that cutoff. The target indicates whether the customer makes at least one purchase during the following 90 days. Six snapshots are spaced 90 days apart, giving up to five prospective test origins.

A training snapshot is eligible only when its full target horizon has ended by the test cutoff. This prevents immature future labels from entering training. Customer ID, cutoff date, horizon end, future targets and raw monetary values are excluded from model inputs. Within-country monetary percentile is retained as a relative feature.

## Baselines

Each probability model is evaluated against a `DummyClassifier(strategy="prior")` fitted only on that fold's training labels. The dummy predicts the training-fold positive prevalence for every test customer.

The recency-only baseline ranks customers by shorter historical recency. It is a ranking heuristic, not a probability model; probability calibration metrics are not defined for it. BG/NBD is evaluated separately as a purchase-frequency model in the CLV diagnostics and is not treated as a binary churn probability.

## Metrics and calibration

- Average precision summarises the precision-recall curve; its no-skill reference is test-fold prevalence. Average-precision lift is AP divided by test prevalence.
- ROC-AUC measures ranking discrimination when the test fold contains both classes.
- Brier score is the mean squared probability error.
- Brier skill is (1 - Brier_{model}/Brier_{prevalence}), where the reference Brier score uses the training-fold prevalence as a constant prediction over the test fold. Positive skill indicates improvement over that reference.
- Expected calibration error (ECE) is the test-row-weighted absolute difference between mean predicted probability and observed event rate across ten fixed-width probability bins. The accompanying bins expose counts, mean prediction and observed rate.
- Metrics are reported by temporal origin. Mean, standard deviation and a descriptive 95% Student-t interval are calculated across usable origins.

Temporal origins can share customers and are few in number. Intervals are descriptive, not formal independent-sample guarantees. Calibration is assessed on each held-out test fold; no calibration transform is fitted on the test fold.

## Class imbalance and probability interpretation

The logistic, LightGBM and XGBoost benchmarks do not use class weights or positive-class scaling. Such weighting changes the effective class prior and can distort raw probability interpretation. If class weighting is evaluated in a future experiment, probability correction/calibration must be fitted using validation data only and evaluated on a separate test period.

## CLV

BG/NBD calibration summaries use unique customer purchase dates so multiple invoice lines on the same date do not inflate purchase occasions. Recency and customer age (T) share the same calibration end and time unit. The 90-day holdout begins strictly after calibration.

Holdout purchase-day MAE and RMSE compare expected purchase occasions with observed distinct purchase dates. BG/NBD estimates purchase frequency, not revenue, profit or customer lifetime value by itself. Gamma-Gamma monetary modelling is withheld when repeat-customer assumptions, sample size or currency grouping are unsuitable. Monetary estimates require verified currency groups.

## Churn and survival

Operational churn is defined as no observed purchase for 90 days. Kaplan-Meier time-to-event estimates account for right-censoring at the dataset end. The 90-day threshold is a modelling choice, not a universal definition of churn.

## Explainability

SHAP uses a bounded random sample with a fixed seed for reproducibility. SHAP values describe how a fitted model uses its features; they are not causal effects and do not establish that changing a feature will change customer behaviour.

## Cohorts and monitoring

Retention is the share of a cohort purchasing in each calendar month. The historical mean retention by cohort age is a descriptive baseline, not a validated forecast.

Population Stability Index (PSI) is used as a feature-distribution screening statistic. The bands are low below 0.10, moderate from 0.10 to below 0.25, and high at or above 0.25. PSI does not prove churn or model-performance decay. Review seasonality, acquisition mix, country and segment composition, product availability and performance metrics before intervention.

## Reproducibility and reporting

The pipeline writes machine-readable JSON and tabular outputs, then generates `reports/RESULTS.md` from the current run. Historical notebook outputs must not be relabelled as new release metrics. Failed or unavailable model fits are recorded as unavailable, not presented as successful results.

## Limitations

Online Retail II is historical and observational. It cannot identify causal campaign effects. Monetary currency is unverified, temporal origins are dependent, and the number of validation origins is limited. A production deployment requires validation on current, representative business data and operational monitoring of outcomes.
