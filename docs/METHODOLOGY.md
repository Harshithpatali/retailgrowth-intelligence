# Methodology and validation safeguards

## Currency
The dataset does not provide an explicit currency field. Keep monetary values in source units, report them by country, and do not compare/sum across countries as a common currency. Customer model inputs use within-country monetary percentile rather than raw monetary amount.

## Temporal targets and leakage
Features use transactions on or before each cutoff. The target covers the following 90 days. Six temporal snapshots are spaced 90 days apart, producing up to five test origins. A training snapshot is eligible for a test origin only after its entire target horizon has ended by that origin. Customer ID, cutoff timestamps, target columns and raw monetary values are excluded from predictive features.

## Uncertainty across origins
Metrics are reported by temporal origin. The pipeline also reports the mean, standard deviation and 95% Student-t interval across usable origins. Origins, rather than customer rows, are treated as the sampling units. Since adjacent origins can share customers and the number of origins is limited, intervals are descriptive and not formal independent-sample guarantees.

## Baselines and probability calibration

Each probability-producing classifier is compared on the same matured temporal fold with a constant prior-probability classifier fitted on training-fold prevalence. Brier skill is calculated as 1 - model Brier / baseline Brier; the baseline Brier is computed on the test fold using training-fold prevalence as the constant prediction. Positive skill means the model improves on this reference. Average-precision lift is AP divided by test-fold prevalence.

Expected calibration error (ECE) is the test-row-weighted absolute gap between mean predicted probability and observed event rate across ten fixed-width probability bins. Reliability-bin counts, average predictions and observed rates are saved per fold. The recency-only benchmark is a ranking heuristic, not a probability model, so Brier and ECE are not calculated for it. Probability models are not class-weighted in the benchmark configuration because class weighting can distort raw probability interpretation.

## Conformal prediction
Split (inductive) conformal prediction supplies finite-sample, distribution-free marginal coverage guarantees for prediction *sets*.

Within each matured training window the data are partitioned into a proper fitting set and a calibration set (preferentially by time so that calibration points are more recent). The nonconformity score is

```
s_i = 1 − p̂(y_i | x_i)
```

The conformal quantile uses the standard finite-sample correction

```
q = Quantile(s_cal ; ⌈(n_cal+1)(1−α)⌉ / n_cal)
```

A test point receives the prediction set

```
Γ(x) = { y ∈ {0,1} : 1 − p̂(y|x) ≤ q }
```

Under exchangeability of calibration and test points, P(Y ∈ Γ(X)) ≥ 1−α. Reported diagnostics include empirical coverage, average set size, singleton rate and empty-set rate, both per origin and summarised across origins. Coverage is marginal, not conditional on a customer segment. Strong temporal shift can degrade realised coverage relative to the nominal level; the method is therefore treated as a calibrated uncertainty layer on top of the point-prediction benchmarks, not as a substitute for them.

Default miscoverage level: α = 0.10 (nominal 90% coverage).

## CLV
BG/NBD calibration summaries are constructed explicitly from unique customer purchase dates. Recency is the duration between first and last calibration purchase; T is the duration from first purchase to the common calibration end. The 90-day holdout starts after calibration ends. Holdout purchase-day MAE and RMSE compare predicted purchase occasions with observed distinct purchase dates. BG/NBD predicts purchase frequency, not profit or lifetime value. Gamma-Gamma monetary modelling is only defensible when repeat-customer assumptions and the frequency/monetary relationship are suitable. Monetary CLV must be fitted within a verified currency group; pooled Gamma-Gamma is withheld when multiple countries are present.

## Churn and survival
Operational churn is defined as no purchase for 90 days. Kaplan-Meier time-to-event estimates use right-censoring at the dataset end. The threshold is a modelling choice, not a universal churn definition.

## Model evaluation
Use rolling temporal origins and compare simple and boosted models on identical matured folds. Report average precision, ROC-AUC, Brier score, Brier skill versus training-fold prevalence, ECE and AP lift over test prevalence. Decision-focused validation additionally reports paired fold comparisons, segment/country diagnostics and intervention-capacity sensitivity; its model-selection gate is review-only and does not automatically promote a model. Conformal prediction sets and coverage diagnostics accompany the logistic and histogram-gradient-boosting benchmarks. SHAP is an attribution method, not causal evidence.

The pipeline generates reports/RESULTS.md from the current run's metrics. Historical notebook outputs are not reused as current-release metrics.

## Cohorts and monitoring
Retention is the share of a cohort purchasing in each calendar month. Feature drift uses population stability index (PSI) as a screening statistic, not an automatic retraining trigger. Recency drift includes reference/current medians, means and 90th percentiles plus a business interpretation. A high PSI can reflect seasonality, customer-mix changes, campaign cadence or product availability; validate with performance metrics and country/segment slices before intervention.

## Limitations
Online Retail II is observational and covers a limited period. It cannot identify causal campaign effects. Temporal origins are dependent. Any unavailable/failed model fit must be reported as unavailable, not silently represented as a successful result. Conformal guarantees assume approximate exchangeability; they do not restore causal identification.
