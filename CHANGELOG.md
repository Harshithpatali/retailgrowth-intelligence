# Changelog

## 0.2.0

- Added fold-specific prior-prevalence probability baselines to temporal model evaluation.
- Added Brier skill relative to training-fold prevalence and average-precision lift relative to test prevalence.
- Added ten-bin calibration diagnostics and expected calibration error for probability models.
- Added a recency-only ranking benchmark, explicitly labelled as non-probabilistic.
- Added the same baseline and probability diagnostics to LightGBM/XGBoost evaluation.
- Enabled LightGBM row subsampling with `subsample_freq=1`.
- Removed class weighting and XGBoost positive-class scaling from probability benchmark configurations.
- Made SHAP test sampling reproducible with a fixed random seed.
- Added deterministic `reports/RESULTS.md` generation from current pipeline outputs.
- Expanded evaluation-rigor tests, release documentation and model card.
- Updated package/project version to 0.2.0.

## 0.1.0

- Initial RetailGrowth Intelligence analytics pipeline, API and Streamlit dashboard.
