# Advanced Sales Forecasting & Statistical Inference

A full analytics project on 4 years of synthetic daily sales data (3 regions ×
3 categories), combining classical and modern forecasting with frequentist and
Bayesian statistical inference.

## Structure

```
sales_forecast/
├── data/
│   └── sales_data.csv              # synthetic daily sales (generated)
├── src/
│   └── generate_data.py            # synthetic data generator
├── notebooks/
│   └── sales_forecasting_analysis.ipynb   # the full analysis (already executed)
├── requirements.txt
└── README.md
```

## What's inside the notebook

1. **EDA** — national/regional trends, monthly growth, day-of-week effects.
2. **Decomposition & stationarity** — STL decomposition, ADF + KPSS tests, ACF/PACF.
3. **Classical forecasting** — Holt-Winters exponential smoothing and auto-tuned
   SARIMA, evaluated on a 12-week holdout (MAE / MAPE / RMSE).
4. **Modern forecasting** — Prophet with custom promo events and 95% uncertainty
   intervals, trend/seasonality component plots.
5. **Regression-based inference** — OLS with hypothesis tests, 95% confidence
   intervals, Breusch-Pagan / Ljung-Box / VIF diagnostics, and HAC-robust
   standard errors.
6. **Bayesian inference** — PyMC model (NUTS sampler) giving full posterior
   distributions, 94% credible intervals, and direct probability statements
   (e.g. P(effect > 0 | data)).
7. **Backtesting** — rolling-origin (walk-forward) cross-validation comparing
   Holt-Winters vs SARIMA across multiple folds, not just one split.
8. **Executive summary** — plain-language synthesis of findings and caveats.

## Regenerating the data

```bash
cd src
python3 generate_data.py
```

This overwrites `data/sales_data.csv` with a freshly-seeded (seed=42, so
reproducible by default) synthetic dataset. Edit the seed or generation
parameters in `generate_data.py` to explore sensitivity.

## Re-running the notebook

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/sales_forecasting_analysis.ipynb
```

Bayesian sampling (PyMC/NUTS) and Prophet fitting are the slowest steps;
expect several minutes total on a laptop.

## Adapting this to real data

Swap `data/sales_data.csv` for your own file with at minimum a `date` and
`sales` column (plus any regressors you want in the regression/Bayesian
sections, e.g. marketing spend, price, promotions). Update column names in
the notebook's data-loading cell accordingly. Everything downstream — EDA,
decomposition, forecasting models, regression, and the Bayesian model — is
written generically enough to work with minimal changes.
