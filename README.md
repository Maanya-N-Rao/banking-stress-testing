# Banking Portfolio Stress Testing Framework

XGBoost-based NPA prediction model with Monte Carlo stress simulation and Basel III capital adequacy assessment, applied on 200K+ loan records and validated against RBI Financial Stability Report macroeconomic stress scenarios.

## Overview

Built a production-grade banking stress testing pipeline that:
- Trains an XGBoost classifier to predict loan defaults (NPA) with AUC ~0.79
- Runs Monte Carlo simulations across 5 RBI-aligned macroeconomic stress scenarios (GDP shock, repo rate hike, INR depreciation)
- Maps results to IDFC FIRST Bank's publicly reported portfolio mix to quantify at-risk exposure
- Calculates additional capital buffer requirements under Basel III norms

## Stress Scenarios (RBI Financial Stability Report aligned)

| Scenario | GDP Shock | Repo Rate | INR Depreciation |
|----------|-----------|-----------|------------------|
| Baseline | 0% | +0 bps | 0% |
| Moderate | -1% | +100 bps | -8% |
| Adverse | -2% | +200 bps | -15% |
| Severe Adverse | -4% | +350 bps | -25% |
| Tail Risk | -6% | +500 bps | -35% |

## Tech Stack
Python, XGBoost, scikit-learn, SHAP, Monte Carlo Simulation, Pandas, Matplotlib

## Output
- `roc_curve.png` — Model performance
- `feature_importance.png` — Key default predictors
- `shap_summary.png` — SHAP explainability
- `stress_test_results.png` — Scenario comparison charts
- `stress_test_summary.csv` — Detailed results table

## How to Run
```bash
pip install -r requirements.txt
python stress_testing.py
```

## Context
Extension of Consilium 5.0 portfolio restructuring case work, applying quantitative risk modeling techniques used by RBI-regulated scheduled commercial banks.
