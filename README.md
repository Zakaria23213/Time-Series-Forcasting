# Time Series Analysis — Box-Jenkins Pipeline
**NHSM Group Project 2026 | Brockwell & Davis**

---

## Project Structure

```
.
├── app.py            ← Main integrator (run this)
├── axis1.py          ← Data pre-processing & stationarity
├── axis2.py          ← Spectral analysis & cycle detection
├── axis3.py          ← Model identification & selection
├── axis4.py          ← Model validation & residual diagnostics
├── axis5.py          ← Forecasting & uncertainty quantification
├── requirements.txt
└── README.md
```

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pipeline (Box-Jenkins Wizard)

| Tab | Title | Axis | Key Output |
|-----|-------|------|------------|
| 1 | Data Load & Explore | Axis 1 | Raw series, rolling stats |
| 2 | Transform to Stationarity | Axis 1 | Stationary series, ADF test |
| 3 | Spectral Exploration | Axis 2 | Smoothed f̂(λ), detected cycles |
| 4 | Model Identification | Axis 3 | AICc table, fitted ARIMA |
| 5 | Model Validation | Axis 4 | Ljung-Box, JB, cum. periodogram |
| 6 | Forecasting | Axis 5 | Fan chart, PI table (CSV export) |

## Tab Locking

Each tab unlocks only after the previous step is confirmed:
- Tab 3 unlocks after clicking **Confirm & Proceed** in Tab 2
- Tab 6 unlocks **only** if the model passes **all three** Axis 4 tests

## Implemented from Scratch (no black-box libraries)

| Function | Location | Reference |
|----------|----------|-----------|
| ADF test regression | `axis1.py` | B&D §9.1 |
| Box-Cox profile log-likelihood | `axis1.py` | B&D §9.4 |
| Differencing engine | `axis1.py` | B&D §9.1 |
| Cosine bell taper | `axis2.py` | B&D §4.2 |
| Lag-window estimator (Bartlett, Parzen, Daniell) | `axis2.py` | B&D §4.2 |
| ARMA theoretical spectrum | `axis2.py` | B&D §4.4 |
| Sample ACF | `axis3.py` | B&D §3.2 |
| Sample PACF (Durbin-Levinson) | `axis3.py` | B&D §3.2, §5.1 |
| Box-Jenkins pattern recognition | `axis3.py` | B&D §5.1 |
| AICc grid search | `axis3.py` | B&D §5.5.2 |
| ψ-weight recursion | `axis3.py`, `axis5.py` | B&D §3.3 eq.17 |
| Ljung-Box statistic | `axis4.py` | B&D §9.4 |
| Jarque-Bera statistic | `axis4.py` | B&D §5.3.3 |
| Cumulative periodogram + KS bounds | `axis4.py` | B&D §10.2.2 |
| Gaussian KDE (Silverman bandwidth) | `axis4.py` | — |
| Prediction error variance σ²(h) | `axis5.py` | B&D §3.3 eq.15 |
| Back-transformation chain | `axis5.py` | B&D §6.1 |

## Allowed Library Usage

| Library | Purpose |
|---------|---------|
| `statsmodels.SARIMAX` | MLE via Kalman filter (fitting only) |
| `numpy.fft` | FFT as numerical primitive for periodogram |
| `scipy.stats.chi2.ppf`, `norm.ppf` | Quantile table lookups only |
| `plotly` | All visualisations |
| `pandas` | DataFrames and CSV export |

---
*Supervisor: Abderrahim Kessira | NHSM, 2026*
