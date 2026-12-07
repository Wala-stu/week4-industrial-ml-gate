# Week 4 Training Gate: Leakage-Free Industrial Residual & TTF Pipeline

## 1. Problem & Engineering Objective
Industrial assets often operate across multiple load regimes while experiencing gradual degradation. Evaluating predictive maintenance models with random splits or global statistics introduces **future data leakage**, inflating offline accuracy while failing in live plant operation.

This project implements a reproducible, strictly causal end-to-end pipeline on synthetic multi-mode pump telemetry (`160` operating hours) to:
1. Segment operating modes (`Low_Load` vs. `Full_Load`) and engineer features using **past and present observations only**.
2. Fit regime-specific **Linear Regression** healthy baseline models (trained on `t < 80h` and validated out-of-time on `80h–99h`) to isolate degradation residuals.
3. Track **Time-to-Threshold (TTF)** via expanding-window walk-forward validation across both **failing** and **right-censored (non-failing)** assets, evaluated with asymmetric error ($3\times$ late penalty), prediction coverage, jitter stability, and false breach rate.

---

## 2. Pipeline Architecture & Leakage Prevention
- **Causal Segmentation & Feature Engineering (`causal_segmentation_and_features`):** Mode transitions are detected via `shift(1)` comparisons, and lagged/rolling flow features (`flow_lag1`, `flow_roll3`) are computed strictly within each active segment without look-ahead windows.
- **Regime-Specific Healthy Baseline (`fit_healthy_baseline`):** Separate `LinearRegression` models are fitted exclusively on healthy training data (`t < 80h`) and validated on an unseen healthy holdout window (`80h–99h`), preventing regime switches from triggering false alarms (as seen when a single global model flags anomalies at mode-switch boundaries).
- **Causal Residual Smoothing (`predict_residuals`):** Raw temperature residuals ($T_{\text{actual}} - \hat{T}_{\text{healthy}}$) are smoothed via a causal Exponentially Weighted Moving Average (EWMA) across multiple $\alpha$ values to quantify the lag-vs.-stability trade-off.
- **Expanding-Window Walk-Forward Backtest (`run_walk_forward_backtest`):** At every evaluation timestamp $t_{\text{now}}$, linear degradation trajectories are fitted strictly on `[100, t_now]` to estimate threshold intersection ($R_{\text{crit}} = 12.0$).

![Multi-Regime Temperature Tracking & Residual Trajectory](pipeline_diagnostics.png)

---

## 3. Evaluation Metrics & Key Findings

### A. Failing vs. Right-Censored Walk-Forward Results ($\alpha = 0.25$)
| Metric | Raw Trajectory | Causally Smoothed ($\alpha=0.25$) | Engineering Takeaway |
| :--- | :---: | :---: | :--- |
| **Healthy Train MAE (`<80h`)** | `0.297` | `0.297` | Strong baseline fit across both operating modes |
| **Healthy Holdout Validation MAE / RMSE (`80–99h`)** | `0.670 / 0.855` | `0.670 / 0.855` | Generalizes to unseen healthy hours prior to degradation |
| **Asymmetric TTF Error ($3\times$ late penalty)** | **`5.35h`** | `35.53h` | Heavy smoothing delays ramp detection, incurring $3\times$ late penalty |
| **Failure Prediction Coverage** | **`100.0%`** | **`100.0%`** | Every finite failure window produced a finite TTF warning |
| **Step-to-Step TTF Jitter** | `1.58h` | `2.13h` | Direct trajectory extrapolation remains stable under moderate noise |
| **Right-Censored False Breach Rate ($H=24\text{h}$)** | **`0.0%`** | **`0.0%`** | Healthy non-failing runs safely yield $\text{TTF} = \infty$ |

### B. EWMA $\alpha$ Sensitivity Analysis (Failing Scenario)
| EWMA $\alpha$ | Asymmetric TTF Error | Prediction Coverage | Step-to-Step Jitter | Trade-off Summary |
| :---: | :---: | :---: | :---: | :--- |
| `0.15` | `77.98h` | `100.0%` | `3.58h` | Severe lag on linear degradation ramp; high late penalty |
| `0.25` | `35.53h` | `100.0%` | `2.13h` | Moderate smoothing; still lags steep onset |
| `0.50` | `9.80h` | `100.0%` | **`1.33h`** | **Best stability (`1.33h` jitter)** with low warning delay |
| `0.80` | **`5.67h`** | `100.0%` | `1.42h` | Near-raw responsiveness (`5.67h` error) with lower jitter (`1.42h`) |

![Walk-Forward TTF Comparison](ttf_comparison.png)

---

## 4. Key Insights, Limitations & Reproducibility
- **Notebook Exercises vs. Integrated Pipeline:** Earlier daily exercises (`Week_4.ipynb`) tested isolated concepts on separate synthetic series (e.g., demonstrating why unsegmented models trigger false anomalies at the `t=59h` mode switch, and how heavy EWMA reduces jitter from `4.48h` to `1.25h` on high-noise series). In contrast, `pipeline.py` integrates regime-aware baselines, where moderate sensor noise makes higher $\alpha$ (`0.50–0.80`) optimal to avoid ramp lag.
- **Limitations:** All experiments use deterministic synthetic pump telemetry with a linear degradation ramp. Real industrial equipment exhibits non-linear wear, sensor dropouts, and unmodeled load transients requiring adaptive thresholds and domain calibration.
- **Verification & Quality Assurance:** Deterministic execution (`seed=42`, `seed=99`), `9/9` passing unit tests in `test_pipeline.py` (verifying zero future leakage, infinite-prediction coverage tracking, censoring, and threshold edge cases), and clean `ruff` linting (`All checks passed!`).