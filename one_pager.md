# Week 4 Training Gate: Leakage-Free Industrial Residual & TTF Pipeline

## 1. Problem & Engineering Objective
Industrial assets often operate across multiple load regimes while undergoing gradual degradation. Evaluating predictive maintenance models with random splits or global statistics introduces **future data leakage**, inflating offline accuracy while failing in live plant operation.

This project delivers a reproducible, strictly causal end-to-end pipeline on synthetic multi-mode pump telemetry (`160` operating hours) to:
1. Segment operating modes (`Low_Load` vs. `Full_Load`) and engineer lag/rolling features using **past and present observations only**.
2. Fit regime-specific **Linear Regression** healthy baseline models (trained on `t < 80h` and validated out-of-time on `80h–99h`) to isolate degradation residuals. (An exploratory bottleneck **Autoencoder** was also evaluated in `Week_4.ipynb` to study multi-sensor reconstruction error across operating modes).
3. Track **Time-to-Threshold (TTF)** via expanding-window walk-forward validation across both **failing** and **right-censored (non-failing)** assets, evaluated with **Conditional Asymmetric Error** ($3\times$ late penalty), **Prediction Coverage**, **Missed Failures**, **Horizon-Adjusted TTF Jitter**, and **False Breach Rate**.

---

## 2. Pipeline Architecture & Leakage Prevention
- **Causal Segmentation & Feature Engineering (`causal_segmentation_and_features`):** Verifies strict ascending chronological order without duplicate timestamps, detects regime switches via `shift(1)`, and computes `flow_lag1` and `flow_roll3` within each active segment without future look-ahead.
- **Regime-Specific Healthy Baseline (`fit_healthy_baseline`):** Trains separate `LinearRegression` models exclusively on healthy training hours (`t < 80h`) and validates generalization on unseen healthy hours (`80h–99h`), preventing regime transitions from triggering false alarms.
- **Causal Residual Smoothing (`predict_residuals`):** Computes $T_{\text{actual}} - \hat{T}_{\text{healthy}}$ (validating that every operating mode has a trained model) and applies causal Exponentially Weighted Moving Average (EWMA) smoothing.
- **Expanding-Window Walk-Forward Backtest (`run_walk_forward_backtest`):** At every evaluation hour $t_{\text{now}} \in [105, 148)$, linear degradation trajectories are fitted strictly on `[100, t_now]` to estimate intersection with an experimental critical threshold ($R_{\text{crit}} = 12.0^\circ\text{C}$).

![Multi-Regime Temperature Tracking & Residual Trajectory](pipeline_diagnostics.png)

---

## 3. Evaluation Metrics & Key Findings

### A. Failing vs. Right-Censored Walk-Forward Results ($\alpha = 0.25$)
| Metric | Raw Trajectory | Causally Smoothed ($\alpha=0.25$) | Engineering Takeaway |
| :--- | :---: | :---: | :--- |
| **Healthy Train MAE (`<80h`)** | `0.297` | `0.297` | Strong baseline fit across both operating modes |
| **Healthy Holdout Validation MAE / RMSE (`80–99h`)** | `0.670 / 0.855` | `0.670 / 0.855` | Generalizes cleanly to unseen healthy hours |
| **Conditional Asymmetric TTF Error ($3\times$ late penalty)** | **`5.35h`** | `35.53h` | Heavy smoothing delays ramp tracking, incurring $3\times$ late penalty |
| **Failure Prediction Coverage / Missed Failures** | **`100.0%` (`0`)** | **`100.0%` (`0`)** | All `43` failing evaluation steps produced finite TTF warnings |
| **Horizon-Adjusted TTF Jitter** | **`1.09h`** | `1.17h` | Measures excess instability $|(\text{TTF}_t - \text{TTF}_{t-1}) + \Delta t|$ |
| **Right-Censored False Breach Rate ($H=24\text{h}$, $n=43$)** | **`0.0%`** | **`0.0%`** | Healthy non-failing runs safely yield $\text{TTF} = \infty$ within $24\text{h}$ |

### B. EWMA $\alpha$ Sensitivity Analysis (Failing Scenario)
| EWMA $\alpha$ | Conditional Asymmetric Error | Prediction Coverage | Horizon-Adjusted Jitter | Trade-off Summary |
| :---: | :---: | :---: | :---: | :--- |
| `0.15` | `77.98h` | `100.0%` | `2.58h` | Heavy lag on linear degradation ramp; high late penalty |
| `0.25` | `35.53h` | `100.0%` | `1.17h` | Moderate smoothing; still lags steep onset |
| `0.50` | `9.80h` | `100.0%` | **`0.59h`** | Lowest measured step-to-step TTF instability in this scenario |
| `0.80` | **`5.67h`** | `100.0%` | `0.88h` | Lower prediction error with near-raw responsiveness |

*In this synthetic scenario, $\alpha = 0.50$ provided the lowest measured horizon-adjusted TTF variation (`0.59h`), while $\alpha = 0.80$ achieved a lower conditional prediction error (`5.67h`).*

![Walk-Forward TTF Comparison](ttf_comparison.png)

---

## 4. Key Insights, Limitations & Reproducibility
- **Notebook Exercises vs. Integrated Pipeline:** `Week_4.ipynb` explores standalone concepts—including an Autoencoder (`MLPRegressor`) reconstruction experiment across operating modes, independent threshold calibration on healthy training residuals, and a comparison showing that fixed `Single-Shot` extrapolation (`1.72h` MAE) outperformed continuous `Walk-Forward` updates (`3.63h` MAE) on this specific linear-ramp noise realization. `pipeline.py` integrates the regime-aware regression baseline and walk-forward metrics into a single deterministic workflow.
- **Limitations:**
  - All telemetry is generated synthetically (`seed=42`, `seed=99`) with a pre-defined degradation onset (`t=100h`) and an assumed synthetic failure time (`t=148h`).
  - The critical residual threshold (`12.0°C`) is an experimental synthetic threshold rather than a calibrated OEM equipment limit.
  - No calibration has been performed against real industrial sensor data, which exhibits non-linear wear, sensor dropouts, and unmodeled load transients.
- **Verification & Quality Assurance:** Deterministic execution, `13/13` passing unit tests in `test_pipeline.py` (verifying zero future leakage, horizon-adjusted zero-jitter countdowns, infinite-prediction coverage, censoring with `NaN` handling, and threshold edge cases), and clean `ruff` linting (`All checks passed!`).