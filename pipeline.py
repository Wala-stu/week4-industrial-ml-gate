from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def generate_synthetic_telemetry(
    seed: int = 42, n_hours: int = 160, include_degradation: bool = True
) -> pd.DataFrame:
    """Generate reproducible synthetic pump telemetry with two operating modes."""
    rng = np.random.default_rng(seed)
    time = np.arange(n_hours)
    mode = np.where(time < 60, "Low_Load", "Full_Load")

    flow = np.where(time < 60, 40.0, 65.0) + 5.0 * np.sin(time / 8.0) + rng.normal(0, 0.5, n_hours)
    base_temp = np.where(time < 60, 55.0, 75.0)
    degradation = (
        np.where(time >= 100, 0.25 * (time - 100), 0.0)
        if include_degradation
        else np.zeros(n_hours)
    )
    actual_temp = base_temp + 0.2 * flow + degradation + rng.normal(0, 0.4, n_hours)

    return pd.DataFrame({
        "time": time,
        "mode": mode,
        "flow": flow,
        "actual_temp": actual_temp,
    })


def causal_segmentation_and_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate chronological order, segment operating modes causally, and compute lag/rolling features."""
    if not df["time"].is_monotonic_increasing:
        raise ValueError("Input telemetry must be sorted in ascending chronological order by 'time'.")
    if df["time"].duplicated().any():
        raise ValueError("Input telemetry contains duplicate timestamps in 'time'.")

    out = df.copy()
    out["segment_id"] = (out["mode"] != out["mode"].shift(1)).cumsum()
    out["flow_lag1"] = out.groupby("segment_id")["flow"].shift(1)
    out["flow_roll3"] = out.groupby("segment_id")["flow"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    return out.dropna().reset_index(drop=True)


def fit_healthy_baseline(df: pd.DataFrame, healthy_train_end: int = 80) -> dict[str, LinearRegression]:
    """Fit separate baseline regression models per operating mode on healthy training slice."""
    models: dict[str, LinearRegression] = {}
    features = ["flow", "flow_lag1", "flow_roll3"]
    healthy_train = df[df["time"] < healthy_train_end]

    for mode, group in healthy_train.groupby("mode"):
        reg = LinearRegression()
        reg.fit(group[features], group["actual_temp"])
        models[str(mode)] = reg
    return models


def predict_residuals(
    df: pd.DataFrame, models: dict[str, LinearRegression], ewma_alpha: float = 0.25
) -> pd.DataFrame:
    """Predict healthy expected temperature per mode and compute causal EWMA residuals."""
    missing_modes = set(df["mode"].unique()) - set(models.keys())
    if missing_modes:
        raise ValueError(f"Missing trained baseline model(s) for operating mode(s): {missing_modes}")

    out = df.copy()
    features = ["flow", "flow_lag1", "flow_roll3"]
    preds = np.zeros(len(out))

    for mode, reg in models.items():
        mask = out["mode"] == mode
        preds[mask] = reg.predict(out.loc[mask, features])

    out["pred_temp"] = preds
    out["residual"] = out["actual_temp"] - out["pred_temp"]
    out["smooth_residual"] = out.groupby("segment_id")["residual"].transform(
        lambda s: s.ewm(alpha=ewma_alpha).mean()
    )
    return out


def estimate_ttf(time_arr: np.ndarray, res_arr: np.ndarray, threshold: float) -> float:
    """Estimate remaining hours until residual trajectory crosses failure threshold."""
    valid = np.isfinite(time_arr) & np.isfinite(res_arr)
    t_clean = time_arr[valid]
    r_clean = res_arr[valid]

    if len(t_clean) < 3:
        return float(np.inf)
    if r_clean[-1] >= threshold:
        return 0.0
    slope, intercept = np.polyfit(t_clean, r_clean, 1)
    current_t = float(t_clean[-1])
    if slope <= 1e-6:
        return float(np.inf)
    t_fail = (threshold - intercept) / slope
    return float(max(0.0, t_fail - current_t))


def evaluate_ttf_predictions(
    true_ttf: np.ndarray, pred_ttf: np.ndarray, late_penalty: float = 3.0
) -> dict[str, float | int]:
    """Compute Conditional Asymmetric TTF Error alongside Prediction Coverage and Missed Failures."""
    true_failing = np.isfinite(true_ttf)
    if not np.any(true_failing):
        return {
            "cond_asym_error": float(np.nan),
            "coverage": float(np.nan),
            "missed_failures": 0,
        }

    covered = true_failing & np.isfinite(pred_ttf)
    coverage = float(np.mean(np.isfinite(pred_ttf[true_failing])))
    missed_failures = int(np.sum(true_failing & ~np.isfinite(pred_ttf)))

    if not np.any(covered):
        return {
            "cond_asym_error": float(np.inf),
            "coverage": 0.0,
            "missed_failures": missed_failures,
        }

    diff = pred_ttf[covered] - true_ttf[covered]
    weights = np.where(diff > 0, late_penalty, 1.0)
    cond_asym_err = float(np.mean(weights * np.abs(diff)))
    return {
        "cond_asym_error": cond_asym_err,
        "coverage": coverage,
        "missed_failures": missed_failures,
    }


def compute_ttf_jitter(pred_ttf: np.ndarray, time_arr: np.ndarray | None = None) -> float:
    """Measure true step-to-step TTF instability after subtracting expected elapsed time delta_t.

    Only adjacent finite predictions are evaluated so non-contiguous segments across np.inf gaps
    are never bridged.
    """
    n = len(pred_ttf)
    if n < 2:
        return 0.0

    times = np.arange(n, dtype=float) if time_arr is None else np.asarray(time_arr, dtype=float)
    adjacent_finite = np.isfinite(pred_ttf[:-1]) & np.isfinite(pred_ttf[1:])
    if not np.any(adjacent_finite):
        return 0.0

    delta_ttf = pred_ttf[1:][adjacent_finite] - pred_ttf[:-1][adjacent_finite]
    delta_t = times[1:][adjacent_finite] - times[:-1][adjacent_finite]
    excess_variation = np.abs(delta_ttf + delta_t)
    return float(np.mean(excess_variation))


def false_breach_rate(
    true_ttf: np.ndarray, pred_ttf: np.ndarray, horizon: float = 24.0
) -> dict[str, float | int]:
    """Compute false alarm rate and sample count on valid right-censored (non-failing) cases."""
    valid = ~np.isnan(true_ttf) & ~np.isnan(pred_ttf)
    censored = valid & np.isinf(true_ttf)
    n_evaluated = int(np.sum(censored))
    if n_evaluated == 0:
        return {"fbr": float(np.nan), "n_evaluated": 0}
    fbr = float(np.mean(pred_ttf[censored] < horizon))
    return {"fbr": fbr, "n_evaluated": n_evaluated}


def run_walk_forward_backtest(
    df: pd.DataFrame,
    start_hour: int = 105,
    end_hour: int = 148,
    threshold: float = 12.0,
    true_fail_hour: float | None = 148.0,
    degradation_start: int = 100,
) -> pd.DataFrame:
    """Run expanding-window walk-forward evaluation on [degradation_start, t_now] for t_now in [start_hour, end_hour)."""
    records = []
    for t_now in range(start_hour, end_hour):
        history = df[(df["time"] >= degradation_start) & (df["time"] <= t_now)]
        raw_ttf = estimate_ttf(history["time"].to_numpy(), history["residual"].to_numpy(), threshold)
        smooth_ttf = estimate_ttf(
            history["time"].to_numpy(), history["smooth_residual"].to_numpy(), threshold
        )
        true_ttf = float(np.inf) if true_fail_hour is None else max(0.0, true_fail_hour - t_now)
        records.append({
            "time": t_now,
            "true_ttf": true_ttf,
            "raw_pred_ttf": raw_ttf,
            "smooth_pred_ttf": smooth_ttf,
        })
    return pd.DataFrame(records)


def generate_diagnostic_plots(
    scored_df: pd.DataFrame,
    wf_failing: pd.DataFrame,
    threshold: float = 12.0,
    output_dir: str = ".",
) -> None:
    """Save diagnostic plots for temperature tracking, residuals, and TTF trajectory comparison."""
    out_path = Path(output_dir)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(scored_df["time"], scored_df["actual_temp"], label="Actual Temp", color="#1f77b4")
    ax1.plot(
        scored_df["time"],
        scored_df["pred_temp"],
        "--",
        label="Predicted Healthy Baseline",
        color="#ff7f0e",
    )
    ax1.axvline(60, color="gray", linestyle=":", label="Mode Switch (Low -> Full)")
    ax1.axvline(100, color="red", linestyle="--", label="Degradation Onset (t=100h)")
    ax1.set_ylabel("Temperature (°C)")
    ax1.set_title("Multi-Regime Temperature Tracking & Degradation Onset")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.plot(scored_df["time"], scored_df["residual"], alpha=0.5, label="Raw Residual")
    ax2.plot(
        scored_df["time"],
        scored_df["smooth_residual"],
        linewidth=2,
        label="Causally Smoothed Residual (EWMA α=0.25)",
    )
    ax2.axhline(threshold, color="darkred", linestyle="--", label=f"Critical Threshold ({threshold})")
    ax2.axvline(100, color="red", linestyle="--")
    ax2.set_xlabel("Operating Hour")
    ax2.set_ylabel("Residual (°C)")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path / "pipeline_diagnostics.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(wf_failing["time"], wf_failing["true_ttf"], "k--", linewidth=2, label="True TTF (Synthetic)")
    ax.plot(
        wf_failing["time"],
        wf_failing["raw_pred_ttf"],
        marker="o",
        markersize=3,
        label="Raw Trajectory TTF",
    )
    ax.plot(
        wf_failing["time"],
        wf_failing["smooth_pred_ttf"],
        linewidth=2,
        label="Smoothed Trajectory TTF (EWMA α=0.25)",
    )
    ax.fill_between(
        wf_failing["time"],
        wf_failing["true_ttf"],
        wf_failing["smooth_pred_ttf"],
        where=(wf_failing["smooth_pred_ttf"] > wf_failing["true_ttf"]),
        color="red",
        alpha=0.15,
        label="Late Prediction Zone (3x Penalty)",
    )
    ax.set_xlabel("Operating Hour")
    ax.set_ylabel("Time-to-Threshold (Hours)")
    ax.set_title("Walk-Forward TTF Tracking: Raw vs. Smoothed & Late-Warning Risk")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path / "ttf_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    # 1. Failing asset scenario (synthetic degradation at t=100h, assumed failure at t=148h)
    raw_df = generate_synthetic_telemetry(seed=42, include_degradation=True)
    feat_df = causal_segmentation_and_features(raw_df)
    models = fit_healthy_baseline(feat_df, healthy_train_end=80)
    scored_df = predict_residuals(feat_df, models, ewma_alpha=0.25)

    train_slice = scored_df[scored_df["time"] < 80]
    val_slice = scored_df[(scored_df["time"] >= 80) & (scored_df["time"] < 100)]

    train_mae = mean_absolute_error(train_slice["actual_temp"], train_slice["pred_temp"])
    val_mae = mean_absolute_error(val_slice["actual_temp"], val_slice["pred_temp"])
    val_rmse = root_mean_squared_error(val_slice["actual_temp"], val_slice["pred_temp"])

    wf_fail = run_walk_forward_backtest(scored_df, true_fail_hour=148.0)
    t_eval = wf_fail["time"].to_numpy()
    raw_eval = evaluate_ttf_predictions(
        wf_fail["true_ttf"].to_numpy(), wf_fail["raw_pred_ttf"].to_numpy()
    )
    smooth_eval = evaluate_ttf_predictions(
        wf_fail["true_ttf"].to_numpy(), wf_fail["smooth_pred_ttf"].to_numpy()
    )
    raw_jit = compute_ttf_jitter(wf_fail["raw_pred_ttf"].to_numpy(), t_eval)
    smooth_jit = compute_ttf_jitter(wf_fail["smooth_pred_ttf"].to_numpy(), t_eval)

    # 2. Right-Censored (Healthy / No-Breach) asset scenario
    censored_raw = generate_synthetic_telemetry(seed=99, include_degradation=False)
    censored_feat = causal_segmentation_and_features(censored_raw)
    censored_scored = predict_residuals(censored_feat, models, ewma_alpha=0.25)
    wf_censored = run_walk_forward_backtest(censored_scored, true_fail_hour=None)

    raw_fbr = false_breach_rate(
        wf_censored["true_ttf"].to_numpy(), wf_censored["raw_pred_ttf"].to_numpy(), horizon=24.0
    )
    smooth_fbr = false_breach_rate(
        wf_censored["true_ttf"].to_numpy(), wf_censored["smooth_pred_ttf"].to_numpy(), horizon=24.0
    )

    print(
        f"Healthy Train MAE (<80h): {train_mae:.3f} | "
        f"Healthy Val MAE (80-99h): {val_mae:.3f}, RMSE: {val_rmse:.3f}"
    )
    print(
        f"Raw TTF      -> Cond Asym Error: {raw_eval['cond_asym_error']:.2f}h | "
        f"Coverage: {raw_eval['coverage']*100:.1f}% (Missed: {raw_eval['missed_failures']}) | "
        f"Horizon-Adj Jitter: {raw_jit:.2f}h | "
        f"Censored FBR: {raw_fbr['fbr']*100:.1f}% (n={raw_fbr['n_evaluated']})"
    )
    print(
        f"Smoothed TTF -> Cond Asym Error: {smooth_eval['cond_asym_error']:.2f}h | "
        f"Coverage: {smooth_eval['coverage']*100:.1f}% (Missed: {smooth_eval['missed_failures']}) | "
        f"Horizon-Adj Jitter: {smooth_jit:.2f}h | "
        f"Censored FBR: {smooth_fbr['fbr']*100:.1f}% (n={smooth_fbr['n_evaluated']})"
    )

    print("\n--- EWMA Alpha Sensitivity (Walk-Forward Failing Scenario) ---")
    for alpha in [0.15, 0.25, 0.50, 0.80]:
        tmp_scored = predict_residuals(feat_df, models, ewma_alpha=alpha)
        tmp_wf = run_walk_forward_backtest(tmp_scored, true_fail_hour=148.0)
        ev = evaluate_ttf_predictions(
            tmp_wf["true_ttf"].to_numpy(), tmp_wf["smooth_pred_ttf"].to_numpy()
        )
        jit = compute_ttf_jitter(
            tmp_wf["smooth_pred_ttf"].to_numpy(), tmp_wf["time"].to_numpy()
        )
        print(
            f"Alpha={alpha:.2f} -> Cond Asym Error: {ev['cond_asym_error']:.2f}h | "
            f"Coverage: {ev['coverage']*100:.1f}% | Horizon-Adj Jitter: {jit:.2f}h"
        )

    generate_diagnostic_plots(scored_df, wf_fail, threshold=12.0, output_dir=".")
    print("\nSaved diagnostic plots: pipeline_diagnostics.png, ttf_comparison.png")