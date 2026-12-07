import numpy as np

from pipeline import (
    causal_segmentation_and_features,
    compute_ttf_jitter,
    estimate_ttf,
    evaluate_ttf_predictions,
    false_breach_rate,
    fit_healthy_baseline,
    generate_synthetic_telemetry,
    predict_residuals,
    run_walk_forward_backtest,
)


def test_causal_features_no_future_leakage():
    """Modifying future rows must not change past causal features."""
    df1 = generate_synthetic_telemetry(seed=10, n_hours=80)
    df2 = df1.copy()
    df2.loc[50:, "flow"] = 999.0

    feat1 = causal_segmentation_and_features(df1)
    feat2 = causal_segmentation_and_features(df2)

    np.testing.assert_allclose(
        feat1[feat1["time"] < 50]["flow_roll3"].to_numpy(),
        feat2[feat2["time"] < 50]["flow_roll3"].to_numpy(),
    )


def test_walk_forward_backtest_is_strictly_causal():
    """Altering future telemetry after t=120 must not affect walk-forward TTF up to t=120."""
    df1 = causal_segmentation_and_features(generate_synthetic_telemetry(seed=7, n_hours=160))
    models = fit_healthy_baseline(df1, healthy_train_end=80)
    scored1 = predict_residuals(df1, models)

    df2 = df1.copy()
    df2.loc[df2["time"] > 120, "actual_temp"] = 500.0
    scored2 = predict_residuals(df2, models)

    wf1 = run_walk_forward_backtest(scored1, start_hour=105, end_hour=121)
    wf2 = run_walk_forward_backtest(scored2, start_hour=105, end_hour=121)

    np.testing.assert_allclose(wf1["raw_pred_ttf"].to_numpy(), wf2["raw_pred_ttf"].to_numpy())
    np.testing.assert_allclose(wf1["smooth_pred_ttf"].to_numpy(), wf2["smooth_pred_ttf"].to_numpy())


def test_asymmetric_ttf_penalizes_late_more():
    """Late predictions (pred > true) must receive a 3x higher penalty than early ones."""
    true_ttf = np.array([10.0])
    early_res = evaluate_ttf_predictions(true_ttf, np.array([6.0]), late_penalty=3.0)
    late_res = evaluate_ttf_predictions(true_ttf, np.array([14.0]), late_penalty=3.0)

    assert early_res["asym_error"] == 4.0
    assert late_res["asym_error"] == 12.0
    assert late_res["coverage"] == 1.0


def test_infinite_prediction_on_finite_failure_tracks_missed_coverage():
    """Predicting np.inf when failure actually occurs must lower coverage and count missed failures."""
    true_ttf = np.array([15.0, 10.0, 5.0])
    pred_ttf = np.array([np.inf, 9.0, 4.0])  # Missed first failure completely

    res = evaluate_ttf_predictions(true_ttf, pred_ttf, late_penalty=3.0)
    assert res["missed_failures"] == 1
    assert np.isclose(res["coverage"], 2.0 / 3.0)
    assert res["asym_error"] == 1.0


def test_censoring_and_false_breach_rate():
    """Infinite true_ttf (no breach) tracks false alarms without polluting failure error."""
    true_ttf = np.array([np.inf, np.inf, 10.0])
    pred_ttf = np.array([12.0, 50.0, 9.0])

    res = evaluate_ttf_predictions(true_ttf, pred_ttf)
    fbr = false_breach_rate(true_ttf, pred_ttf, horizon=24.0)

    assert np.isfinite(res["asym_error"]) and res["asym_error"] == 1.0
    assert fbr == 0.5


def test_already_breached_threshold_returns_zero_ttf():
    """If current residual has already reached or exceeded threshold, TTF must be 0.0."""
    t = np.array([10.0, 11.0, 12.0, 13.0])
    res = np.array([9.0, 10.5, 11.5, 12.5])
    assert estimate_ttf(t, res, threshold=12.0) == 0.0


def test_decreasing_residual_returns_inf_ttf():
    """Decreasing residual trajectory indicates recovery/stability and must return inf."""
    t = np.array([10.0, 11.0, 12.0, 13.0])
    res = np.array([8.0, 7.2, 6.5, 5.8])
    assert np.isinf(estimate_ttf(t, res, threshold=12.0))


def test_insufficient_history_returns_inf_ttf():
    """Fewer than 3 history points cannot reliably extrapolate a trend and must return inf."""
    t = np.array([10.0, 11.0])
    res = np.array([2.0, 5.0])
    assert np.isinf(estimate_ttf(t, res, threshold=12.0))


def test_jitter_calculation():
    """Step-to-step mean absolute difference is computed accurately across finite predictions."""
    assert compute_ttf_jitter(np.array([10.0, 12.0, 11.0])) == 1.5