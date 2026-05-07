import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
except ImportError as exc:
    raise ImportError(
        "This script requires scikit-learn. Install it with: pip install scikit-learn"
    ) from exc

RAW_CSV = "lass_benchmark_final_runtime_raw_1800mhz.csv"
CALIBRATION_FRACTION = 0.5
N_STREAM_JOBS = 5000
SEED = 10
SAFETY_FACTOR = 1.10
EWMA_ALPHA = 0.20
ALPHA_POWER = 3.0
BOOST_SPEED = 1.5

PREDICTORS = [
    "perfect",
    "regression_linear_visible",
    "regression_log_visible",
    "random_forest_visible",
    "gb_quantile_visible",
    "bounded_eta_1_5",
    "bounded_eta_2",
    "bounded_eta_4",
]

# Practical predictors use only visible request features.
# The hidden/variable feature, secondary_feature_value, is NOT used.
VISIBLE_CATEGORICAL_COLS = ["benchmark_group", "job_type"]
VISIBLE_NUMERIC_COLS = ["batch_size", "primary_feature_value", "log_primary_feature_value"]

ETA_CALIBRATION_QUANTILE = 0.99
ETA_CALIBRATION_MARGIN = 1.10
GB_QUANTILE_UPPER = 0.99


def clamp(x, lo, hi):
    return max(lo, min(float(x), hi))


def eta_error(pred, actual):
    pred = max(float(pred), 1e-12)
    actual = max(float(actual), 1e-12)
    return max(pred / actual, actual / pred)


def predictor_type(name):
    if name == "perfect":
        return "oracle"
    if name in ["regression_linear_visible", "regression_log_visible"]:
        return "statistical"
    if name in ["random_forest_visible", "gb_quantile_visible"]:
        return "ml"
    if name.startswith("bounded_eta"):
        return "controlled"
    return "unknown"


def visible_only(name):
    return name in [
        "regression_linear_visible",
        "regression_log_visible",
        "random_forest_visible",
        "gb_quantile_visible",
    ]


def bounded_eta_value(name):
    if name == "bounded_eta_1_5":
        return 1.5
    if name == "bounded_eta_2":
        return 2.0
    if name == "bounded_eta_4":
        return 4.0
    return None


def format_latex_table(df, output_path, float_digits=3):
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: f"{x:.{float_digits}f}")
    out.to_latex(output_path, index=False, escape=False)


def split_calibration_stream(raw_df, calibration_fraction=0.5, seed=1):
    rng = np.random.default_rng(seed)
    group_cols = [
        "benchmark_group", "job_type", "variability_source", "batch_size",
        "primary_feature_name", "primary_feature_value",
        "secondary_feature_name", "secondary_feature_value",
    ]
    calibration_indices, stream_indices = [], []
    for _, group in raw_df.groupby(group_cols):
        idx = group.index.to_numpy()
        rng.shuffle(idx)
        cut = int(len(idx) * calibration_fraction)
        calibration_indices.extend(idx[:cut])
        stream_indices.extend(idx[cut:])
    return raw_df.loc[calibration_indices].reset_index(drop=True), raw_df.loc[stream_indices].reset_index(drop=True)


def make_job_stream(stream_pool_df, n_jobs=5000, seed=10):
    rng = np.random.default_rng(seed)
    indices = rng.choice(stream_pool_df.index.to_numpy(), size=n_jobs, replace=True)
    jobs = stream_pool_df.loc[indices].reset_index(drop=True)
    jobs["stream_index"] = np.arange(len(jobs))
    return jobs


def summarize_raw(raw_df):
    group_cols = [
        "benchmark_group", "job_type", "variability_source", "batch_size",
        "primary_feature_name", "primary_feature_value",
        "secondary_feature_name", "secondary_feature_value",
    ]
    rows = []
    for key, group in raw_df.groupby(group_cols):
        times = group["runtime_sec"].astype(float).values
        rows.append({
            "benchmark_group": key[0], "job_type": key[1], "variability_source": key[2],
            "batch_size": key[3], "primary_feature_name": key[4], "primary_feature_value": key[5],
            "secondary_feature_name": key[6], "secondary_feature_value": key[7],
            "count": len(times), "min_time_sec": float(np.min(times)),
            "mean_time_sec": float(np.mean(times)), "p50_time_sec": float(np.percentile(times, 50)),
            "p90_time_sec": float(np.percentile(times, 90)), "p99_time_sec": float(np.percentile(times, 99)),
            "max_time_sec": float(np.max(times)),
        })
    return pd.DataFrame(rows)


def compute_jobtype_variability(summary_df, safety_factor):
    rows = []
    for job_type, group in summary_df.groupby("job_type"):
        bcet = float(group["min_time_sec"].min())
        wcet = float(group["max_time_sec"].max() * safety_factor)
        rows.append({
            "benchmark_group": group["benchmark_group"].iloc[0],
            "job_type": job_type,
            "variability_source": group["variability_source"].iloc[0],
            "bcet_sec": bcet,
            "wcet_sec": wcet,
            "rho": wcet / bcet,
        })
    return pd.DataFrame(rows)


def compute_within_fixed_request_variability(summary_df, safety_factor):
    group_cols = [
        "benchmark_group", "job_type", "variability_source", "batch_size",
        "primary_feature_name", "primary_feature_value", "secondary_feature_name",
    ]
    rows = []
    for key, group in summary_df.groupby(group_cols):
        bcet = float(group["min_time_sec"].min())
        wcet = float(group["max_time_sec"].max() * safety_factor)
        rows.append({
            "benchmark_group": key[0], "job_type": key[1], "variability_source": key[2],
            "batch_size": key[3], "fixed_feature": key[4], "fixed_feature_value": key[5],
            "varied_feature": key[6], "bcet_sec": bcet, "wcet_sec": wcet, "rho": wcet / bcet,
        })
    all_df = pd.DataFrame(rows)
    paper_rows = []
    for job_type, group in all_df.groupby("job_type"):
        row = group.loc[group["rho"].idxmax()]
        paper_rows.append({
            "job_type": job_type,
            "within_fixed_request_rho_max": float(row["rho"]),
            "within_fixed_feature": row["fixed_feature"],
            "within_fixed_feature_value": row["fixed_feature_value"],
            "within_varied_feature": row["varied_feature"],
        })
    return all_df, pd.DataFrame(paper_rows)


def compute_configuration_level_variability(raw_df, safety_factor):
    group_cols = [
        "benchmark_group", "job_type", "variability_source", "batch_size",
        "primary_feature_name", "primary_feature_value",
        "secondary_feature_name", "secondary_feature_value",
    ]
    rows = []
    for key, group in raw_df.groupby(group_cols):
        times = group["runtime_sec"].astype(float).values
        bcet = float(np.min(times))
        wcet = float(np.max(times) * safety_factor)
        rows.append({
            "benchmark_group": key[0], "job_type": key[1], "variability_source": key[2],
            "batch_size": key[3], "primary_feature_name": key[4], "primary_feature_value": key[5],
            "secondary_feature_name": key[6], "secondary_feature_value": key[7],
            "rho": wcet / bcet,
        })
    all_df = pd.DataFrame(rows)
    paper_rows = []
    for job_type, group in all_df.groupby("job_type"):
        paper_rows.append({
            "job_type": job_type,
            "configuration_level_rho_mean": float(group["rho"].mean()),
            "configuration_level_rho_max": float(group["rho"].max()),
        })
    return all_df, pd.DataFrame(paper_rows)


def make_table_1_workload_variability(raw_df):
    summary_df = summarize_raw(raw_df)
    jobtype_df = compute_jobtype_variability(summary_df, SAFETY_FACTOR)
    _, within_paper_df = compute_within_fixed_request_variability(summary_df, SAFETY_FACTOR)
    _, config_paper_df = compute_configuration_level_variability(raw_df, SAFETY_FACTOR)
    rows = []
    for _, row in jobtype_df.iterrows():
        job_type = row["job_type"]
        within = within_paper_df[within_paper_df["job_type"] == job_type].iloc[0]
        config = config_paper_df[config_paper_df["job_type"] == job_type].iloc[0]
        rows.append({
            "benchmark_group": row["benchmark_group"],
            "job_type": job_type,
            "variability_source": row["variability_source"],
            "job_type_rho": float(row["rho"]),
            "within_fixed_request_rho_max": float(within["within_fixed_request_rho_max"]),
            "configuration_level_rho_mean": float(config["configuration_level_rho_mean"]),
            "configuration_level_rho_max": float(config["configuration_level_rho_max"]),
            "job_type_bcet_ms": float(row["bcet_sec"] * 1000.0),
            "job_type_wcet_ms": float(row["wcet_sec"] * 1000.0),
        })
    table = pd.DataFrame(rows)
    order = ["early_exit_transformer", "llm_generation", "moe_mlp", "multi_object_tracking", "object_detection_nms", "semantic_segmentation"]
    table["order"] = table["job_type"].map({j: i for i, j in enumerate(order)})
    return table.sort_values("order").drop(columns=["order"]).reset_index(drop=True)


def compute_jobtype_bounds(calibration_df, safety_factor):
    bounds = {}
    for job_type, group in calibration_df.groupby("job_type"):
        bcet = float(group["runtime_sec"].min())
        wcet = float(group["runtime_sec"].max() * safety_factor)
        bounds[job_type] = {"bcet": bcet, "wcet": wcet, "rho": wcet / bcet}
    return bounds


def initialize_history(calibration_df):
    history = {}
    for _, row in calibration_df.iterrows():
        history.setdefault(row["job_type"], []).append(float(row["runtime_sec"]))
    return history


def initialize_ewma(calibration_df):
    return {job_type: float(group["runtime_sec"].mean()) for job_type, group in calibration_df.groupby("job_type")}


def fit_linear_regression_per_jobtype(calibration_df):
    models = {}
    for job_type, group in calibration_df.groupby("job_type"):
        x = group["primary_feature_value"].astype(float).values
        y = group["runtime_sec"].astype(float).values
        if len(np.unique(x)) < 2:
            beta1, beta0 = 0.0, float(np.mean(y))
        else:
            beta1, beta0 = np.polyfit(x, y, deg=1)
        models[job_type] = {"beta0": float(beta0), "beta1": float(beta1)}
    return models


def fit_log_regression_per_jobtype(calibration_df):
    models = {}
    for job_type, group in calibration_df.groupby("job_type"):
        x = np.maximum(group["primary_feature_value"].astype(float).values, 1e-12)
        y = np.maximum(group["runtime_sec"].astype(float).values, 1e-12)
        lx, ly = np.log(x), np.log(y)
        if len(np.unique(lx)) < 2:
            beta1, beta0 = 0.0, float(np.mean(ly))
        else:
            beta1, beta0 = np.polyfit(lx, ly, deg=1)
        models[job_type] = {"beta0": float(beta0), "beta1": float(beta1)}
    return models


def predict_linear_visible(model, x):
    return max(float(model["beta0"] + model["beta1"] * float(x)), 1e-12)


def predict_log_visible(model, x):
    pred_log = model["beta0"] + model["beta1"] * np.log(max(float(x), 1e-12))
    return max(float(np.exp(pred_log)), 1e-12)


# ============================================================
# Visible-feature ML predictors
# ============================================================

def make_visible_feature_frame(df):
    """
    Visible features available at request admission time.

    We intentionally do not use secondary_feature_value because it represents
    hidden runtime variability such as output_tokens, exit_layer, candidate_boxes,
    active_regions, etc.
    """
    out = df[["benchmark_group", "job_type", "batch_size", "primary_feature_value"]].copy()
    out["batch_size"] = out["batch_size"].astype(float)
    out["primary_feature_value"] = out["primary_feature_value"].astype(float)
    out["log_primary_feature_value"] = np.log(np.maximum(out["primary_feature_value"].values, 1e-12))
    x = pd.get_dummies(
        out[VISIBLE_CATEGORICAL_COLS + VISIBLE_NUMERIC_COLS],
        columns=VISIBLE_CATEGORICAL_COLS,
        drop_first=False,
    )
    return x


def align_visible_features(x, feature_columns):
    return x.reindex(columns=feature_columns, fill_value=0.0).astype(float)


def fit_random_forest_visible(train_df):
    x = make_visible_feature_frame(train_df)
    y = train_df["runtime_sec"].astype(float).values
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=1,
    )
    model.fit(x, y)
    return model, list(x.columns)


def fit_gb_quantile_visible(train_df):
    x = make_visible_feature_frame(train_df)
    y = train_df["runtime_sec"].astype(float).values
    median_model = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.50,
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=2,
        random_state=SEED,
    )
    upper_model = GradientBoostingRegressor(
        loss="quantile",
        alpha=GB_QUANTILE_UPPER,
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=2,
        random_state=SEED + 1,
    )
    median_model.fit(x, y)
    upper_model.fit(x, y)
    return median_model, upper_model, list(x.columns)


def predict_random_forest_visible(model, feature_columns, job):
    x = make_visible_feature_frame(pd.DataFrame([job]))
    x = align_visible_features(x, feature_columns)
    return max(float(model.predict(x)[0]), 1e-12)


def predict_gb_quantile_visible(median_model, upper_model, feature_columns, job):
    x = make_visible_feature_frame(pd.DataFrame([job]))
    x = align_visible_features(x, feature_columns)
    pred = max(float(median_model.predict(x)[0]), 1e-12)
    upper = max(float(upper_model.predict(x)[0]), pred)
    return pred, upper


def compute_calibrated_eta_bounds(calibration_df, bounds):
    """
    For non-quantile practical predictors, estimate predictor-specific and
    job-type-specific multiplicative error bounds from a held-out calibration
    subset.

    eta_{predictor,j} = min(rho_j, 1.10 * Q_0.99(max(pred/e, e/pred)))

    For gb_quantile_visible, the safety bound is request-dependent:
        eta_i = 1.10 * max(1, upper_i / median_i)
    so it is not included here.
    """
    shuffled = calibration_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    cut = max(1, int(0.7 * len(shuffled)))
    fit_df = shuffled.iloc[:cut].reset_index(drop=True)
    eta_df = shuffled.iloc[cut:].reset_index(drop=True)
    if len(eta_df) == 0:
        eta_df = fit_df.copy()

    linear_models = fit_linear_regression_per_jobtype(fit_df)
    log_models = fit_log_regression_per_jobtype(fit_df)
    rf_model, rf_columns = fit_random_forest_visible(fit_df)

    predictors_to_calibrate = [
        "regression_linear_visible",
        "regression_log_visible",
        "random_forest_visible",
    ]
    errors = {(p, jt): [] for p in predictors_to_calibrate for jt in bounds.keys()}

    for _, job in eta_df.iterrows():
        job_type = job["job_type"]
        actual = clamp(float(job["runtime_sec"]), bounds[job_type]["bcet"], bounds[job_type]["wcet"])
        primary_value = float(job["primary_feature_value"])
        preds = {
            "regression_linear_visible": predict_linear_visible(linear_models[job_type], primary_value),
            "regression_log_visible": predict_log_visible(log_models[job_type], primary_value),
            "random_forest_visible": predict_random_forest_visible(rf_model, rf_columns, job),
        }
        for predictor, pred in preds.items():
            pred = clamp(pred, bounds[job_type]["bcet"], bounds[job_type]["wcet"])
            errors[(predictor, job_type)].append(eta_error(pred, actual))

    calibrated = {}
    rows = []
    for (predictor, job_type), vals in errors.items():
        rho = bounds[job_type]["rho"]
        if len(vals) == 0:
            eta_cal = rho
        else:
            eta_cal = float(np.quantile(np.asarray(vals, dtype=float), ETA_CALIBRATION_QUANTILE))
            eta_cal *= ETA_CALIBRATION_MARGIN
            eta_cal = max(1.0, min(eta_cal, rho))
        calibrated[(predictor, job_type)] = eta_cal
        rows.append({
            "predictor": predictor,
            "job_type": job_type,
            "calibrated_eta_bound": eta_cal,
            "rho": rho,
            "quantile": ETA_CALIBRATION_QUANTILE,
            "margin": ETA_CALIBRATION_MARGIN,
        })
    return calibrated, pd.DataFrame(rows)


def bounded_eta_prediction(actual, eta_bound, rng):
    """
    Controlled multiplicative predictor using Gaussian noise in log space,
    clipped to satisfy the hard multiplicative error bound.

        z ~ N(0, sigma^2)
        r = exp(z)
        r <- clip(r, 1/eta_bound, eta_bound)
        pred = actual * r

    Therefore:
        max(pred / actual, actual / pred) <= eta_bound

    We set sigma = log(eta_bound) / 2, so about 95% of samples
    naturally fall inside [1/eta_bound, eta_bound] before clipping.
    """
    sigma = np.log(eta_bound) / 2.0
    z = rng.normal(loc=0.0, scale=sigma)
    r = np.exp(z)
    r = np.clip(r, 1.0 / eta_bound, eta_bound)
    return float(actual * r)


def generate_prediction(
        predictor,
        job,
        actual_model,
        bounds,
        linear_models,
        log_models,
        rf_model,
        rf_columns,
        gb_median_model,
        gb_upper_model,
        gb_columns,
        rng,
):
    job_type = job["job_type"]
    primary_value = float(job["primary_feature_value"])
    bcet, wcet = bounds[job_type]["bcet"], bounds[job_type]["wcet"]
    request_eta_bound = None

    if predictor == "perfect":
        pred = actual_model
        request_eta_bound = 1.0
    elif predictor == "regression_linear_visible":
        pred = predict_linear_visible(linear_models[job_type], primary_value)
    elif predictor == "regression_log_visible":
        pred = predict_log_visible(log_models[job_type], primary_value)
    elif predictor == "random_forest_visible":
        pred = predict_random_forest_visible(rf_model, rf_columns, job)
    elif predictor == "gb_quantile_visible":
        pred, upper = predict_gb_quantile_visible(gb_median_model, gb_upper_model, gb_columns, job)
        pred = clamp(pred, bcet, wcet)
        upper = clamp(upper, bcet, wcet)
        request_eta_bound = max(1.0, upper / max(pred, 1e-12)) * ETA_CALIBRATION_MARGIN
        request_eta_bound = min(request_eta_bound, bounds[job_type]["rho"])
    elif predictor == "bounded_eta_1_5":
        pred = bounded_eta_prediction(actual_model, 1.5, rng)
        request_eta_bound = 1.5
    elif predictor == "bounded_eta_2":
        pred = bounded_eta_prediction(actual_model, 2.0, rng)
        request_eta_bound = 2.0
    elif predictor == "bounded_eta_4":
        pred = bounded_eta_prediction(actual_model, 4.0, rng)
        request_eta_bound = 4.0
    else:
        raise ValueError(f"Unknown predictor: {predictor}")

    return clamp(pred, bcet, wcet), request_eta_bound


def eta_bound_used_by_lass(predictor, job_type, rho, request_eta_bound, calibrated_eta_bounds):
    if request_eta_bound is not None:
        return max(1.0, min(float(request_eta_bound), rho))
    key = (predictor, job_type)
    if key in calibrated_eta_bounds:
        return max(1.0, min(float(calibrated_eta_bounds[key]), rho))
    return rho


def compute_lambda(pred, wcet, eta_bound, sB):
    if eta_bound <= 1.0 + 1e-12:
        return 1.0
    if pred <= wcet / eta_bound:
        return 1.0 - ((eta_bound - 1.0) * pred) / (sB * wcet)
    return 1.0 - (1.0 / sB) * (1.0 - pred / wcet)


def lass_energy(e, pred, bcet, wcet, eta_bound, sB, alpha=3.0):
    e = clamp(e, bcet, wcet)
    pred = clamp(pred, bcet, wcet)
    lam = clamp(compute_lambda(pred, wcet, eta_bound, sB), 1e-12, 1.0)
    s_hat = clamp(pred / (lam * wcet), 1e-12, sB)
    t_sw = lam * wcet
    completed_in_phase1 = pred
    if e <= completed_in_phase1 + 1e-15:
        runtime = e / s_hat
        energy = (s_hat ** alpha) * runtime
        return {
            "energy": energy, "deadline_met": runtime <= wcet + 1e-12,
            "used_boost": False, "lambda": lam, "s_hat": s_hat,
            "remaining_after_prediction": 0.0, "boost_time": 0.0, "total_time": runtime,
        }
    remaining = e - completed_in_phase1
    boost_time = remaining / sB
    total_time = t_sw + boost_time
    energy = (s_hat ** alpha) * t_sw + (sB ** alpha) * boost_time
    return {
        "energy": energy, "deadline_met": total_time <= wcet + 1e-12,
        "used_boost": True, "lambda": lam, "s_hat": s_hat,
        "remaining_after_prediction": remaining, "boost_time": boost_time, "total_time": total_time,
    }


def opt_energy(e, wcet, alpha=3.0):
    s_star = e / wcet
    return (s_star ** (alpha - 1.0)) * e


def no_scaling_energy(e):
    return e


def unsafe_prediction_energy(e, pred, bcet, wcet, alpha=3.0):
    e = clamp(e, bcet, wcet)
    pred = clamp(pred, bcet, wcet)
    s = max(pred / wcet, 1e-12)
    runtime = e / s
    energy = (s ** alpha) * runtime
    return energy, runtime <= wcet + 1e-12, runtime, s


def run_predictor_stream(jobs, calibration_df, bounds, predictor, seed, calibrated_eta_bounds):
    rng = np.random.default_rng(seed)
    linear_models = fit_linear_regression_per_jobtype(calibration_df)
    log_models = fit_log_regression_per_jobtype(calibration_df)
    rf_model, rf_columns = fit_random_forest_visible(calibration_df)
    gb_median_model, gb_upper_model, gb_columns = fit_gb_quantile_visible(calibration_df)
    prediction_rows, simulation_rows = [], []

    for _, job in jobs.iterrows():
        job_type = job["job_type"]
        actual_raw = float(job["runtime_sec"])
        bcet, wcet, rho = bounds[job_type]["bcet"], bounds[job_type]["wcet"], bounds[job_type]["rho"]
        actual_model = clamp(actual_raw, bcet, wcet)
        pred, request_eta_bound = generate_prediction(
            predictor=predictor,
            job=job,
            actual_model=actual_model,
            bounds=bounds,
            linear_models=linear_models,
            log_models=log_models,
            rf_model=rf_model,
            rf_columns=rf_columns,
            gb_median_model=gb_median_model,
            gb_upper_model=gb_upper_model,
            gb_columns=gb_columns,
            rng=rng,
        )
        eta_i = eta_error(pred, actual_model)
        eta_for_lass = eta_bound_used_by_lass(
            predictor=predictor,
            job_type=job_type,
            rho=rho,
            request_eta_bound=request_eta_bound,
            calibrated_eta_bounds=calibrated_eta_bounds,
        )
        lass = lass_energy(actual_model, pred, bcet, wcet, eta_for_lass, BOOST_SPEED, ALPHA_POWER)
        e_lass = lass["energy"]
        e_opt = opt_energy(actual_model, wcet, ALPHA_POWER)
        e_ns = no_scaling_energy(actual_model)
        e_unsafe, unsafe_ok, unsafe_runtime, unsafe_speed = unsafe_prediction_energy(actual_model, pred, bcet, wcet, ALPHA_POWER)

        prediction_rows.append({
            "stream_index": int(job["stream_index"]), "predictor": predictor,
            "benchmark_group": job["benchmark_group"], "job_type": job_type,
            "actual_sec": actual_model, "prediction_sec": pred, "eta": eta_i,
            "eta_bound_used_by_lass": eta_for_lass,
            "request_eta_bound": request_eta_bound,
            "uses_visible_features_only": visible_only(predictor),
            "predictor_type": predictor_type(predictor),
        })

        simulation_rows.append({
            "stream_index": int(job["stream_index"]), "predictor": predictor,
            "benchmark_group": job["benchmark_group"], "job_type": job_type,
            "actual_raw_sec": actual_raw, "actual_model_sec": actual_model, "prediction_sec": pred,
            "bcet_sec": bcet, "wcet_sec": wcet, "rho": rho, "eta": eta_i,
            "eta_bound_used_by_lass": eta_for_lass,
            "request_eta_bound": request_eta_bound,
            "is_underprediction": bool(pred < actual_model),
            "is_overprediction": bool(pred >= actual_model),
            "lambda": lass["lambda"], "s_hat": lass["s_hat"],
            "remaining_after_prediction_sec": lass["remaining_after_prediction"],
            "remaining_fraction": lass["remaining_after_prediction"] / actual_model,
            "boost_time_sec": lass["boost_time"], "lass_total_time_sec": lass["total_time"],
            "unsafe_speed": unsafe_speed, "unsafe_runtime_sec": unsafe_runtime,
            "lass_energy": e_lass, "opt_energy": e_opt, "no_scaling_energy": e_ns, "unsafe_energy": e_unsafe,
            "lass_deadline_met": lass["deadline_met"], "unsafe_deadline_met": unsafe_ok,
            "used_boost": lass["used_boost"], "actual_was_clamped": actual_raw != actual_model,
            "lass_over_opt": e_lass / e_opt, "no_scaling_over_opt": e_ns / e_opt,
            "unsafe_over_opt": e_unsafe / e_opt,
            "lass_over_no_scaling": e_lass / e_ns,
            "unsafe_over_no_scaling": e_unsafe / e_ns,
        })

    return pd.DataFrame(prediction_rows), pd.DataFrame(simulation_rows)


def make_table_2_predictor_quality(prediction_df):
    rows = []
    for predictor, group in prediction_df.groupby("predictor"):
        eta = group["eta"].astype(float).values
        rows.append({
            "predictor": predictor, "predictor_type": predictor_type(predictor),
            "visible_only": visible_only(predictor),
            "mean_eta": float(np.mean(eta)), "median_eta": float(np.percentile(eta, 50)),
            "p90_eta": float(np.percentile(eta, 90)), "p99_eta": float(np.percentile(eta, 99)),
            "max_eta": float(np.max(eta)),
        })
    table = pd.DataFrame(rows)
    table["order"] = table["predictor"].map({p: i for i, p in enumerate(PREDICTORS)})
    return table.sort_values("order").drop(columns=["order"]).reset_index(drop=True)


def ratio_sum(num_df, denom_col="no_scaling_energy"):
    if len(num_df) == 0:
        return 0.0
    return float(num_df["lass_energy"].sum() / num_df[denom_col].sum())


def make_table_3_lass_results(simulation_df):
    rows = []
    for predictor, group in simulation_df.groupby("predictor"):
        under = group[group["is_underprediction"]]
        over = group[group["is_overprediction"]]
        lass_total = group["lass_energy"].sum()
        unsafe_total = group["unsafe_energy"].sum()
        ns_total = group["no_scaling_energy"].sum()
        lass_under_total = ratio_sum(under)
        lass_over_total = ratio_sum(over)
        rows.append({
            "predictor": predictor,
            "predictor_type": predictor_type(predictor),
            "mean_eta": float(group["eta"].mean()),
            "p99_eta": float(np.percentile(group["eta"], 99)),
            "underprediction_fraction": float(len(under) / len(group)),
            "mean_remaining_fraction_under": float(under["remaining_fraction"].mean()) if len(under) else 0.0,
            "mean_lass_over_opt": float(group["lass_over_opt"].mean()),
            "mean_unsafe_over_opt": float(group["unsafe_over_opt"].mean()),
            "mean_no_scaling_over_opt": float(group["no_scaling_over_opt"].mean()),
            "lass_over_no_scaling_total": float(lass_total / ns_total),
            "lass_over_no_scaling_under_total": float(lass_under_total),
            "lass_over_no_scaling_over_total": float(lass_over_total),
            "unsafe_over_no_scaling_total": float(unsafe_total / ns_total),
            "lass_energy_saving_percent": float((1.0 - lass_total / ns_total) * 100.0),
            "unsafe_energy_saving_percent": float((1.0 - unsafe_total / ns_total) * 100.0),
            "lass_deadline_misses": int((~group["lass_deadline_met"]).sum()),
            "unsafe_deadline_misses": int((~group["unsafe_deadline_met"]).sum()),
            "boost_fraction": float(group["used_boost"].mean()),
            "actual_clamped_count": int(group["actual_was_clamped"].sum()),
        })
    table = pd.DataFrame(rows)
    table["order"] = table["predictor"].map({p: i for i, p in enumerate(PREDICTORS)})
    return table.sort_values("order").drop(columns=["order"]).reset_index(drop=True)


def make_lass_under_over_diagnostics(simulation_df):
    rows = []
    for predictor, group in simulation_df.groupby("predictor"):
        under = group[group["is_underprediction"]]
        over = group[group["is_overprediction"]]
        over_bad = over[over["lass_over_no_scaling"] > 1.0 + 1e-9]

        total_ratio_all = float(group["lass_energy"].sum() / group["no_scaling_energy"].sum())
        total_ratio_under = ratio_sum(under)
        total_ratio_over = ratio_sum(over)

        rows.append({
            "predictor": predictor,
            "num_jobs": int(len(group)),
            "underprediction_fraction": float(len(under) / len(group)),
            "overprediction_fraction": float(len(over) / len(group)),
            "mean_eta_all": float(group["eta"].mean()),
            "p99_eta_all": float(np.percentile(group["eta"], 99)),
            "mean_remaining_fraction_all": float(group["remaining_fraction"].mean()),
            "mean_remaining_fraction_under": float(under["remaining_fraction"].mean()) if len(under) else 0.0,
            "max_remaining_fraction_under": float(under["remaining_fraction"].max()) if len(under) else 0.0,

            # Unweighted per-job averages.
            "mean_lass_over_no_scaling_all": float(group["lass_over_no_scaling"].mean()),
            "mean_lass_over_no_scaling_under": float(under["lass_over_no_scaling"].mean()) if len(under) else 0.0,
            "mean_lass_over_no_scaling_over": float(over["lass_over_no_scaling"].mean()) if len(over) else 0.0,

            # Energy-weighted ratios. These explain total saving/loss.
            "total_lass_over_no_scaling_all": total_ratio_all,
            "total_lass_over_no_scaling_under": total_ratio_under,
            "total_lass_over_no_scaling_over": total_ratio_over,
            "total_lass_saving_percent_all": float((1.0 - total_ratio_all) * 100.0),
            "total_lass_saving_percent_under": float((1.0 - total_ratio_under) * 100.0),
            "total_lass_saving_percent_over": float((1.0 - total_ratio_over) * 100.0),

            "max_lass_over_no_scaling_under": float(under["lass_over_no_scaling"].max()) if len(under) else 0.0,
            "max_lass_over_no_scaling_over": float(over["lass_over_no_scaling"].max()) if len(over) else 0.0,
            "num_overprediction_energy_violations": int(len(over_bad)),
        })
    table = pd.DataFrame(rows)
    table["order"] = table["predictor"].map({p: i for i, p in enumerate(PREDICTORS)})
    return table.sort_values("order").drop(columns=["order"]).reset_index(drop=True)


def main():
    raw_df = pd.read_csv(RAW_CSV)
    required_cols = [
        "benchmark_group", "job_type", "variability_source", "batch_size",
        "primary_feature_name", "primary_feature_value",
        "secondary_feature_name", "secondary_feature_value", "runtime_sec",
    ]
    missing = [c for c in required_cols if c not in raw_df.columns]
    if missing:
        raise RuntimeError(f"Missing required columns in {RAW_CSV}: {missing}")

    print("Generating Table 1: workload variability...")
    table1 = make_table_1_workload_variability(raw_df)
    table1.to_csv("paper_table_1_workload_variability.csv", index=False)
    format_latex_table(table1, "paper_table_1_workload_variability.tex")

    print("Preparing calibration and stream...")
    calibration_df, stream_pool_df = split_calibration_stream(raw_df, CALIBRATION_FRACTION, SEED)
    jobs = make_job_stream(stream_pool_df, N_STREAM_JOBS, SEED)
    bounds = compute_jobtype_bounds(calibration_df, SAFETY_FACTOR)

    print("Calibrating eta bounds for linear/log/random-forest predictors...")
    calibrated_eta_bounds, calibrated_eta_df = compute_calibrated_eta_bounds(
        calibration_df=calibration_df,
        bounds=bounds,
    )
    calibrated_eta_df.to_csv("calibrated_eta_bounds_practical_predictors.csv", index=False)

    all_prediction_dfs, all_simulation_dfs = [], []
    for predictor in PREDICTORS:
        print(f"Running predictor and simulation: {predictor}")
        pred_df, sim_df = run_predictor_stream(
            jobs=jobs,
            calibration_df=calibration_df,
            bounds=bounds,
            predictor=predictor,
            seed=SEED,
            calibrated_eta_bounds=calibrated_eta_bounds,
        )
        all_prediction_dfs.append(pred_df)
        all_simulation_dfs.append(sim_df)

    prediction_df = pd.concat(all_prediction_dfs, ignore_index=True)
    simulation_df = pd.concat(all_simulation_dfs, ignore_index=True)
    prediction_df.to_csv("all_predictor_predictions_stream.csv", index=False)
    simulation_df.to_csv("all_lass_simulation_results.csv", index=False)

    print("Generating Table 2: predictor quality...")
    table2 = make_table_2_predictor_quality(prediction_df)
    table2.to_csv("paper_table_2_predictor_quality.csv", index=False)
    format_latex_table(table2, "paper_table_2_predictor_quality.tex")

    print("Generating Table 3: LASS vs unsafe prediction scaling...")
    table3 = make_table_3_lass_results(simulation_df)
    table3.to_csv("paper_table_3_lass_vs_unsafe_energy_deadline.csv", index=False)
    format_latex_table(table3, "paper_table_3_lass_vs_unsafe_energy_deadline.tex")

    print("Generating diagnostics: weighted underprediction vs overprediction...")
    diagnostics_df = make_lass_under_over_diagnostics(simulation_df)
    diagnostics_df.to_csv("lass_under_over_diagnostics.csv", index=False)
    format_latex_table(diagnostics_df, "lass_under_over_diagnostics.tex")

    print("\nSaved:")
    print("- paper_table_1_workload_variability.csv/.tex")
    print("- paper_table_2_predictor_quality.csv/.tex")
    print("- paper_table_3_lass_vs_unsafe_energy_deadline.csv/.tex")
    print("- lass_under_over_diagnostics.csv/.tex")
    print("- all_predictor_predictions_stream.csv")
    print("- all_lass_simulation_results.csv")
    print("- calibrated_eta_bounds_practical_predictors.csv")

    print("\nTable 1:")
    print(table1)
    print("\nTable 2:")
    print(table2)
    print("\nTable 3:")
    print(table3)
    print("\nDiagnostics:")
    print(diagnostics_df)

    print("\nCheck these diagnostic columns:")
    print("1) num_overprediction_energy_violations should be 0.")
    print("2) total_lass_over_no_scaling_under and total_lass_over_no_scaling_over explain the total ratio.")


if __name__ == "__main__":
    main()