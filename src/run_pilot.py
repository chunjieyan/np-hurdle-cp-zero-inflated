"""30-minute Pilot: Diagnosing Event-Conditional Coverage Collapse on real
intermittent / zero-inflated time series (Car Parts & M5 subsample).

Zero leakage:
  - Train split fits forecasters (LightGBM Tweedie / Hurdle / Quantile; Croston/SBA/TSB are online causal).
  - Calibration split fits all conformal quantiles & occurrence thresholds.
  - Test split is evaluated strictly sequentially using only past Y_{<t}.
  - ADI-CV^2 quadrants and zero-rate buckets are computed strictly on Train+Cal.
"""
from __future__ import annotations
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from forecasters import (
    compute_adi_cv2,
    croston_sba_tsb_series,
    fit_predict_lgbm_hurdle,
)
from conformal import (
    conformal_quantile,
    evaluate_intervals,
    run_split_cp,
    run_split_cp_onesided,
    run_cqr_split,
    run_aci_series,
    run_agaci_series,
    run_ec_hurdle_conformal,
    run_ec_hurdle_marginal_routed,
)

warnings.filterwarnings("ignore")

ROOT = r"d:\谷歌\反重力\第五篇"
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "results_pilot")
os.makedirs(OUT_DIR, exist_ok=True)


def load_car_parts() -> tuple[np.ndarray, str]:
    """Load Monash Car Parts .tsf file -> matrix Y (N, T) of monthly counts."""
    tsf_dir = os.path.join(DATA_DIR, "car_parts")
    tsf_path = None
    for root, _, files in os.walk(tsf_dir):
        for fn in files:
            if fn.endswith(".tsf"):
                tsf_path = os.path.join(root, fn)
                break
    if tsf_path is None:
        raise FileNotFoundError(f"No .tsf found in {tsf_dir}")
    series_list = []
    in_data = False
    with open(tsf_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("@data"):
                in_data = True
                continue
            if not in_data:
                continue
            parts = line.split(":")
            vals_str = parts[-1].split(",")
            vals = [0.0 if v.strip() in ("?", "", "NaN", "nan") else max(0.0, float(v)) for v in vals_str]
            series_list.append(vals)
    min_len = min(len(s) for s in series_list)
    Y = np.asarray([s[:min_len] for s in series_list], dtype=np.float64)
    return Y, "CarParts"


def load_m5_sample(n_series: int = 1500, n_days: int = 730, seed: int = 42) -> tuple[np.ndarray, str]:
    """Load stratified sample of M5 daily SKU series (last n_days for speed + recency)."""
    m5_dir = os.path.join(DATA_DIR, "m5")
    cand = None
    for root, _, files in os.walk(m5_dir):
        for fn in files:
            if fn in ("sales_train_evaluation.csv", "sales_train_validation.csv"):
                cand = os.path.join(root, fn)
                if "evaluation" in fn:
                    break
        if cand and "evaluation" in cand:
            break
    if cand is None:
        raise FileNotFoundError(f"No M5 sales CSV found in {m5_dir}")
    df = pd.read_csv(cand)
    day_cols = [c for c in df.columns if c.startswith("d_")]
    day_cols = day_cols[-n_days:]
    Y_all = df[day_cols].to_numpy(dtype=np.float64)
    # Remove series that are 100% zero in the first 70% (unobservable)
    t_obs = int(0.7 * n_days)
    active = (Y_all[:, :t_obs] > 0).sum(axis=1) >= 3
    Y_all = Y_all[active]
    # Stratified sample across zero-rate bins so ALL ADI-CV^2 quadrants & pi0 bins are well represented
    zrates = (Y_all[:, :t_obs] == 0).mean(axis=1)
    rng = np.random.default_rng(seed)
    bins = [(0.0, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.0)]
    per_bin = max(1, n_series // len(bins))
    chosen = []
    for lo, hi in bins:
        idx = np.flatnonzero((zrates >= lo) & (zrates < hi))
        if len(idx) == 0:
            continue
        k = min(len(idx), per_bin)
        chosen.append(rng.choice(idx, size=k, replace=False))
    chosen = np.concatenate(chosen)
    Y = Y_all[chosen]
    return Y, f"M5_n{len(Y)}_d{n_days}"


def run_dataset_experiment(
    Y: np.ndarray,
    name: str,
    alpha: float = 0.10,
    lags: tuple[int, ...] = (1, 2, 3, 7, 14, 28),
    windows: tuple[int, ...] = (7, 28),
    include_dow: bool = True,
    train_frac: float = 0.50,
    cal_frac: float = 0.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run full zero-leakage diagnostic + EC-Hurdle comparison on Y (N, T)."""
    t0 = time.time()
    N, T = Y.shape
    t_start = max(max(lags), max(windows))
    t_tr_end = max(t_start + 12, int(T * train_frac))
    t_cal_end = max(t_tr_end + 8, int(T * (train_frac + cal_frac)))

    print(f"\n=== [{name}] N={N}, T={T}, t_start={t_start}, tr<{t_tr_end}, cal=[{t_tr_end},{t_cal_end}), te>={t_cal_end} ===")

    # Stratification strictly on Train + Cal (zero test leakage!)
    adis, cv2s, quads, zrs = [], [], [], []
    for i in range(N):
        a, c, q, z = compute_adi_cv2(Y[i, :t_cal_end])
        adis.append(a); cv2s.append(c); quads.append(q); zrs.append(z)
    meta = pd.DataFrame({"series_idx": np.arange(N), "adi": adis, "cv2": cv2s, "quad": quads, "pi0_obs": zrs})
    meta["pi0_bin"] = pd.cut(
        meta["pi0_obs"],
        bins=[-0.01, 0.3, 0.6, 0.8, 0.9, 1.01],
        labels=["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"],
    )
    print("Quadrant counts:", meta["quad"].value_counts().to_dict())
    print("pi0_bin counts:", meta["pi0_bin"].value_counts().sort_index().to_dict())

    # 1. Classical causal intermittent forecasters (Croston / SBA / TSB)
    y_sba = np.zeros_like(Y); p_sba = np.zeros_like(Y); mu_sba = np.zeros_like(Y)
    y_tsb = np.zeros_like(Y); p_tsb = np.zeros_like(Y); mu_tsb = np.zeros_like(Y)
    for i in range(N):
        y_sba[i], p_sba[i], mu_sba[i] = croston_sba_tsb_series(Y[i], alpha=0.15, method="sba")
        y_tsb[i], p_tsb[i], mu_tsb[i] = croston_sba_tsb_series(Y[i], alpha=0.15, beta=0.15, method="tsb")

    # 2. Global LightGBM Tweedie + Hurdle (fit strictly on t < t_tr_end)
    t_lgb = time.time()
    lgb_out = fit_predict_lgbm_hurdle(
        Y, t_tr_end=t_tr_end, lags=lags, windows=windows, include_dow=include_dow, seed=seed
    )
    print(f"GBDT ({lgb_out['backend']}: Count + Hurdle + Quantiles) done in {time.time() - t_lgb:.1f}s")
    from sklearn.metrics import roc_auc_score, average_precision_score
    _yt = Y[:, t_cal_end:].reshape(-1) > 0
    _pt = lgb_out["p_hat"][:, t_cal_end:].reshape(-1)
    occ_auc = float(roc_auc_score(_yt, _pt)) if 0 < _yt.sum() < len(_yt) else np.nan
    occ_ap = float(average_precision_score(_yt, _pt)) if _yt.sum() > 0 else np.nan
    print(f"  Occurrence predictability on Test: ROC-AUC={occ_auc:.4f}, PR-AUC={occ_ap:.4f} (pos_rate={_yt.mean():.4f})")

    # Slices
    y_cal = Y[:, t_tr_end:t_cal_end]
    y_te = Y[:, t_cal_end:]

    # Collect per-method (lo, hi, has_zero_atom) arrays on test window (N, T_te)
    T_te = y_te.shape[1]
    methods: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}

    def alloc():
        return np.zeros((N, T_te), dtype=np.float64), np.zeros((N, T_te), dtype=np.float64)

    # --- A. Pooled-Global Split-CP (shows cross-series cannibalization) ---
    for base_name, yhat_all in [("TSB", y_tsb), ("LGBM-Tw", lgb_out["tweedie"])]:
        lo_g, hi_g = run_split_cp_onesided(
            y_cal.reshape(-1),
            yhat_all[:, t_tr_end:t_cal_end].reshape(-1),
            yhat_all[:, t_cal_end:].reshape(-1),
            alpha=alpha,
        )
        methods[f"{base_name}+GlobalSplitCP-1S"] = (lo_g.reshape(N, T_te), hi_g.reshape(N, T_te), None)

    # --- B. Per-Series Split-CP (Symmetric & One-Sided) + ACI + AgACI ---
    for base_name, yhat_all in [("SBA", y_sba), ("TSB", y_tsb), ("LGBM-Tw", lgb_out["tweedie"])]:
        lo_sym, hi_sym = alloc()
        lo_1s, hi_1s = alloc()
        lo_aci, hi_aci = alloc()
        lo_ag, hi_ag = alloc()
        for i in range(N):
            yc = y_cal[i]; yt = y_te[i]
            fc = yhat_all[i, t_tr_end:t_cal_end]; ft = yhat_all[i, t_cal_end:]
            lo_sym[i], hi_sym[i] = run_split_cp(yc, fc, ft, alpha=alpha)
            lo_1s[i], hi_1s[i] = run_split_cp_onesided(yc, fc, ft, alpha=alpha)
            lo_aci[i], hi_aci[i] = run_aci_series(yc, fc, yt, ft, alpha=alpha, gamma=0.05, onesided=True)
            lo_ag[i], hi_ag[i] = run_agaci_series(yc, fc, yt, ft, alpha=alpha, onesided=True)
        methods[f"{base_name}+SplitCP-Sym"] = (lo_sym, hi_sym, None)
        methods[f"{base_name}+SplitCP-1S"] = (lo_1s, hi_1s, None)
        methods[f"{base_name}+ACI-1S"] = (lo_aci, hi_aci, None)
        methods[f"{base_name}+AgACI-1S"] = (lo_ag, hi_ag, None)

    # --- C. Per-Series CQR (LightGBM Quantile 0.05/0.95) & Global CQR ---
    lo_cqr_g, hi_cqr_g = run_cqr_split(
        y_cal.reshape(-1),
        lgb_out["q_lo"][:, t_tr_end:t_cal_end].reshape(-1),
        lgb_out["q_hi"][:, t_tr_end:t_cal_end].reshape(-1),
        lgb_out["q_lo"][:, t_cal_end:].reshape(-1),
        lgb_out["q_hi"][:, t_cal_end:].reshape(-1),
        alpha=alpha,
    )
    methods["LGBM+GlobalCQR"] = (lo_cqr_g.reshape(N, T_te), hi_cqr_g.reshape(N, T_te), None)

    lo_cqr, hi_cqr = alloc()
    for i in range(N):
        lo_cqr[i], hi_cqr[i] = run_cqr_split(
            y_cal[i],
            lgb_out["q_lo"][i, t_tr_end:t_cal_end],
            lgb_out["q_hi"][i, t_tr_end:t_cal_end],
            lgb_out["q_lo"][i, t_cal_end:],
            lgb_out["q_hi"][i, t_cal_end:],
            alpha=alpha,
        )
    methods["LGBM+PerSeriesCQR"] = (lo_cqr, hi_cqr, None)

    # --- D. Quadrant-Mondrian Split-CP (observable ADI-CV^2 quadrant) ---
    lo_mq, hi_mq = alloc()
    for qname in meta["quad"].unique():
        idx = meta.index[meta["quad"] == qname].to_numpy()
        l_q, h_q = run_split_cp_onesided(
            y_cal[idx].reshape(-1),
            lgb_out["tweedie"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["tweedie"][idx, t_cal_end:].reshape(-1),
            alpha=alpha,
        )
        lo_mq[idx] = l_q.reshape(len(idx), T_te)
        hi_mq[idx] = h_q.reshape(len(idx), T_te)
    methods["LGBM-Tw+MondrianQuad-1S"] = (lo_mq, hi_mq, None)

    # --- E. Naive Hurdle -> Marginal CP vs Proposed EC-Hurdle (Global Calib by Quadrant/pi0) ---
    p_cal_g = lgb_out["p_hat"][:, t_tr_end:t_cal_end].reshape(-1)
    p_te_g = lgb_out["p_hat"][:, t_cal_end:].reshape(-1)
    mu_cal_g = lgb_out["mu_pos"][:, t_tr_end:t_cal_end].reshape(-1)
    mu_te_g = lgb_out["mu_pos"][:, t_cal_end:].reshape(-1)
    pql_cal_g = lgb_out["pq_lo"][:, t_tr_end:t_cal_end].reshape(-1)
    pqh_cal_g = lgb_out["pq_hi"][:, t_tr_end:t_cal_end].reshape(-1)
    pql_te_g = lgb_out["pq_lo"][:, t_cal_end:].reshape(-1)
    pqh_te_g = lgb_out["pq_hi"][:, t_cal_end:].reshape(-1)

    lo_hm, hi_hm = run_ec_hurdle_marginal_routed(
        y_cal.reshape(-1), p_cal_g, mu_cal_g, p_te_g, mu_te_g, alpha=alpha
    )
    methods["LGBM+HurdleMarginal-1S"] = (lo_hm.reshape(N, T_te), hi_hm.reshape(N, T_te), None)

    # Proposed EC-Hurdle (pooled positive calibration, leakage-free union bound guarantee)
    for mode, label in [
        ("envelope", "LGBM+EC-Hurdle-Env"),
        ("set", "LGBM+EC-Hurdle-Set"),
        ("envelope_always_pos", "LGBM+HurdleAlwaysPos-Env"),
    ]:
        l_e, h_e, hz = run_ec_hurdle_conformal(
            y_cal.reshape(-1), p_cal_g, mu_cal_g, pql_cal_g, pqh_cal_g,
            p_te_g, mu_te_g, pql_te_g, pqh_te_g,
            alpha=alpha, alpha_split=0.5, mode=mode, use_pos_cqr=True,
        )
        methods[label] = (
            l_e.reshape(N, T_te),
            h_e.reshape(N, T_te),
            (hz.reshape(N, T_te) if hz is not None else None),
        )

    # Proposed EC-Hurdle stratified by observable ADI-CV^2 quadrant (sharper Stage-1/2!)
    lo_ecq, hi_ecq = alloc()
    lo_ecs, hi_ecs = alloc()
    hz_ecs = np.ones((N, T_te), dtype=bool)
    for qname in meta["quad"].unique():
        idx = meta.index[meta["quad"] == qname].to_numpy()
        l1, h1, _ = run_ec_hurdle_conformal(
            y_cal[idx].reshape(-1),
            lgb_out["p_hat"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["mu_pos"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["pq_lo"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["pq_hi"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["p_hat"][idx, t_cal_end:].reshape(-1),
            lgb_out["mu_pos"][idx, t_cal_end:].reshape(-1),
            lgb_out["pq_lo"][idx, t_cal_end:].reshape(-1),
            lgb_out["pq_hi"][idx, t_cal_end:].reshape(-1),
            alpha=alpha, alpha_split=0.5, mode="envelope", use_pos_cqr=True,
            fallback_y_cal=y_cal.reshape(-1),
        )
        lo_ecq[idx] = l1.reshape(len(idx), T_te)
        hi_ecq[idx] = h1.reshape(len(idx), T_te)

        l2, h2, hz2 = run_ec_hurdle_conformal(
            y_cal[idx].reshape(-1),
            lgb_out["p_hat"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["mu_pos"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["pq_lo"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["pq_hi"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["p_hat"][idx, t_cal_end:].reshape(-1),
            lgb_out["mu_pos"][idx, t_cal_end:].reshape(-1),
            lgb_out["pq_lo"][idx, t_cal_end:].reshape(-1),
            lgb_out["pq_hi"][idx, t_cal_end:].reshape(-1),
            alpha=alpha, alpha_split=0.5, mode="set", use_pos_cqr=True,
            fallback_y_cal=y_cal.reshape(-1),
        )
        lo_ecs[idx] = l2.reshape(len(idx), T_te)
        hi_ecs[idx] = h2.reshape(len(idx), T_te)
        hz_ecs[idx] = hz2.reshape(len(idx), T_te)
    methods["LGBM+EC-HurdleQuad-Env"] = (lo_ecq, hi_ecq, None)
    methods["LGBM+EC-HurdleQuad-Set"] = (lo_ecs, hi_ecs, hz_ecs)

    # Proposed EC-Hurdle stratified by observable pi0_bin (prevents Stage-1 cross-SKU cannibalization!)
    lo_ecp, hi_ecp = alloc()
    lo_ecps, hi_ecps = alloc()
    hz_ecps = np.ones((N, T_te), dtype=bool)
    for bname in meta["pi0_bin"].dropna().unique():
        idx = meta.index[meta["pi0_bin"] == bname].to_numpy()
        l1, h1, _ = run_ec_hurdle_conformal(
            y_cal[idx].reshape(-1),
            lgb_out["p_hat"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["mu_pos"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["pq_lo"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["pq_hi"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["p_hat"][idx, t_cal_end:].reshape(-1),
            lgb_out["mu_pos"][idx, t_cal_end:].reshape(-1),
            lgb_out["pq_lo"][idx, t_cal_end:].reshape(-1),
            lgb_out["pq_hi"][idx, t_cal_end:].reshape(-1),
            alpha=alpha, alpha_split=0.5, mode="envelope", use_pos_cqr=True,
            fallback_y_cal=y_cal.reshape(-1),
        )
        lo_ecp[idx] = l1.reshape(len(idx), T_te)
        hi_ecp[idx] = h1.reshape(len(idx), T_te)

        l2, h2, hz2 = run_ec_hurdle_conformal(
            y_cal[idx].reshape(-1),
            lgb_out["p_hat"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["mu_pos"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["pq_lo"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["pq_hi"][idx, t_tr_end:t_cal_end].reshape(-1),
            lgb_out["p_hat"][idx, t_cal_end:].reshape(-1),
            lgb_out["mu_pos"][idx, t_cal_end:].reshape(-1),
            lgb_out["pq_lo"][idx, t_cal_end:].reshape(-1),
            lgb_out["pq_hi"][idx, t_cal_end:].reshape(-1),
            alpha=alpha, alpha_split=0.5, mode="set", use_pos_cqr=True,
            fallback_y_cal=y_cal.reshape(-1),
        )
        lo_ecps[idx] = l2.reshape(len(idx), T_te)
        hi_ecps[idx] = h2.reshape(len(idx), T_te)
        hz_ecps[idx] = hz2.reshape(len(idx), T_te)
    methods["LGBM+EC-HurdlePi0-Env"] = (lo_ecp, hi_ecp, None)
    methods["LGBM+EC-HurdlePi0-Set"] = (lo_ecps, hi_ecps, hz_ecps)

    # Also test EC-Hurdle on pure classical TSB (no ML needed!)
    lo_tsbe, hi_tsbe, _ = run_ec_hurdle_conformal(
        y_cal.reshape(-1),
        p_tsb[:, t_tr_end:t_cal_end].reshape(-1),
        mu_tsb[:, t_tr_end:t_cal_end].reshape(-1),
        None, None,
        p_tsb[:, t_cal_end:].reshape(-1),
        mu_tsb[:, t_cal_end:].reshape(-1),
        None, None,
        alpha=alpha, alpha_split=0.5, mode="envelope", use_pos_cqr=False,
    )
    methods["TSB+EC-Hurdle-Env"] = (lo_tsbe.reshape(N, T_te), hi_tsbe.reshape(N, T_te), None)

    # Evaluate overall, by quadrant, and by pi0_bin
    overall_rows = []
    strat_rows = []
    y_flat = y_te.reshape(-1)
    for mname, (lo, hi, hz) in methods.items():
        hz_flat = hz.reshape(-1) if hz is not None else None
        ev = evaluate_intervals(y_flat, lo.reshape(-1), hi.reshape(-1), alpha=alpha, has_zero_atom=hz_flat)
        ev["dataset"] = name
        ev["method"] = mname
        ev["stratum_type"] = "overall"
        ev["stratum"] = "all"
        overall_rows.append(ev)

        for stype in ["quad", "pi0_bin"]:
            for sval in meta[stype].dropna().unique():
                idx = meta.index[meta[stype] == sval].to_numpy()
                if len(idx) == 0:
                    continue
                hz_s = hz[idx].reshape(-1) if hz is not None else None
                evs = evaluate_intervals(
                    y_te[idx].reshape(-1), lo[idx].reshape(-1), hi[idx].reshape(-1),
                    alpha=alpha, has_zero_atom=hz_s
                )
                evs["dataset"] = name
                evs["method"] = mname
                evs["stratum_type"] = stype
                evs["stratum"] = str(sval)
                evs["n_series"] = int(len(idx))
                strat_rows.append(evs)

    df_overall = pd.DataFrame(overall_rows)
    df_strat = pd.DataFrame(strat_rows)
    info = {
        "dataset": name,
        "N": N,
        "T": T,
        "t_tr_end": t_tr_end,
        "t_cal_end": t_cal_end,
        "T_te": T_te,
        "test_zero_rate": float((y_flat == 0).mean()),
        "test_n_pos": int((y_flat > 0).sum()),
        "gbdt_backend": lgb_out["backend"],
        "occ_roc_auc": round(occ_auc, 4) if pd.notna(occ_auc) else None,
        "occ_pr_auc": round(occ_ap, 4) if pd.notna(occ_ap) else None,
        "elapsed_s": round(time.time() - t0, 2),
        "quad_counts": meta["quad"].value_counts().to_dict(),
        "pi0_bin_counts": {str(k): int(v) for k, v in meta["pi0_bin"].value_counts().sort_index().items()},
    }
    print(f"[{name}] completed in {info['elapsed_s']:.1f}s (test zero_rate={info['test_zero_rate']:.3f}, n_pos={info['test_n_pos']})")
    return df_overall, df_strat, info


def make_pilot_figure(df_strat: pd.DataFrame, df_overall: pd.DataFrame, out_path: str) -> None:
    """Create killer Figure 1: Marginal vs Non-Zero Coverage Collapse vs Theorem 1 bound + Pareto."""
    datasets = list(df_overall["dataset"].unique())
    fig, axes = plt.subplots(len(datasets), 3, figsize=(15.5, 4.4 * len(datasets)), squeeze=False)

    focus_methods = [
        ("TSB+SplitCP-1S", "#7f8c8d", "o", "-"),
        ("LGBM-Tw+SplitCP-1S", "#e74c3c", "s", "-"),
        ("LGBM-Tw+ACI-1S", "#e67e22", "^", "--"),
        ("LGBM-Tw+AgACI-1S", "#9b59b6", "D", "--"),
        ("LGBM+HurdleMarginal-1S", "#3498db", "v", ":"),
        ("LGBM+EC-Hurdle-Env", "#27ae60", "P", "-"),
        ("LGBM+EC-HurdlePi0-Env", "#0e6251", "*", "-"),
    ]
    pi0_order = ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"]
    pi0_mids = [0.15, 0.45, 0.70, 0.85, 0.95]

    for row, dname in enumerate(datasets):
        ds_s = df_strat[(df_strat["dataset"] == dname) & (df_strat["stratum_type"] == "pi0_bin")]
        ds_q = df_strat[(df_strat["dataset"] == dname) & (df_strat["stratum_type"] == "quad")]
        ds_o = df_overall[df_overall["dataset"] == dname]

        # Panel A: Non-zero coverage vs pi0_bin + Theorem 1 tight lower bound
        ax = axes[row, 0]
        th_x = np.linspace(0.0, 0.98, 200)
        th_y = np.maximum(0.0, 1.0 - 0.10 / np.maximum(1.0 - th_x, 1e-6))
        ax.plot(th_x, th_y, "k:", linewidth=1.8, label="Thm 1 bound: max(0, 1-α/(1-π₀))")
        ax.axhline(0.90, color="#2c3e50", linestyle="--", linewidth=1.1, alpha=0.7, label="Target 1-α = 0.90")
        for m, col, mk, ls in focus_methods:
            sub = ds_s[ds_s["method"] == m].set_index("stratum")
            xs, ys = [], []
            for lbl, xm in zip(pi0_order, pi0_mids):
                if lbl in sub.index and pd.notna(sub.loc[lbl, "cov_pos"]):
                    xs.append(xm); ys.append(float(sub.loc[lbl, "cov_pos"]))
            if xs:
                ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=6, label=m)
        ax.set_title(f"{dname}: Non-Zero Event Coverage vs Zero Rate π₀", fontsize=11, fontweight="bold")
        ax.set_xlabel("Observed Train+Cal Zero Rate (π₀)")
        ax.set_ylabel("P(Y ∈ C | Y > 0)")
        ax.set_ylim(-0.04, 1.05)
        ax.set_xlim(0.05, 1.0)
        ax.grid(True, alpha=0.25)
        if row == 0:
            ax.legend(fontsize=7.2, loc="lower left")

        # Panel B: Cov_All vs Cov_Pos gap by Syntetos-Boylan Quadrant
        ax = axes[row, 1]
        quad_order = [q for q in ["smooth", "erratic", "intermittent", "lumpy"] if q in set(ds_q["stratum"])]
        bar_methods = [
            ("LGBM-Tw+SplitCP-1S", "#e74c3c", "SplitCP-1S"),
            ("LGBM-Tw+ACI-1S", "#e67e22", "ACI-1S"),
            ("LGBM-Tw+AgACI-1S", "#9b59b6", "AgACI-1S"),
            ("LGBM+EC-Hurdle-Env", "#27ae60", "EC-Hurdle-Env"),
        ]
        x = np.arange(len(quad_order))
        w = 0.20
        for j, (m, col, lbl) in enumerate(bar_methods):
            sub = ds_q[ds_q["method"] == m].set_index("stratum")
            vals = [float(sub.loc[q, "cov_pos"]) if q in sub.index else np.nan for q in quad_order]
            ax.bar(x + (j - 1.5) * w, vals, width=w, color=col, alpha=0.9, label=lbl)
        ax.axhline(0.90, color="#2c3e50", linestyle="--", linewidth=1.1, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([q.capitalize() for q in quad_order])
        ax.set_title(f"{dname}: Cov_Pos by ADI-CV² Quadrant", fontsize=11, fontweight="bold")
        ax.set_ylabel("P(Y ∈ C | Y > 0)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, axis="y", alpha=0.25)
        if row == 0:
            ax.legend(fontsize=7.5, loc="lower left")

        # Panel C: Operational trade-off (Zero-state wasted width vs Non-zero Coverage)
        ax = axes[row, 2]
        for _, r in ds_o.iterrows():
            m = r["method"]
            if "EC-Hurdle" in m:
                c, mk = "#1e8449", "*"
                sz = 120
            elif "ACI" in m:
                c, mk = "#8e44ad", "^"
                sz = 70
            elif "Hurdle" in m:
                c, mk = "#2980b9", "v"
                sz = 70
            elif "Global" in m:
                c, mk = "#34495e", "s"
                sz = 65
            else:
                c, mk = "#c0392b", "o"
                sz = 55
            ax.scatter(r["w_zero"], r["cov_pos"], c=c, marker=mk, s=sz, alpha=0.9, edgecolors="white", linewidths=0.5)
            short = m.replace("LGBM-Tw+", "LT:").replace("LGBM+", "L:").replace("EC-Hurdle", "ECH").replace("SplitCP", "SCP")
            ax.annotate(short, (r["w_zero"], r["cov_pos"]), xytext=(4, 2), textcoords="offset points", fontsize=6.3)
        ax.axhline(0.90, color="#2c3e50", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_title(f"{dname}: Zero-State Width vs Non-Zero Coverage", fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Interval Width on Zero Days (Lower = Less Waste)")
        ax.set_ylabel("P(Y ∈ C | Y > 0) (Target ≥ 0.90)")
        ax.set_ylim(-0.04, 1.05)
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main():
    all_overall = []
    all_strat = []
    infos = []

    # 1. Car Parts (monthly, 2674 series, 51 months) -> lags suited to monthly
    Y_cp, n_cp = load_car_parts()
    o1, s1, i1 = run_dataset_experiment(
        Y_cp, n_cp, alpha=0.10, lags=(1, 2, 3, 6, 12), windows=(3, 12),
        include_dow=False, train_frac=0.50, cal_frac=0.25, seed=42
    )
    all_overall.append(o1); all_strat.append(s1); infos.append(i1)

    # 2. M5 stratified daily retail sample (1500 SKUs, last 730 days) — only if downloaded
    if os.path.isdir(os.path.join(DATA_DIR, "m5")) and any(
        fn.endswith(".csv") for _, _, fs in os.walk(os.path.join(DATA_DIR, "m5")) for fn in fs
    ):
        Y_m5, n_m5 = load_m5_sample(n_series=1500, n_days=730, seed=42)
        o2, s2, i2 = run_dataset_experiment(
            Y_m5, n_m5, alpha=0.10, lags=(1, 2, 3, 7, 14, 28), windows=(7, 28),
            include_dow=True, train_frac=0.50, cal_frac=0.25, seed=42
        )
        all_overall.append(o2); all_strat.append(s2); infos.append(i2)
    else:
        print("[SKIP] M5 CSV not yet present; running CarParts only for now.")

    df_overall = pd.concat(all_overall, ignore_index=True)
    df_strat = pd.concat(all_strat, ignore_index=True)

    df_overall.to_csv(os.path.join(OUT_DIR, "pilot_overall.csv"), index=False)
    df_strat.to_csv(os.path.join(OUT_DIR, "pilot_stratified.csv"), index=False)
    with open(os.path.join(OUT_DIR, "pilot_meta.json"), "w", encoding="utf-8") as f:
        json.dump(infos, f, indent=2, ensure_ascii=False)

    if HAS_MPL:
        make_pilot_figure(df_strat, df_overall, os.path.join(OUT_DIR, "fig1_pilot_collapse.png"))
    else:
        print("Skipping plot in compute env (matplotlib absent); run src/plot_pilot.py with base conda python.")

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    cols = ["method", "cov_all", "cov_zero", "cov_pos", "w_all", "w_zero", "far_zero", "winkler_all", "nv_cost", "nv_cost_19", "nv_cost_49"]
    for dname in df_overall["dataset"].unique():
        print(f"\n================ OVERALL SUMMARY: {dname} (target 1-alpha = 0.90) ================")
        sub = df_overall[df_overall["dataset"] == dname][cols].copy()
        print(sub.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        print(f"\n--- NON-ZERO COVERAGE BY PI0_BIN: {dname} (Thm 1 bound: [0,0.3)>=0.86, [0.3,0.6)>=0.75, [0.6,0.8)>=0.50, [0.8,0.9)>=0.00, [0.9,1.0]>=0.00) ---")
        sp = df_strat[(df_strat["dataset"] == dname) & (df_strat["stratum_type"] == "pi0_bin")]
        piv = sp.pivot(index="method", columns="stratum", values="cov_pos")
        order = [c for c in ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"] if c in piv.columns]
        print(piv[order].to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
