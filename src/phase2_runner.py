"""Phase 2 Comprehensive Benchmark Runner (strictly zero leakage).

Stages (run individually or all together; saves incremental CSV/JSON results):
  --stage main      : 5 datasets x {TSB, GBDT, DLinear-CUDA, PatchTST-tiny-CUDA} x 3 seeds
                      with alpha-sweep fair Pareto curves, exact Cov_Pos=0.900 linear
                      interpolation, series-level Cluster Bootstrap 95% CI, CQR zero-atom
                      degeneracy diagnostics, and Solar daytime-only slice!
  --stage horizon   : Multi-horizon real-data phase transition (M5/OR2 h in {1,7,14},
                      Rain h in {1,3,7}, Solar h in {1,6,24}).
  --stage ablation  : Event-Clock vs Calendar-Clock ACI, gamma/buffer sensitivity,
                      NP scoring ablation, PosOnly-LogCQR-EC-ACI isolation.

Usage:
  python src/phase2_runner.py --stage main
  python src/phase2_runner.py --stage horizon
  python src/phase2_runner.py --stage ablation
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(__file__))
from run_pilot import load_car_parts, load_m5_sample
from phase2_conformal import (
    conformal_quantile,
    compute_interval_arrays,
    compute_discrete_set_arrays,
    summarize_arrays,
    series_cluster_bootstrap_ci,
    run_aci_series_fast,
    run_agaci_series_fast,
    np_scores_discrete,
    run_np_discrete_static,
    run_np_discrete_aci,
    run_np_continuous_static,
    run_np_continuous_aci,
    run_posonly_logcqr_ec_aci,
    interpolate_at_target_cov,
)
from phase2_models import (
    fit_predict_tsb_hurdle,
    fit_predict_gbdt_full,
    fit_predict_torch_hurdle,
)

warnings.filterwarnings("ignore")

ROOT = r"d:\谷歌\反重力\第五篇"
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "results_phase2")
os.makedirs(OUT_DIR, exist_ok=True)

PI0_BINS = [-0.01, 0.3, 0.6, 0.8, 0.9, 1.01]
PI0_LABELS = ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"]


# ---------------------------------------------------------------------------
# Dataset loaders (5 real zero-inflated benchmarks across 4 domains)
# ---------------------------------------------------------------------------

def load_solar_hourly(last_hours: int = 8760) -> tuple[np.ndarray, dict]:
    p = os.path.join(DATA_DIR, "solar", "solar_10_minutes_dataset.tsf")
    rows = []
    in_d = False
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.lower().startswith("@data"):
                in_d = True
                continue
            if not in_d:
                continue
            rows.append(np.fromstring(s.split(":")[-1], sep=",", dtype=np.float64))
    Y10 = np.stack(rows)
    Yh = Y10[:, :(Y10.shape[1] // 6) * 6].reshape(Y10.shape[0], -1, 6).mean(axis=2)
    if last_hours and Yh.shape[1] > last_hours:
        Yh = Yh[:, -last_hours:]
    return Yh, {
        "name": "SolarHourly",
        "domain": "Energy (PV)",
        "freq": "hourly",
        "is_discrete": False,
        "lags": (1, 2, 3, 6, 12, 24, 48, 168),
        "windows": (6, 24, 168),
        "seq_len": 48,
        "include_dow": True,
        "period": 24,
        "horizons": [1, 6, 24],
        "day_hours": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
    }


def load_rain_daily() -> tuple[np.ndarray, dict]:
    p = os.path.join(DATA_DIR, "rain", "rain_daily.npz")
    d = np.load(p, allow_pickle=True)
    Y = d["Y"].astype(np.float64)
    return Y, {
        "name": "RainDaily",
        "domain": "Meteorology (Precip)",
        "freq": "daily",
        "is_discrete": False,
        "lags": (1, 2, 3, 7, 14, 30),
        "windows": (7, 30),
        "seq_len": 28,
        "include_dow": True,
        "period": 365,
        "horizons": [1, 3, 7],
    }


def load_online_retail_ii(n_series: int = 1500, seed: int = 42) -> tuple[np.ndarray, dict]:
    p = os.path.join(DATA_DIR, "online_retail_ii", "or_daily.npz")
    d = np.load(p, allow_pickle=True)
    Y_all = d["Y"].astype(np.float64)
    t_obs = int(0.7 * Y_all.shape[1])
    zrates = (Y_all[:, :t_obs] == 0).mean(axis=1)
    rng = np.random.default_rng(seed)
    if len(Y_all) > n_series:
        bins = [(0.0, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)]
        per = max(1, n_series // len(bins))
        chosen = []
        for lo, hi in bins:
            idx = np.flatnonzero((zrates >= lo) & (zrates < hi))
            if len(idx):
                chosen.append(rng.choice(idx, size=min(len(idx), per), replace=False))
        # Fill remaining randomly if some bin small
        used = np.concatenate(chosen)
        if len(used) < n_series:
            rem = np.setdiff1d(np.arange(len(Y_all)), used)
            extra = rng.choice(rem, size=min(len(rem), n_series - len(used)), replace=False)
            used = np.concatenate([used, extra])
        Y = Y_all[used]
    else:
        Y = Y_all
    return Y, {
        "name": "OnlineRetail2",
        "domain": "E-Commerce (UK)",
        "freq": "daily",
        "is_discrete": True,
        "lags": (1, 2, 3, 7, 14, 28),
        "windows": (7, 28),
        "seq_len": 28,
        "include_dow": True,
        "period": 7,
        "horizons": [1, 7, 14],
    }


def load_usgs_quakes() -> tuple[np.ndarray, dict]:
    p = os.path.join(DATA_DIR, "quakes", "quakes_daily.npz")
    d = np.load(p, allow_pickle=True)
    Y = d["Y"].astype(np.float64)
    return Y, {
        "name": "USGSQuakes",
        "domain": "Seismology (Hawkes)",
        "freq": "daily",
        "is_discrete": True,
        "lags": (1, 2, 3, 7, 14, 30),
        "windows": (7, 30),
        "seq_len": 28,
        "include_dow": False,
        "period": 365,
        "horizons": [1, 3, 7],
    }


def load_all_datasets(include_optional: bool = True) -> list[tuple[np.ndarray, dict]]:
    ds = []
    Y_cp, _ = load_car_parts()
    ds.append((Y_cp, {
        "name": "CarParts",
        "domain": "Auto Spare Parts",
        "freq": "monthly",
        "is_discrete": True,
        "lags": (1, 2, 3, 6, 12),
        "windows": (3, 12),
        "seq_len": 12,
        "include_dow": False,
        "period": 12,
        "horizons": [1],
    }))
    Y_m5, _ = load_m5_sample(n_series=1500, n_days=730, seed=42)
    ds.append((Y_m5, {
        "name": "M5",
        "domain": "Retail (Walmart US)",
        "freq": "daily",
        "is_discrete": True,
        "lags": (1, 2, 3, 7, 14, 28),
        "windows": (7, 28),
        "seq_len": 28,
        "include_dow": True,
        "period": 7,
        "horizons": [1, 7, 14],
    }))
    if include_optional and os.path.exists(os.path.join(DATA_DIR, "quakes", "quakes_daily.npz")):
        ds.append(load_usgs_quakes())
    if include_optional and os.path.exists(os.path.join(DATA_DIR, "solar", "solar_10_minutes_dataset.tsf")):
        ds.append(load_solar_hourly(last_hours=4392))  # exact multiple of 24 (183 days)!
    if include_optional and os.path.exists(os.path.join(DATA_DIR, "rain", "rain_daily.npz")):
        ds.append(load_rain_daily())
    if include_optional and os.path.exists(os.path.join(DATA_DIR, "online_retail_ii", "or_daily.npz")):
        ds.append(load_online_retail_ii(n_series=1500, seed=42))
    return ds


# ---------------------------------------------------------------------------
# Slice helper for discrete f_plus
# ---------------------------------------------------------------------------

def extract_fplus_slice(base: dict, N: int, t0: int, t1: int) -> np.ndarray:
    t_idx = base["t_idx"]
    s_idx = base["s_idx"]
    mask = (t_idx >= t0) & (t_idx < t1)
    y_max = base["y_max_grid"]
    out = np.zeros((N, t1 - t0, y_max), dtype=np.float32)
    out[s_idx[mask], t_idx[mask] - t0] = base["f_plus_flat"][mask]
    return out


# ---------------------------------------------------------------------------
# Evaluate ALL conformal methods on a fitted backbone dict `base`
# ---------------------------------------------------------------------------

def evaluate_backbone(
    Y: np.ndarray,
    cfg: dict,
    base: dict,
    backbone_name: str,
    seed: int,
    horizon: int = 1,
    t_tr_end: int = 0,
    t_cal_end: int = 0,
    do_sweep: bool = True,
    do_bootstrap: bool = False,
    gamma_aci: float = 0.02,
    include_calendar_baselines: bool = True,
    eval_daytime: bool = True,
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict]:
    """Returns (rows_overall, rows_strat, rows_boot, rows_cqr_diag, meta)."""
    name = cfg["name"]
    is_disc = bool(cfg["is_discrete"])
    N, T = Y.shape
    y_cal = Y[:, t_tr_end:t_cal_end]
    y_te = Y[:, t_cal_end:]
    T_te = y_te.shape[1]

    # Strictly causal pi0 stratification on Train + Cal
    zrs = (Y[:, :t_cal_end] == 0).mean(axis=1)
    bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)

    p_cal = base["p_hat"][:, t_tr_end:t_cal_end]
    p_te = base["p_hat"][:, t_cal_end:]
    lmu_cal = base["lmu"][:, t_tr_end:t_cal_end]
    lmu_te = base["lmu"][:, t_cal_end:]
    lsig_cal = base["lsig"][:, t_tr_end:t_cal_end]
    lsig_te = base["lsig"][:, t_cal_end:]
    mu_cal = base["mu_marg"][:, t_tr_end:t_cal_end]
    mu_te = base["mu_marg"][:, t_cal_end:]

    # Daytime mask for Solar (honest non-deterministic zero evaluation!)
    day_mask_2d = None
    if eval_daytime and "day_hours" in cfg:
        hrs = np.arange(t_cal_end, T) % 24
        dm_1d = np.isin(hrs, cfg["day_hours"])
        day_mask_2d = np.broadcast_to(dm_1d[None, :], (N, T_te)).copy()

    # Occurrence predictability metrics
    yt_bin = (y_te > 0).reshape(-1)
    pt_flat = p_te.reshape(-1)
    occ_auc = float(roc_auc_score(yt_bin, pt_flat)) if 0 < yt_bin.sum() < len(yt_bin) else np.nan
    occ_ap = float(average_precision_score(yt_bin, pt_flat)) if yt_bin.sum() > 0 else np.nan
    day_auc = np.nan
    if day_mask_2d is not None:
        yd = (y_te[day_mask_2d] > 0)
        pd_ = p_te[day_mask_2d]
        if 0 < yd.sum() < len(yd):
            day_auc = float(roc_auc_score(yd, pd_))

    z_thr = conformal_quantile(p_cal[y_cal == 0], 0.99) if (y_cal == 0).any() else 1.0
    hz_te = p_te <= z_thr

    rows_o, rows_s, rows_b, rows_diag = [], [], [], []
    y_flat = y_te.reshape(-1)

    def record_arrays(method: str, family: str, a_nom: float, arr_1d: dict[str, np.ndarray]):
        ev = summarize_arrays(arr_1d, y_flat)
        rec = {
            "dataset": name, "backbone": backbone_name, "horizon": horizon, "seed": seed,
            "method": method, "family": family, "alpha_nom": a_nom, "slice": "all", **ev,
        }
        rows_o.append(rec)
        # Optional daytime-only slice on Solar
        if day_mask_2d is not None:
            dm_f = day_mask_2d.reshape(-1)
            evd = summarize_arrays(arr_1d, y_flat, mask=dm_f)
            rows_o.append({
                "dataset": name, "backbone": backbone_name, "horizon": horizon, "seed": seed,
                "method": method, "family": family, "alpha_nom": a_nom, "slice": "daytime", **evd,
            })
        # Stratified by observable pi0 bin (only at alpha_nom == 0.10 or key sweep points to keep CSV clean)
        if abs(a_nom - 0.10) < 1e-6 or method in (
            "MondrianPi0-CQR", "MondrianPi0-LogCQR", "PerSeries-SplitCP-1S",
            "PosOnly-LogCQR", "NP-HurdlePi0-Wz-Set", "NP-HurdlePi0-Wz-Env",
            "NP-HurdlePi0-ACI-Set", "NP-HurdlePi0-ACI-Env", "PosOnly-LogCQR-EC-ACI",
        ):
            for b, lbl in enumerate(PI0_LABELS):
                idx = np.flatnonzero(bin_idx == b)
                if len(idx) == 0:
                    continue
                bm = np.zeros((N, T_te), dtype=bool)
                bm[idx, :] = True
                evs = summarize_arrays(arr_1d, y_flat, mask=bm.reshape(-1))
                rows_s.append({
                    "dataset": name, "backbone": backbone_name, "horizon": horizon, "seed": seed,
                    "method": method, "family": family, "alpha_nom": a_nom, "stratum": lbl, **evs,
                })
        # Cluster bootstrap CI at nominal alpha=0.10 (and key matched methods)
        if do_bootstrap and abs(a_nom - 0.10) < 1e-6:
            arr_2d = {k: v.reshape(N, T_te) for k, v in arr_1d.items()}
            ci = series_cluster_bootstrap_ci(arr_2d, y_te, n_boot=1000, seed=42)
            for mk, (pt, lo_ci, hi_ci) in ci.items():
                rows_b.append({
                    "dataset": name, "backbone": backbone_name, "horizon": horizon, "seed": seed,
                    "method": method, "family": family, "alpha_nom": a_nom, "slice": "all",
                    "metric": mk, "point": pt, "ci_lo": lo_ci, "ci_hi": hi_ci,
                })

    def eval_iv(method, family, a_nom, lo, hi, hz=None):
        hz_f = hz.reshape(-1) if hz is not None else None
        arr = compute_interval_arrays(y_flat, lo.reshape(-1), hi.reshape(-1), alpha=0.10, has_zero_atom=hz_f)
        record_arrays(method, family, a_nom, arr)

    def eval_disc(method, family, a_nom, inc, as_env=False):
        arr = compute_discrete_set_arrays(y_flat, inc.reshape(-1, base["y_max_grid"]),
                                          hz_te.reshape(-1), alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=as_env)
        record_arrays(method, family, a_nom, arr)

    alpha_grid = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15] if do_sweep else [0.10]
    np_grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25] if do_sweep else [0.10]
    has_q = "qlo_90" in base

    # --- 1. SplitCP baselines (available for ALL 4 backbones!) ---
    for a_nom in alpha_grid:
        # Global SplitCP-1S
        qg = conformal_quantile((y_cal - mu_cal).reshape(-1), 1.0 - a_nom)
        hi = np.maximum(0.0, mu_te + qg)
        eval_iv("Global-SplitCP-1S", "baseline", a_nom, np.zeros_like(hi), hi)

        # PerSeries SplitCP-1S
        hi_ps = np.zeros_like(y_te)
        for i in range(N):
            qi = conformal_quantile(y_cal[i] - mu_cal[i], 1.0 - a_nom)
            hi_ps[i] = np.maximum(0.0, mu_te[i] + qi)
        eval_iv("PerSeries-SplitCP-1S", "baseline", a_nom, np.zeros_like(hi_ps), hi_ps)

        # MondrianPi0 SplitCP-1S
        hi_mp = np.zeros_like(y_te)
        for b in range(len(PI0_LABELS)):
            idx = np.flatnonzero(bin_idx == b)
            if len(idx):
                qb = conformal_quantile((y_cal[idx] - mu_cal[idx]).reshape(-1), 1.0 - a_nom)
                hi_mp[idx] = np.maximum(0.0, mu_te[idx] + qb)
        eval_iv("MondrianPi0-SplitCP-1S", "baseline", a_nom, np.zeros_like(hi_mp), hi_mp)

    # Calendar-Clock ACI & AgACI at nominal alpha=0.10 (fast SortedBuffer!)
    if include_calendar_baselines:
        lo_aci, hi_aci = np.zeros_like(y_te), np.zeros_like(y_te)
        lo_ag, hi_ag = np.zeros_like(y_te), np.zeros_like(y_te)
        for i in range(N):
            lo_aci[i], hi_aci[i] = run_aci_series_fast(y_cal[i], mu_cal[i], y_te[i], mu_te[i], alpha=0.10, gamma=0.05)
            lo_ag[i], hi_ag[i] = run_agaci_series_fast(y_cal[i], mu_cal[i], y_te[i], mu_te[i], alpha=0.10)
        eval_iv("PerSeries-ACI-1S", "baseline_aci", 0.10, lo_aci, hi_aci)
        eval_iv("PerSeries-AgACI-1S", "baseline_aci", 0.10, lo_ag, hi_ag)

    # --- 2. CQR baselines + Zero-Atom Degeneracy Diagnostic ---
    if has_q:
        for a_nom in alpha_grid:
            tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
            ql_c, qh_c = base[f"qlo_{tag}"][:, t_tr_end:t_cal_end], base[f"qhi_{tag}"][:, t_tr_end:t_cal_end]
            ql_t, qh_t = base[f"qlo_{tag}"][:, t_cal_end:], base[f"qhi_{tag}"][:, t_cal_end:]

            # Additive GlobalCQR & MondrianPi0-CQR + degeneracy diagnostic!
            sc_g = np.maximum(ql_c - y_cal, y_cal - qh_c).reshape(-1)
            qg = conformal_quantile(sc_g, 1.0 - a_nom)
            lo = np.maximum(0.0, ql_t - qg); hi = np.maximum(lo, np.maximum(0.0, qh_t + qg))
            eval_iv("Global-CQR", "baseline", a_nom, lo, hi)

            lo_m, hi_m = np.zeros_like(y_te), np.zeros_like(y_te)
            bin_qs = {}
            for b, lbl in enumerate(PI0_LABELS):
                idx = np.flatnonzero(bin_idx == b)
                if len(idx):
                    sc_b = np.maximum(ql_c[idx] - y_cal[idx], y_cal[idx] - qh_c[idx]).reshape(-1)
                    qb = conformal_quantile(sc_b, 1.0 - a_nom)
                    bin_qs[lbl] = float(qb)
                    lo_m[idx] = np.maximum(0.0, ql_t[idx] - qb)
                    hi_m[idx] = np.maximum(lo_m[idx], np.maximum(0.0, qh_t[idx] + qb))
            eval_iv("MondrianPi0-CQR", "baseline", a_nom, lo_m, hi_m)

            if seed == 42 and backbone_name == "GBDT" and horizon == 1:
                rows_diag.append({
                    "dataset": name, "alpha_nom": a_nom, "tag": tag,
                    "frac_sc_eq0": float((sc_g == 0.0).mean()),
                    "frac_sc_le0": float((sc_g <= 0.0).mean()),
                    "q_global_add": float(qg),
                    "q_bin_min": float(min(bin_qs.values())),
                    "q_bin_max": float(max(bin_qs.values())),
                    "all_bins_equal_global": bool(all(abs(v - qg) < 1e-9 for v in bin_qs.values())),
                })

            # Log1p-scale MondrianPi0-LogCQR (stronger scale-aware baseline!)
            lql_c, lqh_c = base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end]
            lql_t, lqh_t = base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:]
            ly_c = np.log1p(np.maximum(y_cal, 0.0))
            lql_cl, lqh_cl = np.log1p(np.maximum(lql_c, 0.0)), np.log1p(np.maximum(lqh_c, 0.0))
            lql_tl, lqh_tl = np.log1p(np.maximum(lql_t, 0.0)), np.log1p(np.maximum(lqh_t, 0.0))
            lo_lc, hi_lc = np.zeros_like(y_te), np.zeros_like(y_te)
            for b in range(len(PI0_LABELS)):
                idx = np.flatnonzero(bin_idx == b)
                if len(idx):
                    sc_b = np.maximum(lql_cl[idx] - ly_c[idx], ly_c[idx] - lqh_cl[idx]).reshape(-1)
                    qb = conformal_quantile(sc_b, 1.0 - a_nom)
                    lt = np.expm1(np.maximum(0.0, lql_tl[idx] - qb))
                    ht = np.expm1(np.maximum(0.0, lqh_tl[idx] + qb))
                    lo_lc[idx] = lt
                    hi_lc[idx] = np.maximum(lt, ht)
            eval_iv("MondrianPi0-LogCQR", "baseline", a_nom, lo_lc, hi_lc)

            # Multiplicative/Normalized MondrianPi0-MultCQR (tests if scaling fixes degeneracy!)
            sc_scale_c = np.maximum(qh_c - ql_c, 0.25 if not is_disc else 0.5)
            sc_scale_t = np.maximum(qh_t - ql_t, 0.25 if not is_disc else 0.5)
            lo_nc, hi_nc = np.zeros_like(y_te), np.zeros_like(y_te)
            for b in range(len(PI0_LABELS)):
                idx = np.flatnonzero(bin_idx == b)
                if len(idx):
                    sc_b = (np.maximum(ql_c[idx] - y_cal[idx], y_cal[idx] - qh_c[idx]) / sc_scale_c[idx]).reshape(-1)
                    qb = conformal_quantile(sc_b, 1.0 - a_nom)
                    lt = np.maximum(0.0, ql_t[idx] - qb * sc_scale_t[idx])
                    ht = np.maximum(lt, np.maximum(0.0, qh_t[idx] + qb * sc_scale_t[idx]))
                    lo_nc[idx] = lt
                    hi_nc[idx] = ht
            eval_iv("MondrianPi0-MultCQR", "baseline", a_nom, lo_nc, hi_nc)

            # PerSeries CQR (additive)
            if abs(a_nom - 0.10) < 1e-6 or do_sweep:
                lo_p, hi_p = np.zeros_like(y_te), np.zeros_like(y_te)
                for i in range(N):
                    qi = conformal_quantile(np.maximum(ql_c[i] - y_cal[i], y_cal[i] - qh_c[i]), 1.0 - a_nom)
                    lo_p[i] = np.maximum(0.0, ql_t[i] - qi)
                    hi_p[i] = np.maximum(lo_p[i], np.maximum(0.0, qh_t[i] + qi))
                eval_iv("PerSeries-CQR", "baseline", a_nom, lo_p, hi_p)

            # PosOnly-LogCQR (strong positive-conditioned baseline, ignores p_hat!)
            pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
            pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]
            lpql_c, lpqh_c = np.log1p(np.maximum(pql_c, 0.0)), np.log1p(np.maximum(pqh_c, 0.0))
            lpql_t, lpqh_t = np.log1p(np.maximum(pql_t, 0.0)), np.log1p(np.maximum(pqh_t, 0.0))
            pm = y_cal > 0
            qp = conformal_quantile(np.maximum(lpql_c[pm] - ly_c[pm], ly_c[pm] - lpqh_c[pm]), 1.0 - a_nom)
            lt_p = np.expm1(np.maximum(0.0, lpql_t - qp))
            ht_p = np.maximum(lt_p, np.expm1(np.maximum(0.0, lpqh_t + qp)))
            eval_iv("PosOnly-LogCQR", "ablation", a_nom, lt_p, ht_p, hz=np.ones_like(y_te, dtype=bool))

        # PosOnly-LogCQR + Event-Clock ACI (isolates p_hat NP weighting vs Event-Clock ACI!)
        l_pa, h_pa, hz_pa = run_posonly_logcqr_ec_aci(
            y_cal, base["pqlo_90"][:, t_tr_end:t_cal_end], base["pqhi_90"][:, t_tr_end:t_cal_end],
            y_te, base["pqlo_90"][:, t_cal_end:], base["pqhi_90"][:, t_cal_end:],
            alpha=0.10, gamma=gamma_aci, strat_cal=bin_idx, strat_te=bin_idx,
        )
        eval_iv("PosOnly-LogCQR-EC-ACI", "ablation", 0.10, l_pa, h_pa, hz=hz_pa)

        # EC-Hurdle-BinaryGate (two-stage binary occurrence gate, optimal for FAR_Zero!)
        pql_c95, pqh_c95 = base["pqlo_95"][:, t_tr_end:t_cal_end], base["pqhi_95"][:, t_tr_end:t_cal_end]
        pql_t95, pqh_t95 = base["pqlo_95"][:, t_cal_end:], base["pqhi_95"][:, t_cal_end:]
        ly_c = np.log1p(np.maximum(y_cal, 0.0))
        lpql_c95, lpqh_c95 = np.log1p(np.maximum(pql_c95, 0.0)), np.log1p(np.maximum(pqh_c95, 0.0))
        lpql_t95, lpqh_t95 = np.log1p(np.maximum(pql_t95, 0.0)), np.log1p(np.maximum(pqh_t95, 0.0))
        lo_bg, hi_bg = np.zeros_like(y_te), np.zeros_like(y_te)
        for b in range(len(PI0_LABELS)):
            ic = np.flatnonzero(bin_idx == b)
            if len(ic) == 0:
                continue
            pm_b = y_cal[ic] > 0
            if pm_b.sum() < 10:
                pm_all = y_cal > 0
                tau_b = 1.0 - conformal_quantile(1.0 - p_cal[pm_all], 0.95)
                qm_b = conformal_quantile(np.maximum(lpql_c95[pm_all] - ly_c[pm_all], ly_c[pm_all] - lpqh_c95[pm_all]), 0.95)
            else:
                tau_b = 1.0 - conformal_quantile(1.0 - p_cal[ic][pm_b], 0.95)
                qm_b = conformal_quantile(np.maximum(lpql_c95[ic][pm_b] - ly_c[ic][pm_b], ly_c[ic][pm_b] - lpqh_c95[ic][pm_b]), 0.95)
            act_b = p_te[ic] >= tau_b
            lt_b = np.expm1(np.maximum(0.0, lpql_t95[ic] - qm_b))
            ht_b = np.maximum(lt_b, np.expm1(np.maximum(0.0, lpqh_t95[ic] + qm_b)))
            lo_bg[ic] = np.where(act_b, lt_b, 1.0)
            hi_bg[ic] = np.where(act_b, ht_b, 0.0)
        eval_iv("EC-HurdlePi0-BinaryGate", "ours_bg", 0.10, lo_bg, hi_bg, hz=hz_te)

    # --- 3. Proposed NP-Hurdle-CP (Discrete PMF+tail OR Continuous Closed-Form LogNormal!) ---
    if is_disc:
        fp_cal = extract_fplus_slice(base, N, t_tr_end, t_cal_end)
        fp_te = extract_fplus_slice(base, N, t_cal_end, T)
        sc_wz_cal = np_scores_discrete(p_cal, fp_cal, "w_zero")
        sc_wz_te = np_scores_discrete(p_te, fp_te, "w_zero")
        sc_wa_cal = np_scores_discrete(p_cal, fp_cal, "w_all")
        sc_wa_te = np_scores_discrete(p_te, fp_te, "w_all")
        sc_fp_cal = np_scores_discrete(p_cal, fp_cal, "f_plus")
        sc_fp_te = np_scores_discrete(p_te, fp_te, "f_plus")

        for a_nom in np_grid:
            inc_g = run_np_discrete_static(y_cal, sc_wz_cal, sc_wz_te, alpha=a_nom)
            eval_disc("NP-Hurdle-Wz-Set", "ours", a_nom, inc_g, as_env=False)
            eval_disc("NP-Hurdle-Wz-Env", "ours", a_nom, inc_g, as_env=True)

            inc_a = run_np_discrete_static(y_cal, sc_wa_cal, sc_wa_te, alpha=a_nom)
            eval_disc("NP-Hurdle-Wa-Set", "ours", a_nom, inc_a, as_env=False)

            inc_f = run_np_discrete_static(y_cal, sc_fp_cal, sc_fp_te, alpha=a_nom)
            eval_disc("Hurdle-PureDensity-Set", "ablation", a_nom, inc_f, as_env=False)

            inc_p = run_np_discrete_static(y_cal, sc_wz_cal, sc_wz_te, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
            eval_disc("NP-HurdlePi0-Wz-Set", "ours", a_nom, inc_p, as_env=False)
            eval_disc("NP-HurdlePi0-Wz-Env", "ours", a_nom, inc_p, as_env=True)

        # Event-Clock ACI (Theorem 3!)
        inc_paci, _ = run_np_discrete_aci(
            y_cal, sc_wz_cal, y_te, sc_wz_te, alpha=0.10, gamma=gamma_aci,
            strat_cal=bin_idx, strat_te=bin_idx, event_clock=True, sequential_events=False,
        )
        eval_disc("NP-HurdlePi0-ACI-Set", "ours_aci", 0.10, inc_paci, as_env=False)
        eval_disc("NP-HurdlePi0-ACI-Env", "ours_aci", 0.10, inc_paci, as_env=True)
    else:
        # Continuous exact closed-form LogNormal superlevel sets (ZERO holes, scale-invariant!)
        for a_nom in np_grid:
            l, h, hz = run_np_continuous_static(y_cal, p_cal, lmu_cal, lsig_cal, p_te, lmu_te, lsig_te,
                                                alpha=a_nom, objective="w_zero", as_envelope=False)
            eval_iv("NP-Hurdle-Wz-Set", "ours", a_nom, l, h, hz=hz)
            l, h, _ = run_np_continuous_static(y_cal, p_cal, lmu_cal, lsig_cal, p_te, lmu_te, lsig_te,
                                               alpha=a_nom, objective="w_zero", as_envelope=True)
            eval_iv("NP-Hurdle-Wz-Env", "ours", a_nom, l, h)

            l, h, hz = run_np_continuous_static(y_cal, p_cal, lmu_cal, lsig_cal, p_te, lmu_te, lsig_te,
                                                alpha=a_nom, objective="w_all", as_envelope=False)
            eval_iv("NP-Hurdle-Wa-Set", "ours", a_nom, l, h, hz=hz)

            l, h, hz = run_np_continuous_static(y_cal, p_cal, lmu_cal, lsig_cal, p_te, lmu_te, lsig_te,
                                                alpha=a_nom, objective="f_plus", as_envelope=False)
            eval_iv("Hurdle-PureDensity-Set", "ablation", a_nom, l, h, hz=hz)

            l, h, hz = run_np_continuous_static(y_cal, p_cal, lmu_cal, lsig_cal, p_te, lmu_te, lsig_te,
                                                alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=False)
            eval_iv("NP-HurdlePi0-Wz-Set", "ours", a_nom, l, h, hz=hz)
            l, h, _ = run_np_continuous_static(y_cal, p_cal, lmu_cal, lsig_cal, p_te, lmu_te, lsig_te,
                                               alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
            eval_iv("NP-HurdlePi0-Wz-Env", "ours", a_nom, l, h)

        l, h, hz = run_np_continuous_aci(y_cal, p_cal, lmu_cal, lsig_cal, y_te, p_te, lmu_te, lsig_te,
                                         alpha=0.10, gamma=gamma_aci, objective="w_zero",
                                         strat_cal=bin_idx, strat_te=bin_idx, as_envelope=False, event_clock=True)
        eval_iv("NP-HurdlePi0-ACI-Set", "ours_aci", 0.10, l, h, hz=hz)
        l, h, _ = run_np_continuous_aci(y_cal, p_cal, lmu_cal, lsig_cal, y_te, p_te, lmu_te, lsig_te,
                                        alpha=0.10, gamma=gamma_aci, objective="w_zero",
                                        strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True, event_clock=True)
        eval_iv("NP-HurdlePi0-ACI-Env", "ours_aci", 0.10, l, h)

    meta = {
        "dataset": name,
        "domain": cfg["domain"],
        "freq": cfg["freq"],
        "is_discrete": is_disc,
        "backbone": backbone_name,
        "horizon": horizon,
        "seed": seed,
        "N": N,
        "T": T,
        "test_zero_rate": float((y_te == 0).mean()),
        "test_n_pos": int((y_te > 0).sum()),
        "occ_roc_auc": occ_auc,
        "occ_pr_auc": occ_ap,
        "day_roc_auc": day_auc,
        "pi0_bins": {PI0_LABELS[b]: int((bin_idx == b).sum()) for b in range(len(PI0_LABELS))},
    }
    return rows_o, rows_s, rows_b, rows_diag, meta


# ---------------------------------------------------------------------------
# Stage 1: Main 5-dataset x 4-backbone x 3-seed benchmark
# ---------------------------------------------------------------------------

def run_main_stage(seeds: list[int] = [42, 123, 2026], only_datasets: list[str] | None = None, merge: bool = False):
    datasets = load_all_datasets(include_optional=True)
    if only_datasets:
        datasets = [(Y, c) for Y, c in datasets if c["name"] in set(only_datasets)]
    print(f"Loaded {len(datasets)} datasets:", [c["name"] for _, c in datasets], flush=True)

    def _load_prev(fname: str) -> list[dict]:
        fp = os.path.join(OUT_DIR, fname)
        if merge and os.path.exists(fp):
            drop_set = {c["name"] for _, c in datasets}
            if fname.endswith(".json"):
                old = json.load(open(fp, "r", encoding="utf-8"))
                return [r for r in old if r["dataset"] not in drop_set]
            df_old = pd.read_csv(fp)
            return df_old[~df_old["dataset"].isin(drop_set)].to_dict("records")
        return []

    all_o = _load_prev("main_overall.csv")
    all_s = _load_prev("main_stratified.csv")
    all_b = _load_prev("main_bootstrap.csv")
    all_diag = _load_prev("cqr_degeneracy.csv")
    all_meta = _load_prev("main_meta.json")
    for Y, cfg in datasets:
        N, T = Y.shape
        t_start = max(max(cfg["lags"]), max(cfg["windows"]))
        t_tr_end = max(t_start + 12, int(T * 0.50))
        t_cal_end = max(t_tr_end + 8, int(T * 0.75))
        print(f"\n================ MAIN [{cfg['name']}] N={N} T={T} disc={cfg['is_discrete']} ================", flush=True)

        # 1. TSB (deterministic, 1 run)
        t0 = time.time()
        b_tsb = fit_predict_tsb_hurdle(Y, t_tr_end=t_tr_end, horizon=1, is_discrete=cfg["is_discrete"], k_exact=12)
        ro, rs, rb, rd, mt = evaluate_backbone(
            Y, cfg, b_tsb, "TSB", seed=42, horizon=1, t_tr_end=t_tr_end, t_cal_end=t_cal_end,
            do_sweep=True, do_bootstrap=True, gamma_aci=0.05, include_calendar_baselines=True,
        )
        all_o += ro; all_s += rs; all_b += rb; all_diag += rd; all_meta.append(mt)
        print(f"  [TSB] {time.time()-t0:.1f}s AUC={mt['occ_roc_auc']:.4f} z_te={mt['test_zero_rate']:.3f}", flush=True)

        # 2. GBDT (3 seeds; full bootstrap & CQR diag on seed 42)
        for sd in seeds:
            t0 = time.time()
            b_gb = fit_predict_gbdt_full(
                Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
                include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=cfg["is_discrete"],
                k_exact=12, seed=sd, max_train_rows=180000, fit_all_quantiles=True,
            )
            ro, rs, rb, rd, mt = evaluate_backbone(
                Y, cfg, b_gb, "GBDT", seed=sd, horizon=1, t_tr_end=t_tr_end, t_cal_end=t_cal_end,
                do_sweep=True, do_bootstrap=(sd == seeds[0]), gamma_aci=0.05,
                include_calendar_baselines=(sd == seeds[0]),
            )
            all_o += ro; all_s += rs; all_b += rb; all_diag += rd; all_meta.append(mt)
            print(f"  [GBDT s={sd}] {time.time()-t0:.1f}s AUC={mt['occ_roc_auc']:.4f} dayAUC={mt['day_roc_auc']:.4f}", flush=True)

        # 3. DLinear-Hurdle (CUDA, 3 seeds) & 4. PatchTST-tiny-Hurdle (CUDA, 3 seeds)
        for arch, bname, ep in [("dlinear", "DLinear", 12), ("patchtst", "PatchTST", 12)]:
            for sd in seeds:
                t0 = time.time()
                b_nn = fit_predict_torch_hurdle(
                    Y, t_tr_end=t_tr_end, arch=arch, seq_len=cfg["seq_len"], horizon=1,
                    include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=cfg["is_discrete"],
                    k_exact=12, epochs=ep, batch_size=512, lr=2e-3, seed=sd, max_train_samples=160000,
                )
                ro, rs, rb, rd, mt = evaluate_backbone(
                    Y, cfg, b_nn, bname, seed=sd, horizon=1, t_tr_end=t_tr_end, t_cal_end=t_cal_end,
                    do_sweep=True, do_bootstrap=(sd == seeds[0]), gamma_aci=0.05,
                    include_calendar_baselines=False,
                )
                all_o += ro; all_s += rs; all_b += rb; all_diag += rd; all_meta.append(mt)
                print(f"  [{bname} s={sd} {b_nn.get('device')}] {time.time()-t0:.1f}s AUC={mt['occ_roc_auc']:.4f} dayAUC={mt['day_roc_auc']:.4f}", flush=True)

        # Flush incremental checkpoints after every dataset!
        pd.DataFrame(all_o).to_csv(os.path.join(OUT_DIR, "main_overall.csv"), index=False)
        pd.DataFrame(all_s).to_csv(os.path.join(OUT_DIR, "main_stratified.csv"), index=False)
        pd.DataFrame(all_b).to_csv(os.path.join(OUT_DIR, "main_bootstrap.csv"), index=False)
        pd.DataFrame(all_diag).to_csv(os.path.join(OUT_DIR, "cqr_degeneracy.csv"), index=False)
        with open(os.path.join(OUT_DIR, "main_meta.json"), "w", encoding="utf-8") as f:
            json.dump(all_meta, f, indent=2)

    # Compute exact Cov_Pos = 0.900 linearly interpolated comparison table!
    df_o = pd.DataFrame(all_o)
    interp_rows = []
    for (ds_n, bb, sl, sd, meth), grp in df_o.groupby(["dataset", "backbone", "slice", "seed", "method"]):
        r = interpolate_at_target_cov(grp, target_cov=0.90)
        interp_rows.append({"dataset": ds_n, "backbone": bb, "slice": sl, "seed": sd, "method": meth, **r})
    pd.DataFrame(interp_rows).to_csv(os.path.join(OUT_DIR, "main_interp90.csv"), index=False)
    print("\n[MAIN STAGE COMPLETE] Saved all CSVs & JSON to", OUT_DIR, flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Multi-Horizon Real-Data Phase Transition
# ---------------------------------------------------------------------------

def run_horizon_stage(only_datasets: list[str] | None = None, merge: bool = False):
    datasets = load_all_datasets(include_optional=True)
    if only_datasets:
        datasets = [(Y, c) for Y, c in datasets if c["name"] in set(only_datasets)]
    drop_set = {c["name"] for _, c in datasets}

    def _load_prev(fname: str) -> list[dict]:
        fp = os.path.join(OUT_DIR, fname)
        if merge and os.path.exists(fp):
            if fname.endswith(".json"):
                return [r for r in json.load(open(fp, "r", encoding="utf-8")) if r["dataset"] not in drop_set]
            df_old = pd.read_csv(fp)
            return df_old[~df_old["dataset"].isin(drop_set)].to_dict("records")
        return []

    all_o = _load_prev("horizon_overall.csv")
    all_s = _load_prev("horizon_stratified.csv")
    all_meta = _load_prev("horizon_meta.json")
    for Y, cfg in datasets:
        if len(cfg["horizons"]) <= 1:
            continue
        N, T = Y.shape
        t_start = max(max(cfg["lags"]), max(cfg["windows"]))
        t_tr_end = max(t_start + 12, int(T * 0.50))
        t_cal_end = max(t_tr_end + 8, int(T * 0.75))
        for h in cfg["horizons"]:
            t0 = time.time()
            print(f"\n--- HORIZON [{cfg['name']} h={h}] ---", flush=True)
            b_gb = fit_predict_gbdt_full(
                Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=h,
                include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=cfg["is_discrete"],
                k_exact=12, seed=42, max_train_rows=180000, fit_all_quantiles=True,
            )
            ro, rs, _, _, mt = evaluate_backbone(
                Y, cfg, b_gb, "GBDT", seed=42, horizon=h, t_tr_end=t_tr_end, t_cal_end=t_cal_end,
                do_sweep=True, do_bootstrap=False, gamma_aci=0.02, include_calendar_baselines=False,
            )
            all_o += ro; all_s += rs; all_meta.append(mt)
            print(f"  done in {time.time()-t0:.1f}s | AUC={mt['occ_roc_auc']:.4f} dayAUC={mt['day_roc_auc']:.4f}", flush=True)
            pd.DataFrame(all_o).to_csv(os.path.join(OUT_DIR, "horizon_overall.csv"), index=False)
            pd.DataFrame(all_s).to_csv(os.path.join(OUT_DIR, "horizon_stratified.csv"), index=False)
            with open(os.path.join(OUT_DIR, "horizon_meta.json"), "w", encoding="utf-8") as f:
                json.dump(all_meta, f, indent=2)

    df_o = pd.DataFrame(all_o)
    interp_rows = []
    for (ds_n, h, sl, meth), grp in df_o.groupby(["dataset", "horizon", "slice", "method"]):
        r = interpolate_at_target_cov(grp, target_cov=0.90)
        interp_rows.append({"dataset": ds_n, "horizon": h, "slice": sl, "method": meth, **r})
    pd.DataFrame(interp_rows).to_csv(os.path.join(OUT_DIR, "horizon_interp90.csv"), index=False)
    print("\n[HORIZON STAGE COMPLETE]", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Mechanism Ablations (Event-Clock vs Calendar-Clock, gamma/buf, etc.)
# ---------------------------------------------------------------------------

def run_ablation_stage(only_datasets: list[str] | None = None, merge: bool = False):
    target_names = set(only_datasets) if only_datasets else {"CarParts", "M5", "RainDaily"}
    datasets = [d for d in load_all_datasets(include_optional=True) if d[1]["name"] in target_names]
    drop_set = {c["name"] for _, c in datasets}
    fp_ab = os.path.join(OUT_DIR, "ablation_event_clock.csv")
    if merge and os.path.exists(fp_ab):
        df_old = pd.read_csv(fp_ab)
        rows = df_old[~df_old["dataset"].isin(drop_set)].to_dict("records")
    else:
        rows = []
    for Y, cfg in datasets:
        N, T = Y.shape
        t_start = max(max(cfg["lags"]), max(cfg["windows"]))
        t_tr_end = max(t_start + 12, int(T * 0.50))
        t_cal_end = max(t_tr_end + 8, int(T * 0.75))
        y_cal = Y[:, t_tr_end:t_cal_end]
        y_te = Y[:, t_cal_end:]
        zrs = (Y[:, :t_cal_end] == 0).mean(axis=1)
        bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
        b_gb = fit_predict_gbdt_full(
            Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
            include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=cfg["is_discrete"],
            k_exact=12, seed=42, max_train_rows=180000, fit_all_quantiles=False,
        )
        p_cal, p_te = b_gb["p_hat"][:, t_tr_end:t_cal_end], b_gb["p_hat"][:, t_cal_end:]
        z_thr = conformal_quantile(p_cal[y_cal == 0], 0.99) if (y_cal == 0).any() else 1.0
        hz_te = (p_te <= z_thr).reshape(-1)
        y_flat = y_te.reshape(-1)

        print(f"\n--- ABLATION [{cfg['name']}] ---", flush=True)
        configs = [
            ("static", True, 0.0, 500),
            ("cal_clock_g0.02", False, 0.02, 500),
            ("cal_clock_g0.05", False, 0.05, 500),
            ("ev_clock_g0.005_b500", True, 0.005, 500),
            ("ev_clock_g0.01_b500", True, 0.01, 500),
            ("ev_clock_g0.02_b500", True, 0.02, 500),
            ("ev_clock_g0.05_b500", True, 0.05, 500),
            ("ev_clock_g0.02_b200", True, 0.02, 200),
            ("ev_clock_g0.02_b1000", True, 0.02, 1000),
        ]
        if cfg["is_discrete"]:
            fp_cal = extract_fplus_slice(b_gb, N, t_tr_end, t_cal_end)
            fp_te = extract_fplus_slice(b_gb, N, t_cal_end, T)
            sc_c = np_scores_discrete(p_cal, fp_cal, "w_zero")
            sc_t = np_scores_discrete(p_te, fp_te, "w_zero")
            for tag, ec, gam, mlen in configs:
                if tag == "static":
                    inc = run_np_discrete_static(y_cal, sc_c, sc_t, alpha=0.10, strat_cal=bin_idx, strat_te=bin_idx)
                else:
                    inc, _ = run_np_discrete_aci(y_cal, sc_c, y_te, sc_t, alpha=0.10, gamma=gam,
                                                 max_pos_buf=mlen, strat_cal=bin_idx, strat_te=bin_idx,
                                                 event_clock=ec, sequential_events=False)
                arr = compute_discrete_set_arrays(y_flat, inc.reshape(-1, b_gb["y_max_grid"]), hz_te,
                                                  alpha=0.10, y_max_grid=b_gb["y_max_grid"], as_envelope=False)
                ev = summarize_arrays(arr, y_flat)
                rows.append({"dataset": cfg["name"], "variant": tag, "stratum": "all", **ev})
                for b, lbl in enumerate(PI0_LABELS):
                    idx = np.flatnonzero(bin_idx == b)
                    if len(idx):
                        bm = np.zeros_like(y_te, dtype=bool); bm[idx, :] = True
                        rows.append({"dataset": cfg["name"], "variant": tag, "stratum": lbl,
                                     **summarize_arrays(arr, y_flat, mask=bm.reshape(-1))})
        else:
            lm_c, lm_t = b_gb["lmu"][:, t_tr_end:t_cal_end], b_gb["lmu"][:, t_cal_end:]
            ls_c, ls_t = b_gb["lsig"][:, t_tr_end:t_cal_end], b_gb["lsig"][:, t_cal_end:]
            for tag, ec, gam, mlen in configs:
                if tag == "static":
                    l, h, hz = run_np_continuous_static(y_cal, p_cal, lm_c, ls_c, p_te, lm_t, ls_t,
                                                        alpha=0.10, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx)
                else:
                    l, h, hz = run_np_continuous_aci(y_cal, p_cal, lm_c, ls_c, y_te, p_te, lm_t, ls_t,
                                                     alpha=0.10, gamma=gam, max_pos_buf=mlen, objective="w_zero",
                                                     strat_cal=bin_idx, strat_te=bin_idx, event_clock=ec)
                arr = compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1))
                ev = summarize_arrays(arr, y_flat)
                rows.append({"dataset": cfg["name"], "variant": tag, "stratum": "all", **ev})
                for b, lbl in enumerate(PI0_LABELS):
                    idx = np.flatnonzero(bin_idx == b)
                    if len(idx):
                        bm = np.zeros_like(y_te, dtype=bool); bm[idx, :] = True
                        rows.append({"dataset": cfg["name"], "variant": tag, "stratum": lbl,
                                     **summarize_arrays(arr, y_flat, mask=bm.reshape(-1))})
        df_ab = pd.DataFrame(rows)
        df_ab.to_csv(os.path.join(OUT_DIR, "ablation_event_clock.csv"), index=False)
        sub = df_ab[(df_ab["dataset"] == cfg["name"]) & (df_ab["stratum"].isin(["all", "[0,0.3)", "[0.9,1.0]"]))]
        piv = sub.pivot(index="variant", columns="stratum", values="cov_pos")
        print(piv.to_string(float_format=lambda x: f"{x:.3f}"), flush=True)
    print("\n[ABLATION STAGE COMPLETE]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "horizon", "ablation", "all"], default="main")
    ap.add_argument("--seeds", type=str, default="42,123,2026")
    ap.add_argument("--datasets", type=str, default="")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    only = [x.strip() for x in args.datasets.split(",") if x.strip()] or None
    if args.stage in ("main", "all"):
        run_main_stage(seeds=seeds, only_datasets=only, merge=args.merge)
    if args.stage in ("horizon", "all"):
        run_horizon_stage(only_datasets=only, merge=args.merge)
    if args.stage in ("ablation", "all"):
        run_ablation_stage(only_datasets=only, merge=args.merge)


if __name__ == "__main__":
    main()
