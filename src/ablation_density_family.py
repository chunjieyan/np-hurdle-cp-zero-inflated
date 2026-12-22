"""Quick reviewer-proofing ablation: Continuous positive density family
LogNormal vs Gamma (heteroscedastic mean + variance, exact closed-form/numerical superlevel set)
on RainDaily and SolarHourly (GBDT seed=42, h=1).

Gamma PDF on y > 0: f(y | k, theta) = y^{k-1} exp(-y/theta) / (Gamma(k) * theta^k),
where shape k(x) = mu(x)^2 / var(x), scale theta(x) = var(x) / mu(x).
Note: For k > 1, Gamma is strictly unimodal with mode (k-1)*theta (single connected interval!).
For k <= 1, Gamma is strictly decreasing (superlevel set is (0, U(x)] -> zero holes!).
Thus BOTH regimes yield a single connected interval — zero holes!
"""
from __future__ import annotations
import math
import os
import sys
import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(__file__))
from phase2_runner import load_rain_daily, load_solar_hourly, PI0_BINS, PI0_LABELS
from phase2_models import build_causal_panel_h
from phase2_conformal import (
    conformal_quantile,
    conformal_lower_quantile,
    compute_interval_arrays,
    summarize_arrays,
    lognormal_pdf,
    lognormal_np_superlevel_interval,
)

OUT_DIR = r"d:\谷歌\反重力\第五篇\results_phase2"


def gamma_logpdf(y: np.ndarray, k: np.ndarray, theta: np.ndarray) -> np.ndarray:
    ys = np.maximum(y, 1e-8)
    return (k - 1.0) * np.log(ys) - ys / theta - gammaln(k) - k * np.log(theta)


def gamma_np_superlevel_interval(
    k: np.ndarray, theta: np.ndarray, w: np.ndarray, thr: float, n_grid: int = 240
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact connected superlevel set {y > 0 : w * f_Gamma(y | k, theta) >= thr}.

    Vectorized bisection / grid bracket (fast for M ~ 100k in chunks).
    """
    n = len(k)
    lo = np.ones(n, dtype=np.float64)
    hi = np.zeros(n, dtype=np.float64)
    act = np.zeros(n, dtype=bool)
    if thr <= 0.0:
        return np.zeros(n), k * theta + 4.0 * np.sqrt(k) * theta, np.ones(n, dtype=bool)
    if not np.isfinite(thr):
        return lo, hi, act

    log_c = np.log(max(thr, 1e-300)) - np.log(np.maximum(w, 1e-12))
    mu = k * theta
    sd = np.sqrt(k) * theta
    # Peak location: mode = (k-1)*theta if k > 1 else tiny eps=1e-4
    mode = np.where(k > 1.0, (k - 1.0) * theta, 1e-4)
    l_max = gamma_logpdf(mode, k, theta)
    is_act = l_max >= log_c

    # Case 1: k <= 1 (monotone decreasing): superlevel is [1e-4, U]
    # Case 2: k > 1 (unimodal): superlevel is [L, U] bracketing mode
    y_hi_max = np.maximum(mu + 3.5 * sd, mode * 2.0 + 1e-2)
    idx = np.flatnonzero(is_act)
    if len(idx) == 0:
        return lo, hi, act
    act[idx] = True

    # Vectorized bisection for U in [mode, y_hi_max]
    a = mode[idx].copy()
    b = y_hi_max[idx].copy()
    ki, ti, lci = k[idx], theta[idx], log_c[idx]
    # If upper end still >= log_c, keep b directly
    hi_in = gamma_logpdf(b, ki, ti) >= lci
    for _ in range(28):
        m = 0.5 * (a + b)
        ok = gamma_logpdf(m, ki, ti) >= lci
        a = np.where(ok, m, a)
        b = np.where(ok, b, m)
    hi_res = np.where(hi_in, y_hi_max[idx], a)

    # Vectorized bisection for L in [1e-4, mode] (only needed when k > 1; else L=0)
    gt1 = ki > 1.0
    lo_res = np.zeros(len(idx), dtype=np.float64)
    if gt1.any():
        ig = np.flatnonzero(gt1)
        la = np.full(len(ig), 1e-4, dtype=np.float64)
        lb = mode[idx[ig]].copy()
        kg, tg, lcg = ki[ig], ti[ig], lci[ig]
        lo_in = gamma_logpdf(la, kg, tg) >= lcg
        for _ in range(28):
            m = 0.5 * (la + lb)
            ok = gamma_logpdf(m, kg, tg) >= lcg
            lb = np.where(ok, m, lb)
            la = np.where(ok, la, m)
        lo_res[ig] = np.where(lo_in, 0.0, lb)

    lo[idx] = lo_res
    hi[idx] = hi_res
    return lo, hi, act


def run_one(Y: np.ndarray, cfg: dict, seed: int = 42) -> list[dict]:
    N, T = Y.shape
    t_start = max(max(cfg["lags"]), max(cfg["windows"]))
    t_tr_end = max(t_start + 12, int(T * 0.50))
    t_cal_end = max(t_tr_end + 8, int(T * 0.75))

    X, y, s_idx, t_idx, _ = build_causal_panel_h(
        Y, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
        include_dow=cfg["include_dow"], period=cfg["period"],
    )
    tr_mask = t_idx < t_tr_end
    X_tr, y_tr = X[tr_mask], y[tr_mask]
    if len(X_tr) > 180000:
        rng = np.random.default_rng(seed)
        pk = rng.choice(len(X_tr), size=180000, replace=False)
        X_tr, y_tr = X_tr[pk], y_tr[pk]
    pos = y_tr > 0
    X_pos, y_pos = X_tr[pos], y_tr[pos]

    def scat(a):
        out = np.zeros((N, T), dtype=np.float64)
        out[s_idx, t_idx] = a
        return out

    m_cls = HistGradientBoostingClassifier(loss="log_loss", max_iter=180, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, random_state=seed)
    m_cls.fit(X_tr, pos.astype(np.int32))
    p_all = scat(np.clip(m_cls.predict_proba(X)[:, 1], 1e-5, 1.0 - 1e-5))

    # LogNormal fit on positives
    y_floor = max(1e-4, float(np.quantile(y_pos, 0.005)) * 0.1)
    log_yp = np.log(np.maximum(y_pos, y_floor))
    m_lmu = HistGradientBoostingRegressor(loss="squared_error", max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, random_state=seed)
    m_lmu.fit(X_pos, log_yp)
    r2_l = (log_yp - m_lmu.predict(X_pos)) ** 2
    m_lv = HistGradientBoostingRegressor(loss="squared_error", max_iter=100, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=seed)
    m_lv.fit(X_pos, np.log(np.maximum(r2_l, 1e-4)))
    lmu = scat(m_lmu.predict(X))
    lsig = scat(np.clip(np.sqrt(np.exp(m_lv.predict(X))), 0.10, 2.5))

    # Gamma fit on positives (moment-matched: mean mu(x) via Gamma deviance, variance var(x) via log-sq-resid!)
    y_ceil = float(np.max(y_pos)) * 1.5
    m_gmu = HistGradientBoostingRegressor(loss="gamma", max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, random_state=seed)
    m_gmu.fit(X_pos, np.maximum(y_pos, y_floor))
    gmu_tr_raw = m_gmu.predict(X_pos)
    gmu_tr = np.clip(np.nan_to_num(gmu_tr_raw, nan=float(np.median(y_pos)), posinf=y_ceil, neginf=y_floor), y_floor, y_ceil)
    # Relative variance ratio v = E[(y - mu)^2] / mu^2 = 1/k (Gamma dispersion!)
    disp_tr = np.clip(((y_pos - gmu_tr) / gmu_tr) ** 2, 1e-3, 1e4)
    disp_tr = np.nan_to_num(disp_tr, nan=1.0, posinf=1e4, neginf=1e-3)
    m_gd = HistGradientBoostingRegressor(loss="squared_error", max_iter=100, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=seed)
    m_gd.fit(X_pos, np.log(disp_tr))
    gmu_all = np.clip(np.nan_to_num(m_gmu.predict(X), nan=float(np.median(y_pos)), posinf=y_ceil, neginf=y_floor), y_floor, y_ceil)
    disp_all = np.clip(np.exp(np.clip(m_gd.predict(X), -6.0, 4.0)), 0.02, 10.0)
    k_all = scat(np.clip(1.0 / disp_all, 0.2, 50.0))
    th_all = scat(gmu_all * disp_all)

    y_cal = Y[:, t_tr_end:t_cal_end]
    y_te = Y[:, t_cal_end:]
    p_cal, p_te = p_all[:, t_tr_end:t_cal_end], p_all[:, t_cal_end:]
    w_cal = p_cal / np.maximum(1.0 - p_cal, 1e-5)
    w_te = p_te / np.maximum(1.0 - p_te, 1e-5)
    pos_c = y_cal > 0
    z_thr = conformal_quantile(p_cal[y_cal == 0], 0.99) if (y_cal == 0).any() else 1.0
    hz_te = (p_te <= z_thr).reshape(-1)
    y_flat = y_te.reshape(-1)

    rows = []
    # LogNormal Set & Env
    sc_ln = (w_cal * lognormal_pdf(y_cal, lmu[:, t_tr_end:t_cal_end], lsig[:, t_tr_end:t_cal_end]))[pos_c]
    thr_ln = conformal_lower_quantile(sc_ln, 0.10)
    l_ln, h_ln, act_ln = lognormal_np_superlevel_interval(
        lmu[:, t_cal_end:].reshape(-1), lsig[:, t_cal_end:].reshape(-1), w_te.reshape(-1), thr_ln
    )
    for mode, lo_m, hi_m, hz_m in [
        ("Set", l_ln, h_ln, hz_te),
        ("Env", np.zeros_like(h_ln), np.where(act_ln, h_ln, 0.0), None),
    ]:
        ev = summarize_arrays(compute_interval_arrays(y_flat, lo_m, hi_m, alpha=0.10, has_zero_atom=hz_m), y_flat)
        rows.append({"dataset": cfg["name"], "density": "LogNormal", "mode": mode, **ev})

    # Gamma Set & Env
    kc, tc = k_all[:, t_tr_end:t_cal_end], th_all[:, t_tr_end:t_cal_end]
    kt, tt = k_all[:, t_cal_end:], th_all[:, t_cal_end:]
    sc_gm = (w_cal * np.exp(gamma_logpdf(y_cal, kc, tc)))[pos_c]
    thr_gm = conformal_lower_quantile(sc_gm, 0.10)
    l_gm, h_gm, act_gm = gamma_np_superlevel_interval(kt.reshape(-1), tt.reshape(-1), w_te.reshape(-1), thr_gm)
    for mode, lo_m, hi_m, hz_m in [
        ("Set", l_gm, h_gm, hz_te),
        ("Env", np.zeros_like(h_gm), np.where(act_gm, h_gm, 0.0), None),
    ]:
        ev = summarize_arrays(compute_interval_arrays(y_flat, lo_m, hi_m, alpha=0.10, has_zero_atom=hz_m), y_flat)
        rows.append({"dataset": cfg["name"], "density": "Gamma", "mode": mode, **ev})
    return rows


def main():
    all_rows = []
    Y_r, cfg_r = load_rain_daily()
    all_rows += run_one(Y_r, cfg_r)
    Y_s, cfg_s = load_solar_hourly(last_hours=4392)
    all_rows += run_one(Y_s, cfg_s)
    df = pd.DataFrame(all_rows)
    out = os.path.join(OUT_DIR, "ablation_density_family.csv")
    df.to_csv(out, index=False)
    cols = ["dataset", "density", "mode", "cov_all", "cov_pos", "w_zero", "far_zero", "winkler_all", "nv_cost_49"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("Saved:", out)


if __name__ == "__main__":
    main()
