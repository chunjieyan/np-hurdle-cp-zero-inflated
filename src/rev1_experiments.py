"""Comprehensive experiments: CQR decomposition, EC-ACI, fair baselines, and diagnostics:
- M1.2: CQR zero-atom decomposition (Y=0 vs Y=q_hi vs q_lo>0)
- M2.1-2.5: Exact Proposition 2 EC-ACI (lambda=0, NO 3.5*sigma cap, NO clip) vs
            stabilized EC-ACI (Q_0.005, 3.5*sigma cap), reporting BOTH event-weighted
            Cov_+ AND step-mean Cov_+, clip/floor/cap hit rates, and sigma quantiles.
- M3: Fair Cov_+-targeted baselines across ALL 5 datasets x 3 backbones x 3 seeds:
      PosOnly-Global-SplitCP, PosOnly-Pi0-SplitCP, PosOnly-Pi0-CQR, PosOnly-Pi0-LogCQR,
      Li2026-TwoStage-Pi0 (explicit alpha1=alpha2=alpha/2), EC-HurdlePi0-BinaryGate
      (explicit alpha1=alpha2=alpha/2), PureDensity-Pi0, EC-DtACI-Exact, EC-ConformalPID-Exact.
- M4: Discrete hybrid PMF hole rate & tau_0 zero-day exclusion rate.
- M6: 3-seed x series cluster bootstrap AND moving time-block bootstrap (B=1,000),
      RE-INTERPOLATING inside each bootstrap resample to exact Cov_+ = 0.900!
- M7: RainDaily threshold sensitivity (<0.1, <0.2, <0.5, <1.0 mm), SolarHourly daytime
      primary slice, and M5 unstratified random 1,500-SKU check.

Outputs written to results_rev1/*.csv
"""
from __future__ import annotations
import argparse
import math
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(__file__))
from phase2_runner import load_all_datasets, load_solar_hourly, load_rain_daily, extract_fplus_slice, PI0_BINS, PI0_LABELS
from phase2_models import fit_predict_gbdt_full, fit_predict_torch_hurdle
from phase2_conformal import (
    SortedBuffer,
    conformal_quantile,
    conformal_lower_quantile,
    compute_interval_arrays,
    compute_discrete_set_arrays,
    np_scores_discrete,
    lognormal_pdf,
    continuous_np_weight,
    lognormal_np_superlevel_interval,
    run_np_discrete_static,
    run_np_discrete_aci,
    run_np_continuous_static,
    run_np_continuous_aci,
)

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev1")
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Exact (unclipped, untruncated) LogNormal superlevel & online Event-Clock CP
# ---------------------------------------------------------------------------

def lognormal_np_superlevel_exact(
    lmu: np.ndarray, lsig: np.ndarray, w: np.ndarray, thr: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EXACT superlevel set {y > 0 : w * f_+(y) >= thr} with NO delta cap and lambda=0 -> (0, inf)."""
    if thr <= 0.0:
        return np.zeros_like(lmu), np.full_like(lmu, np.inf), np.ones_like(lmu, dtype=bool)
    if not np.isfinite(thr):
        return np.ones_like(lmu), np.zeros_like(lmu), np.zeros_like(lmu, dtype=bool)
    log_thr_eff = np.log(max(thr, 1e-300)) - np.log(np.maximum(w, 1e-12))
    l_max = -lmu + 0.5 * lsig * lsig - np.log(lsig * math.sqrt(2.0 * math.pi))
    margin = l_max - log_thr_eff
    active = margin >= 0.0
    delta = lsig * np.sqrt(np.maximum(2.0 * margin, 0.0))
    u_star = lmu - lsig * lsig
    # Avoid float overflow in exp() while keeping exact coverage check via score >= thr
    lo_act = np.exp(np.clip(u_star - delta, -700.0, 700.0))
    hi_act = np.exp(np.clip(u_star + delta, -700.0, 700.0))
    hi_act = np.where((u_star + delta) > 700.0, np.inf, hi_act)
    return np.where(active, lo_act, 1.0), np.where(active, hi_act, 0.0), active


def run_online_ec_continuous(
    y_cal: np.ndarray, p_cal: np.ndarray, lm_cal: np.ndarray, ls_cal: np.ndarray,
    y_te: np.ndarray, p_te: np.ndarray, lm_te: np.ndarray, ls_te: np.ndarray,
    bin_idx: np.ndarray,
    method: str,  # 'static', 'cal_aci', 'ec_aci_exact', 'ec_aci_stab', 'ec_dtaci_exact', 'ec_pid_exact'
    alpha: float = 0.10,
    gamma: float = 0.05,
    max_pos_buf: int = 500,
    as_envelope: bool = False,
) -> dict:
    """Run online Event-Clock / Calendar-Clock continuous NP-Hurdle-Wz wrapper with full diagnostics."""
    w_cal = continuous_np_weight(p_cal, "w_zero")
    w_te = continuous_np_weight(p_te, "w_zero")
    rs_cal = w_cal * lognormal_pdf(y_cal, lm_cal, ls_cal)
    rs_te = w_te * lognormal_pdf(y_te, lm_te, ls_te)
    pos_cal = y_cal > 0.0
    N, T_te = y_te.shape
    groups = sorted(set(bin_idx.tolist()))

    lo = np.zeros_like(y_te)
    hi = np.zeros_like(y_te)
    cov_pos_mat = np.zeros_like(y_te)
    step_means = []
    n_floor_hits = 0
    n_inf_hits = 0
    n_cap_hits = 0
    n_steps_tot = 0
    final_alphas = []

    z_thr = conformal_quantile(p_cal[y_cal == 0.0], 0.99) if (y_cal == 0.0).any() else 1.0
    hz = (p_te <= z_thr) if not as_envelope else None

    for g in groups:
        it = np.flatnonzero(bin_idx == g)
        vals = rs_cal[it][pos_cal[it]]
        if len(vals) < 5:
            vals = rs_cal[pos_cal]
        buf = SortedBuffer(vals, max_len=max_pos_buf)

        # Static
        if method == "static":
            k = max(0, int(math.floor((len(vals) + 1) * alpha)))
            thr = 0.0 if k == 0 else float(np.partition(vals, min(k - 1, len(vals) - 1))[min(k - 1, len(vals) - 1)])
            l_t, h_t, act_t = lognormal_np_superlevel_interval(lm_te[it], ls_te[it], w_te[it], thr)
            if as_envelope:
                lo[it] = 0.0; hi[it] = np.where(act_t, h_t, 0.0)
                cov_pos_mat[it] = (y_te[it] <= hi[it]).astype(np.float64)
            else:
                lo[it] = l_t; hi[it] = h_t
                cov_pos_mat[it] = ((hi[it] >= lo[it]) & (y_te[it] >= lo[it]) & (y_te[it] <= hi[it])).astype(np.float64)
            for t in range(T_te):
                pm = y_te[it, t] > 0
                if pm.any():
                    step_means.append(float(cov_pos_mat[it[pm], t].mean()))
            final_alphas.append(alpha)
            continue

        # EC-DtACI state (Gibbs & Candes, JMLR 2024)
        gammas = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.20], dtype=np.float64)
        K_exp = len(gammas)
        a_exps = np.full(K_exp, alpha, dtype=np.float64)
        w_exps = np.ones(K_exp, dtype=np.float64) / K_exp
        eta_dt = math.sqrt(math.log(K_exp) / max(T_te, 50))
        sig_dt = 1.0 / 200.0

        # EC-ConformalPID state (Angelopoulos, Candes & Tibshirani, NeurIPS 2023)
        # Work on nonconformity r = -log(score) so higher r => miscoverage
        r_vals = -np.log(np.maximum(vals, 1e-300))
        r_buf = SortedBuffer(r_vals, max_len=max_pos_buf)
        r_scale = max(float(np.quantile(r_vals, 0.95) - np.quantile(r_vals, 0.05)), 0.5)
        kp_pid = 0.05 * r_scale
        ki_pid = 0.02 * r_scale
        err_sum_pid = 0.0
        last_e_pid = 0.0

        alpha_t = float(alpha)

        for t in range(T_te):
            n_steps_tot += 1
            if method == "ec_pid_exact":
                q_base = r_buf.lower_quantile(min(max(1.0 - alpha, 0.0), 1.0)) if len(r_buf) else 0.0
                q_t = q_base + kp_pid * last_e_pid + ki_pid * err_sum_pid
                # Convert back to score threshold thr = exp(-q_t)
                thr = 0.0 if q_t > 690.0 else (float("inf") if q_t < -690.0 else math.exp(-q_t))
                l_t, h_t, act_t = lognormal_np_superlevel_exact(lm_te[it, t], ls_te[it, t], w_te[it, t], thr)
                if thr <= 0.0:
                    n_floor_hits += 1
            else:
                if method == "ec_dtaci_exact":
                    a_eff = float(np.dot(w_exps, a_exps))
                else:
                    a_eff = alpha_t

                if a_eff <= 0.0:
                    n_floor_hits += 1
                    if method == "ec_aci_stab":
                        thr = max(buf.lower_quantile(0.005), 1e-12) if len(buf) else 0.0
                    else:
                        thr = 0.0
                elif a_eff >= 1.0:
                    n_inf_hits += 1
                    thr = float("inf")
                else:
                    # Exact k = floor((|B|+1)*a_eff)
                    k_idx = int(math.floor((len(buf) + 1) * a_eff))
                    if k_idx <= 0:
                        n_floor_hits += 1
                        thr = 0.0 if method != "ec_aci_stab" else max(buf.lower_quantile(0.005), 1e-12)
                    else:
                        thr = buf.sorted[min(k_idx - 1, len(buf) - 1)]

                if method in ("ec_aci_exact", "ec_dtaci_exact"):
                    l_t, h_t, act_t = lognormal_np_superlevel_exact(lm_te[it, t], ls_te[it, t], w_te[it, t], thr)
                else:
                    # Track how often 3.5*sigma cap triggers
                    if thr > 0.0 and np.isfinite(thr):
                        lt_e = np.log(max(thr, 1e-300)) - np.log(np.maximum(w_te[it, t], 1e-12))
                        lmax = -lm_te[it, t] + 0.5 * ls_te[it, t] ** 2 - np.log(ls_te[it, t] * math.sqrt(2.0 * math.pi))
                        d_raw = ls_te[it, t] * np.sqrt(np.maximum(2.0 * (lmax - lt_e), 0.0))
                        n_cap_hits += int(((lmax >= lt_e) & (d_raw > 3.5 * ls_te[it, t])).sum())
                    l_t, h_t, act_t = lognormal_np_superlevel_interval(lm_te[it, t], ls_te[it, t], w_te[it, t], thr)

            if as_envelope:
                lo[it, t] = 0.0
                hi[it, t] = np.where(act_t, h_t, 0.0)
            else:
                lo[it, t] = l_t
                hi[it, t] = h_t

            y_now = y_te[it, t]
            pos_now = np.flatnonzero(y_now > 0.0)
            if len(pos_now):
                ii = it[pos_now]
                if method in ("ec_aci_exact", "ec_dtaci_exact", "ec_pid_exact"):
                    # Exact score coverage check avoids exp() overflow
                    if thr <= 0.0:
                        cov_arr = np.ones(len(pos_now), dtype=bool)
                    elif not np.isfinite(thr):
                        cov_arr = np.zeros(len(pos_now), dtype=bool)
                    elif as_envelope:
                        cov_arr = (y_te[ii, t] <= hi[ii, t])
                    else:
                        cov_arr = rs_te[ii, t] >= thr
                elif as_envelope:
                    cov_arr = y_te[ii, t] <= hi[ii, t]
                else:
                    cov_arr = (hi[ii, t] >= lo[ii, t]) & (y_te[ii, t] >= lo[ii, t]) & (y_te[ii, t] <= hi[ii, t])
                cov_pos_mat[ii, t] = cov_arr.astype(np.float64)
                mean_e = float(1.0 - cov_arr.astype(np.float64).mean())
                step_means.append(1.0 - mean_e)

                if method == "ec_pid_exact":
                    err_sum_pid += (mean_e - alpha)
                    last_e_pid = mean_e - alpha
                    for jj in ii:
                        r_buf.append(-math.log(max(float(rs_te[jj, t]), 1e-300)))
                elif method == "ec_dtaci_exact":
                    # Update expert weights via pinball loss on realized quantile level u_bar
                    s_arr = rs_te[ii, t]
                    # Compute expert errors against current buffer BEFORE updating buffer
                    n_b = len(buf)
                    u_mean = 0.0
                    for sv in s_arr:
                        # fraction of buffer scores < sv
                        import bisect
                        u_mean += bisect.bisect_left(buf.sorted, float(sv)) / max(n_b + 1, 1)
                    u_mean /= len(s_arr)
                    losses = np.array([(alpha - (1.0 if u_mean < ak else 0.0)) * (u_mean - ak) for ak in a_exps])
                    losses -= losses.min()
                    w_exps = w_exps * np.exp(-eta_dt * losses)
                    w_exps = (1.0 - sig_dt) * w_exps + (sig_dt / K_exp) * w_exps.sum()
                    w_exps /= max(w_exps.sum(), 1e-30)
                    # Update each expert on event clock (unclipped exact)
                    for k_e in range(K_exp):
                        ak = a_exps[k_e]
                        if ak <= 0.0:
                            ek = 0.0
                        elif ak >= 1.0:
                            ek = 1.0
                        else:
                            k_i = int(math.floor((n_b + 1) * ak))
                            tk = 0.0 if k_i <= 0 else buf.sorted[min(k_i - 1, n_b - 1)]
                            ek = float((s_arr < tk).mean())
                        a_exps[k_e] = ak + gammas[k_e] * (alpha - ek)
                    for jj in ii:
                        buf.append(float(rs_te[jj, t]))
                elif method == "ec_aci_exact":
                    alpha_t = alpha_t + gamma * (alpha - mean_e)  # NO clip needed!
                    for jj in ii:
                        buf.append(float(rs_te[jj, t]))
                elif method == "ec_aci_stab":
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha - mean_e), -gamma, 1.0 + gamma))
                    for jj in ii:
                        buf.append(float(rs_te[jj, t]))
                else:  # cal_aci
                    cov_v = np.where(y_now == 0.0, 1.0, 0.0)
                    cov_v[pos_now] = cov_arr.astype(np.float64)
                    me_cal = float((1.0 - cov_v).mean())
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha - me_cal), -gamma, 1.0 + gamma))
                    for jj in ii:
                        buf.append(float(rs_te[jj, t]))
            elif method == "cal_aci":
                # All zeros: err = 0 -> alpha drifts upward!
                alpha_t = float(np.clip(alpha_t + gamma * alpha, -gamma, 1.0 + gamma))

        final_alphas.append(float(np.dot(w_exps, a_exps)) if method == "ec_dtaci_exact" else alpha_t)

    # Cap infinite widths strictly when reporting numeric mean W_Zero (also report inf_frac!)
    z_m = y_te == 0.0
    p_m = y_te > 0.0
    w_arr = np.where(hi >= lo, hi - lo, 0.0)
    w_fin = np.isfinite(w_arr)
    w_zero_fin = float(w_arr[z_m & w_fin].mean()) if (z_m & w_fin).any() else np.nan
    inf_frac_z = float((~w_fin[z_m]).mean()) if z_m.any() else 0.0
    return {
        "cov_pos_event": float(cov_pos_mat[p_m].mean()) if p_m.any() else np.nan,
        "cov_pos_step": float(np.mean(step_means)) if step_means else np.nan,
        "w_zero_fin": w_zero_fin,
        "inf_frac_zero": inf_frac_z,
        "far_zero": float(((hi >= lo) & (hi > 0.0))[z_m].mean()) if z_m.any() else np.nan,
        "floor_hit_rate": n_floor_hits / max(n_steps_tot, 1),
        "inf_hit_rate": n_inf_hits / max(n_steps_tot, 1),
        "cap_hit_obs": n_cap_hits,
        "final_alpha_mean": float(np.mean(final_alphas)),
        "cov_pos_mat": cov_pos_mat,
        "lo": lo,
        "hi": hi,
        "hz": hz,
    }


def run_online_ec_discrete(
    y_cal: np.ndarray, sc_cal: np.ndarray, y_te: np.ndarray, sc_te: np.ndarray,
    bin_idx: np.ndarray, y_max_grid: int, hz_te: np.ndarray,
    method: str, alpha: float = 0.10, gamma: float = 0.05, max_pos_buf: int = 500, as_envelope: bool = False,
) -> dict:
    """Exact vs stabilized online Event-Clock CP on discrete sets."""
    pos_cal = y_cal > 0.0
    N, T_te = y_te.shape
    groups = sorted(set(bin_idx.tolist()))
    inc = np.zeros((N, T_te, y_max_grid), dtype=bool)
    cov_pos_mat = np.zeros_like(y_te)
    step_means = []
    n_floor_hits = 0
    n_inf_hits = 0
    n_steps = 0
    final_alphas = []
    y_int_te = np.clip(np.rint(y_te).astype(np.int32), 0, y_max_grid)

    for g in groups:
        it = np.flatnonzero(bin_idx == g)
        yc_g = y_cal[it]
        ii_c, tt_c = np.nonzero(yc_g > 0.0)
        yi_c = np.clip(np.rint(yc_g[ii_c, tt_c]).astype(np.int32) - 1, 0, y_max_grid - 1)
        vals = sc_cal[it[ii_c], tt_c, yi_c]
        if len(vals) < 5:
            ii_a, tt_a = np.nonzero(pos_cal)
            yi_a = np.clip(np.rint(y_cal[ii_a, tt_a]).astype(np.int32) - 1, 0, y_max_grid - 1)
            vals = sc_cal[ii_a, tt_a, yi_a]
        buf = SortedBuffer(vals, max_len=max_pos_buf)

        if method == "static":
            k = max(0, int(math.floor((len(vals) + 1) * alpha)))
            thr = 0.0 if k == 0 else float(np.partition(vals, min(k - 1, len(vals) - 1))[min(k - 1, len(vals) - 1)])
            inc[it] = sc_te[it] >= thr
            for t in range(T_te):
                pm = y_te[it, t] > 0
                if pm.any():
                    ii = it[pm]
                    y_i = y_int_te[ii, t]
                    if as_envelope:
                        has = inc[ii, t].any(axis=-1)
                        umax = np.where(has, y_max_grid - np.argmax(inc[ii, t, ::-1], axis=-1), 0)
                        c = (y_i <= umax)
                    else:
                        c = np.where(y_i <= y_max_grid, inc[ii, t, np.clip(y_i - 1, 0, y_max_grid - 1)], False)
                    cov_pos_mat[ii, t] = c.astype(np.float64)
                    step_means.append(float(c.mean()))
            final_alphas.append(alpha)
            continue

        gammas = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.20], dtype=np.float64)
        K_exp = len(gammas)
        a_exps = np.full(K_exp, alpha, dtype=np.float64)
        w_exps = np.ones(K_exp, dtype=np.float64) / K_exp
        eta_dt = math.sqrt(math.log(K_exp) / max(T_te, 50))
        sig_dt = 1.0 / 200.0

        r_vals = -np.log(np.maximum(vals, 1e-300))
        r_buf = SortedBuffer(r_vals, max_len=max_pos_buf)
        r_scale = max(float(np.quantile(r_vals, 0.95) - np.quantile(r_vals, 0.05)), 0.5)
        kp_pid = 0.05 * r_scale
        ki_pid = 0.02 * r_scale
        err_sum_pid = 0.0
        last_e_pid = 0.0
        alpha_t = float(alpha)

        for t in range(T_te):
            n_steps += 1
            if method == "ec_pid_exact":
                q_base = r_buf.lower_quantile(min(max(1.0 - alpha, 0.0), 1.0)) if len(r_buf) else 0.0
                q_t = q_base + kp_pid * last_e_pid + ki_pid * err_sum_pid
                thr = 0.0 if q_t > 690.0 else (float("inf") if q_t < -690.0 else math.exp(-q_t))
                if thr <= 0.0:
                    n_floor_hits += 1
            else:
                a_eff = float(np.dot(w_exps, a_exps)) if method == "ec_dtaci_exact" else alpha_t
                if a_eff <= 0.0:
                    n_floor_hits += 1
                    thr = max(buf.lower_quantile(0.005), 1e-12) if (method == "ec_aci_stab" and len(buf)) else 0.0
                elif a_eff >= 1.0:
                    n_inf_hits += 1
                    thr = float("inf")
                else:
                    k_i = int(math.floor((len(buf) + 1) * a_eff))
                    if k_i <= 0:
                        n_floor_hits += 1
                        thr = max(buf.lower_quantile(0.005), 1e-12) if method == "ec_aci_stab" else 0.0
                    else:
                        thr = buf.sorted[min(k_i - 1, len(buf) - 1)]

            inc[it, t] = sc_te[it, t] >= thr
            y_now = y_te[it, t]
            pos_now = np.flatnonzero(y_now > 0.0)
            if len(pos_now):
                ii = it[pos_now]
                y_i = y_int_te[ii, t]
                if thr <= 0.0:
                    c = np.ones(len(pos_now), dtype=bool)
                elif not np.isfinite(thr):
                    c = np.zeros(len(pos_now), dtype=bool)
                elif as_envelope:
                    has = inc[ii, t].any(axis=-1)
                    umax = np.where(has, y_max_grid - np.argmax(inc[ii, t, ::-1], axis=-1), 0)
                    c = (y_i <= umax)
                else:
                    c = np.where(y_te[ii, t] <= y_max_grid, inc[ii, t, np.clip(y_i - 1, 0, y_max_grid - 1)], False)
                cov_pos_mat[ii, t] = c.astype(np.float64)
                me = float(1.0 - c.astype(np.float64).mean())
                step_means.append(1.0 - me)

                # Observed realized scores at y_{i,t}
                s_obs = np.array([
                    float(sc_te[jj, t, min(max(int(round(y_te[jj, t])) - 1, 0), y_max_grid - 1)])
                    for jj in ii
                ], dtype=np.float64)

                if method == "ec_pid_exact":
                    err_sum_pid += (me - alpha)
                    last_e_pid = me - alpha
                    for sv in s_obs:
                        r_buf.append(-math.log(max(float(sv), 1e-300)))
                elif method == "ec_dtaci_exact":
                    import bisect
                    n_b = len(buf)
                    u_mean = float(np.mean([bisect.bisect_left(buf.sorted, float(sv)) / max(n_b + 1, 1) for sv in s_obs]))
                    losses = np.array([(alpha - (1.0 if u_mean < ak else 0.0)) * (u_mean - ak) for ak in a_exps])
                    losses -= losses.min()
                    w_exps = w_exps * np.exp(-eta_dt * losses)
                    w_exps = (1.0 - sig_dt) * w_exps + (sig_dt / K_exp) * w_exps.sum()
                    w_exps /= max(w_exps.sum(), 1e-30)
                    for k_e in range(K_exp):
                        ak = a_exps[k_e]
                        if ak <= 0.0:
                            ek = 0.0
                        elif ak >= 1.0:
                            ek = 1.0
                        else:
                            k_i = int(math.floor((n_b + 1) * ak))
                            tk = 0.0 if k_i <= 0 else buf.sorted[min(k_i - 1, n_b - 1)]
                            ek = float((s_obs < tk).mean())
                        a_exps[k_e] = ak + gammas[k_e] * (alpha - ek)
                    for sv in s_obs:
                        buf.append(float(sv))
                elif method == "ec_aci_exact":
                    alpha_t = alpha_t + gamma * (alpha - me)
                    for sv in s_obs:
                        buf.append(float(sv))
                elif method == "ec_aci_stab":
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha - me), -gamma, 1.0 + gamma))
                    for sv in s_obs:
                        buf.append(float(sv))
                else:
                    cov_v = np.where(y_now == 0.0, 1.0, 0.0)
                    cov_v[pos_now] = c.astype(np.float64)
                    alpha_t = float(np.clip(alpha_t + gamma * (1.0 - float(cov_v.mean()) - alpha), -gamma, 1.0 + gamma)) if False else float(np.clip(alpha_t + gamma * (alpha - float((1.0 - cov_v).mean())), -gamma, 1.0 + gamma))
                    for sv in s_obs:
                        buf.append(float(sv))
            elif method == "cal_aci":
                alpha_t = float(np.clip(alpha_t + gamma * alpha, -gamma, 1.0 + gamma))
        final_alphas.append(float(np.dot(w_exps, a_exps)) if method == "ec_dtaci_exact" else alpha_t)

    arr = compute_discrete_set_arrays(y_te.reshape(-1), inc.reshape(-1, y_max_grid), hz_te.reshape(-1),
                                      alpha=alpha, y_max_grid=y_max_grid, as_envelope=as_envelope)
    z_m = (y_te == 0.0).reshape(-1)
    p_m = (y_te > 0.0)
    return {
        "cov_pos_event": float(cov_pos_mat[p_m].mean()) if p_m.any() else np.nan,
        "cov_pos_step": float(np.mean(step_means)) if step_means else np.nan,
        "w_zero_fin": float(arr["width"][z_m].mean()) if z_m.any() else np.nan,
        "inf_frac_zero": 0.0,
        "far_zero": float(arr["far_zero"][z_m].mean()) if z_m.any() else np.nan,
        "floor_hit_rate": n_floor_hits / max(n_steps, 1),
        "inf_hit_rate": n_inf_hits / max(n_steps, 1),
        "cap_hit_obs": 0,
        "final_alpha_mean": float(np.mean(final_alphas)),
    }


# ---------------------------------------------------------------------------
# Helper: Per-series and per-time-block sums for paired re-interpolated CIs
# ---------------------------------------------------------------------------

def aggregate_sums(arr_1d: dict[str, np.ndarray], y_2d: np.ndarray, mask_2d: np.ndarray | None = None) -> dict[str, np.ndarray]:
    N, T = y_2d.shape
    m = np.ones((N, T), dtype=bool) if mask_2d is None else mask_2d
    zm = m & (y_2d == 0.0)
    pm = m & (y_2d > 0.0)
    return {
        "s_cnt_z": zm.sum(axis=1).astype(np.float64),
        "s_cnt_p": pm.sum(axis=1).astype(np.float64),
        "s_cov_p": (arr_1d["covered"].reshape(N, T) * pm).sum(axis=1),
        "s_w_z": (arr_1d["width"].reshape(N, T) * zm).sum(axis=1),
        "s_far_z": (arr_1d["far_zero"].reshape(N, T) * zm).sum(axis=1),
        "t_cnt_z": zm.sum(axis=0).astype(np.float64),
        "t_cnt_p": pm.sum(axis=0).astype(np.float64),
        "t_cov_p": (arr_1d["covered"].reshape(N, T) * pm).sum(axis=0),
        "t_w_z": (arr_1d["width"].reshape(N, T) * zm).sum(axis=0),
        "t_far_z": (arr_1d["far_zero"].reshape(N, T) * zm).sum(axis=0),
    }


def interp_total_at_cov(cp_vec: np.ndarray, wz_vec: np.ndarray, fz_vec: np.ndarray, target: float = 0.90) -> tuple[float, float, bool]:
    order = np.argsort(cp_vec)
    c, w, f = cp_vec[order], wz_vec[order], fz_vec[order]
    below = np.flatnonzero(c <= target)
    above = np.flatnonzero(c >= target)
    if len(below) and len(above):
        i0, i1 = below[-1], above[0]
        if i0 == i1 or abs(c[i1] - c[i0]) < 1e-12:
            return float(w[i0]), float(f[i0]), True
        wt = (target - c[i0]) / (c[i1] - c[i0])
        return float((1.0 - wt) * w[i0] + wt * w[i1]), float((1.0 - wt) * f[i0] + wt * f[i1]), True
    ic = int(np.argmin(np.abs(c - target)))
    return float(w[ic]), float(f[ic]), False


def eval_discrete_hole_rate(inc_3d: np.ndarray) -> float:
    """Fraction of (i, t) points where C_+ contains an internal integer hole."""
    # Hole exists iff there is a False strictly between the first True and last True along axis=-1
    has_any = inc_3d.any(axis=-1)
    if not has_any.any():
        return 0.0
    sub = inc_3d[has_any]
    first = np.argmax(sub, axis=-1)
    last = sub.shape[1] - 1 - np.argmax(sub[:, ::-1], axis=-1)
    span = last - first + 1
    cnt = sub.sum(axis=-1)
    return float((cnt < span).mean())


# ---------------------------------------------------------------------------
# Fair Cov_+-targeted static baseline evaluators
# ---------------------------------------------------------------------------

def posonly_splitcp(y_cal, mu_cal, y_te, mu_te, a_nom, bin_idx=None):
    res_c = np.abs(y_cal - mu_cal)
    pm = y_cal > 0
    if bin_idx is None:
        q = conformal_quantile(res_c[pm], 1.0 - a_nom)
        return np.maximum(0.0, mu_te - q), np.maximum(0.0, mu_te + q)
    lo = np.zeros_like(y_te); hi = np.zeros_like(y_te)
    for b in range(len(PI0_LABELS)):
        ic = np.flatnonzero(bin_idx == b)
        if not len(ic):
            continue
        pb = pm[ic]
        qb = conformal_quantile(res_c[ic][pb], 1.0 - a_nom) if pb.sum() >= 5 else conformal_quantile(res_c[pm], 1.0 - a_nom)
        lo[ic] = np.maximum(0.0, mu_te[ic] - qb)
        hi[ic] = np.maximum(0.0, mu_te[ic] + qb)
    return lo, hi


def posonly_cqr_pi0(y_cal, ql_c, qh_c, y_te, ql_t, qh_t, a_nom, bin_idx, log_scale=False):
    pm = y_cal > 0
    lo = np.zeros_like(y_te); hi = np.zeros_like(y_te)
    if log_scale:
        yc = np.log1p(np.maximum(y_cal, 0.0))
        lc, hc = np.log1p(np.maximum(ql_c, 0.0)), np.log1p(np.maximum(qh_c, 0.0))
        lt, ht = np.log1p(np.maximum(ql_t, 0.0)), np.log1p(np.maximum(qh_t, 0.0))
    else:
        yc, lc, hc, lt, ht = y_cal, ql_c, qh_c, ql_t, qh_t
    sc = np.maximum(lc - yc, yc - hc)
    for b in range(len(PI0_LABELS)):
        ic = np.flatnonzero(bin_idx == b)
        if not len(ic):
            continue
        pb = pm[ic]
        qb = conformal_quantile(sc[ic][pb], 1.0 - a_nom) if pb.sum() >= 5 else conformal_quantile(sc[pm], 1.0 - a_nom)
        if log_scale:
            l_b = np.expm1(np.maximum(0.0, lt[ic] - qb))
            h_b = np.maximum(l_b, np.expm1(np.maximum(0.0, ht[ic] + qb)))
        else:
            l_b = np.maximum(0.0, lt[ic] - qb)
            h_b = np.maximum(l_b, np.maximum(0.0, ht[ic] + qb))
        lo[ic], hi[ic] = l_b, h_b
    return lo, hi


def li2026_twostage_pi0(y_cal, p_cal, ql_c, qh_c, y_te, p_te, ql_t, qh_t, a_nom, bin_idx):
    """Faithful static adaptation of Li et al. (2026) two-stage alpha1=alpha2=alpha/2 splitting:
    Stage 1: occurrence gate p >= tau_b so P(p >= tau_b | Y>0, b) >= 1 - alpha/2.
    Stage 2: positive-conditioned LogCQR so P(Y in [L, U] | Y>0, b) >= 1 - alpha/2.
    Note: mathematically equivalent to EC-HurdlePi0-BinaryGate with explicit alpha1=alpha2=alpha/2.
    """
    a1 = 0.5 * a_nom
    a2 = 0.5 * a_nom
    pm = y_cal > 0
    yc = np.log1p(np.maximum(y_cal, 0.0))
    lc, hc = np.log1p(np.maximum(ql_c, 0.0)), np.log1p(np.maximum(qh_c, 0.0))
    lt, ht = np.log1p(np.maximum(ql_t, 0.0)), np.log1p(np.maximum(qh_t, 0.0))
    sc = np.maximum(lc - yc, yc - hc)
    lo = np.zeros_like(y_te); hi = np.zeros_like(y_te)
    for b in range(len(PI0_LABELS)):
        ic = np.flatnonzero(bin_idx == b)
        if not len(ic):
            continue
        pb = pm[ic]
        if pb.sum() >= 10:
            tau_b = 1.0 - conformal_quantile(1.0 - p_cal[ic][pb], 1.0 - a1)
            qb = conformal_quantile(sc[ic][pb], 1.0 - a2)
        else:
            tau_b = 1.0 - conformal_quantile(1.0 - p_cal[pm], 1.0 - a1)
            qb = conformal_quantile(sc[pm], 1.0 - a2)
        act_b = p_te[ic] >= tau_b
        l_b = np.expm1(np.maximum(0.0, lt[ic] - qb))
        h_b = np.maximum(l_b, np.expm1(np.maximum(0.0, ht[ic] + qb)))
        lo[ic] = np.where(act_b, l_b, 1.0)
        hi[ic] = np.where(act_b, h_b, 0.0)
    return lo, hi


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_all(backbones=("GBDT", "DLinear", "PatchTST"), seeds=(42, 123, 2026)):
    datasets = load_all_datasets(include_optional=True)
    alpha_grid = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
    np_grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]

    rows_decomp = []
    rows_diag = []
    rows_overall = []
    rows_strat = []
    rows_online = []
    rows_boot = []

    for Y, cfg in datasets:
        name = cfg["name"]
        N, T = Y.shape
        is_disc = bool(cfg["is_discrete"])
        t_start = max(max(cfg["lags"]), max(cfg["windows"]))
        t_tr_end = max(t_start + 12, int(T * 0.50))
        t_cal_end = max(t_tr_end + 8, int(T * 0.75))
        y_cal = Y[:, t_tr_end:t_cal_end]
        y_te = Y[:, t_cal_end:]
        y_flat = y_te.reshape(-1)
        T_te = y_te.shape[1]
        zrs = (Y[:, :t_cal_end] == 0).mean(axis=1)
        bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)

        # Primary evaluation slice: daytime-only for SolarHourly (all-hour saved too!)
        slices = [("all", np.ones((N, T_te), dtype=bool))]
        if "day_hours" in cfg:
            hrs = np.arange(t_cal_end, T) % 24
            dm = np.broadcast_to(np.isin(hrs, cfg["day_hours"])[None, :], (N, T_te)).copy()
            slices.append(("daytime", dm))

        # Block length for moving time-block bootstrap
        blk_len = 3 if cfg["freq"] == "monthly" else (24 if cfg["freq"] == "hourly" else 14)

        for bb in backbones:
            print(f"\n=== [{name}] Backbone={bb} ({N}x{T}) ===", flush=True)
            # Store per-seed sweeps for 3-seed x series / block bootstrap
            boot_store: dict[str, dict[int, list[dict[str, np.ndarray]]]] = {}
            boot_methods = [
                "PerSeries-SplitCP-1S",
                "PosOnly-Pi0-SplitCP",
                "PosOnly-Pi0-LogCQR",
                "Li2026-TwoStage-Pi0",
                "PureDensity-Pi0",
                "NP-Hurdle-Wz-Env",
                "NP-Hurdle-Wz-Set",
            ]
            for bm in boot_methods:
                boot_store[bm] = {}

            for sd in seeds:
                t0 = time.time()
                if bb == "GBDT":
                    base = fit_predict_gbdt_full(
                        Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
                        include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=is_disc,
                        k_exact=12, seed=sd, max_train_rows=180000, fit_all_quantiles=True,
                    )
                else:
                    arch = "dlinear" if bb == "DLinear" else "patchtst"
                    base = fit_predict_torch_hurdle(
                        Y, arch=arch, t_tr_end=t_tr_end, seq_len=cfg["seq_len"], horizon=1,
                        include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=is_disc,
                        k_exact=12, epochs=12, batch_size=512, lr=2e-3, seed=sd, max_train_samples=180000,
                    )

                p_cal, p_te = base["p_hat"][:, t_tr_end:t_cal_end], base["p_hat"][:, t_cal_end:]
                mu_cal, mu_te = base["mu_marg"][:, t_tr_end:t_cal_end], base["mu_marg"][:, t_cal_end:]
                z_thr = conformal_quantile(p_cal[y_cal == 0.0], 0.99) if (y_cal == 0.0).any() else 1.0
                hz_te_2d = (p_te <= z_thr)
                hz_te = hz_te_2d.reshape(-1)
                cov_zero_tau0 = float(hz_te_2d[y_te == 0.0].mean()) if (y_te == 0.0).any() else np.nan

                # M1.2: CQR zero-atom decomposition (GBDT seed=42)
                if bb == "GBDT" and sd == 42:
                    ql_c90, qh_c90 = base["qlo_90"][:, t_tr_end:t_cal_end], base["qhi_90"][:, t_tr_end:t_cal_end]
                    sc90 = np.maximum(ql_c90 - y_cal, y_cal - qh_c90)
                    qg = conformal_quantile(sc90.reshape(-1), 0.90)
                    bqs = [conformal_quantile(sc90[bin_idx == b].reshape(-1), 0.90) for b in range(len(PI0_LABELS)) if (bin_idx == b).any()]
                    y0 = (y_cal == 0.0)
                    qlo0 = (ql_c90 <= 0.0)
                    y_eq_qhi = (~y0) & (np.abs(y_cal - qh_c90) <= 1e-6)
                    rows_decomp.append({
                        "dataset": name,
                        "frac_v_eq0": float((sc90 == 0.0).mean()),
                        "frac_v_le0": float((sc90 <= 0.0).mean()),
                        "frac_v_lt0": float((sc90 < 0.0).mean()),
                        "frac_y0_qlo0": float((y0 & qlo0).mean()),
                        "frac_y0_qlo_gt0": float((y0 & (~qlo0)).mean()),
                        "frac_qlo_gt0_all": float((~qlo0).mean()),
                        "frac_ypos_eq_qhi": float(y_eq_qhi.mean()),
                        "q_global": float(qg),
                        "q_bin_min": float(min(bqs)),
                        "q_bin_max": float(max(bqs)),
                    })

                    # M2.2 / M4: Continuous sigma diagnostics
                    if not is_disc:
                        ls_te_f = base["lsig"][:, t_cal_end:][y_te > 0.0]
                        lm_te_f = base["lmu"][:, t_cal_end:][y_te > 0.0]
                        yp_f = y_te[y_te > 0.0]
                        ustar = lm_te_f - ls_te_f ** 2
                        out_cap = (np.log(np.maximum(yp_f, 1e-12)) < ustar - 3.5 * ls_te_f) | (np.log(np.maximum(yp_f, 1e-12)) > ustar + 3.5 * ls_te_f)
                        qs = np.quantile(ls_te_f, [0.50, 0.90, 0.95, 0.99, 1.00])
                        rows_diag.append({
                            "dataset": name, "kind": "continuous",
                            "sigma_p50": float(qs[0]), "sigma_p90": float(qs[1]), "sigma_p95": float(qs[2]),
                            "sigma_p99": float(qs[3]), "sigma_max": float(qs[4]),
                            "theo_mass_p50": float(norm.cdf(3.5 - qs[0]) - norm.cdf(-3.5 - qs[0])),
                            "theo_mass_p95": float(norm.cdf(3.5 - qs[2]) - norm.cdf(-3.5 - qs[2])),
                            "theo_mass_max": float(norm.cdf(3.5 - qs[4]) - norm.cdf(-3.5 - qs[4])),
                            "emp_outside_3p5sig": float(out_cap.mean()),
                            "hole_rate": 0.0,
                            "cov_zero_tau0": cov_zero_tau0,
                        })

                for bm in boot_methods:
                    boot_store[bm][sd] = []

                def rec(method: str, a_nom: float, arr_1d: dict[str, np.ndarray], store_boot: bool = False):
                    # Save per-slice overall & stratified (for alpha=0.10)
                    for sl_name, sm in slices:
                        zm = (sm & (y_te == 0.0)).reshape(-1)
                        pm = (sm & (y_te > 0.0)).reshape(-1)
                        mm = sm.reshape(-1)
                        rows_overall.append({
                            "dataset": name, "backbone": bb, "seed": sd, "slice": sl_name,
                            "method": method, "alpha_nom": a_nom,
                            "cov_all": float(arr_1d["covered"][mm].mean()) if mm.any() else np.nan,
                            "cov_zero": float(arr_1d["covered"][zm].mean()) if zm.any() else np.nan,
                            "cov_pos": float(arr_1d["covered"][pm].mean()) if pm.any() else np.nan,
                            "w_all": float(arr_1d["width"][mm].mean()) if mm.any() else np.nan,
                            "w_zero": float(arr_1d["width"][zm].mean()) if zm.any() else np.nan,
                            "far_zero": float(arr_1d["far_zero"][zm].mean()) if zm.any() else np.nan,
                            "winkler_all": float(arr_1d["winkler"][mm].mean()) if mm.any() else np.nan,
                            "nv_cost_49": float(arr_1d["nv49"][mm].mean()) if mm.any() else np.nan,
                        })
                        if sl_name == "all" and abs(a_nom - 0.10) < 1e-6:
                            for b, lbl in enumerate(PI0_LABELS):
                                bi = np.flatnonzero(bin_idx == b)
                                if not len(bi):
                                    continue
                                bm2 = np.zeros((N, T_te), dtype=bool); bm2[bi, :] = True
                                pm_b = (bm2 & (y_te > 0.0)).reshape(-1)
                                zm_b = (bm2 & (y_te == 0.0)).reshape(-1)
                                rows_strat.append({
                                    "dataset": name, "backbone": bb, "seed": sd, "method": method,
                                    "stratum": lbl,
                                    "cov_pos": float(arr_1d["covered"][pm_b].mean()) if pm_b.any() else np.nan,
                                    "w_zero": float(arr_1d["width"][zm_b].mean()) if zm_b.any() else np.nan,
                                })
                    if store_boot and method in boot_store:
                        prim_mask = slices[-1][1] if name == "SolarHourly" else slices[0][1]
                        boot_store[method][sd].append(aggregate_sums(arr_1d, y_te, mask_2d=prim_mask))

                # --- Baseline sweeps (alpha_grid) ---
                for a_nom in alpha_grid:
                    # PerSeries-SplitCP-1S (marginal diagnostic)
                    hi_ps = np.zeros_like(y_te)
                    for i in range(N):
                        qi = conformal_quantile(y_cal[i] - mu_cal[i], 1.0 - a_nom)
                        hi_ps[i] = np.maximum(0.0, mu_te[i] + qi)
                    rec("PerSeries-SplitCP-1S", a_nom, compute_interval_arrays(y_flat, np.zeros_like(y_flat), hi_ps.reshape(-1), alpha=0.10), store_boot=True)

                    # PosOnly-Global-SplitCP & PosOnly-Pi0-SplitCP (fair Cov_+ baselines!)
                    lg, hg = posonly_splitcp(y_cal, mu_cal, y_te, mu_te, a_nom, bin_idx=None)
                    rec("PosOnly-Global-SplitCP", a_nom, compute_interval_arrays(y_flat, lg.reshape(-1), hg.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                    lp, hp = posonly_splitcp(y_cal, mu_cal, y_te, mu_te, a_nom, bin_idx=bin_idx)
                    rec("PosOnly-Pi0-SplitCP", a_nom, compute_interval_arrays(y_flat, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te), store_boot=True)

                    # CQR & Li2026 two-stage (alpha1 = alpha2 = alpha/2)
                    tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                    ql_c, qh_c = base[f"qlo_{tag}"][:, t_tr_end:t_cal_end], base[f"qhi_{tag}"][:, t_tr_end:t_cal_end]
                    ql_t, qh_t = base[f"qlo_{tag}"][:, t_cal_end:], base[f"qhi_{tag}"][:, t_cal_end:]
                    lql_c, lqh_c = base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end]
                    lql_t, lqh_t = base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:]

                    # Marginal MondrianPi0-LogCQR
                    ly_c = np.log1p(np.maximum(y_cal, 0.0))
                    lcl, hcl = np.log1p(np.maximum(lql_c, 0.0)), np.log1p(np.maximum(lqh_c, 0.0))
                    ltl, htl = np.log1p(np.maximum(lql_t, 0.0)), np.log1p(np.maximum(lqh_t, 0.0))
                    lo_m, hi_m = np.zeros_like(y_te), np.zeros_like(y_te)
                    for b in range(len(PI0_LABELS)):
                        ic = np.flatnonzero(bin_idx == b)
                        if len(ic):
                            qb = conformal_quantile(np.maximum(lcl[ic] - ly_c[ic], ly_c[ic] - hcl[ic]).reshape(-1), 1.0 - a_nom)
                            lt_b = np.expm1(np.maximum(0.0, ltl[ic] - qb))
                            lo_m[ic], hi_m[ic] = lt_b, np.maximum(lt_b, np.expm1(np.maximum(0.0, htl[ic] + qb)))
                    rec("MondrianPi0-LogCQR", a_nom, compute_interval_arrays(y_flat, lo_m.reshape(-1), hi_m.reshape(-1), alpha=0.10))

                    # Fair PosOnly-Pi0-CQR & PosOnly-Pi0-LogCQR
                    lcq, hcq = posonly_cqr_pi0(y_cal, ql_c, qh_c, y_te, ql_t, qh_t, a_nom, bin_idx, log_scale=False)
                    rec("PosOnly-Pi0-CQR", a_nom, compute_interval_arrays(y_flat, lcq.reshape(-1), hcq.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                    llq, hlq = posonly_cqr_pi0(y_cal, lql_c, lqh_c, y_te, lql_t, lqh_t, a_nom, bin_idx, log_scale=True)
                    rec("PosOnly-Pi0-LogCQR", a_nom, compute_interval_arrays(y_flat, llq.reshape(-1), hlq.reshape(-1), alpha=0.10, has_zero_atom=hz_te), store_boot=True)

                    # Li2026 Two-Stage (explicit alpha1 = alpha2 = alpha/2 split; uses positive quantile heads!)
                    pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                    pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]
                    l2, h2 = li2026_twostage_pi0(y_cal, p_cal, pql_c, pqh_c, y_te, p_te, pql_t, pqh_t, a_nom, bin_idx)
                    rec("Li2026-TwoStage-Pi0", a_nom, compute_interval_arrays(y_flat, l2.reshape(-1), h2.reshape(-1), alpha=0.10, has_zero_atom=hz_te), store_boot=True)

                # --- Proposed NP-Hurdle sweeps (np_grid) ---
                if is_disc:
                    fp_cal = extract_fplus_slice(base, N, t_tr_end, t_cal_end)
                    fp_te = extract_fplus_slice(base, N, t_cal_end, T)
                    sc_wz_c, sc_wz_t = np_scores_discrete(p_cal, fp_cal, "w_zero"), np_scores_discrete(p_te, fp_te, "w_zero")
                    sc_fp_c, sc_fp_t = np_scores_discrete(p_cal, fp_cal, "f_plus"), np_scores_discrete(p_te, fp_te, "f_plus")
                    for a_nom in np_grid:
                        inc_w = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                        if bb == "GBDT" and sd == 42 and abs(a_nom - 0.10) < 1e-6:
                            rows_diag.append({
                                "dataset": name, "kind": "discrete",
                                "sigma_p50": np.nan, "sigma_p90": np.nan, "sigma_p95": np.nan,
                                "sigma_p99": np.nan, "sigma_max": np.nan,
                                "theo_mass_p50": np.nan, "theo_mass_p95": np.nan, "theo_mass_max": np.nan,
                                "emp_outside_3p5sig": np.nan,
                                "hole_rate": eval_discrete_hole_rate(inc_w),
                                "cov_zero_tau0": cov_zero_tau0,
                            })
                        rec("NP-Hurdle-Wz-Set", a_nom, compute_discrete_set_arrays(y_flat, inc_w.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=False), store_boot=True)
                        rec("NP-Hurdle-Wz-Env", a_nom, compute_discrete_set_arrays(y_flat, inc_w.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True), store_boot=True)
                        inc_f = run_np_discrete_static(y_cal, sc_fp_c, sc_fp_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                        rec("PureDensity-Pi0", a_nom, compute_discrete_set_arrays(y_flat, inc_f.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=False), store_boot=True)
                        inc_wp = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                        rec("NP-HurdlePi0-Wz-Set", a_nom, compute_discrete_set_arrays(y_flat, inc_wp.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=False))
                        rec("NP-HurdlePi0-Wz-Env", a_nom, compute_discrete_set_arrays(y_flat, inc_wp.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True))
                else:
                    lm_c, lm_t = base["lmu"][:, t_tr_end:t_cal_end], base["lmu"][:, t_cal_end:]
                    ls_c, ls_t = base["lsig"][:, t_tr_end:t_cal_end], base["lsig"][:, t_cal_end:]
                    for a_nom in np_grid:
                        l, h, hz = run_np_continuous_static(y_cal, p_cal, lm_c, ls_c, p_te, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=False)
                        rec("NP-Hurdle-Wz-Set", a_nom, compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1)), store_boot=True)
                        l, h, _ = run_np_continuous_static(y_cal, p_cal, lm_c, ls_c, p_te, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=True)
                        rec("NP-Hurdle-Wz-Env", a_nom, compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10), store_boot=True)
                        l, h, hz = run_np_continuous_static(y_cal, p_cal, lm_c, ls_c, p_te, lm_t, ls_t, alpha=a_nom, objective="f_plus", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=False)
                        rec("PureDensity-Pi0", a_nom, compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1)), store_boot=True)
                        l, h, hz = run_np_continuous_static(y_cal, p_cal, lm_c, ls_c, p_te, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=False)
                        rec("NP-HurdlePi0-Wz-Set", a_nom, compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1)))
                        l, h, _ = run_np_continuous_static(y_cal, p_cal, lm_c, ls_c, p_te, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                        rec("NP-HurdlePi0-Wz-Env", a_nom, compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10))

                # --- Online Event-Clock comparison (seed=42, alpha=0.10, consistent B=500) ---
                if sd == 42 and bb == "GBDT":
                    modes = [("Set", False), ("Env", True)] if name == "SolarHourly" else [("Set", False)]
                    for mlbl, as_env in modes:
                        for om in ["static", "cal_aci", "ec_aci_exact", "ec_aci_stab", "ec_dtaci_exact", "ec_pid_exact"]:
                            if is_disc:
                                out = run_online_ec_discrete(y_cal, sc_wz_c, y_te, sc_wz_t, bin_idx, base["y_max_grid"], hz_te_2d,
                                                             method=om, alpha=0.10, gamma=0.05, max_pos_buf=500, as_envelope=as_env)
                            else:
                                out = run_online_ec_continuous(y_cal, p_cal, lm_c, ls_c, y_te, p_te, lm_t, ls_t, bin_idx,
                                                               method=om, alpha=0.10, gamma=0.05, max_pos_buf=500, as_envelope=as_env)
                            out_row = {"setting": f"{name}-{mlbl}", "method": om}
                            out_row.update({k: v for k, v in out.items() if k not in ("cov_pos_mat", "lo", "hi", "hz")})
                            # Daytime W_Zero for SolarHourly!
                            if name == "SolarHourly":
                                dm_z = (slices[1][1] & (y_te == 0.0))
                                w_arr = np.where(out["hi"] >= out["lo"], out["hi"] - out["lo"], 0.0)
                                wf = np.isfinite(w_arr)
                                out_row["w_zero_day_fin"] = float(w_arr[dm_z & wf].mean()) if (dm_z & wf).any() else np.nan
                            rows_online.append(out_row)

                print(f"  [{bb} s={sd}] {time.time()-t0:.1f}s done", flush=True)

            # --- 3-seed x series cluster bootstrap & moving time-block bootstrap (RE-INTERPOLATED!) ---
            rng = np.random.default_rng(42)
            n_boot = 1000
            n_s = len(seeds)
            # Use NP-Hurdle-Wz-Env on continuous (and both Set/Env reported on discrete; primary = Env for uniform comparison)
            ours_key = "NP-Hurdle-Wz-Env"
            for bmode in ["cluster_3seed", "block_3seed"]:
                if bmode == "cluster_3seed":
                    # Sample series with replacement (shared across seeds for pairing)
                    idx_b = rng.integers(0, N, size=(n_boot, N))
                    # Pre-aggregate across seeds for each alpha index
                    def get_bs_curve(mname: str):
                        n_a = len(boot_store[mname][seeds[0]])
                        cp_pt, wz_pt, fz_pt = np.zeros(n_a), np.zeros(n_a), np.zeros(n_a)
                        cp_bs, wz_bs, fz_bs = np.zeros((n_boot, n_a)), np.zeros((n_boot, n_a)), np.zeros((n_boot, n_a))
                        for ai in range(n_a):
                            cnt_p = sum(boot_store[mname][sd][ai]["s_cnt_p"] for sd in seeds)
                            cnt_z = sum(boot_store[mname][sd][ai]["s_cnt_z"] for sd in seeds)
                            cov_p = sum(boot_store[mname][sd][ai]["s_cov_p"] for sd in seeds)
                            w_z = sum(boot_store[mname][sd][ai]["s_w_z"] for sd in seeds)
                            f_z = sum(boot_store[mname][sd][ai]["s_far_z"] for sd in seeds)
                            cp_pt[ai] = cov_p.sum() / max(cnt_p.sum(), 1e-12)
                            wz_pt[ai] = w_z.sum() / max(cnt_z.sum(), 1e-12)
                            fz_pt[ai] = f_z.sum() / max(cnt_z.sum(), 1e-12)
                            cp_bs[:, ai] = cov_p[idx_b].sum(axis=1) / np.maximum(cnt_p[idx_b].sum(axis=1), 1e-12)
                            wz_bs[:, ai] = w_z[idx_b].sum(axis=1) / np.maximum(cnt_z[idx_b].sum(axis=1), 1e-12)
                            fz_bs[:, ai] = f_z[idx_b].sum(axis=1) / np.maximum(cnt_z[idx_b].sum(axis=1), 1e-12)
                        return cp_pt, wz_pt, fz_pt, cp_bs, wz_bs, fz_bs
                else:
                    # Moving time-block bootstrap over T_te (accounts for cross-series temporal shocks!)
                    n_blk = max(1, int(math.ceil(T_te / blk_len)))
                    max_st = max(1, T_te - blk_len + 1)
                    starts = rng.integers(0, max_st, size=(n_boot, n_blk))
                    offsets = np.arange(blk_len)[None, None, :]
                    idx_t = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :T_te]
                    def get_bs_curve(mname: str):
                        n_a = len(boot_store[mname][seeds[0]])
                        cp_pt, wz_pt, fz_pt = np.zeros(n_a), np.zeros(n_a), np.zeros(n_a)
                        cp_bs, wz_bs, fz_bs = np.zeros((n_boot, n_a)), np.zeros((n_boot, n_a)), np.zeros((n_boot, n_a))
                        for ai in range(n_a):
                            cnt_p = sum(boot_store[mname][sd][ai]["t_cnt_p"] for sd in seeds)
                            cnt_z = sum(boot_store[mname][sd][ai]["t_cnt_z"] for sd in seeds)
                            cov_p = sum(boot_store[mname][sd][ai]["t_cov_p"] for sd in seeds)
                            w_z = sum(boot_store[mname][sd][ai]["t_w_z"] for sd in seeds)
                            f_z = sum(boot_store[mname][sd][ai]["t_far_z"] for sd in seeds)
                            cp_pt[ai] = cov_p.sum() / max(cnt_p.sum(), 1e-12)
                            wz_pt[ai] = w_z.sum() / max(cnt_z.sum(), 1e-12)
                            fz_pt[ai] = f_z.sum() / max(cnt_z.sum(), 1e-12)
                            cp_bs[:, ai] = cov_p[idx_t].sum(axis=1) / np.maximum(cnt_p[idx_t].sum(axis=1), 1e-12)
                            wz_bs[:, ai] = w_z[idx_t].sum(axis=1) / np.maximum(cnt_z[idx_t].sum(axis=1), 1e-12)
                            fz_bs[:, ai] = f_z[idx_t].sum(axis=1) / np.maximum(cnt_z[idx_t].sum(axis=1), 1e-12)
                        return cp_pt, wz_pt, fz_pt, cp_bs, wz_bs, fz_bs

                o_cp_p, o_wz_p, o_fz_p, o_cp_b, o_wz_b, o_fz_b = get_bs_curve(ours_key)
                o_wz_pt, o_fz_pt, o_br = interp_total_at_cov(o_cp_p, o_wz_p, o_fz_p, 0.90)
                o_wz_vec = np.zeros(n_boot); o_fz_vec = np.zeros(n_boot)
                for j in range(n_boot):
                    o_wz_vec[j], o_fz_vec[j], _ = interp_total_at_cov(o_cp_b[j], o_wz_b[j], o_fz_b[j], 0.90)

                for bname in ["PerSeries-SplitCP-1S", "PosOnly-Pi0-SplitCP", "PosOnly-Pi0-LogCQR", "Li2026-TwoStage-Pi0", "PureDensity-Pi0"]:
                    b_cp_p, b_wz_p, b_fz_p, b_cp_b, b_wz_b, b_fz_b = get_bs_curve(bname)
                    b_wz_pt, b_fz_pt, b_br = interp_total_at_cov(b_cp_p, b_wz_p, b_fz_p, 0.90)
                    b_wz_vec = np.zeros(n_boot); b_fz_vec = np.zeros(n_boot)
                    for j in range(n_boot):
                        b_wz_vec[j], b_fz_vec[j], _ = interp_total_at_cov(b_cp_b[j], b_wz_b[j], b_fz_b[j], 0.90)
                    dw = o_wz_vec - b_wz_vec
                    pct = 100.0 * (1.0 - o_wz_vec / np.maximum(b_wz_vec, 1e-12))
                    df = o_fz_vec - b_fz_vec
                    rows_boot.append({
                        "dataset": name, "backbone": bb, "boot_type": bmode,
                        "slice": "daytime" if name == "SolarHourly" else "all",
                        "ours": ours_key, "baseline": bname,
                        "ours_br": o_br, "base_br": b_br,
                        "ours_wz": o_wz_pt, "base_wz": b_wz_pt,
                        "delta_wz": o_wz_pt - b_wz_pt,
                        "delta_wz_lo": float(np.quantile(dw, 0.025)),
                        "delta_wz_hi": float(np.quantile(dw, 0.975)),
                        "pct_red": 100.0 * (1.0 - o_wz_pt / max(b_wz_pt, 1e-12)),
                        "pct_red_lo": float(np.quantile(pct, 0.025)),
                        "pct_red_hi": float(np.quantile(pct, 0.975)),
                        "delta_far": o_fz_pt - b_fz_pt,
                        "delta_far_lo": float(np.quantile(df, 0.025)),
                        "delta_far_hi": float(np.quantile(df, 0.975)),
                    })

        # Flush incrementally per dataset!
        pd.DataFrame(rows_decomp).to_csv(os.path.join(OUT_DIR, "cqr_atom_decomposition.csv"), index=False)
        pd.DataFrame(rows_diag).to_csv(os.path.join(OUT_DIR, "discrete_hole_and_sigma.csv"), index=False)
        pd.DataFrame(rows_overall).to_csv(os.path.join(OUT_DIR, "fair_main_overall.csv"), index=False)
        pd.DataFrame(rows_strat).to_csv(os.path.join(OUT_DIR, "fair_main_stratified.csv"), index=False)
        pd.DataFrame(rows_online).to_csv(os.path.join(OUT_DIR, "online_ec_comparison.csv"), index=False)
        pd.DataFrame(rows_boot).to_csv(os.path.join(OUT_DIR, "bootstrap_3seed_and_block.csv"), index=False)

    # --- Synthetic abrupt regime shift (CONSISTENT B=500!) ---
    print("\n=== [Synthetic Abrupt Shift] B=500 exact vs stabilized vs DtACI vs PID ===", flush=True)
    rng = np.random.default_rng(42)
    Ns, Tc, Tt = 120, 400, 600
    t_mod = np.arange(Tc + Tt) % 25
    active_t = t_mod >= 20
    p_true = np.broadcast_to(np.where(active_t, 0.90, 0.0)[None, :], (Ns, Tc + Tt)).copy()
    p_hat = np.clip(np.where(active_t, 0.85, 0.02)[None, :] + rng.normal(0.0, 0.01, (Ns, Tc + Tt)), 0.005, 0.995)
    shift_mask = np.arange(Tc + Tt) >= (Tc + 200)
    true_mu = np.broadcast_to(np.where(shift_mask, 1.8, 1.0)[None, :], (Ns, Tc + Tt)).copy()
    true_sig = np.broadcast_to(np.where(shift_mask, 0.70, 0.50)[None, :], (Ns, Tc + Tt)).copy()
    hat_mu = np.full((Ns, Tc + Tt), 1.0, dtype=np.float64)
    hat_sig = np.full((Ns, Tc + Tt), 0.50, dtype=np.float64)
    Ys = np.where((rng.random((Ns, Tc + Tt)) < p_true), np.exp(true_mu + true_sig * rng.normal(size=(Ns, Tc + Tt))), 0.0)
    b_s = np.zeros(Ns, dtype=np.int32)
    m_pre = np.zeros((Ns, Tt), dtype=bool); m_pre[:, :200] = True
    m_post = np.zeros((Ns, Tt), dtype=bool); m_post[:, 200:] = True
    m_late = np.zeros((Ns, Tt), dtype=bool); m_late[:, 400:] = True
    for om in ["static", "cal_aci", "ec_aci_exact", "ec_aci_stab", "ec_dtaci_exact", "ec_pid_exact"]:
        out = run_online_ec_continuous(
            Ys[:, :Tc], p_hat[:, :Tc], hat_mu[:, :Tc], hat_sig[:, :Tc],
            Ys[:, Tc:], p_hat[:, Tc:], hat_mu[:, Tc:], hat_sig[:, Tc:],
            b_s, method=om, alpha=0.10, gamma=0.05, max_pos_buf=500, as_envelope=False,
        )
        cm = out["cov_pos_mat"]
        rows_online.append({
            "setting": "SynthShift-B500", "method": om,
            "cov_pos_event": out["cov_pos_event"],
            "cov_pos_step": out["cov_pos_step"],
            "cov_pos_pre": float(cm[m_pre & (Ys[:, Tc:] > 0)].mean()),
            "cov_pos_post": float(cm[m_post & (Ys[:, Tc:] > 0)].mean()),
            "cov_pos_late": float(cm[m_late & (Ys[:, Tc:] > 0)].mean()),
            "w_zero_fin": out["w_zero_fin"],
            "inf_frac_zero": out["inf_frac_zero"],
            "far_zero": out["far_zero"],
            "floor_hit_rate": out["floor_hit_rate"],
            "inf_hit_rate": out["inf_hit_rate"],
            "cap_hit_obs": out["cap_hit_obs"],
            "final_alpha_mean": out["final_alpha_mean"],
        })
        print(f"  SynthShift {om:15s} pre={rows_online[-1]['cov_pos_pre']:.3f} post={rows_online[-1]['cov_pos_post']:.3f} late={rows_online[-1]['cov_pos_late']:.3f} ev={out['cov_pos_event']:.3f} st={out['cov_pos_step']:.3f} infZ={out['inf_frac_zero']:.3f} W0={out['w_zero_fin']:.2f}", flush=True)
    pd.DataFrame(rows_online).to_csv(os.path.join(OUT_DIR, "online_ec_comparison.csv"), index=False)


def run_rain_threshold_sensitivity():
    print("\n=== [RainDaily] Dry-day threshold sensitivity ===", flush=True)
    Y_raw, cfg = load_rain_daily()
    N, T = Y_raw.shape
    t_start = max(max(cfg["lags"]), max(cfg["windows"]))
    t_tr_end = max(t_start + 12, int(T * 0.50))
    t_cal_end = max(t_tr_end + 8, int(T * 0.75))
    rows = []
    for thr in [0.10, 0.20, 0.50, 1.00]:
        Y = np.where(Y_raw < (thr + 1e-3), 0.0, Y_raw)
        y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
        zrs = (Y[:, :t_cal_end] == 0).mean(axis=1)
        bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
        base = fit_predict_gbdt_full(
            Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
            include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=False,
            k_exact=12, seed=42, max_train_rows=180000, fit_all_quantiles=True,
        )
        p_c, p_t = base["p_hat"][:, t_tr_end:t_cal_end], base["p_hat"][:, t_cal_end:]
        lm_c, lm_t = base["lmu"][:, t_tr_end:t_cal_end], base["lmu"][:, t_cal_end:]
        ls_c, ls_t = base["lsig"][:, t_tr_end:t_cal_end], base["lsig"][:, t_cal_end:]
        mu_c, mu_t = base["mu_marg"][:, t_tr_end:t_cal_end], base["mu_marg"][:, t_cal_end:]
        z_thr = conformal_quantile(p_c[y_cal == 0], 0.99) if (y_cal == 0).any() else 1.0
        hz_te = (p_t <= z_thr).reshape(-1)
        yf = y_te.reshape(-1)

        # Match Cov_+ = 0.900 for SplitCP-1S, PosOnly-Pi0-LogCQR, NP-Hurdle-Wz-Env
        out_r = {"threshold_mm": thr, "test_zero_rate": float((y_te == 0).mean())}
        for mname in ["SplitCP-1S", "PosOnly-Pi0-LogCQR", "NP-Hurdle-Wz-Env"]:
            grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25] if mname.startswith("NP") else [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
            cps, wzs, fzs = [], [], []
            for a_nom in grid:
                if mname == "SplitCP-1S":
                    hi_ps = np.zeros_like(y_te)
                    for i in range(N):
                        hi_ps[i] = np.maximum(0.0, mu_t[i] + conformal_quantile(y_cal[i] - mu_c[i], 1.0 - a_nom))
                    arr = compute_interval_arrays(yf, np.zeros_like(yf), hi_ps.reshape(-1), alpha=0.10)
                elif mname == "PosOnly-Pi0-LogCQR":
                    tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                    lp, hp = posonly_cqr_pi0(y_cal, base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end],
                                             y_te, base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:], a_nom, bin_idx, log_scale=True)
                    arr = compute_interval_arrays(yf, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                else:
                    l, h, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=True)
                    arr = compute_interval_arrays(yf, l.reshape(-1), h.reshape(-1), alpha=0.10)
                pm = yf > 0; zm = yf == 0
                cps.append(float(arr["covered"][pm].mean())); wzs.append(float(arr["width"][zm].mean())); fzs.append(float(arr["far_zero"][zm].mean()))
            wz, fz, br = interp_total_at_cov(np.array(cps), np.array(wzs), np.array(fzs), 0.90)
            out_r[f"{mname}_wz"] = wz; out_r[f"{mname}_br"] = br
        rows.append(out_r)
        print(f"  thr<{thr:.1f}mm z_te={out_r['test_zero_rate']:.3f} SplitCP={out_r['SplitCP-1S_wz']:.3f} PosLogCQR={out_r['PosOnly-Pi0-LogCQR_wz']:.3f} NP-Wz={out_r['NP-Hurdle-Wz-Env_wz']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "rain_threshold_sensitivity.csv"), index=False)


def run_m5_unstratified_check():
    print("\n=== [M5] Unstratified random 1,500-SKU check ===", flush=True)
    m5_csv = os.path.join(DATA_DIR, "m5", "sales_train_evaluation.csv")
    df = pd.read_csv(m5_csv)
    day_cols = [c for c in df.columns if c.startswith("d_")][-730:]
    Y_all = df[day_cols].values.astype(np.float64)
    rng = np.random.default_rng(123)
    idx = rng.choice(len(Y_all), size=1500, replace=False)
    Y = Y_all[idx]
    N, T = Y.shape
    t_tr_end = int(T * 0.50); t_cal_end = int(T * 0.75)
    y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
    yf = y_te.reshape(-1)
    zrs = (Y[:, :t_cal_end] == 0).mean(axis=1)
    bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
    base = fit_predict_gbdt_full(
        Y, t_tr_end=t_tr_end, lags=(1, 2, 3, 7, 14, 28), windows=(7, 28), horizon=1,
        include_dow=True, period=7, is_discrete=True, k_exact=12, seed=42, max_train_rows=180000, fit_all_quantiles=True,
    )
    p_c, p_t = base["p_hat"][:, t_tr_end:t_cal_end], base["p_hat"][:, t_cal_end:]
    mu_c, mu_t = base["mu_marg"][:, t_tr_end:t_cal_end], base["mu_marg"][:, t_cal_end:]
    fp_c, fp_t = extract_fplus_slice(base, N, t_tr_end, t_cal_end), extract_fplus_slice(base, N, t_cal_end, T)
    sc_wz_c, sc_wz_t = np_scores_discrete(p_c, fp_c, "w_zero"), np_scores_discrete(p_t, fp_t, "w_zero")
    z_thr = conformal_quantile(p_c[y_cal == 0], 0.99)
    hz_te = (p_t <= z_thr).reshape(-1)
    rows = []
    for mname in ["SplitCP-1S", "PosOnly-Pi0-SplitCP", "PosOnly-Pi0-LogCQR", "NP-Hurdle-Wz-Env"]:
        grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25] if mname.startswith("NP") else [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
        cps, wzs, fzs = [], [], []
        for a_nom in grid:
            if mname == "SplitCP-1S":
                hi_ps = np.zeros_like(y_te)
                for i in range(N):
                    hi_ps[i] = np.maximum(0.0, mu_t[i] + conformal_quantile(y_cal[i] - mu_c[i], 1.0 - a_nom))
                arr = compute_interval_arrays(yf, np.zeros_like(yf), hi_ps.reshape(-1), alpha=0.10)
            elif mname == "PosOnly-Pi0-SplitCP":
                lp, hp = posonly_splitcp(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx=bin_idx)
                arr = compute_interval_arrays(yf, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
            elif mname == "PosOnly-Pi0-LogCQR":
                tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                lp, hp = posonly_cqr_pi0(y_cal, base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end],
                                         y_te, base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:], a_nom, bin_idx, log_scale=True)
                arr = compute_interval_arrays(yf, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
            else:
                inc_w = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                arr = compute_discrete_set_arrays(yf, inc_w.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
            pm = yf > 0; zm = yf == 0
            cps.append(float(arr["covered"][pm].mean())); wzs.append(float(arr["width"][zm].mean())); fzs.append(float(arr["far_zero"][zm].mean()))
        wz, fz, br = interp_total_at_cov(np.array(cps), np.array(wzs), np.array(fzs), 0.90)
        rows.append({"test_zero_rate": float((y_te == 0).mean()), "method": mname, "bracketed": br, "w_zero": wz, "far_zero": fz})
        print(f"  M5-rand {mname:22s} br={br} W0={wz:.3f} FAR={fz:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "m5_unstratified_check.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "main", "extras"], default="all")
    ap.add_argument("--backbones", type=str, default="GBDT,DLinear,PatchTST")
    ap.add_argument("--seeds", type=str, default="42,123,2026")
    args = ap.parse_args()
    bbs = tuple(x.strip() for x in args.backbones.split(",") if x.strip())
    sds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    if args.part in ("all", "main"):
        run_all(backbones=bbs, seeds=sds)
    if args.part in ("all", "extras"):
        run_rain_threshold_sensitivity()
        run_m5_unstratified_check()
    print("\n[REV1 EXPERIMENTS COMPLETE]", flush=True)
