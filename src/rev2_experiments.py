"""Extended baseline experiments: Li2026-Opt, secondary metrics, and Event-Clock checks:
- N1: True single-budget, event-conditional, two-fold optimal-allocation Li et al. (2026)
      baselines: Li2026-Opt-Abs (|y - mu_pos|) and Li2026-Opt-LogCQR (log1p CQR),
      eliminating Bonferroni alpha/2 loss; plus old naive alpha/2 split renamed
      TwoStage-Naive-Half.
- N3: Full secondary metrics at matched Cov_+ = 0.900: W_All, W_+, W_Zero, FAR_Zero,
      Winkler, and NV-49 across all fair baselines (GBDT/DLinear/PatchTST, 3 seeds).
- N5: Env designated primary across tables/text/bootstrap (Set reported alongside).
- N6: RainDaily & all-strata T_+, n_pos, (1+gamma)/(gamma*T_+), Event vs Step Cov_+,
      Exact vs Stab comparison (plus SolarHourly-Set Exact vs Stab!).
- 3.1: Print exact USGSQuakes Li2026 bootstrap distribution diagnostics.
- 3.2/3.3: Fix RainDaily dry-day threshold (<0.1 mm raw == 0.0 -> pi0=0.618, W0=4.729).
- 3.4: Fix EC-DtACI-Exact in Env mode to evaluate actual envelope coverage (y <= hi).
- 3.5/3.6/3.7: Clean ZeroThr% / PID Final-alpha='---' / finite-only W_Zero note.
- 3.11: Continuous positive-event PIT and CRPS calibration diagnostics.
- Minor #4: TSB PosOnly-Pi0-SplitCP on all 5 datasets.
- N7: SolarHourly daytime density ablation (LogNormal vs Gamma).
"""
from __future__ import annotations
import bisect
import math
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, os.path.dirname(__file__))
from phase2_runner import (
    load_all_datasets, load_rain_daily, load_solar_hourly,
    extract_fplus_slice, PI0_BINS, PI0_LABELS,
)
from phase2_models import fit_predict_tsb_hurdle, fit_predict_gbdt_full, fit_predict_torch_hurdle
from phase2_conformal import (
    SortedBuffer,
    conformal_quantile,
    compute_interval_arrays,
    compute_discrete_set_arrays,
    np_scores_discrete,
    lognormal_pdf,
    continuous_np_weight,
    lognormal_np_superlevel_interval,
    run_np_discrete_static,
    run_np_continuous_static,
)
from rev1_experiments import (
    lognormal_np_superlevel_exact,
    posonly_splitcp,
    posonly_cqr_pi0,
    li2026_twostage_pi0,
    interp_total_at_cov,
)

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev2")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# N1: Li et al. (2026) Single-Budget Event-Conditional Two-Stage Optimal Split
# ---------------------------------------------------------------------------

def li2026_opt_pi0(
    y_cal: np.ndarray, p_cal: np.ndarray,
    mu_pos_cal: np.ndarray, ql_c: np.ndarray, qh_c: np.ndarray,
    y_te: np.ndarray, p_te: np.ndarray,
    mu_pos_te: np.ndarray, ql_t: np.ndarray, qh_t: np.ndarray,
    a_nom: float, bin_idx: np.ndarray,
    score_type: str = "abs",  # "abs" or "logcqr"
    r_grid: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50),
) -> tuple[np.ndarray, np.ndarray]:
    """Two-fold chronological split (Cal1, Cal2) within each pi0 stratum:
    1. Pick candidate Stage-1 threshold tau_r = Q_r(p_hat | Y>0, Cal1, b).
    2. Estimate activation rate p_act = P(p_hat >= tau_r | Y>0, Cal2, b).
    3. Exact single-budget Stage-2 level: alpha_2 = 1 - min(1, (1 - alpha) / p_act)
       (NO Bonferroni union bound loss!).
    4. Calibrate |y - mu_pos| (or log1p CQR) on Cal2 activated positives {Y>0, p >= tau_r}.
    5. Select r* minimizing zero-day wasted width on Cal2 zeros (zero test leakage!).
    """
    N, T_cal = y_cal.shape
    t_mid = max(2, T_cal // 2)
    lo = np.zeros_like(y_te)
    hi = np.zeros_like(y_te)

    # Precompute log1p transforms if logcqr
    if score_type == "logcqr":
        yc_l = np.log1p(np.maximum(y_cal, 0.0))
        lc_l = np.log1p(np.maximum(ql_c, 0.0))
        hc_l = np.log1p(np.maximum(qh_c, 0.0))
        lt_l = np.log1p(np.maximum(ql_t, 0.0))
        ht_l = np.log1p(np.maximum(qh_t, 0.0))
        sc_cal = np.maximum(lc_l - yc_l, yc_l - hc_l)
    else:
        sc_cal = np.abs(y_cal - mu_pos_cal)

    for b in range(len(PI0_LABELS)):
        ic = np.flatnonzero(bin_idx == b)
        if not len(ic):
            continue
        yc1, pc1 = y_cal[ic, :t_mid], p_cal[ic, :t_mid]
        yc2, pc2 = y_cal[ic, t_mid:], p_cal[ic, t_mid:]
        sc2 = sc_cal[ic, t_mid:]
        pos1 = yc1 > 0.0
        pos2 = yc2 > 0.0
        zer2 = yc2 == 0.0
        # Fallback to global pool if stratum is ultra-tiny
        if pos1.sum() < 15 or pos2.sum() < 15:
            yc1_g, pc1_g = y_cal[:, :t_mid], p_cal[:, :t_mid]
            yc2_g, pc2_g = y_cal[:, t_mid:], p_cal[:, t_mid:]
            p1_vals = pc1_g[yc1_g > 0.0]
            sc2_pos_src, pc2_pos_src = sc_cal[:, t_mid:][yc2_g > 0.0], pc2_g[yc2_g > 0.0]
        else:
            p1_vals = pc1[pos1]
            sc2_pos_src, pc2_pos_src = sc2[pos2], pc2[pos2]

        best_wz = float("inf")
        best_tau = 0.0
        best_q = 0.0
        for r in r_grid:
            if r == 0.0:
                tau = -1.0
            else:
                tau = float(np.quantile(p1_vals, r))
            act2_p = pc2_pos_src >= tau
            p_act = float(act2_p.mean()) if len(act2_p) else 0.0
            if p_act < (1.0 - a_nom) and r > 0.0:
                continue
            if act2_p.sum() < 5:
                continue
            a2 = 1.0 - min(1.0, (1.0 - a_nom) / max(p_act, 1e-12))
            q = conformal_quantile(sc2_pos_src[act2_p], 1.0 - a2)
            # Zero-day wasted width on Cal2 zeros in stratum b
            if zer2.any():
                act2_z = pc2[zer2] >= tau
                if act2_z.any():
                    if score_type == "logcqr":
                        l2 = np.expm1(np.maximum(0.0, lc_l[ic, t_mid:][zer2][act2_z] - q))
                        h2 = np.maximum(l2, np.expm1(np.maximum(0.0, hc_l[ic, t_mid:][zer2][act2_z] + q)))
                        wz_val = float((h2 - l2).sum() / zer2.sum())
                    else:
                        mp2 = mu_pos_cal[ic, t_mid:][zer2][act2_z]
                        l2 = np.maximum(0.0, mp2 - q)
                        h2 = np.maximum(l2, mp2 + q)
                        wz_val = float((h2 - l2).sum() / zer2.sum())
                else:
                    wz_val = 0.0
            else:
                wz_val = 0.0
            if wz_val < best_wz:
                best_wz, best_tau, best_q = wz_val, tau, q

        act_t = p_te[ic] >= best_tau
        if score_type == "logcqr":
            lt_b = np.expm1(np.maximum(0.0, lt_l[ic] - best_q))
            ht_b = np.maximum(lt_b, np.expm1(np.maximum(0.0, ht_l[ic] + best_q)))
        else:
            mp_t = mu_pos_te[ic]
            lt_b = np.maximum(0.0, mp_t - best_q)
            ht_b = np.maximum(lt_b, mp_t + best_q)
        lo[ic] = np.where(act_t, lt_b, 1.0)
        hi[ic] = np.where(act_t, ht_b, 0.0)
    return lo, hi


# ---------------------------------------------------------------------------
# Fixed online Event-Clock continuous runner (fixes DtACI-Env feedback!)
# ---------------------------------------------------------------------------

def run_online_fixed_continuous(
    y_cal: np.ndarray, p_cal: np.ndarray, lm_cal: np.ndarray, ls_cal: np.ndarray,
    y_te: np.ndarray, p_te: np.ndarray, lm_te: np.ndarray, ls_te: np.ndarray,
    bin_idx: np.ndarray, method: str, alpha: float = 0.10, gamma: float = 0.05,
    max_pos_buf: int = 500, as_envelope: bool = False,
) -> dict:
    w_cal = continuous_np_weight(p_cal, "w_zero")
    w_te = continuous_np_weight(p_te, "w_zero")
    rs_cal = w_cal * lognormal_pdf(y_cal, lm_cal, ls_cal)
    rs_te = w_te * lognormal_pdf(y_te, lm_te, ls_te)
    pos_cal = y_cal > 0.0
    N, T_te = y_te.shape
    groups = sorted(set(bin_idx.tolist()))

    lo = np.zeros_like(y_te)
    hi = np.zeros_like(y_te)
    cov_mat = np.zeros_like(y_te)
    step_means = []
    n_zero_thr = 0
    n_inf_hits = 0
    n_steps = 0
    final_alphas = []
    stratum_stats = []

    for g in groups:
        it = np.flatnonzero(bin_idx == g)
        vals = rs_cal[it][pos_cal[it]]
        if len(vals) < 5:
            vals = rs_cal[pos_cal]
        buf = SortedBuffer(vals, max_len=max_pos_buf)

        # For DtACI in Env mode, track envelope upper-bound score directly!
        def env_score_fn(lm_a, ls_a, w_a, y_a):
            """Smallest thr such that y <= exp(u* + delta(thr)), computed cleanly in log-space."""
            u_s = lm_a - ls_a ** 2
            lmax = -lm_a + 0.5 * ls_a ** 2 - np.log(ls_a * math.sqrt(2.0 * math.pi))
            # If y <= exp(u*), any valid thr <= w * f(mode) covers y -> score = w * exp(lmax)
            # Else delta_req = log(y) - u*, log_thr = log(w) + lmax - delta_req^2 / (2*sig^2)
            ly = np.log(np.maximum(y_a, 1e-12))
            d_req = np.maximum(ly - u_s, 0.0)
            return w_a * np.exp(np.clip(lmax - (d_req ** 2) / (2.0 * ls_a ** 2), -690.0, 690.0))

        es_cal = env_score_fn(lm_cal[it], ls_cal[it], w_cal[it], y_cal[it])[pos_cal[it]] if as_envelope else vals
        if as_envelope and len(es_cal) < 5:
            es_cal = env_score_fn(lm_cal, ls_cal, w_cal, y_cal)[pos_cal]
        buf_use = SortedBuffer(es_cal, max_len=max_pos_buf) if (method == "ec_dtaci_exact" and as_envelope) else buf

        if method == "static":
            k = max(0, int(math.floor((len(vals) + 1) * alpha)))
            thr = 0.0 if k == 0 else float(np.partition(vals, min(k - 1, len(vals) - 1))[min(k - 1, len(vals) - 1)])
            l_t, h_t, act_t = lognormal_np_superlevel_interval(lm_te[it], ls_te[it], w_te[it], thr)
            if as_envelope:
                lo[it] = 0.0; hi[it] = np.where(act_t, h_t, 0.0)
                cov_mat[it] = (y_te[it] <= hi[it]).astype(np.float64)
            else:
                lo[it] = l_t; hi[it] = h_t
                cov_mat[it] = ((hi[it] >= lo[it]) & (y_te[it] >= lo[it]) & (y_te[it] <= hi[it])).astype(np.float64)
            g_steps = []
            for t in range(T_te):
                pm = y_te[it, t] > 0
                if pm.any():
                    sv = float(cov_mat[it[pm], t].mean())
                    step_means.append(sv); g_steps.append(sv)
            final_alphas.append(alpha)
            gp = y_te[it] > 0
            stratum_stats.append({
                "stratum": PI0_LABELS[g], "n_pos": int(gp.sum()), "T_plus": len(g_steps),
                "bound": (1.0 + gamma) / (gamma * max(len(g_steps), 1)),
                "event_cov": float(cov_mat[it][gp].mean()) if gp.any() else np.nan,
                "step_cov": float(np.mean(g_steps)) if g_steps else np.nan,
            })
            continue

        gammas = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.20], dtype=np.float64)
        K_exp = len(gammas)
        a_exps = np.full(K_exp, alpha, dtype=np.float64)
        w_exps = np.ones(K_exp, dtype=np.float64) / K_exp
        eta_dt = math.sqrt(math.log(K_exp) / max(T_te, 50))
        sig_dt = 1.0 / 200.0

        r_vals = -np.log(np.maximum(es_cal if as_envelope else vals, 1e-300))
        r_buf = SortedBuffer(r_vals, max_len=max_pos_buf)
        r_scale = max(float(np.quantile(r_vals, 0.95) - np.quantile(r_vals, 0.05)), 0.5)
        kp_pid, ki_pid = 0.05 * r_scale, 0.02 * r_scale
        err_sum_pid, last_e_pid = 0.0, 0.0
        alpha_t = float(alpha)
        g_steps = []

        for t in range(T_te):
            n_steps += 1
            if method == "ec_pid_exact":
                q_base = r_buf.lower_quantile(min(max(1.0 - alpha, 0.0), 1.0)) if len(r_buf) else 0.0
                q_t = q_base + kp_pid * last_e_pid + ki_pid * err_sum_pid
                thr = 0.0 if q_t > 690.0 else (float("inf") if q_t < -690.0 else math.exp(-q_t))
                if thr <= 0.0:
                    n_zero_thr += 1
                l_t, h_t, act_t = lognormal_np_superlevel_exact(lm_te[it, t], ls_te[it, t], w_te[it, t], thr)
            else:
                a_eff = float(np.dot(w_exps, a_exps)) if method == "ec_dtaci_exact" else alpha_t
                if a_eff <= 0.0:
                    n_zero_thr += 1
                    thr = max(buf_use.lower_quantile(0.005), 1e-12) if (method == "ec_aci_stab" and len(buf_use)) else 0.0
                elif a_eff >= 1.0:
                    n_inf_hits += 1
                    thr = float("inf")
                else:
                    k_i = int(math.floor((len(buf_use) + 1) * a_eff))
                    if k_i <= 0:
                        n_zero_thr += 1
                        thr = max(buf_use.lower_quantile(0.005), 1e-12) if method == "ec_aci_stab" else 0.0
                    else:
                        thr = buf_use.sorted[min(k_i - 1, len(buf_use) - 1)]

                if method in ("ec_aci_exact", "ec_dtaci_exact"):
                    l_t, h_t, act_t = lognormal_np_superlevel_exact(lm_te[it, t], ls_te[it, t], w_te[it, t], thr)
                else:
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
                    if thr <= 0.0:
                        cov_arr = np.ones(len(pos_now), dtype=bool)
                    elif not np.isfinite(thr):
                        cov_arr = np.zeros(len(pos_now), dtype=bool)
                    elif as_envelope:
                        cov_arr = y_te[ii, t] <= hi[ii, t]
                    else:
                        cov_arr = rs_te[ii, t] >= thr
                elif as_envelope:
                    cov_arr = y_te[ii, t] <= hi[ii, t]
                else:
                    cov_arr = (hi[ii, t] >= lo[ii, t]) & (y_te[ii, t] >= lo[ii, t]) & (y_te[ii, t] <= hi[ii, t])
                cov_mat[ii, t] = cov_arr.astype(np.float64)
                me = float(1.0 - cov_arr.astype(np.float64).mean())
                step_means.append(1.0 - me); g_steps.append(1.0 - me)

                if method == "ec_pid_exact":
                    err_sum_pid += (me - alpha)
                    last_e_pid = me - alpha
                    sc_now = env_score_fn(lm_te[ii, t], ls_te[ii, t], w_te[ii, t], y_te[ii, t]) if as_envelope else rs_te[ii, t]
                    for sv in sc_now:
                        r_buf.append(-math.log(max(float(sv), 1e-300)))
                elif method == "ec_dtaci_exact":
                    s_arr = env_score_fn(lm_te[ii, t], ls_te[ii, t], w_te[ii, t], y_te[ii, t]) if as_envelope else rs_te[ii, t]
                    n_b = len(buf_use)
                    u_mean = float(np.mean([bisect.bisect_left(buf_use.sorted, float(sv)) / max(n_b + 1, 1) for sv in s_arr]))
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
                            tk = 0.0 if k_i <= 0 else buf_use.sorted[min(k_i - 1, n_b - 1)]
                            ek = float((s_arr < tk).mean())
                        a_exps[k_e] = ak + gammas[k_e] * (alpha - ek)
                    for sv in s_arr:
                        buf_use.append(float(sv))
                elif method == "ec_aci_exact":
                    alpha_t = alpha_t + gamma * (alpha - me)
                    for jj in ii:
                        buf_use.append(float(rs_te[jj, t]))
                elif method == "ec_aci_stab":
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha - me), -gamma, 1.0 + gamma))
                    for jj in ii:
                        buf_use.append(float(rs_te[jj, t]))
                else:  # cal_aci (uses stabilized floor & clip — explicitly documented!)
                    cov_v = np.where(y_now == 0.0, 1.0, 0.0)
                    cov_v[pos_now] = cov_arr.astype(np.float64)
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha - float((1.0 - cov_v).mean())), -gamma, 1.0 + gamma))
                    for jj in ii:
                        buf_use.append(float(rs_te[jj, t]))
            elif method == "cal_aci":
                alpha_t = float(np.clip(alpha_t + gamma * alpha, -gamma, 1.0 + gamma))

        final_alphas.append(float("nan") if method == "ec_pid_exact" else (float(np.dot(w_exps, a_exps)) if method == "ec_dtaci_exact" else alpha_t))
        gp = y_te[it] > 0
        stratum_stats.append({
            "stratum": PI0_LABELS[g], "n_pos": int(gp.sum()), "T_plus": len(g_steps),
            "bound": (1.0 + gamma) / (gamma * max(len(g_steps), 1)),
            "event_cov": float(cov_mat[it][gp].mean()) if gp.any() else np.nan,
            "step_cov": float(np.mean(g_steps)) if g_steps else np.nan,
        })

    z_m = y_te == 0.0
    p_m = y_te > 0.0
    w_arr = np.where(hi >= lo, hi - lo, 0.0)
    wf = np.isfinite(w_arr)
    return {
        "cov_pos_event": float(cov_mat[p_m].mean()) if p_m.any() else np.nan,
        "cov_pos_step": float(np.mean(step_means)) if step_means else np.nan,
        "w_zero_fin": float(w_arr[z_m & wf].mean()) if (z_m & wf).any() else np.nan,
        "inf_frac_zero": float((~wf[z_m]).mean()) if z_m.any() else 0.0,
        "far_zero": float(((hi >= lo) & (hi > 0.0))[z_m].mean()) if z_m.any() else np.nan,
        "zero_thr_rate": n_zero_thr / max(n_steps, 1),
        "final_alpha_mean": float(np.nanmean(final_alphas)) if method != "ec_pid_exact" else np.nan,
        "stratum_stats": stratum_stats,
        "cov_mat": cov_mat,
        "lo": lo, "hi": hi,
    }


def lognormal_crps(y: np.ndarray, mu: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Exact closed-form CRPS for LogNormal(mu, sig^2) (Baran & Lerch 2015)."""
    ys = np.maximum(y, 1e-12)
    z = (np.log(ys) - mu) / sig
    ex = np.exp(np.clip(mu + 0.5 * sig ** 2, -30.0, 30.0))
    return ys * (2.0 * norm.cdf(z) - 1.0) - 2.0 * ex * (norm.cdf(z - sig) + norm.cdf(sig / math.sqrt(2.0)) - 1.0)


# ---------------------------------------------------------------------------
# Main Round 2 suite
# ---------------------------------------------------------------------------

def run_main_rev2():
    datasets = load_all_datasets(include_optional=True)
    alpha_grid = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
    np_grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
    seeds = (42, 123, 2026)

    rows_main = []
    rows_boot = []
    rows_tsb = []
    rows_online = []
    rows_rain_strata = []
    rows_calib = []

    for Y, cfg in datasets:
        name = cfg["name"]
        N, T = Y.shape
        is_disc = bool(cfg["is_discrete"])
        t_start = max(max(cfg["lags"]), max(cfg["windows"]))
        t_tr_end = max(t_start + 12, int(T * 0.50))
        t_cal_end = max(t_tr_end + 8, int(T * 0.75))
        y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
        y_flat = y_te.reshape(-1)
        T_te = y_te.shape[1]
        zrs = (Y[:, :t_cal_end] == 0).mean(axis=1)
        bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
        prim_mask = np.ones((N, T_te), dtype=bool)
        if "day_hours" in cfg:
            hrs = np.arange(t_cal_end, T) % 24
            prim_mask = np.broadcast_to(np.isin(hrs, cfg["day_hours"])[None, :], (N, T_te)).copy()
        blk_len = 3 if cfg["freq"] == "monthly" else (24 if cfg["freq"] == "hourly" else 14)

        # Minor #4: TSB PosOnly-Pi0-SplitCP
        b_tsb = fit_predict_tsb_hurdle(Y, t_tr_end=t_tr_end, horizon=1, is_discrete=is_disc, k_exact=12)
        pt_c, pt_t = b_tsb["p_hat"][:, t_tr_end:t_cal_end], b_tsb["p_hat"][:, t_cal_end:]
        zt_tsb = conformal_quantile(pt_c[y_cal == 0.0], 0.99) if (y_cal == 0.0).any() else 1.0
        hzt_tsb = (pt_t <= zt_tsb).reshape(-1)
        lp_t, hp_t = posonly_splitcp(y_cal, b_tsb["mu_marg"][:, t_tr_end:t_cal_end], y_te, b_tsb["mu_marg"][:, t_cal_end:], 0.10, bin_idx=bin_idx)
        arr_t = compute_interval_arrays(y_flat, lp_t.reshape(-1), hp_t.reshape(-1), alpha=0.10, has_zero_atom=hzt_tsb)
        hi_mask = np.zeros((N, T_te), dtype=bool); hi_mask[bin_idx == (len(PI0_LABELS) - 1), :] = True
        pm_hi = (hi_mask & (y_te > 0)).reshape(-1)
        rows_tsb.append({
            "dataset": name,
            "cov_pos_all": float(arr_t["covered"][y_flat > 0].mean()),
            "cov_pos_hi": float(arr_t["covered"][pm_hi].mean()) if pm_hi.any() else np.nan,
        })
        print(f"\n[{name}] TSB PosOnly-Pi0-SplitCP hi={rows_tsb[-1]['cov_pos_hi']:.3f} all={rows_tsb[-1]['cov_pos_all']:.3f}", flush=True)

        # Evaluate GBDT, DLinear, PatchTST (3 seeds each)
        for bb in ("GBDT", "DLinear", "PatchTST"):
            boot_store: dict[str, dict[int, list[dict[str, np.ndarray]]]] = {
                m: {} for m in [
                    "PerSeries-SplitCP-1S", "PosOnly-Pi0-SplitCP", "PosOnly-Pi0-LogCQR",
                    "Li2026-Opt-Abs", "Li2026-Opt-LogCQR", "TwoStage-Naive-Half",
                    "PureDensity-Pi0", "NP-Hurdle-Wz-Env",
                ]
            }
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
                p_c, p_t = base["p_hat"][:, t_tr_end:t_cal_end], base["p_hat"][:, t_cal_end:]
                mu_c, mu_t = base["mu_marg"][:, t_tr_end:t_cal_end], base["mu_marg"][:, t_cal_end:]
                lm_c, lm_t = base["lmu"][:, t_tr_end:t_cal_end], base["lmu"][:, t_cal_end:]
                ls_c, ls_t = base["lsig"][:, t_tr_end:t_cal_end], base["lsig"][:, t_cal_end:]
                # Conditional positive mean E[Y|Y>0, X] for Li2026-Opt-Abs
                mup_c = np.exp(np.clip(lm_c + 0.5 * ls_c ** 2, -20.0, 15.0))
                mup_t = np.exp(np.clip(lm_t + 0.5 * ls_t ** 2, -20.0, 15.0))
                z_thr = conformal_quantile(p_c[y_cal == 0.0], 0.99) if (y_cal == 0.0).any() else 1.0
                hz_te = (p_t <= z_thr).reshape(-1)

                # 3.11: Continuous positive-event PIT & CRPS calibration (GBDT seed=42)
                if not is_disc and bb == "GBDT" and sd == 42:
                    pm_c = y_te > 0.0
                    yp, lmp, lsp = y_te[pm_c], lm_t[pm_c], ls_t[pm_c]
                    pit = norm.cdf((np.log(np.maximum(yp, 1e-12)) - lmp) / lsp)
                    crps = lognormal_crps(yp, lmp, lsp)
                    rows_calib.append({
                        "dataset": name, "n_pos": int(pm_c.sum()),
                        "pit_mean": float(pit.mean()), "pit_std": float(pit.std()),
                        "pit_out_90": float(((pit < 0.05) | (pit > 0.95)).mean()),
                        "crps_pos": float(crps.mean()), "mean_y_pos": float(yp.mean()),
                    })

                if bb == "GBDT":
                    for bm in boot_store:
                        boot_store[bm][sd] = []

                def rec(method: str, a_nom: float, arr_1d: dict[str, np.ndarray]):
                    zm = (prim_mask & (y_te == 0.0)).reshape(-1)
                    pm = (prim_mask & (y_te > 0.0)).reshape(-1)
                    mm = prim_mask.reshape(-1)
                    rows_main.append({
                        "dataset": name, "backbone": bb, "seed": sd, "method": method, "alpha_nom": a_nom,
                        "cov_pos": float(arr_1d["covered"][pm].mean()),
                        "w_all": float(arr_1d["width"][mm].mean()),
                        "w_zero": float(arr_1d["width"][zm].mean()),
                        "w_pos": float(arr_1d["width"][pm].mean()),
                        "far_zero": float(arr_1d["far_zero"][zm].mean()),
                        "winkler_all": float(arr_1d["winkler"][mm].mean()),
                        "nv_cost_49": float(arr_1d["nv49"][mm].mean()),
                    })
                    if bb == "GBDT" and method in boot_store:
                        zm2 = prim_mask & (y_te == 0.0)
                        pm2 = prim_mask & (y_te > 0.0)
                        boot_store[method][sd].append({
                            "scz": zm2.sum(axis=1).astype(np.float64),
                            "scp": pm2.sum(axis=1).astype(np.float64),
                            "scovp": (arr_1d["covered"].reshape(N, T_te) * pm2).sum(axis=1),
                            "swz": (arr_1d["width"].reshape(N, T_te) * zm2).sum(axis=1),
                            "sfz": (arr_1d["far_zero"].reshape(N, T_te) * zm2).sum(axis=1),
                            "tcz": zm2.sum(axis=0).astype(np.float64),
                            "tcp": pm2.sum(axis=0).astype(np.float64),
                            "tcovp": (arr_1d["covered"].reshape(N, T_te) * pm2).sum(axis=0),
                            "twz": (arr_1d["width"].reshape(N, T_te) * zm2).sum(axis=0),
                            "tfz": (arr_1d["far_zero"].reshape(N, T_te) * zm2).sum(axis=0),
                        })

                for a_nom in alpha_grid:
                    # Marginal SplitCP-1S
                    hi_ps = np.zeros_like(y_te)
                    for i in range(N):
                        hi_ps[i] = np.maximum(0.0, mu_t[i] + conformal_quantile(y_cal[i] - mu_c[i], 1.0 - a_nom))
                    rec("PerSeries-SplitCP-1S", a_nom, compute_interval_arrays(y_flat, np.zeros_like(y_flat), hi_ps.reshape(-1), alpha=0.10))

                    # PosOnly-Pi0-SplitCP
                    lp, hp = posonly_splitcp(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx=bin_idx)
                    rec("PosOnly-Pi0-SplitCP", a_nom, compute_interval_arrays(y_flat, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te))

                    tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                    lql_c, lqh_c = base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end]
                    lql_t, lqh_t = base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:]
                    pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                    pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]

                    # PosOnly-Pi0-LogCQR
                    ll, hl = posonly_cqr_pi0(y_cal, lql_c, lqh_c, y_te, lql_t, lqh_t, a_nom, bin_idx, log_scale=True)
                    rec("PosOnly-Pi0-LogCQR", a_nom, compute_interval_arrays(y_flat, ll.reshape(-1), hl.reshape(-1), alpha=0.10, has_zero_atom=hz_te))

                    # N1: Li2026-Opt-Abs & Li2026-Opt-LogCQR (single-budget optimal allocation!)
                    la, ha = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="abs")
                    rec("Li2026-Opt-Abs", a_nom, compute_interval_arrays(y_flat, la.reshape(-1), ha.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                    lo_, ho_ = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="logcqr")
                    rec("Li2026-Opt-LogCQR", a_nom, compute_interval_arrays(y_flat, lo_.reshape(-1), ho_.reshape(-1), alpha=0.10, has_zero_atom=hz_te))

                    # Old alpha/2 naive split honestly renamed TwoStage-Naive-Half
                    ln, hn = li2026_twostage_pi0(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom, bin_idx)
                    rec("TwoStage-Naive-Half", a_nom, compute_interval_arrays(y_flat, ln.reshape(-1), hn.reshape(-1), alpha=0.10, has_zero_atom=hz_te))

                if is_disc:
                    fp_c, fp_t = extract_fplus_slice(base, N, t_tr_end, t_cal_end), extract_fplus_slice(base, N, t_cal_end, T)
                    sc_wz_c, sc_wz_t = np_scores_discrete(p_c, fp_c, "w_zero"), np_scores_discrete(p_t, fp_t, "w_zero")
                    sc_fp_c, sc_fp_t = np_scores_discrete(p_c, fp_c, "f_plus"), np_scores_discrete(p_t, fp_t, "f_plus")
                    for a_nom in np_grid:
                        inc_f = run_np_discrete_static(y_cal, sc_fp_c, sc_fp_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                        rec("PureDensity-Pi0", a_nom, compute_discrete_set_arrays(y_flat, inc_f.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=False))
                        inc_w = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                        rec("NP-Hurdle-Wz-Env", a_nom, compute_discrete_set_arrays(y_flat, inc_w.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True))
                        rec("NP-Hurdle-Wz-Set", a_nom, compute_discrete_set_arrays(y_flat, inc_w.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=False))
                else:
                    for a_nom in np_grid:
                        l, h, hz = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="f_plus", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=False)
                        rec("PureDensity-Pi0", a_nom, compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1)))
                        l, h, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=True)
                        rec("NP-Hurdle-Wz-Env", a_nom, compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10))
                        l, h, hz = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=False)
                        rec("NP-Hurdle-Wz-Set", a_nom, compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1)))

                # Fixed online comparison on continuous datasets (RainDaily strata + SolarHourly Set/Env DtACI fix!)
                if bb == "GBDT" and sd == 42 and not is_disc:
                    modes = [("Set", False), ("Env", True)] if name == "SolarHourly" else [("Set", False)]
                    for mlbl, as_env in modes:
                        for om in ["static", "cal_aci", "ec_aci_exact", "ec_aci_stab", "ec_dtaci_exact", "ec_pid_exact"]:
                            out = run_online_fixed_continuous(
                                y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t,
                                bin_idx, method=om, alpha=0.10, gamma=0.05, max_pos_buf=500, as_envelope=as_env,
                            )
                            w_arr = np.where(out["hi"] >= out["lo"], out["hi"] - out["lo"], 0.0)
                            wf = np.isfinite(w_arr)
                            dm_z = prim_mask & (y_te == 0.0)
                            rows_online.append({
                                "setting": f"{name}-{mlbl}", "method": om,
                                "cov_pos_event": out["cov_pos_event"], "cov_pos_step": out["cov_pos_step"],
                                "w_zero_fin": float(w_arr[dm_z & wf].mean()) if (dm_z & wf).any() else np.nan,
                                "inf_frac_zero": out["inf_frac_zero"],
                                "zero_thr_rate": out["zero_thr_rate"],
                                "final_alpha_mean": out["final_alpha_mean"],
                            })
                            if name == "RainDaily" and om in ("ec_aci_exact", "ec_aci_stab"):
                                for ss in out["stratum_stats"]:
                                    rows_rain_strata.append({"dataset": name, "method": om, **ss})
                            if name == "SolarHourly" and mlbl == "Set" and om in ("ec_aci_exact", "ec_aci_stab"):
                                for ss in out["stratum_stats"]:
                                    rows_rain_strata.append({"dataset": "SolarHourly-Set", "method": om, **ss})
                            if name == "SolarHourly":
                                print(f"  Solar-{mlbl} {om:15s} ev={out['cov_pos_event']:.3f} st={out['cov_pos_step']:.3f} inf={100*out['inf_frac_zero']:.1f}% zthr={100*out['zero_thr_rate']:.1f}% a={out['final_alpha_mean']}", flush=True)

                print(f"  [{name} {bb} s={sd}] {time.time()-t0:.1f}s", flush=True)

            # 3-seed paired bootstrap (GBDT only — matches Table 4!)
            if bb == "GBDT":
                rng = np.random.default_rng(42)
                n_boot = 1000
                for bmode in ("cluster_3seed", "block_3seed"):
                    if bmode == "cluster_3seed":
                        idx_b = rng.integers(0, N, size=(n_boot, N))
                        def curve(mn):
                            na = len(boot_store[mn][seeds[0]])
                            cp_p, wz_p, fz_p = np.zeros(na), np.zeros(na), np.zeros(na)
                            cp_b, wz_b, fz_b = np.zeros((n_boot, na)), np.zeros((n_boot, na)), np.zeros((n_boot, na))
                            for ai in range(na):
                                cz = sum(boot_store[mn][s][ai]["scz"] for s in seeds)
                                cp = sum(boot_store[mn][s][ai]["scp"] for s in seeds)
                                vp = sum(boot_store[mn][s][ai]["scovp"] for s in seeds)
                                wz = sum(boot_store[mn][s][ai]["swz"] for s in seeds)
                                fz = sum(boot_store[mn][s][ai]["sfz"] for s in seeds)
                                cp_p[ai] = vp.sum() / max(cp.sum(), 1e-12)
                                wz_p[ai] = wz.sum() / max(cz.sum(), 1e-12)
                                fz_p[ai] = fz.sum() / max(cz.sum(), 1e-12)
                                cp_b[:, ai] = vp[idx_b].sum(axis=1) / np.maximum(cp[idx_b].sum(axis=1), 1e-12)
                                wz_b[:, ai] = wz[idx_b].sum(axis=1) / np.maximum(cz[idx_b].sum(axis=1), 1e-12)
                                fz_b[:, ai] = fz[idx_b].sum(axis=1) / np.maximum(cz[idx_b].sum(axis=1), 1e-12)
                            return cp_p, wz_p, fz_p, cp_b, wz_b, fz_b
                    else:
                        n_blk = max(1, int(math.ceil(T_te / blk_len)))
                        starts = rng.integers(0, max(1, T_te - blk_len + 1), size=(n_boot, n_blk))
                        idx_t = (starts[:, :, None] + np.arange(blk_len)[None, None, :]).reshape(n_boot, -1)[:, :T_te]
                        def curve(mn):
                            na = len(boot_store[mn][seeds[0]])
                            cp_p, wz_p, fz_p = np.zeros(na), np.zeros(na), np.zeros(na)
                            cp_b, wz_b, fz_b = np.zeros((n_boot, na)), np.zeros((n_boot, na)), np.zeros((n_boot, na))
                            for ai in range(na):
                                cz = sum(boot_store[mn][s][ai]["tcz"] for s in seeds)
                                cp = sum(boot_store[mn][s][ai]["tcp"] for s in seeds)
                                vp = sum(boot_store[mn][s][ai]["tcovp"] for s in seeds)
                                wz = sum(boot_store[mn][s][ai]["twz"] for s in seeds)
                                fz = sum(boot_store[mn][s][ai]["tfz"] for s in seeds)
                                cp_p[ai] = vp.sum() / max(cp.sum(), 1e-12)
                                wz_p[ai] = wz.sum() / max(cz.sum(), 1e-12)
                                fz_p[ai] = fz.sum() / max(cz.sum(), 1e-12)
                                cp_b[:, ai] = vp[idx_t].sum(axis=1) / np.maximum(cp[idx_t].sum(axis=1), 1e-12)
                                wz_b[:, ai] = wz[idx_t].sum(axis=1) / np.maximum(cz[idx_t].sum(axis=1), 1e-12)
                                fz_b[:, ai] = fz[idx_t].sum(axis=1) / np.maximum(cz[idx_t].sum(axis=1), 1e-12)
                            return cp_p, wz_p, fz_p, cp_b, wz_b, fz_b

                    ocp, owz, ofz, ocpb, owzb, ofzb = curve("NP-Hurdle-Wz-Env")
                    ow_pt, of_pt, o_br = interp_total_at_cov(ocp, owz, ofz, 0.90)
                    ow_v = np.zeros(n_boot); of_v = np.zeros(n_boot)
                    for j in range(n_boot):
                        ow_v[j], of_v[j], _ = interp_total_at_cov(ocpb[j], owzb[j], ofzb[j], 0.90)

                    for bn in ["PerSeries-SplitCP-1S", "PosOnly-Pi0-SplitCP", "PosOnly-Pi0-LogCQR",
                               "Li2026-Opt-Abs", "Li2026-Opt-LogCQR", "TwoStage-Naive-Half", "PureDensity-Pi0"]:
                        bcp, bwz, bfz, bcpb, bwzb, bfzb = curve(bn)
                        bw_pt, bf_pt, b_br = interp_total_at_cov(bcp, bwz, bfz, 0.90)
                        bw_v = np.zeros(n_boot); bf_v = np.zeros(n_boot)
                        b_br_cnt = 0
                        for j in range(n_boot):
                            bw_v[j], bf_v[j], brj = interp_total_at_cov(bcpb[j], bwzb[j], bfzb[j], 0.90)
                            b_br_cnt += int(brj)
                        dw = ow_v - bw_v; df_ = of_v - bf_v
                        rows_boot.append({
                            "dataset": name, "boot_type": bmode, "baseline": bn,
                            "ours_br": o_br, "base_br": b_br, "base_br_frac": b_br_cnt / n_boot,
                            "ours_wz": ow_pt, "base_wz": bw_pt,
                            "delta_wz": ow_pt - bw_pt,
                            "delta_wz_lo": float(np.quantile(dw, 0.025)),
                            "delta_wz_hi": float(np.quantile(dw, 0.975)),
                            "delta_far": of_pt - bf_pt,
                            "delta_far_lo": float(np.quantile(df_, 0.025)),
                            "delta_far_hi": float(np.quantile(df_, 0.975)),
                        })
                        if name == "USGSQuakes" and bn in ("Li2026-Opt-Abs", "Li2026-Opt-LogCQR", "TwoStage-Naive-Half", "PureDensity-Pi0") and bmode == "cluster_3seed":
                            qs = np.quantile(dw, [0.0, 0.025, 0.5, 0.975, 1.0])
                            print(f"  [Diag USGS {bn}] br_frac={b_br_cnt/n_boot:.3f} dw_q={np.round(qs, 3)}", flush=True)

        pd.DataFrame(rows_main).to_csv(os.path.join(OUT_DIR, "li2026_opt_and_secondary.csv"), index=False)
        pd.DataFrame(rows_boot).to_csv(os.path.join(OUT_DIR, "rev2_bootstrap_3seed.csv"), index=False)
        pd.DataFrame(rows_tsb).to_csv(os.path.join(OUT_DIR, "rev2_tsb_posonly.csv"), index=False)
        pd.DataFrame(rows_online).to_csv(os.path.join(OUT_DIR, "rev2_online_ec_fixed.csv"), index=False)
        pd.DataFrame(rows_rain_strata).to_csv(os.path.join(OUT_DIR, "rev2_strata_tplus.csv"), index=False)
        pd.DataFrame(rows_calib).to_csv(os.path.join(OUT_DIR, "rev2_continuous_calib.csv"), index=False)

    # Fix 3.2 & 3.3: RainDaily dry-day threshold sensitivity (<0.1 raw, <0.2, <0.5, <1.0 mm)
    print("\n=== [RainDaily] Fixed dry-day threshold sensitivity ===", flush=True)
    Y_raw, cfg = load_rain_daily()
    N, T = Y_raw.shape
    t_start = max(max(cfg["lags"]), max(cfg["windows"]))
    t_tr_end = max(t_start + 12, int(T * 0.50))
    t_cal_end = max(t_tr_end + 8, int(T * 0.75))
    r_rows = []
    for lbl, cut in [("<0.1", 0.0), ("<0.2", 0.1999), ("<0.5", 0.4999), ("<1.0", 0.9999)]:
        Y = Y_raw.copy() if cut == 0.0 else np.where(Y_raw < cut, 0.0, Y_raw)
        yc, yt = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
        zrs = (Y[:, :t_cal_end] == 0).mean(axis=1)
        b_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
        base = fit_predict_gbdt_full(
            Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
            include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=False,
            k_exact=12, seed=42, max_train_rows=180000, fit_all_quantiles=True,
        )
        p_c, p_t = base["p_hat"][:, t_tr_end:t_cal_end], base["p_hat"][:, t_cal_end:]
        lm_c, lm_t = base["lmu"][:, t_tr_end:t_cal_end], base["lmu"][:, t_cal_end:]
        ls_c, ls_t = base["lsig"][:, t_tr_end:t_cal_end], base["lsig"][:, t_cal_end:]
        mu_c, mu_t = base["mu_marg"][:, t_tr_end:t_cal_end], base["mu_marg"][:, t_cal_end:]
        mup_c = np.exp(np.clip(lm_c + 0.5 * ls_c ** 2, -20.0, 15.0))
        mup_t = np.exp(np.clip(lm_t + 0.5 * ls_t ** 2, -20.0, 15.0))
        zt = conformal_quantile(p_c[yc == 0], 0.99); hzt = (p_t <= zt).reshape(-1); yf = yt.reshape(-1)
        rr = {"threshold_mm": lbl, "test_zero_rate": float((yt == 0).mean())}
        for mn in ["SplitCP-1S", "PosOnly-Pi0-LogCQR", "Li2026-Opt-LogCQR", "NP-Hurdle-Wz-Env"]:
            grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25] if mn.startswith("NP") else [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
            cps, wzs, fzs = [], [], []
            for a_nom in grid:
                if mn == "SplitCP-1S":
                    hp = np.zeros_like(yt)
                    for i in range(N):
                        hp[i] = np.maximum(0.0, mu_t[i] + conformal_quantile(yc[i] - mu_c[i], 1.0 - a_nom))
                    arr = compute_interval_arrays(yf, np.zeros_like(yf), hp.reshape(-1), alpha=0.10)
                elif mn == "PosOnly-Pi0-LogCQR":
                    tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                    lp, hp = posonly_cqr_pi0(yc, base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end],
                                             yt, base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:], a_nom, b_idx, log_scale=True)
                    arr = compute_interval_arrays(yf, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hzt)
                elif mn == "Li2026-Opt-LogCQR":
                    tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                    lp, hp = li2026_opt_pi0(yc, p_c, mup_c, base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end],
                                            yt, p_t, mup_t, base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:], a_nom, b_idx, score_type="logcqr")
                    arr = compute_interval_arrays(yf, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hzt)
                else:
                    l, h, _ = run_np_continuous_static(yc, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=True)
                    arr = compute_interval_arrays(yf, l.reshape(-1), h.reshape(-1), alpha=0.10)
                pm = yf > 0; zm = yf == 0
                cps.append(float(arr["covered"][pm].mean())); wzs.append(float(arr["width"][zm].mean())); fzs.append(float(arr["far_zero"][zm].mean()))
            wz, _, _ = interp_total_at_cov(np.array(cps), np.array(wzs), np.array(fzs), 0.90)
            rr[f"{mn}_wz"] = wz
        r_rows.append(rr)
        print(f"  {lbl}mm z_te={rr['test_zero_rate']:.3f} SplitCP={rr['SplitCP-1S_wz']:.3f} PosLog={rr['PosOnly-Pi0-LogCQR_wz']:.3f} LiOpt={rr['Li2026-Opt-LogCQR_wz']:.3f} NP-Env={rr['NP-Hurdle-Wz-Env_wz']:.3f}", flush=True)
    pd.DataFrame(r_rows).to_csv(os.path.join(OUT_DIR, "rev2_rain_thresholds.csv"), index=False)
    print("\n[REV2 EXPERIMENTS COMPLETE]", flush=True)


if __name__ == "__main__":
    run_main_rev2()
