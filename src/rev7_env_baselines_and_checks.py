"""Round 7 Experiments:
- N3: Equal-output ([0, U] envelope / one-sided upper bound) baseline comparison
      on RainDaily and SolarHourly (GBDT, 3 seeds, dense alpha grid), directly
      testing whether NP-Pi0-Hurdle-W0-Env wins against Env / 1S versions of
      PosOnly-SplitCP, PosOnly-LogCQR, Li2026-Opt-LogCQR, TwoStage-Naive-Half,
      and PureDensity-Pi0!
- 4.2: Exact 3.5*sigma cap activation rate and FAR_Zero at matched alpha=0.24
       on SolarHourly (and alpha=0.10 on RainDaily), fixing mixed-alpha FAR.
- 4.1: Forensic check of why TwoStage-Naive-Half beats Li2026-Opt-LogCQR on
       USGSQuakes (compare selected r*, alpha_1/alpha_2, cal-fold activation
       rates, and test coverage per stratum at alpha=0.10 across 3 seeds).
"""
from __future__ import annotations
import gc
import math
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
sys.path.insert(0, os.path.dirname(__file__))

from phase2_runner import load_all_datasets, PI0_BINS, PI0_LABELS
from phase2_models import fit_predict_gbdt_full
from phase2_conformal import (
    conformal_quantile, conformal_lower_quantile,
    compute_interval_arrays, lognormal_pdf, continuous_np_weight,
    run_np_continuous_static,
)
from rev1_experiments import posonly_cqr_pi0, li2026_twostage_pi0, lognormal_np_superlevel_exact
from rev2_experiments import li2026_opt_pi0
from rev3_experiments import zero_mask
from rev4_fast_gbdt import interp_pareto_adj

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev7")
os.makedirs(OUT_DIR, exist_ok=True)


def posonly_splitcp_1s_pi0(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx):
    """One-sided upper bound [0, max(0, mu + q)] calibrated on Y>0 within each pi0 bin."""
    pm = y_cal > 0.0
    hi = np.zeros_like(y_te)
    sc = y_cal - mu_c
    for b in range(len(PI0_LABELS)):
        ic = np.flatnonzero(bin_idx == b)
        if not len(ic):
            continue
        pb = pm[ic]
        qb = conformal_quantile(sc[ic][pb], 1.0 - a_nom) if pb.sum() >= 5 else conformal_quantile(sc[pm], 1.0 - a_nom)
        hi[ic] = np.maximum(0.0, mu_t[ic] + qb)
    return np.zeros_like(y_te), hi


def posonly_logcqr_1s_pi0(y_cal, qh_c, y_te, qh_t, a_nom, bin_idx):
    """One-sided upper LogCQR [0, expm1(max(0, log1p(q_hi) + q))] calibrated on Y>0."""
    pm = y_cal > 0.0
    yc = np.log1p(np.maximum(y_cal, 0.0))
    hc = np.log1p(np.maximum(qh_c, 0.0))
    ht = np.log1p(np.maximum(qh_t, 0.0))
    sc = yc - hc
    hi = np.zeros_like(y_te)
    for b in range(len(PI0_LABELS)):
        ic = np.flatnonzero(bin_idx == b)
        if not len(ic):
            continue
        pb = pm[ic]
        qb = conformal_quantile(sc[ic][pb], 1.0 - a_nom) if pb.sum() >= 5 else conformal_quantile(sc[pm], 1.0 - a_nom)
        hi[ic] = np.expm1(np.maximum(0.0, ht[ic] + qb))
    return np.zeros_like(y_te), hi


def li2026_opt_logcqr_1s_pi0(
    y_cal, p_cal, qh_c, y_te, p_te, qh_t, a_nom, bin_idx,
    r_grid=(0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50),
):
    """Single-budget two-fold Li2026 using ONE-SIDED upper LogCQR [0, U] (no wasted lower tail!)."""
    N, T_cal = y_cal.shape
    t_mid = max(2, T_cal // 2)
    yc_l = np.log1p(np.maximum(y_cal, 0.0))
    hc_l = np.log1p(np.maximum(qh_c, 0.0))
    ht_l = np.log1p(np.maximum(qh_t, 0.0))
    sc_cal = yc_l - hc_l
    hi = np.zeros_like(y_te)
    for b in range(len(PI0_LABELS)):
        ic = np.flatnonzero(bin_idx == b)
        if not len(ic):
            continue
        yc1, pc1 = y_cal[ic, :t_mid], p_cal[ic, :t_mid]
        yc2, pc2 = y_cal[ic, t_mid:], p_cal[ic, t_mid:]
        sc2 = sc_cal[ic, t_mid:]
        pos1, pos2, zer2 = yc1 > 0.0, yc2 > 0.0, yc2 == 0.0
        if pos1.sum() < 15 or pos2.sum() < 15:
            p1v = p_cal[:, :t_mid][y_cal[:, :t_mid] > 0.0]
            sc2p, pc2p = sc_cal[:, t_mid:][y_cal[:, t_mid:] > 0.0], p_cal[:, t_mid:][y_cal[:, t_mid:] > 0.0]
        else:
            p1v = pc1[pos1]
            sc2p, pc2p = sc2[pos2], pc2[pos2]
        best = (float("inf"), -1.0, 0.0)
        for r in r_grid:
            tau = -1.0 if r == 0.0 else float(np.quantile(p1v, r))
            act2_p = pc2p >= tau
            p_act = float(act2_p.mean()) if len(act2_p) else 0.0
            if (p_act < (1.0 - a_nom) and r > 0.0) or act2_p.sum() < 5:
                continue
            a2 = 1.0 - min(1.0, (1.0 - a_nom) / max(p_act, 1e-12))
            q = conformal_quantile(sc2p[act2_p], 1.0 - a2)
            act2_z = pc2[zer2] >= tau if zer2.any() else np.zeros(0, dtype=bool)
            if act2_z.any():
                h2 = np.expm1(np.maximum(0.0, hc_l[ic, t_mid:][zer2][act2_z] + q))
                wz = float(h2.sum() / zer2.sum())
            else:
                wz = 0.0
            if wz < best[0]:
                best = (wz, tau, q)
        ht_b = np.expm1(np.maximum(0.0, ht_l[ic] + best[2]))
        hi[ic] = np.where(p_te[ic] >= best[1], ht_b, 0.0)
    return np.zeros_like(y_te), hi


def twostage_naive_half_1s_pi0(y_cal, p_cal, qh_c, y_te, p_te, qh_t, a_nom, bin_idx):
    """Bonferroni alpha/2 two-stage baseline with ONE-SIDED upper LogCQR [0, U]."""
    a1, a2 = 0.5 * a_nom, 0.5 * a_nom
    yc_l = np.log1p(np.maximum(y_cal, 0.0))
    hc_l = np.log1p(np.maximum(qh_c, 0.0))
    ht_l = np.log1p(np.maximum(qh_t, 0.0))
    sc_cal = yc_l - hc_l
    hi = np.zeros_like(y_te)
    for b in range(len(PI0_LABELS)):
        ic = np.flatnonzero(bin_idx == b)
        if not len(ic):
            continue
        pb = y_cal[ic] > 0.0
        p_pos = p_cal[ic][pb] if pb.sum() >= 5 else p_cal[y_cal > 0.0]
        tau = 1.0 - conformal_quantile(1.0 - p_pos, 1.0 - a1)
        sc_pos = sc_cal[ic][pb] if pb.sum() >= 5 else sc_cal[y_cal > 0.0]
        q = conformal_quantile(sc_pos, 1.0 - a2)
        ht_b = np.expm1(np.maximum(0.0, ht_l[ic] + q))
        hi[ic] = np.where(p_te[ic] >= tau, ht_b, 0.0)
    return np.zeros_like(y_te), hi


def cap_rate_at_alpha(y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t, bin_idx, prim_mask, alpha_val):
    w_c = continuous_np_weight(p_c, "w_zero")
    w_t = continuous_np_weight(p_t, "w_zero")
    rs_c = w_c * lognormal_pdf(y_cal, lm_c, ls_c)
    pos_c = y_cal > 0.0
    hit = np.zeros_like(p_t, dtype=bool)
    act_m = np.zeros_like(p_t, dtype=bool)
    for g in sorted(set(bin_idx.tolist())):
        ic = np.flatnonzero(bin_idx == g)
        it = np.flatnonzero(bin_idx == g)
        vals = rs_c[ic][pos_c[ic]]
        if len(vals) < 10:
            vals = rs_c[pos_c]
        thr = conformal_lower_quantile(vals, alpha_val)
        if thr <= 0.0:
            hit[it] = True
            act_m[it] = True
            continue
        if not np.isfinite(thr):
            continue
        lte = np.log(max(thr, 1e-300)) - np.log(np.maximum(w_t[it], 1e-12))
        lmax = -lm_t[it] + 0.5 * ls_t[it] ** 2 - np.log(ls_t[it] * math.sqrt(2.0 * math.pi))
        margin = lmax - lte
        act = margin >= 0.0
        delta = ls_t[it] * np.sqrt(np.maximum(2.0 * margin, 0.0))
        act_m[it] = act
        hit[it] = act & (delta > 3.5 * ls_t[it])
    pm = prim_mask & (y_te > 0.0)
    zm = prim_mask & (y_te == 0.0)
    return {
        "alpha": alpha_val,
        "cap_frac_pos": float(hit[pm].mean()),
        "cap_frac_pos_given_act": float(hit[pm & act_m].mean()) if (pm & act_m).any() else np.nan,
        "cap_frac_zero": float(hit[zm].mean()),
        "far_zero": float(act_m[zm].mean()),
    }


def main():
    t_all = time.time()
    dense_bl = [0.005, 0.01, 0.015] + [round(0.02 + 0.005 * j, 3) for j in range(27)]
    dense_np = [round(0.02 + 0.01 * j, 2) for j in range(24)]
    seeds = (42, 123, 2026)

    rows_n3 = []
    rows_42 = []
    rows_41 = []

    for Y, cfg in load_all_datasets():
        name = cfg["name"]
        if name not in ("RainDaily", "SolarHourly", "USGSQuakes"):
            continue
        N, T = Y.shape
        is_disc = bool(cfg["is_discrete"])
        t_start = max(max(cfg["lags"]), max(cfg["windows"]))
        t_tr_end = max(t_start + 12, int(T * 0.50))
        t_cal_end = max(t_tr_end + 8, int(T * 0.75))
        y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
        y_flat = y_te.reshape(-1)
        T_cal, T_te = y_cal.shape[1], y_te.shape[1]
        t_mid = max(2, T_cal // 2)
        zrs = zero_mask(Y[:, :t_cal_end]).mean(axis=1)
        bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
        prim_mask = np.ones((N, T_te), dtype=bool)
        if "day_hours" in cfg:
            hrs = np.arange(t_cal_end, T) % 24
            prim_mask = np.broadcast_to(np.isin(hrs, cfg["day_hours"])[None, :], (N, T_te)).copy()
        zm_m = (prim_mask & zero_mask(y_te)).reshape(-1)
        pm_m = (prim_mask & (y_te > 0.0)).reshape(-1)
        mm_m = prim_mask.reshape(-1)

        for sd in seeds:
            t0 = time.time()
            base = fit_predict_gbdt_full(
                Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
                include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=is_disc,
                k_exact=12, seed=sd, max_train_rows=180000, fit_all_quantiles=True,
            )
            p_c, p_t = base["p_hat"][:, t_tr_end:t_cal_end], base["p_hat"][:, t_cal_end:]
            mu_c, mu_t = base["mu_marg"][:, t_tr_end:t_cal_end], base["mu_marg"][:, t_cal_end:]
            lm_c, lm_t = base["lmu"][:, t_tr_end:t_cal_end], base["lmu"][:, t_cal_end:]
            ls_c, ls_t = base["lsig"][:, t_tr_end:t_cal_end], base["lsig"][:, t_cal_end:]
            mup_c = np.exp(np.clip(lm_c + 0.5 * ls_c ** 2, -20.0, 15.0))
            mup_t = np.exp(np.clip(lm_t + 0.5 * ls_t ** 2, -20.0, 15.0))

            # 4.1: Forensic USGSQuakes r* vs Naive-Half at alpha=0.10
            if name == "USGSQuakes":
                a_nom = 0.10
                pql_c, pqh_c = base["pqlo_90"][:, t_tr_end:t_cal_end], base["pqhi_90"][:, t_tr_end:t_cal_end]
                pql_t, pqh_t = base["pqlo_90"][:, t_cal_end:], base["pqhi_90"][:, t_cal_end:]
                yc_l = np.log1p(np.maximum(y_cal, 0.0))
                lc_l, hc_l = np.log1p(np.maximum(pql_c, 0.0)), np.log1p(np.maximum(pqh_c, 0.0))
                lt_l, ht_l = np.log1p(np.maximum(pql_t, 0.0)), np.log1p(np.maximum(pqh_t, 0.0))
                sc_cal = np.maximum(lc_l - yc_l, yc_l - hc_l)
                for b, bl in enumerate(PI0_LABELS):
                    ic = np.flatnonzero(bin_idx == b)
                    yc1, pc1 = y_cal[ic, :t_mid], p_c[ic, :t_mid]
                    yc2, pc2 = y_cal[ic, t_mid:], p_c[ic, t_mid:]
                    sc2 = sc_cal[ic, t_mid:]
                    pos1, pos2, zer2 = yc1 > 0, yc2 > 0, yc2 == 0
                    p1v = pc1[pos1]
                    sc2p, pc2p = sc2[pos2], pc2[pos2]
                    best = (float("inf"), 0.0, -1.0, 0.0, 1.0, 0.10)
                    for r in (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
                        tau = -1.0 if r == 0.0 else float(np.quantile(p1v, r))
                        act2_p = pc2p >= tau
                        p_act = float(act2_p.mean())
                        if (p_act < (1.0 - a_nom) and r > 0.0) or act2_p.sum() < 5:
                            continue
                        a2 = 1.0 - min(1.0, (1.0 - a_nom) / max(p_act, 1e-12))
                        q = conformal_quantile(sc2p[act2_p], 1.0 - a2)
                        act2_z = pc2[zer2] >= tau
                        if act2_z.any():
                            l2 = np.expm1(np.maximum(0.0, lc_l[ic, t_mid:][zer2][act2_z] - q))
                            h2 = np.maximum(l2, np.expm1(np.maximum(0.0, hc_l[ic, t_mid:][zer2][act2_z] + q)))
                            wz2 = float((h2 - l2).sum() / zer2.sum())
                        else:
                            wz2 = 0.0
                        if wz2 < best[0]:
                            best = (wz2, r, tau, q, p_act, a2)
                    _, r_opt, tau_opt, q_opt, pact_opt, a2_opt = best
                    # Naive-Half on full Cal
                    pb_all = y_cal[ic] > 0
                    tau_nh = 1.0 - conformal_quantile(1.0 - p_c[ic][pb_all], 1.0 - 0.05)
                    q_nh = conformal_quantile(sc_cal[ic][pb_all], 1.0 - 0.05)
                    # Test metrics in stratum b
                    zt = y_te[ic] == 0
                    pt_m = y_te[ic] > 0
                    l_opt = np.expm1(np.maximum(0.0, lt_l[ic] - q_opt))
                    h_opt = np.maximum(l_opt, np.expm1(np.maximum(0.0, ht_l[ic] + q_opt)))
                    a_opt_te = p_t[ic] >= tau_opt
                    wz_opt_te = float((np.where(a_opt_te, h_opt - l_opt, 0.0))[zt].mean())
                    cv_opt_te = float((a_opt_te & (y_te[ic] >= l_opt) & (y_te[ic] <= h_opt))[pt_m].mean())
                    l_nh = np.expm1(np.maximum(0.0, lt_l[ic] - q_nh))
                    h_nh = np.maximum(l_nh, np.expm1(np.maximum(0.0, ht_l[ic] + q_nh)))
                    a_nh_te = p_t[ic] >= tau_nh
                    wz_nh_te = float((np.where(a_nh_te, h_nh - l_nh, 0.0))[zt].mean())
                    cv_nh_te = float((a_nh_te & (y_te[ic] >= l_nh) & (y_te[ic] <= h_nh))[pt_m].mean())
                    rows_41.append({
                        "seed": sd, "stratum": bl, "r_star": r_opt,
                        "tau_opt": tau_opt, "q_opt": q_opt, "a2_opt": a2_opt, "cov_opt": cv_opt_te, "wz_opt": wz_opt_te,
                        "tau_nh": tau_nh, "q_nh": q_nh, "cov_nh": cv_nh_te, "wz_nh": wz_nh_te,
                        "far_opt": float(a_opt_te[zt].mean()), "far_nh": float(a_nh_te[zt].mean()),
                    })
                del base
                gc.collect()
                print(f"  [4.1 USGS s={sd}] {time.time()-t0:.1f}s", flush=True)
                continue

            # 4.2: Exact 3.5*sigma cap rate at alpha=0.10 (RainDaily) and alpha=0.10/0.24 (SolarHourly)
            alphas_c = [0.10, 0.24] if name == "SolarHourly" else [0.10]
            for ac in alphas_c:
                ci = cap_rate_at_alpha(y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t, bin_idx, prim_mask, ac)
                rows_42.append({"dataset": name, "seed": sd, **ci})

            # N3: Equal-output [0, U] Env / 1S baselines vs NP-Pi0-Hurdle-Wz-Env on RainDaily & SolarHourly
            def rec_n3(meth, a_nom, lo_a, hi_a):
                ar = compute_interval_arrays(y_flat, lo_a.reshape(-1), hi_a.reshape(-1), alpha=0.10)
                rows_n3.append({
                    "dataset": name, "seed": sd, "method": meth, "alpha_nom": a_nom,
                    "cov_pos": float(ar["covered"][pm_m].mean()),
                    "w_zero": float(ar["width"][zm_m].mean()),
                    "w_all": float(ar["width"][mm_m].mean()),
                    "far_zero": float(ar["far_zero"][zm_m].mean()),
                    "nv_cost_49": float(ar["nv49"][mm_m].mean()),
                })

            for a_nom in dense_bl:
                tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                lql_c, lqh_c = base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end]
                lql_t, lqh_t = base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:]
                pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]

                # 1. PosOnly-Pi0-SplitCP-1S [0, U]
                l_, h_ = posonly_splitcp_1s_pi0(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx)
                rec_n3("PosOnly-Pi0-SplitCP-1S", a_nom, l_, h_)
                # 2. PosOnly-Pi0-LogCQR-1S [0, U]
                l_, h_ = posonly_logcqr_1s_pi0(y_cal, lqh_c, y_te, lqh_t, a_nom, bin_idx)
                rec_n3("PosOnly-Pi0-LogCQR-1S", a_nom, l_, h_)
                # 3. Li2026-Opt-LogCQR-Env (two-sided q, lower bound zeroed to [0, U] when active)
                l_, h_ = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="logcqr")
                rec_n3("Li2026-Opt-LogCQR-Env", a_nom, np.zeros_like(h_), np.where(h_ >= l_, h_, 0.0))
                # 4. Li2026-Opt-LogCQR-1S (true one-sided upper calibration [0, U])
                l_, h_ = li2026_opt_logcqr_1s_pi0(y_cal, p_c, pqh_c, y_te, p_t, pqh_t, a_nom, bin_idx)
                rec_n3("Li2026-Opt-LogCQR-1S", a_nom, l_, h_)
                # 5. TwoStage-Naive-Half-Env (two-sided q, [0, U] when active)
                l_, h_ = li2026_twostage_pi0(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom, bin_idx)
                rec_n3("TwoStage-Naive-Half-Env", a_nom, np.zeros_like(h_), np.where(h_ >= l_, h_, 0.0))
                # 6. TwoStage-Naive-Half-1S (true one-sided upper calibration [0, U])
                l_, h_ = twostage_naive_half_1s_pi0(y_cal, p_c, pqh_c, y_te, p_t, pqh_t, a_nom, bin_idx)
                rec_n3("TwoStage-Naive-Half-1S", a_nom, l_, h_)

            for a_nom in dense_np:
                # 7. PureDensity-Pi0-Env ([0, U])
                l_, h_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="f_plus", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                rec_n3("PureDensity-Pi0-Env", a_nom, l_, h_)
                # 8. NP-Pi0-Hurdle-Wz-Env (primary [0, U])
                l_, h_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                rec_n3("NP-Pi0-Hurdle-Wz-Env", a_nom, l_, h_)

            del base
            gc.collect()
            print(f"  [N3/4.2 {name} s={sd}] {time.time()-t0:.1f}s", flush=True)

    pd.DataFrame(rows_n3).to_csv(os.path.join(OUT_DIR, "n3_env_baselines_sweep.csv"), index=False)
    pd.DataFrame(rows_42).to_csv(os.path.join(OUT_DIR, "r42_cap_rates_matched.csv"), index=False)
    pd.DataFrame(rows_41).to_csv(os.path.join(OUT_DIR, "r41_usgs_li_vs_nh.csv"), index=False)

    # Print clean summary!
    df3 = pd.DataFrame(rows_n3)
    print("\n=== N3 EQUAL-OUTPUT [0, U] SUMMARY (matched Cov_+ = 0.900, 3-seed GBDT) ===")
    for ds in ("RainDaily", "SolarHourly"):
        print(f"\n--- {ds} ---")
        for m in df3[df3.dataset == ds]["method"].unique():
            s = df3[(df3.dataset == ds) & (df3.method == m)].groupby("alpha_nom", as_index=False)[["cov_pos", "w_zero", "far_zero", "nv_cost_49", "w_all"]].mean().sort_values("alpha_nom").reset_index(drop=True)
            cp = s["cov_pos"].to_numpy()
            best = None
            for i in range(len(s) - 1):
                c0, c1 = cp[i], cp[i + 1]
                if (c0 <= 0.9 <= c1) or (c1 <= 0.9 <= c0):
                    t = 0.0 if abs(c1 - c0) < 1e-12 else (0.9 - c0) / (c1 - c0)
                    r = {c: float((1 - t) * s.loc[i, c] + t * s.loc[i + 1, c]) for c in ["w_zero", "far_zero", "nv_cost_49", "w_all"]}
                    r["a"] = float((1 - t) * s.loc[i, "alpha_nom"] + t * s.loc[i + 1, "alpha_nom"])
                    if best is None or r["w_zero"] < best["w_zero"]:
                        best = r
            if best:
                print(f"  {m:24s} a*={best['a']:.3f}  W0={best['w_zero']:.3f}  WAll={best['w_all']:.3f}  FAR={best['far_zero']:.3f}  NV49={best['nv_cost_49']:.3f}")
            else:
                ic = int(np.argmin(np.abs(cp - 0.9)))
                print(f"  {m:24s} *NO BRACKET* closest cov={cp[ic]:.3f} a={s.loc[ic,'alpha_nom']:.3f} W0={s.loc[ic,'w_zero']:.3f}")

    print("\n=== 4.2 MATCHED ALPHA CAP RATES ===")
    print(pd.DataFrame(rows_42).groupby(["dataset", "alpha"]).mean(numeric_only=True).round(4))

    print("\n=== 4.1 USGSQUAKES Li2026-Opt vs Naive-Half (3-seed mean per stratum, alpha=0.10) ===")
    print(pd.DataFrame(rows_41).groupby("stratum")[["r_star", "a2_opt", "cov_opt", "wz_opt", "cov_nh", "wz_nh", "far_opt", "far_nh", "q_opt", "q_nh"]].mean().round(3))

    print(f"\nALL ROUND 7 CHECKS DONE in {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
