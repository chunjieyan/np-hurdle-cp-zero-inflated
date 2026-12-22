"""Round 6 GBDT dense-grid sweep, SolarHourly Table 8 daytime audit,
untruncated static NP ablation, and USGSQuakes stratified Naive-Half draws.

Addresses Neurocomputing Round 6 review items:
- N1 (GBDT): Dense alpha-grid sweep (matching Table 4: step 0.005 baselines,
             step 0.01 NP) for Tables 3 & 5 -> n1_gbdt_dense_sweep.csv
- N6:        Nominal alpha=0.10 uninterpolated metrics come directly from
             alpha_nom == 0.10 in n1_gbdt_dense_sweep.csv
- N2:        SolarHourly Table 8 exact daytime-only Inf%, ZeroThr%, and
             W_Zero(fin.) across all 6 online methods x {Set, Env}
             -> n2_solar_online_daytime.csv
- N5:        Untruncated (NO 3.5*sigma cap) static NP-Pi0-Hurdle-W0-{Env,Set}
             on RainDaily & SolarHourly (GBDT 3-seed) -> n5_untruncated_static.csv
- 4.1:       USGSQuakes stratified NP-Pi0 vs TwoStage-Naive-Half cluster
             bootstrap draws (full vs bracketed-only CI) -> r41_usgs_strat_nh_*.
"""
from __future__ import annotations
import bisect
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

from phase2_runner import load_all_datasets, extract_fplus_slice, PI0_BINS, PI0_LABELS
from phase2_models import fit_predict_gbdt_full
from phase2_conformal import (
    SortedBuffer, conformal_quantile, conformal_lower_quantile,
    compute_interval_arrays, compute_discrete_set_arrays,
    np_scores_discrete, lognormal_pdf, continuous_np_weight,
    lognormal_np_superlevel_interval,
    run_np_discrete_static, run_np_continuous_static,
)
from rev1_experiments import (
    lognormal_np_superlevel_exact, posonly_splitcp, posonly_cqr_pi0, li2026_twostage_pi0,
)
from rev2_experiments import li2026_opt_pi0, run_online_fixed_continuous
from rev3_experiments import zero_mask
from rev4_fast_gbdt import interp_pareto_adj

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev6")
os.makedirs(OUT_DIR, exist_ok=True)


def run_np_continuous_untrunc(
    y_cal, p_cal, lm_cal, ls_cal, p_te, lm_te, ls_te,
    alpha=0.10, strat_cal=None, strat_te=None, as_envelope=True,
):
    w_c = continuous_np_weight(p_cal, "w_zero")
    w_t = continuous_np_weight(p_te, "w_zero")
    rs_c = w_c * lognormal_pdf(y_cal, lm_cal, ls_cal)
    pos_c = y_cal > 0.0
    N = p_te.shape[0]
    if strat_cal is None:
        groups, gc_, gt_ = [0], np.zeros(y_cal.shape[0], dtype=np.int32), np.zeros(N, dtype=np.int32)
    else:
        groups = sorted(set(strat_cal.tolist()) | set(strat_te.tolist()))
        gc_, gt_ = strat_cal, strat_te
    lo = np.zeros_like(p_te)
    hi = np.zeros_like(p_te)
    z_thr = conformal_quantile(p_cal[y_cal == 0.0], 0.99) if (y_cal == 0.0).any() else 1.0
    hz = (p_te <= z_thr) if not as_envelope else None
    for g in groups:
        ic = np.flatnonzero(gc_ == g)
        it = np.flatnonzero(gt_ == g)
        if not len(it):
            continue
        vals = rs_c[ic][pos_c[ic]]
        if len(vals) < 10:
            vals = rs_c[pos_c]
        thr = conformal_lower_quantile(vals, alpha)
        l_g, h_g, act_g = lognormal_np_superlevel_exact(lm_te[it], ls_te[it], w_t[it], thr)
        if as_envelope:
            lo[it] = 0.0
            hi[it] = np.where(act_g, h_g, 0.0)
        else:
            lo[it] = l_g
            hi[it] = h_g
    return lo, hi, hz


def solar_online_daytime_audit(y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t, bin_idx, prim_mask):
    """Exact mirror of rev2_experiments.run_online_fixed_continuous, adding daytime-only
    Inf% and ZeroThr% alongside all-hour values so Table 8 columns share one convention."""
    day_step = prim_mask[0]  # SolarHourly day mask depends strictly on hour t % 24
    rows = []
    for mlbl, as_env in [("Set", False), ("Env", True)]:
        for om in ["static", "cal_aci", "ec_aci_exact", "ec_aci_stab", "ec_dtaci_exact", "ec_pid_exact"]:
            out = run_online_fixed_continuous(
                y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t,
                bin_idx, method=om, alpha=0.10, gamma=0.05, max_pos_buf=500, as_envelope=as_env,
            )
            w_arr = np.where(out["hi"] >= out["lo"], out["hi"] - out["lo"], 0.0)
            wf = np.isfinite(w_arr)
            zm_all = y_te == 0.0
            zm_day = prim_mask & zm_all

            # Recompute daytime-only ZeroThr% via minimal replay of alpha/thr flag per step
            # (or direct comparison of hi==inf/hi>0 on exact methods? For Stab floor, replay directly.)
            zt_day = np.nan
            if om == "static":
                zt_day = 0.0
            else:
                zt_day = replay_solar_zerothr_day(
                    y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t,
                    bin_idx, day_step, method=om, alpha=0.10, gamma=0.05, max_pos_buf=500, as_envelope=as_env,
                )

            rows.append({
                "setting": f"SolarHourly-{mlbl}",
                "method": om,
                "cov_pos_event": float(out["cov_pos_event"]),
                "cov_pos_step": float(out["cov_pos_step"]),
                "w_zero_fin_day": float(w_arr[zm_day & wf].mean()) if (zm_day & wf).any() else np.nan,
                "w_zero_fin_all": float(w_arr[zm_all & wf].mean()) if (zm_all & wf).any() else np.nan,
                "inf_frac_day": float((~wf[zm_day]).mean()) if zm_day.any() else 0.0,
                "inf_frac_all": float((~wf[zm_all]).mean()) if zm_all.any() else 0.0,
                "zero_thr_day": float(zt_day),
                "zero_thr_all": float(out["zero_thr_rate"]),
                "final_alpha_mean": float(out["final_alpha_mean"]) if np.isfinite(out["final_alpha_mean"]) else np.nan,
            })
            print(
                f"  [N2 Solar-{mlbl} {om:14s}] ev={out['cov_pos_event']:.3f} st={out['cov_pos_step']:.3f} "
                f"wz_d={rows[-1]['w_zero_fin_day']:.2f} inf_d={100*rows[-1]['inf_frac_day']:.1f}% "
                f"(all={100*rows[-1]['inf_frac_all']:.1f}%) zt_d={100*zt_day:.1f}% (all={100*out['zero_thr_rate']:.1f}%)",
                flush=True,
            )
    return rows


def replay_solar_zerothr_day(
    y_cal, p_cal, lm_cal, ls_cal, y_te, p_te, lm_te, ls_te,
    bin_idx, day_step, method, alpha=0.10, gamma=0.05, max_pos_buf=500, as_envelope=False,
):
    """Exact copy of run_online_fixed_continuous threshold-trigger counter restricted to daytime steps."""
    w_cal = continuous_np_weight(p_cal, "w_zero")
    w_te = continuous_np_weight(p_te, "w_zero")
    rs_cal = w_cal * lognormal_pdf(y_cal, lm_cal, ls_cal)
    rs_te = w_te * lognormal_pdf(y_te, lm_te, ls_te)
    pos_cal = y_cal > 0.0
    T_te = y_te.shape[1]
    n_zt_day, n_st_day = 0, 0

    def env_score_fn(lm_a, ls_a, w_a, y_a):
        u_s = lm_a - ls_a ** 2
        lmax = -lm_a + 0.5 * ls_a ** 2 - np.log(ls_a * math.sqrt(2.0 * math.pi))
        ly = np.log(np.maximum(y_a, 1e-12))
        d_req = np.maximum(ly - u_s, 0.0)
        return w_a * np.exp(np.clip(lmax - (d_req ** 2) / (2.0 * ls_a ** 2), -690.0, 690.0))

    for g in sorted(set(bin_idx.tolist())):
        it = np.flatnonzero(bin_idx == g)
        vals = rs_cal[it][pos_cal[it]]
        if len(vals) < 5:
            vals = rs_cal[pos_cal]
        buf = SortedBuffer(vals, max_len=max_pos_buf)
        es_cal = env_score_fn(lm_cal[it], ls_cal[it], w_cal[it], y_cal[it])[pos_cal[it]] if as_envelope else vals
        if as_envelope and len(es_cal) < 5:
            es_cal = env_score_fn(lm_cal, ls_cal, w_cal, y_cal)[pos_cal]
        buf_use = SortedBuffer(es_cal, max_len=max_pos_buf) if (method == "ec_dtaci_exact" and as_envelope) else buf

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

        for t in range(T_te):
            is_d = bool(day_step[t])
            if is_d:
                n_st_day += 1
            if method == "ec_pid_exact":
                q_base = r_buf.lower_quantile(min(max(1.0 - alpha, 0.0), 1.0)) if len(r_buf) else 0.0
                q_t = q_base + kp_pid * last_e_pid + ki_pid * err_sum_pid
                thr = 0.0 if q_t > 690.0 else (float("inf") if q_t < -690.0 else math.exp(-q_t))
                if thr <= 0.0 and is_d:
                    n_zt_day += 1
                l_t, h_t, act_t = lognormal_np_superlevel_exact(lm_te[it, t], ls_te[it, t], w_te[it, t], thr)
            else:
                a_eff = float(np.dot(w_exps, a_exps)) if method == "ec_dtaci_exact" else alpha_t
                if a_eff <= 0.0:
                    if is_d:
                        n_zt_day += 1
                    thr = max(buf_use.lower_quantile(0.005), 1e-12) if (method == "ec_aci_stab" and len(buf_use)) else 0.0
                elif a_eff >= 1.0:
                    thr = float("inf")
                else:
                    k_i = int(math.floor((len(buf_use) + 1) * a_eff))
                    if k_i <= 0:
                        if is_d:
                            n_zt_day += 1
                        thr = max(buf_use.lower_quantile(0.005), 1e-12) if method == "ec_aci_stab" else 0.0
                    else:
                        thr = buf_use.sorted[min(k_i - 1, len(buf_use) - 1)]
                l_t, h_t, act_t = (lognormal_np_superlevel_exact if method in ("ec_aci_exact", "ec_dtaci_exact") else lognormal_np_superlevel_interval)(
                    lm_te[it, t], ls_te[it, t], w_te[it, t], thr
                )
            lo_v, hi_v = (np.zeros_like(h_t), np.where(act_t, h_t, 0.0)) if as_envelope else (l_t, h_t)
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
                        cov_arr = y_te[ii, t] <= hi_v[pos_now]
                    else:
                        cov_arr = rs_te[ii, t] >= thr
                elif as_envelope:
                    cov_arr = y_te[ii, t] <= hi_v[pos_now]
                else:
                    cov_arr = (hi_v[pos_now] >= lo_v[pos_now]) & (y_te[ii, t] >= lo_v[pos_now]) & (y_te[ii, t] <= hi_v[pos_now])
                me = float(1.0 - cov_arr.astype(np.float64).mean())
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
                else:
                    cov_v = np.where(y_now == 0.0, 1.0, 0.0)
                    cov_v[pos_now] = cov_arr.astype(np.float64)
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha - float((1.0 - cov_v).mean())), -gamma, 1.0 + gamma))
                    for jj in ii:
                        buf_use.append(float(rs_te[jj, t]))
            elif method == "cal_aci":
                alpha_t = float(np.clip(alpha_t + gamma * alpha, -gamma, 1.0 + gamma))
    return n_zt_day / max(n_st_day, 1)


def main():
    t_all = time.time()
    dense_bl = [0.005, 0.01, 0.015] + [round(0.02 + 0.005 * j, 3) for j in range(27)]  # 30 pts
    dense_np = [round(0.02 + 0.01 * j, 2) for j in range(24)]  # 24 pts
    seeds = (42, 123, 2026)

    rows_n1 = []
    rows_n2 = []
    rows_n5 = []

    for Y, cfg in load_all_datasets():
        name = cfg["name"]
        N, T = Y.shape
        is_disc = bool(cfg["is_discrete"])
        t_start = max(max(cfg["lags"]), max(cfg["windows"]))
        t_tr_end = max(t_start + 12, int(T * 0.50))
        t_cal_end = max(t_tr_end + 8, int(T * 0.75))
        y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
        y_flat = y_te.reshape(-1)
        T_te = y_te.shape[1]
        zrs = zero_mask(Y[:, :t_cal_end]).mean(axis=1)
        bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
        prim_mask = np.ones((N, T_te), dtype=bool)
        if "day_hours" in cfg:
            hrs = np.arange(t_cal_end, T) % 24
            prim_mask = np.broadcast_to(np.isin(hrs, cfg["day_hours"])[None, :], (N, T_te)).copy()
        zm2 = prim_mask & zero_mask(y_te)
        pm2 = prim_mask & (y_te > 0.0)
        zm_m, pm_m, mm_m = zm2.reshape(-1), pm2.reshape(-1), prim_mask.reshape(-1)

        def rec(sd, meth, a_nom, arr):
            rows_n1.append({
                "dataset": name, "backbone": "GBDT", "seed": sd, "method": meth, "alpha_nom": a_nom,
                "cov_pos": float(arr["covered"][pm_m].mean()),
                "w_all": float(arr["width"][mm_m].mean()),
                "w_zero": float(arr["width"][zm_m].mean()),
                "w_pos": float(arr["width"][pm_m].mean()),
                "far_zero": float(arr["far_zero"][zm_m].mean()),
                "winkler_all": float(arr["winkler"][mm_m].mean()),
                "nv_cost_49": float(arr["nv49"][mm_m].mean()),
            })

        usgs_store = {"NP": {s: [] for s in seeds}, "NH": {s: [] for s in seeds}} if name == "USGSQuakes" else None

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
            z_thr = conformal_quantile(p_c[zero_mask(y_cal)], 0.99) if zero_mask(y_cal).any() else 1.0
            hz_te = (p_t <= z_thr).reshape(-1)

            if name == "SolarHourly" and sd == 42:
                rows_n2.extend(solar_online_daytime_audit(y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t, bin_idx, prim_mask))

            # Baselines on dense_bl
            for a_nom in dense_bl:
                tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                lql_c, lqh_c = base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end]
                lql_t, lqh_t = base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:]
                pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]

                # PerSeries-SplitCP-1S
                hp1 = np.zeros_like(y_te)
                for i in range(N):
                    hp1[i] = np.maximum(0.0, mu_t[i] + conformal_quantile(y_cal[i] - mu_c[i], 1.0 - a_nom))
                rec(sd, "PerSeries-SplitCP-1S", a_nom, compute_interval_arrays(y_flat, np.zeros_like(y_flat), hp1.reshape(-1), alpha=0.10))

                lp, hp = posonly_splitcp(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx=bin_idx)
                rec(sd, "PosOnly-Pi0-SplitCP", a_nom, compute_interval_arrays(y_flat, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                ll, hl = posonly_cqr_pi0(y_cal, lql_c, lqh_c, y_te, lql_t, lqh_t, a_nom, bin_idx, log_scale=True)
                rec(sd, "PosOnly-Pi0-LogCQR", a_nom, compute_interval_arrays(y_flat, ll.reshape(-1), hl.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                la, ha = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="abs")
                rec(sd, "Li2026-Opt-Abs", a_nom, compute_interval_arrays(y_flat, la.reshape(-1), ha.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                lo_, ho_ = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="logcqr")
                rec(sd, "Li2026-Opt-LogCQR", a_nom, compute_interval_arrays(y_flat, lo_.reshape(-1), ho_.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                ln, hn = li2026_twostage_pi0(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom, bin_idx)
                an = compute_interval_arrays(y_flat, ln.reshape(-1), hn.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                rec(sd, "TwoStage-Naive-Half", a_nom, an)
                if usgs_store is not None:
                    usgs_store["NH"][sd].append({
                        "scz": zm2.sum(axis=1).astype(float), "scp": pm2.sum(axis=1).astype(float),
                        "scovp": (an["covered"].reshape(N, T_te) * pm2).sum(axis=1),
                        "swz": (an["width"].reshape(N, T_te) * zm2).sum(axis=1),
                    })

            # NP methods on dense_np
            if is_disc:
                fp_c = extract_fplus_slice(base, N, t_tr_end, t_cal_end)
                fp_t = extract_fplus_slice(base, N, t_cal_end, T)
                sc_wz_c = np_scores_discrete(p_c, fp_c, "w_zero")
                sc_wz_t = np_scores_discrete(p_t, fp_t, "w_zero")
                sc_fp_c = np_scores_discrete(p_c, fp_c, "f_plus")
                sc_fp_t = np_scores_discrete(p_t, fp_t, "f_plus")
                ym = base["y_max_grid"]
                for a_nom in dense_np:
                    inc_f = run_np_discrete_static(y_cal, sc_fp_c, sc_fp_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                    rec(sd, "PureDensity-Pi0", a_nom, compute_discrete_set_arrays(y_flat, inc_f.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=False))
                    inc_s = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                    as_ = compute_discrete_set_arrays(y_flat, inc_s.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=True)
                    rec(sd, "NP-Pi0-Hurdle-Wz-Env", a_nom, as_)
                    if usgs_store is not None:
                        usgs_store["NP"][sd].append({
                            "scz": zm2.sum(axis=1).astype(float), "scp": pm2.sum(axis=1).astype(float),
                            "scovp": (as_["covered"].reshape(N, T_te) * pm2).sum(axis=1),
                            "swz": (as_["width"].reshape(N, T_te) * zm2).sum(axis=1),
                        })
                    inc_u = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                    rec(sd, "NP-Hurdle-Wz-Env", a_nom, compute_discrete_set_arrays(y_flat, inc_u.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=True))
                    rec(sd, "NP-Hurdle-Wz-Set", a_nom, compute_discrete_set_arrays(y_flat, inc_u.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=False))
                del fp_c, fp_t, sc_wz_c, sc_wz_t, sc_fp_c, sc_fp_t
            else:
                for a_nom in dense_np:
                    l, h, hz = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="f_plus", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=False)
                    rec(sd, "PureDensity-Pi0", a_nom, compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1)))
                    ls_, hs_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                    rec(sd, "NP-Pi0-Hurdle-Wz-Env", a_nom, compute_interval_arrays(y_flat, ls_.reshape(-1), hs_.reshape(-1), alpha=0.10))
                    lu_, hu_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=True)
                    rec(sd, "NP-Hurdle-Wz-Env", a_nom, compute_interval_arrays(y_flat, lu_.reshape(-1), hu_.reshape(-1), alpha=0.10))
                    lus, hus, hzus = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=False)
                    rec(sd, "NP-Hurdle-Wz-Set", a_nom, compute_interval_arrays(y_flat, lus.reshape(-1), hus.reshape(-1), alpha=0.10, has_zero_atom=hzus.reshape(-1)))

                    # N5: Untruncated static ablation (NO 3.5*sigma cap!)
                    for md, ae in [("Env", True), ("Set", False)]:
                        lx, hx, hzx = run_np_continuous_untrunc(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx, as_envelope=ae)
                        wx = np.where(hx >= lx, hx - lx, 0.0)
                        wfx = np.isfinite(wx)
                        if ae:
                            covx = ((hx >= lx) & (y_te >= lx) & (y_te <= hx)).astype(np.float64)
                        else:
                            covx = (((hx >= lx) & (y_te >= lx) & (y_te <= hx)) | ((hzx | (hx < lx)) & (y_te == 0.0))).astype(np.float64)
                        # Check exact cap-free coverage using score check when inf not triggered:
                        rows_n5.append({
                            "dataset": name, "seed": sd, "mode": md, "alpha_nom": a_nom,
                            "cov_pos": float(covx[pm2].mean()),
                            "w_zero_fin": float(wx[zm2 & wfx].mean()) if (zm2 & wfx).any() else np.nan,
                            "inf_frac_zero": float((~wfx[zm2]).mean()) if zm2.any() else 0.0,
                            "far_zero": float(((hx >= lx) & (hx > 0.0))[zm2].mean()) if zm2.any() else 0.0,
                        })

            del base
            gc.collect()
            print(f"  [{name} GBDT s={sd}] {time.time()-t0:.1f}s", flush=True)

        # 4.1: Save USGSQuakes stratified NP vs TwoStage-Naive-Half cluster bootstrap draws
        if usgs_store is not None:
            rng_u = np.random.default_rng(42)
            idx_u = rng_u.integers(0, N, size=(1000, N))

            def curve_u(mn):
                na = len(usgs_store[mn][seeds[0]])
                cp_p, wz_p = np.zeros(na), np.zeros(na)
                cp_b, wz_b = np.zeros((1000, na)), np.zeros((1000, na))
                for ai in range(na):
                    cz = sum(usgs_store[mn][s][ai]["scz"] for s in seeds)
                    cp = sum(usgs_store[mn][s][ai]["scp"] for s in seeds)
                    vp = sum(usgs_store[mn][s][ai]["scovp"] for s in seeds)
                    wz = sum(usgs_store[mn][s][ai]["swz"] for s in seeds)
                    cp_p[ai] = vp.sum() / cp.sum()
                    wz_p[ai] = wz.sum() / cz.sum()
                    cp_b[:, ai] = vp[idx_u].sum(axis=1) / np.maximum(cp[idx_u].sum(axis=1), 1e-12)
                    wz_b[:, ai] = wz[idx_u].sum(axis=1) / np.maximum(cz[idx_u].sum(axis=1), 1e-12)
                return cp_p, wz_p, cp_b, wz_b

            ocp, owz, ocpb, owzb = curve_u("NP")
            bcp, bwz, bcpb, bwzb = curve_u("NH")
            ow_pt, _, _ = interp_pareto_adj(ocp, owz, target=0.90)
            bw_pt, _, _ = interp_pareto_adj(bcp, bwz, target=0.90)
            dw_all, b_br = [], []
            for j in range(1000):
                ow_j, _, _ = interp_pareto_adj(ocpb[j], owzb[j], target=0.90)
                bw_j, _, br_j = interp_pareto_adj(bcpb[j], bwzb[j], target=0.90)
                dw_all.append(ow_j - bw_j)
                b_br.append(bool(br_j))
            dw_all = np.asarray(dw_all, dtype=float)
            b_br = np.asarray(b_br, dtype=bool)
            dw_br = dw_all[b_br]
            dw_un = dw_all[~b_br]
            np.savez(os.path.join(OUT_DIR, "r41_usgs_strat_nh_draws.npz"), dw_all=dw_all, b_br=b_br, pt=ow_pt - bw_pt)
            summ = {
                "pt": float(ow_pt - bw_pt),
                "n_br": int(b_br.sum()),
                "n_unbr": int((~b_br).sum()),
                "all_lo": float(np.quantile(dw_all, 0.025)),
                "all_hi": float(np.quantile(dw_all, 0.975)),
                "br_lo": float(np.quantile(dw_br, 0.025)),
                "br_hi": float(np.quantile(dw_br, 0.975)),
                "unbr_min": float(dw_un.min()) if len(dw_un) else np.nan,
                "unbr_max": float(dw_un.max()) if len(dw_un) else np.nan,
                "n_neg_br": int((dw_br < 0).sum()),
            }
            pd.DataFrame([summ]).to_csv(os.path.join(OUT_DIR, "r41_usgs_strat_nh_summary.csv"), index=False)
            print(f"  [4.1 USGS Strat NH] {summ}", flush=True)

        pd.DataFrame(rows_n1).to_csv(os.path.join(OUT_DIR, "n1_gbdt_dense_sweep.csv"), index=False)
        if rows_n2:
            pd.DataFrame(rows_n2).to_csv(os.path.join(OUT_DIR, "n2_solar_online_daytime.csv"), index=False)
        if rows_n5:
            pd.DataFrame(rows_n5).to_csv(os.path.join(OUT_DIR, "n5_untruncated_static.csv"), index=False)

    print(f"\nALL REV6 GBDT DENSE CHECKS DONE in {time.time()-t_all:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
