"""Round 5 GBDT dense-grid bootstrap, global bootstrap, SolarHourly invB daytime check,
and static 3.5*sigma cap hit rate audit.

Addresses Neurocomputing Round 5 review items:
- R4:    Dense alpha-grid 3-seed GBDT paired cluster & block bootstrap (B=1,000)
         for ALL 5 datasets x ALL 6 stratified baselines -> r4_dense_strat_bootstrap.csv
- 4.4#1: 3-seed GBDT paired bootstrap for global NP-Hurdle-W0-Env vs global baselines
         -> r44_global_bootstrap.csv
- R5:    SolarHourly EC-ACI-Event (invB / invSqrtB, Exact / Stab) comparing daytime-only
         vs all-hour W_Zero(fin.) and Inf% -> r5_invb_solar_check.csv
- 4.3:   Exact fraction of test observations (and positive test events) where the 3.5*sigma
         cap activates in continuous static NP-Pi0-Hurdle-W0-Env -> r43_cap_rates.csv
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
from rev2_experiments import li2026_opt_pi0
from rev3_experiments import zero_mask
from rev4_fast_gbdt import (
    interp_pareto_adj,
    posonly_splitcp_global, posonly_logcqr_global, li2026_opt_global,
)

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev5")
os.makedirs(OUT_DIR, exist_ok=True)


def run_ec_aci_event_solar_check(
    y_cal, p_cal, lm_cal, ls_cal, y_te, p_te, lm_te, ls_te, bin_idx, prim_mask,
    scale_mode="invB", alpha=0.10, gamma0=0.05, max_pos_buf=500, stab=False, as_envelope=True,
):
    """Exact mirror of rev4_fast_gbdt.run_ec_aci_event_scaled_continuous, logging BOTH
    all-hour zeros (Rev 4 script) and daytime-only prim_mask zeros (Table 8 convention)."""
    w_c = continuous_np_weight(p_cal, "w_zero")
    w_t = continuous_np_weight(p_te, "w_zero")
    sc_c = w_c * lognormal_pdf(y_cal, lm_cal, ls_cal)
    sc_t = w_t * lognormal_pdf(y_te, lm_te, ls_te)
    N, T_te = y_te.shape
    cov = np.zeros((N, T_te), dtype=np.float64)
    step_means = []
    wz_all_sum, n_zfin_all, n_inf_all, n_z_all = 0.0, 0, 0, 0
    wz_day_sum, n_zfin_day, n_inf_day, n_z_day = 0.0, 0, 0, 0
    for g in sorted(set(bin_idx.tolist())):
        it = np.flatnonzero(bin_idx == g)
        vals = sc_c[it][y_cal[it] > 0.0]
        if len(vals) < 5:
            vals = sc_c[y_cal > 0.0]
        buf = SortedBuffer(vals, max_len=max_pos_buf)
        alpha_t = float(alpha)
        for t in range(T_te):
            if alpha_t <= 0.0:
                thr = max(buf.lower_quantile(0.005), 1e-12) if (stab and len(buf)) else 0.0
            elif alpha_t >= 1.0:
                thr = float("inf")
            else:
                k_i = int(math.floor((len(buf) + 1) * alpha_t))
                thr = (max(buf.lower_quantile(0.005), 1e-12) if stab else 0.0) if k_i <= 0 else buf.sorted[min(k_i - 1, len(buf) - 1)]
            lt, ht, at = (lognormal_np_superlevel_interval if stab else lognormal_np_superlevel_exact)(
                lm_te[it, t], ls_te[it, t], w_t[it, t], thr
            )
            lo_v, hi_v = (np.zeros_like(ht), np.where(at, ht, 0.0)) if as_envelope else (lt, ht)
            yt = y_te[it, t]
            w_all_t = np.where(hi_v >= lo_v, hi_v - lo_v, 0.0)
            zm = yt == 0.0
            if zm.any():
                wv = w_all_t[zm]
                fin = np.isfinite(wv)
                wz_all_sum += float(wv[fin].sum())
                n_zfin_all += int(fin.sum())
                n_inf_all += int((~fin).sum())
                n_z_all += int(zm.sum())
            zm_day = zm & prim_mask[it, t]
            if zm_day.any():
                wv_d = w_all_t[zm_day]
                fin_d = np.isfinite(wv_d)
                wz_day_sum += float(wv_d[fin_d].sum())
                n_zfin_day += int(fin_d.sum())
                n_inf_day += int((~fin_d).sum())
                n_z_day += int(zm_day.sum())
            pos_now = np.flatnonzero(yt > 0.0)
            if len(pos_now):
                m_b = len(pos_now)
                g_eff = gamma0 / m_b if scale_mode == "invB" else gamma0 / math.sqrt(m_b)
                evs = []
                for pi in pos_now:
                    if thr <= 0.0 and not stab:
                        ok = 1.0
                    elif not np.isfinite(thr):
                        ok = 0.0
                    elif as_envelope:
                        ok = 1.0 if yt[pi] <= hi_v[pi] else 0.0
                    else:
                        ok = 1.0 if (hi_v[pi] >= lo_v[pi] and lo_v[pi] <= yt[pi] <= hi_v[pi]) else 0.0
                    cov[it[pi], t] = ok
                    evs.append(ok)
                step_means.append(float(np.mean(evs)))
                for pi, ok in zip(pos_now, evs):
                    alpha_t = alpha_t + g_eff * (alpha - (1.0 - ok))
                    buf.append(float(sc_t[it[pi], t]))
    return {
        "event_cov": float(cov[y_te > 0.0].mean()),
        "step_cov": float(np.mean(step_means)),
        "w_zero_fin_all": wz_all_sum / max(n_zfin_all, 1),
        "inf_frac_all": n_inf_all / max(n_z_all, 1),
        "n_zero_all": int(n_z_all),
        "w_zero_fin_day": wz_day_sum / max(n_zfin_day, 1),
        "inf_frac_day": n_inf_day / max(n_z_day, 1),
        "n_zero_day": int(n_z_day),
    }


def compute_cap_hit_rate(y_cal, p_cal, lm_cal, ls_cal, y_te, p_te, lm_te, ls_te, bin_idx, prim_mask, alpha=0.10):
    """Exact fraction of test cells (and positive / zero cells within prim_mask) where delta > 3.5*lsig."""
    w_cal = continuous_np_weight(p_cal, "w_zero")
    w_te = continuous_np_weight(p_te, "w_zero")
    rs_cal = w_cal * lognormal_pdf(y_cal, lm_cal, ls_cal)
    pos_cal = y_cal > 0.0
    hit = np.zeros_like(p_te, dtype=bool)
    thr_zero = 0
    for g in sorted(set(bin_idx.tolist())):
        ic = np.flatnonzero(bin_idx == g)
        it = np.flatnonzero(bin_idx == g)
        if len(it) == 0:
            continue
        vals = rs_cal[ic][pos_cal[ic]]
        if len(vals) < 10:
            vals = rs_cal[pos_cal]
        thr = conformal_lower_quantile(vals, alpha)
        if thr <= 0.0:
            hit[it] = True
            thr_zero += len(it)
            continue
        if not np.isfinite(thr):
            continue
        log_thr_eff = np.log(max(thr, 1e-300)) - np.log(np.maximum(w_te[it], 1e-12))
        l_max = -lm_te[it] + 0.5 * ls_te[it] ** 2 - np.log(ls_te[it] * math.sqrt(2.0 * math.pi))
        margin = l_max - log_thr_eff
        active = margin >= 0.0
        delta = ls_te[it] * np.sqrt(np.maximum(2.0 * margin, 0.0))
        hit[it] = active & (delta > 3.5 * ls_te[it])
    pm = prim_mask & (y_te > 0.0)
    zm = prim_mask & (y_te == 0.0)
    return {
        "cap_frac_all": float(hit[prim_mask].mean()),
        "cap_frac_pos": float(hit[pm].mean()) if pm.any() else np.nan,
        "cap_frac_zero": float(hit[zm].mean()) if zm.any() else np.nan,
        "n_pos": int(pm.sum()),
        "n_zero": int(zm.sum()),
        "n_hit_pos": int(hit[pm].sum()),
    }


def make_boot_rows(store, ours_key, base_keys, N, T_te, blk_len, seeds, ds_name, n_boot=1000):
    rng = np.random.default_rng(42)
    rows = []
    for bmode in ("cluster_3seed", "block_3seed"):
        if bmode == "cluster_3seed":
            idx_b = rng.integers(0, N, size=(n_boot, N))

            def curve(mn):
                na = len(store[mn][seeds[0]])
                cp_p, wz_p = np.zeros(na), np.zeros(na)
                cp_b, wz_b = np.zeros((n_boot, na)), np.zeros((n_boot, na))
                for ai in range(na):
                    cz = sum(store[mn][s][ai]["scz"] for s in seeds)
                    cp = sum(store[mn][s][ai]["scp"] for s in seeds)
                    vp = sum(store[mn][s][ai]["scovp"] for s in seeds)
                    wz = sum(store[mn][s][ai]["swz"] for s in seeds)
                    cp_p[ai] = vp.sum() / cp.sum()
                    wz_p[ai] = wz.sum() / cz.sum()
                    cp_b[:, ai] = vp[idx_b].sum(axis=1) / np.maximum(cp[idx_b].sum(axis=1), 1e-12)
                    wz_b[:, ai] = wz[idx_b].sum(axis=1) / np.maximum(cz[idx_b].sum(axis=1), 1e-12)
                return cp_p, wz_p, cp_b, wz_b
        else:
            n_blk = max(1, int(math.ceil(T_te / blk_len)))
            starts = rng.integers(0, max(1, T_te - blk_len + 1), size=(n_boot, n_blk))
            idx_t = (starts[:, :, None] + np.arange(blk_len)[None, None, :]).reshape(n_boot, -1)[:, :T_te]

            def curve(mn):
                na = len(store[mn][seeds[0]])
                cp_p, wz_p = np.zeros(na), np.zeros(na)
                cp_b, wz_b = np.zeros((n_boot, na)), np.zeros((n_boot, na))
                for ai in range(na):
                    cz = sum(store[mn][s][ai]["tcz"] for s in seeds)
                    cp = sum(store[mn][s][ai]["tcp"] for s in seeds)
                    vp = sum(store[mn][s][ai]["tcovp"] for s in seeds)
                    wz = sum(store[mn][s][ai]["twz"] for s in seeds)
                    cp_p[ai] = vp.sum() / cp.sum()
                    wz_p[ai] = wz.sum() / cz.sum()
                    cp_b[:, ai] = vp[idx_t].sum(axis=1) / np.maximum(cp[idx_t].sum(axis=1), 1e-12)
                    wz_b[:, ai] = wz[idx_t].sum(axis=1) / np.maximum(cz[idx_t].sum(axis=1), 1e-12)
                return cp_p, wz_p, cp_b, wz_b

        ocp, owz, ocpb, owzb = curve(ours_key)
        ow_pt, _, o_br = interp_pareto_adj(ocp, owz, target=0.90)
        ow_v = np.array([interp_pareto_adj(ocpb[j], owzb[j], target=0.90)[0] for j in range(n_boot)])
        for bn in base_keys:
            bcp, bwz, bcpb, bwzb = curve(bn)
            bw_pt, _, b_br = interp_pareto_adj(bcp, bwz, target=0.90)
            res_j = [interp_pareto_adj(bcpb[j], bwzb[j], target=0.90) for j in range(n_boot)]
            bw_v = np.array([x[0] for x in res_j])
            br_f = float(np.mean([x[2] for x in res_j]))
            dw = ow_v - bw_v
            rows.append({
                "dataset": ds_name, "boot_type": bmode, "baseline": bn,
                "ours_br": o_br, "base_br": b_br, "base_br_frac": br_f,
                "ours_wz": ow_pt, "base_wz": bw_pt, "delta_wz": ow_pt - bw_pt,
                "delta_wz_lo": float(np.quantile(dw, 0.025)),
                "delta_wz_hi": float(np.quantile(dw, 0.975)),
            })
    return rows


def main():
    t_all = time.time()
    # Dense alpha grids (R4): step 0.005 for baselines across [0.02, 0.15], step 0.01 for NP across [0.02, 0.25]
    dense_bl = [0.005, 0.01, 0.015] + [round(0.02 + 0.005 * j, 3) for j in range(27)]  # 0.005..0.150 (30 pts)
    dense_np = [round(0.02 + 0.01 * j, 2) for j in range(24)]  # 0.02..0.25 (24 pts)
    seeds = (42, 123, 2026)

    strat_methods = [
        "NP-Pi0-Hurdle-Wz-Env", "PosOnly-Pi0-SplitCP", "PosOnly-Pi0-LogCQR",
        "Li2026-Opt-Abs", "Li2026-Opt-LogCQR", "TwoStage-Naive-Half", "PureDensity-Pi0",
    ]
    global_methods = [
        "NP-Hurdle-Wz-Env-Global", "PosOnly-SplitCP-Global", "PosOnly-LogCQR-Global",
        "Li2026-Opt-LogCQR-Global", "PureDensity-Global",
    ]

    rows_strat_boot = []
    rows_global_boot = []
    rows_solar_r5 = []
    rows_cap = []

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
        blk_len = 3 if cfg["freq"] == "monthly" else (24 if cfg["freq"] == "hourly" else 14)

        zm2 = prim_mask & zero_mask(y_te)
        pm2 = prim_mask & (y_te > 0.0)

        strat_store = {m: {s: [] for s in seeds} for m in strat_methods}
        global_store = {m: {s: [] for s in seeds} for m in global_methods}

        def pack_stats(arr):
            cov2 = arr["covered"].reshape(N, T_te)
            wid2 = arr["width"].reshape(N, T_te)
            return {
                "scz": zm2.sum(axis=1).astype(float),
                "scp": pm2.sum(axis=1).astype(float),
                "scovp": (cov2 * pm2).sum(axis=1),
                "swz": (wid2 * zm2).sum(axis=1),
                "tcz": zm2.sum(axis=0).astype(float),
                "tcp": pm2.sum(axis=0).astype(float),
                "tcovp": (cov2 * pm2).sum(axis=0),
                "twz": (wid2 * zm2).sum(axis=0),
            }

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

            # Continuous 3.5*sigma cap hit rate (4.3)
            if not is_disc:
                cap_info = compute_cap_hit_rate(y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t, bin_idx, prim_mask, alpha=0.10)
                rows_cap.append({"dataset": name, "seed": sd, **cap_info})

            # SolarHourly R5 daytime vs all-hour check (GBDT seed 42)
            if name == "SolarHourly" and sd == 42:
                for smode in ("invB", "invSqrtB"):
                    for stab_f in (False, True):
                        mlbl = f"EC-ACI-Event-{smode}-{'Stab' if stab_f else 'Exact'}"
                        for md, ae in [("Set", False), ("Env", True)]:
                            res = run_ec_aci_event_solar_check(
                                y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t, bin_idx, prim_mask,
                                scale_mode=smode, alpha=0.10, gamma0=0.05, stab=stab_f, as_envelope=ae,
                            )
                            rows_solar_r5.append({"dataset": name, "mode": md, "method": mlbl, **res})
                            print(
                                f"  [R5 Solar-{md} {mlbl}] ev={res['event_cov']:.4f} st={res['step_cov']:.4f} "
                                f"wz_all={res['w_zero_fin_all']:.3f} (inf={100*res['inf_frac_all']:.1f}%) "
                                f"wz_day={res['w_zero_fin_day']:.3f} (inf={100*res['inf_frac_day']:.1f}%)",
                                flush=True,
                            )

            # Dense baseline sweeps (stratified + global)
            for a_nom in dense_bl:
                tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                lql_c, lqh_c = base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end]
                lql_t, lqh_t = base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:]
                pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]

                lp, hp = posonly_splitcp(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx=bin_idx)
                strat_store["PosOnly-Pi0-SplitCP"][sd].append(pack_stats(compute_interval_arrays(y_flat, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te)))
                ll, hl = posonly_cqr_pi0(y_cal, lql_c, lqh_c, y_te, lql_t, lqh_t, a_nom, bin_idx, log_scale=True)
                strat_store["PosOnly-Pi0-LogCQR"][sd].append(pack_stats(compute_interval_arrays(y_flat, ll.reshape(-1), hl.reshape(-1), alpha=0.10, has_zero_atom=hz_te)))
                la, ha = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="abs")
                strat_store["Li2026-Opt-Abs"][sd].append(pack_stats(compute_interval_arrays(y_flat, la.reshape(-1), ha.reshape(-1), alpha=0.10, has_zero_atom=hz_te)))
                lo_, ho_ = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="logcqr")
                strat_store["Li2026-Opt-LogCQR"][sd].append(pack_stats(compute_interval_arrays(y_flat, lo_.reshape(-1), ho_.reshape(-1), alpha=0.10, has_zero_atom=hz_te)))
                ln, hn = li2026_twostage_pi0(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom, bin_idx)
                strat_store["TwoStage-Naive-Half"][sd].append(pack_stats(compute_interval_arrays(y_flat, ln.reshape(-1), hn.reshape(-1), alpha=0.10, has_zero_atom=hz_te)))

                lg, hg = posonly_splitcp_global(y_cal, mu_c, y_te, mu_t, a_nom)
                global_store["PosOnly-SplitCP-Global"][sd].append(pack_stats(compute_interval_arrays(y_flat, lg.reshape(-1), hg.reshape(-1), alpha=0.10, has_zero_atom=hz_te)))
                lgl, hgl = posonly_logcqr_global(y_cal, lql_c, lqh_c, y_te, lql_t, lqh_t, a_nom)
                global_store["PosOnly-LogCQR-Global"][sd].append(pack_stats(compute_interval_arrays(y_flat, lgl.reshape(-1), hgl.reshape(-1), alpha=0.10, has_zero_atom=hz_te)))
                lgo, hgo = li2026_opt_global(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom)
                global_store["Li2026-Opt-LogCQR-Global"][sd].append(pack_stats(compute_interval_arrays(y_flat, lgo.reshape(-1), hgo.reshape(-1), alpha=0.10, has_zero_atom=hz_te)))

            # Dense NP sweeps (stratified + global)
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
                    strat_store["PureDensity-Pi0"][sd].append(pack_stats(compute_discrete_set_arrays(y_flat, inc_f.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=False)))
                    inc_fg = run_np_discrete_static(y_cal, sc_fp_c, sc_fp_t, alpha=a_nom)
                    global_store["PureDensity-Global"][sd].append(pack_stats(compute_discrete_set_arrays(y_flat, inc_fg.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=False)))
                    inc_s = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                    strat_store["NP-Pi0-Hurdle-Wz-Env"][sd].append(pack_stats(compute_discrete_set_arrays(y_flat, inc_s.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=True)))
                    inc_u = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                    global_store["NP-Hurdle-Wz-Env-Global"][sd].append(pack_stats(compute_discrete_set_arrays(y_flat, inc_u.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=True)))
                del fp_c, fp_t, sc_wz_c, sc_wz_t, sc_fp_c, sc_fp_t
            else:
                for a_nom in dense_np:
                    l, h, hz = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="f_plus", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=False)
                    strat_store["PureDensity-Pi0"][sd].append(pack_stats(compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1))))
                    lg_, hg_, hzg = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="f_plus", as_envelope=False)
                    global_store["PureDensity-Global"][sd].append(pack_stats(compute_interval_arrays(y_flat, lg_.reshape(-1), hg_.reshape(-1), alpha=0.10, has_zero_atom=hzg.reshape(-1))))
                    ls_, hs_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                    strat_store["NP-Pi0-Hurdle-Wz-Env"][sd].append(pack_stats(compute_interval_arrays(y_flat, ls_.reshape(-1), hs_.reshape(-1), alpha=0.10)))
                    lu_, hu_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=True)
                    global_store["NP-Hurdle-Wz-Env-Global"][sd].append(pack_stats(compute_interval_arrays(y_flat, lu_.reshape(-1), hu_.reshape(-1), alpha=0.10)))

            del base
            gc.collect()
            print(f"  [{name} s={sd}] {time.time()-t0:.1f}s", flush=True)

        rows_strat_boot.extend(make_boot_rows(
            strat_store, "NP-Pi0-Hurdle-Wz-Env",
            ["PosOnly-Pi0-SplitCP", "PosOnly-Pi0-LogCQR", "Li2026-Opt-Abs", "Li2026-Opt-LogCQR", "TwoStage-Naive-Half", "PureDensity-Pi0"],
            N, T_te, blk_len, seeds, name, n_boot=1000,
        ))
        rows_global_boot.extend(make_boot_rows(
            global_store, "NP-Hurdle-Wz-Env-Global",
            ["PosOnly-SplitCP-Global", "PosOnly-LogCQR-Global", "Li2026-Opt-LogCQR-Global", "PureDensity-Global"],
            N, T_te, blk_len, seeds, name, n_boot=1000,
        ))

        pd.DataFrame(rows_strat_boot).to_csv(os.path.join(OUT_DIR, "r4_dense_strat_bootstrap.csv"), index=False)
        pd.DataFrame(rows_global_boot).to_csv(os.path.join(OUT_DIR, "r44_global_bootstrap.csv"), index=False)
        if rows_solar_r5:
            pd.DataFrame(rows_solar_r5).to_csv(os.path.join(OUT_DIR, "r5_invb_solar_check.csv"), index=False)
        if rows_cap:
            pd.DataFrame(rows_cap).to_csv(os.path.join(OUT_DIR, "r43_cap_rates.csv"), index=False)

        del strat_store, global_store
        gc.collect()
        print(f"=== [{name}] bootstrap flushed ({time.time()-t_all:.1f}s elapsed) ===", flush=True)

    print(f"\nALL REV5 GBDT CHECKS DONE in {time.time()-t_all:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
