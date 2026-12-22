"""Round 8 Experiments:
- N2(a): Extend ALL 8 [0, U] methods in Table E.22 on RainDaily & SolarHourly (GBDT, 3 seeds)
         to symmetric alpha_nom <= 0.35 so TwoStage-Naive-Half-Env/-1S bracket 0.900 cleanly.
- N2(b): Paired series-cluster and time-block bootstrap 95% CIs (B=1,000, 3-seed GBDT,
         dense alpha grid) on RainDaily for NP-Pi0-Hurdle-W0-Env minus ALL 7 [0, U] baselines
         (especially PosOnly-Pi0-LogCQR-1S).
- N2(c): Equal-output [0, U] check on RainDaily neural backbones (DLinear & PatchTST, 3 seeds,
         plus paired cluster/block bootstrap vs PosOnly-Pi0-LogCQR-1S) to verify 6/15 claim.
- 4.2:   Exact SolarHourly daytime LogNormal & Gamma ablation (GBDT seed=42, alpha=0.10)
         matching ablation_density_family.py.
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
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

warnings.filterwarnings("ignore", category=UserWarning)
sys.path.insert(0, os.path.dirname(__file__))

from phase2_runner import load_all_datasets, load_solar_hourly, PI0_BINS, PI0_LABELS
from phase2_models import fit_predict_gbdt_full, fit_predict_torch_hurdle, build_causal_panel_h
from phase2_conformal import (
    conformal_quantile, conformal_lower_quantile,
    compute_interval_arrays, summarize_arrays,
    lognormal_pdf, lognormal_np_superlevel_interval,
    run_np_continuous_static,
)
from rev1_experiments import li2026_twostage_pi0
from rev2_experiments import li2026_opt_pi0
from rev3_experiments import zero_mask
from rev4_fast_gbdt import interp_pareto_adj
from rev5_dense_boot_and_checks import make_boot_rows
from rev7_env_baselines_and_checks import (
    posonly_splitcp_1s_pi0,
    posonly_logcqr_1s_pi0,
    li2026_opt_logcqr_1s_pi0,
    twostage_naive_half_1s_pi0,
)
from ablation_density_family import gamma_logpdf, gamma_np_superlevel_interval

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev8")
os.makedirs(OUT_DIR, exist_ok=True)


def agg_series_time(arr, y_te, prim_mask):
    """Aggregate sufficient statistics per series (cluster boot) and per time step (block boot)."""
    N, T_te = y_te.shape
    cov = arr["covered"].reshape(N, T_te)
    wid = arr["width"].reshape(N, T_te)
    pm = prim_mask & (y_te > 0.0)
    zm = prim_mask & (y_te == 0.0)
    return {
        "scz": zm.sum(axis=1).astype(np.float64),
        "scp": pm.sum(axis=1).astype(np.float64),
        "scovp": np.where(pm, cov, 0.0).sum(axis=1).astype(np.float64),
        "swz": np.where(zm, wid, 0.0).sum(axis=1).astype(np.float64),
        "tcz": zm.sum(axis=0).astype(np.float64),
        "tcp": pm.sum(axis=0).astype(np.float64),
        "tcovp": np.where(pm, cov, 0.0).sum(axis=0).astype(np.float64),
        "twz": np.where(zm, wid, 0.0).sum(axis=0).astype(np.float64),
    }


def summarize_sweep(df, group_cols=("dataset", "backbone", "method")):
    out = []
    for keys, sub in df.groupby(list(group_cols), sort=False):
        s = sub.groupby("alpha_nom", as_index=False)[["cov_pos", "w_zero", "w_all", "far_zero", "nv_cost_49"]].mean().sort_values("alpha_nom").reset_index(drop=True)
        cp = s["cov_pos"].to_numpy()
        best = None
        for i in range(len(s) - 1):
            c0, c1 = cp[i], cp[i + 1]
            if (c0 <= 0.9 <= c1) or (c1 <= 0.9 <= c0):
                t = 0.0 if abs(c1 - c0) < 1e-12 else (0.9 - c0) / (c1 - c0)
                r = {c: float((1 - t) * s.loc[i, c] + t * s.loc[i + 1, c]) for c in ["w_zero", "w_all", "far_zero", "nv_cost_49"]}
                r["alpha_star"] = float((1 - t) * s.loc[i, "alpha_nom"] + t * s.loc[i + 1, "alpha_nom"])
                if best is None or r["w_zero"] < best["w_zero"]:
                    best = r
        rec = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        if best is not None:
            rec.update({"bracketed": True, "closest_cov": 0.900, **best})
        else:
            ic = int(np.argmin(np.abs(cp - 0.9)))
            rec.update({
                "bracketed": False,
                "alpha_star": float(s.loc[ic, "alpha_nom"]),
                "closest_cov": float(cp[ic]),
                "w_zero": float(s.loc[ic, "w_zero"]),
                "w_all": float(s.loc[ic, "w_all"]),
                "far_zero": float(s.loc[ic, "far_zero"]),
                "nv_cost_49": float(s.loc[ic, "nv_cost_49"]),
            })
        out.append(rec)
    return pd.DataFrame(out)


def run_solar_daytime_density_check():
    """Exact mirror of ablation_density_family.py for SolarHourly, reporting BOTH all-hour and daytime."""
    Y, cfg = load_solar_hourly(last_hours=4392)
    N, T = Y.shape
    seed = 42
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

    y_floor = max(1e-4, float(np.quantile(y_pos, 0.005)) * 0.1)
    log_yp = np.log(np.maximum(y_pos, y_floor))
    m_lmu = HistGradientBoostingRegressor(loss="squared_error", max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, random_state=seed)
    m_lmu.fit(X_pos, log_yp)
    r2_l = (log_yp - m_lmu.predict(X_pos)) ** 2
    m_lv = HistGradientBoostingRegressor(loss="squared_error", max_iter=100, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=seed)
    m_lv.fit(X_pos, np.log(np.maximum(r2_l, 1e-4)))
    lmu = scat(m_lmu.predict(X))
    lsig = scat(np.clip(np.sqrt(np.exp(m_lv.predict(X))), 0.10, 2.5))

    y_ceil = float(np.max(y_pos)) * 1.5
    m_gmu = HistGradientBoostingRegressor(loss="gamma", max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, random_state=seed)
    m_gmu.fit(X_pos, np.maximum(y_pos, y_floor))
    gmu_tr = np.clip(np.nan_to_num(m_gmu.predict(X_pos), nan=float(np.median(y_pos)), posinf=y_ceil, neginf=y_floor), y_floor, y_ceil)
    disp_tr = np.nan_to_num(np.clip(((y_pos - gmu_tr) / gmu_tr) ** 2, 1e-3, 1e4), nan=1.0, posinf=1e4, neginf=1e-3)
    m_gd = HistGradientBoostingRegressor(loss="squared_error", max_iter=100, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=seed)
    m_gd.fit(X_pos, np.log(disp_tr))
    gmu_all = np.clip(np.nan_to_num(m_gmu.predict(X), nan=float(np.median(y_pos)), posinf=y_ceil, neginf=y_floor), y_floor, y_ceil)
    disp_all = np.clip(np.exp(np.clip(m_gd.predict(X), -6.0, 4.0)), 0.02, 10.0)
    k_all = scat(np.clip(1.0 / disp_all, 0.2, 50.0))
    th_all = scat(gmu_all * disp_all)

    y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
    p_cal, p_te = p_all[:, t_tr_end:t_cal_end], p_all[:, t_cal_end:]
    w_cal = p_cal / np.maximum(1.0 - p_cal, 1e-5)
    w_te = p_te / np.maximum(1.0 - p_te, 1e-5)
    pos_c = y_cal > 0
    z_thr = conformal_quantile(p_cal[y_cal == 0], 0.99)
    hz_te = (p_te <= z_thr).reshape(-1)
    hrs = np.arange(t_cal_end, T) % 24
    dm = np.broadcast_to(np.isin(hrs, cfg["day_hours"])[None, :], y_te.shape).reshape(-1)
    yf = y_te.reshape(-1)

    rows = []
    sc_ln = (w_cal * lognormal_pdf(y_cal, lmu[:, t_tr_end:t_cal_end], lsig[:, t_tr_end:t_cal_end]))[pos_c]
    thr_ln = conformal_lower_quantile(sc_ln, 0.10)
    l_ln, h_ln, act_ln = lognormal_np_superlevel_interval(lmu[:, t_cal_end:].reshape(-1), lsig[:, t_cal_end:].reshape(-1), w_te.reshape(-1), thr_ln)
    sc_gm = (w_cal * np.exp(gamma_logpdf(y_cal, k_all[:, t_tr_end:t_cal_end], th_all[:, t_tr_end:t_cal_end])))[pos_c]
    thr_gm = conformal_lower_quantile(sc_gm, 0.10)
    l_gm, h_gm, act_gm = gamma_np_superlevel_interval(k_all[:, t_cal_end:].reshape(-1), th_all[:, t_cal_end:].reshape(-1), w_te.reshape(-1), thr_gm)

    for dens, (l_, h_, act_) in [("LogNormal", (l_ln, h_ln, act_ln)), ("Gamma", (l_gm, h_gm, act_gm))]:
        for mode, lo_m, hi_m, hz_m in [("Set", l_, h_, hz_te), ("Env", np.zeros_like(h_), np.where(act_, h_, 0.0), None)]:
            ar = compute_interval_arrays(yf, lo_m, hi_m, alpha=0.10, has_zero_atom=hz_m)
            for sl, msk in [("all", np.ones_like(dm, dtype=bool)), ("daytime", dm)]:
                pm = msk & (yf > 0)
                zm = msk & (yf == 0)
                rows.append({
                    "density": dens, "mode": mode, "slice": sl,
                    "n_pos": int(pm.sum()), "n_zero": int(zm.sum()),
                    "cov_all": float(ar["covered"][msk].mean()),
                    "cov_pos": float(ar["covered"][pm].mean()),
                    "w_zero": float(ar["width"][zm].mean()),
                    "far_zero": float(ar["far_zero"][zm].mean()),
                })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "r42_solar_density_daytime.csv"), index=False)
    print("\n=== 4.2 SolarHourly LogNormal/Gamma all vs daytime (seed=42, alpha=0.10) ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main():
    t_all = time.time()
    # Symmetric extended grids up to 0.35!
    dense_bl_ext = (
        [0.005, 0.01, 0.015]
        + [round(0.02 + 0.005 * j, 3) for j in range(27)]  # 0.02..0.15 step 0.005
        + [round(0.16 + 0.01 * j, 2) for j in range(20)]   # 0.16..0.35 step 0.01
    )
    dense_np_ext = [round(0.02 + 0.01 * j, 2) for j in range(34)]  # 0.02..0.35 step 0.01
    seeds = (42, 123, 2026)

    bl_methods = [
        "PosOnly-Pi0-SplitCP-1S",
        "PosOnly-Pi0-LogCQR-1S",
        "Li2026-Opt-LogCQR-Env",
        "Li2026-Opt-LogCQR-1S",
        "TwoStage-Naive-Half-Env",
        "TwoStage-Naive-Half-1S",
    ]
    np_methods = ["PureDensity-Pi0-Env", "NP-Pi0-Hurdle-Wz-Env"]

    rows_gbdt = []
    rows_neural = []
    boot_rows = []

    only_neural = "--neural-only" in sys.argv
    if not only_neural:
        run_solar_daytime_density_check()

    for Y, cfg in load_all_datasets():
        name = cfg["name"]
        if name not in ("RainDaily", "SolarHourly"):
            continue
        if only_neural and name != "RainDaily":
            continue
        N, T = Y.shape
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
        zm_m = (prim_mask & zero_mask(y_te)).reshape(-1)
        pm_m = (prim_mask & (y_te > 0.0)).reshape(-1)
        mm_m = prim_mask.reshape(-1)
        blk_len = 14 if name == "RainDaily" else 24

        backbones = ("DLinear", "PatchTST") if only_neural else (("GBDT", "DLinear", "PatchTST") if name == "RainDaily" else ("GBDT",))
        for bb in backbones:
            store = {m: {} for m in bl_methods + np_methods} if name == "RainDaily" else None
            for sd in seeds:
                t0 = time.time()
                if bb == "GBDT":
                    base = fit_predict_gbdt_full(
                        Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
                        include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=False,
                        k_exact=12, seed=sd, max_train_rows=180000, fit_all_quantiles=True,
                    )
                else:
                    arch = "dlinear" if bb == "DLinear" else "patchtst"
                    base = fit_predict_torch_hurdle(
                        Y, arch=arch, t_tr_end=t_tr_end, seq_len=cfg["seq_len"], horizon=1,
                        include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=False,
                        k_exact=12, epochs=12, batch_size=512, lr=2e-3, seed=sd, max_train_samples=180000,
                    )
                p_c, p_t = base["p_hat"][:, t_tr_end:t_cal_end], base["p_hat"][:, t_cal_end:]
                mu_c, mu_t = base["mu_marg"][:, t_tr_end:t_cal_end], base["mu_marg"][:, t_cal_end:]
                lm_c, lm_t = base["lmu"][:, t_tr_end:t_cal_end], base["lmu"][:, t_cal_end:]
                ls_c, ls_t = base["lsig"][:, t_tr_end:t_cal_end], base["lsig"][:, t_cal_end:]
                mup_c = np.exp(np.clip(lm_c + 0.5 * ls_c ** 2, -20.0, 15.0))
                mup_t = np.exp(np.clip(lm_t + 0.5 * ls_t ** 2, -20.0, 15.0))

                if store is not None:
                    for m in bl_methods + np_methods:
                        store[m][sd] = []

                target_rows = rows_gbdt if bb == "GBDT" else rows_neural

                def rec(meth, a_nom, lo_a, hi_a):
                    ar = compute_interval_arrays(y_flat, lo_a.reshape(-1), hi_a.reshape(-1), alpha=0.10)
                    target_rows.append({
                        "dataset": name, "backbone": bb, "seed": sd, "method": meth, "alpha_nom": a_nom,
                        "cov_pos": float(ar["covered"][pm_m].mean()),
                        "w_zero": float(ar["width"][zm_m].mean()),
                        "w_all": float(ar["width"][mm_m].mean()),
                        "far_zero": float(ar["far_zero"][zm_m].mean()),
                        "nv_cost_49": float(ar["nv49"][mm_m].mean()),
                    })
                    if store is not None:
                        store[meth][sd].append(agg_series_time(ar, y_te, prim_mask))

                for a_nom in dense_bl_ext:
                    tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                    lql_c, lqh_c = base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end]
                    lql_t, lqh_t = base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:]
                    pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                    pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]

                    l_, h_ = posonly_splitcp_1s_pi0(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx)
                    rec("PosOnly-Pi0-SplitCP-1S", a_nom, l_, h_)
                    l_, h_ = posonly_logcqr_1s_pi0(y_cal, lqh_c, y_te, lqh_t, a_nom, bin_idx)
                    rec("PosOnly-Pi0-LogCQR-1S", a_nom, l_, h_)
                    l_, h_ = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="logcqr")
                    rec("Li2026-Opt-LogCQR-Env", a_nom, np.zeros_like(h_), np.where(h_ >= l_, h_, 0.0))
                    l_, h_ = li2026_opt_logcqr_1s_pi0(y_cal, p_c, pqh_c, y_te, p_t, pqh_t, a_nom, bin_idx)
                    rec("Li2026-Opt-LogCQR-1S", a_nom, l_, h_)
                    l_, h_ = li2026_twostage_pi0(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom, bin_idx)
                    rec("TwoStage-Naive-Half-Env", a_nom, np.zeros_like(h_), np.where(h_ >= l_, h_, 0.0))
                    l_, h_ = twostage_naive_half_1s_pi0(y_cal, p_c, pqh_c, y_te, p_t, pqh_t, a_nom, bin_idx)
                    rec("TwoStage-Naive-Half-1S", a_nom, l_, h_)

                for a_nom in dense_np_ext:
                    l_, h_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="f_plus", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                    rec("PureDensity-Pi0-Env", a_nom, l_, h_)
                    l_, h_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                    rec("NP-Pi0-Hurdle-Wz-Env", a_nom, l_, h_)

                del base
                gc.collect()
                print(f"  [{name} {bb} s={sd}] done in {time.time()-t0:.1f}s", flush=True)

            if store is not None:
                br = make_boot_rows(
                    store, "NP-Pi0-Hurdle-Wz-Env",
                    [m for m in bl_methods + ["PureDensity-Pi0-Env"]],
                    N, T_te, blk_len, seeds, name, n_boot=1000,
                )
                for r in br:
                    r["backbone"] = bb
                boot_rows.extend(br)
                del store
                gc.collect()
            # Incremental flush after every backbone!
            if rows_gbdt:
                dg_ = pd.DataFrame(rows_gbdt)
                dg_.to_csv(os.path.join(OUT_DIR, "n2a_env_baselines_ext_sweep.csv"), index=False)
                summarize_sweep(dg_).to_csv(os.path.join(OUT_DIR, "n2a_env_baselines_ext_summary.csv"), index=False)
            if rows_neural:
                dn_ = pd.DataFrame(rows_neural)
                dn_.to_csv(os.path.join(OUT_DIR, "n2c_rain_neural_env_sweep.csv"), index=False)
                summarize_sweep(dn_).to_csv(os.path.join(OUT_DIR, "n2c_rain_neural_env_summary.csv"), index=False)
            if boot_rows:
                pd.DataFrame(boot_rows).to_csv(os.path.join(OUT_DIR, "n2b_rain_env_bootstrap.csv"), index=False)

    df_g = pd.DataFrame(rows_gbdt)
    df_n = pd.DataFrame(rows_neural)
    df_b = pd.DataFrame(boot_rows)
    if len(df_g):
        sum_g = summarize_sweep(df_g)
        print("\n=== N2(a) GBDT [0, U] EXTENDED SUMMARY (alpha <= 0.35) ===")
        print(sum_g.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if len(df_n):
        sum_n = summarize_sweep(df_n)
        print("\n=== N2(c) RAINDAILY NEURAL [0, U] SUMMARY ===")
        print(sum_n.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if len(df_b):
        print("\n=== N2(b)/(c) RAINDAILY [0, U] PAIRED BOOTSTRAP (B=1,000) ===")
        print(df_b[["backbone", "boot_type", "baseline", "base_br_frac", "ours_wz", "base_wz", "delta_wz", "delta_wz_lo", "delta_wz_hi"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nALL ROUND 8 EXPERIMENTS DONE in {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
