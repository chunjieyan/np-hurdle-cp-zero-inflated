"""Companion script for Neurocomputing submission:
1. Paired matched-coverage (Cov_+ = 0.900) series-level cluster bootstrap CIs (B=1,000)
   across all 5 benchmarks (GBDT, seed=42).
2. Regime-shift ablation directly contrasting Static (gamma=0), Calendar-Clock ACI,
   and Event-Clock ACI on (a) real SolarHourly summer->winter shift and
   (b) controlled abrupt shift with synchronized zero streaks.

Outputs:
  results_phase2/paired_matched90_bootstrap.csv
  results_phase2/ablation_regime_shift.csv
"""
from __future__ import annotations
import math
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from phase2_runner import load_all_datasets, load_solar_hourly, extract_fplus_slice, PI0_BINS, PI0_LABELS
from phase2_models import fit_predict_gbdt_full
from phase2_conformal import (
    conformal_quantile,
    compute_interval_arrays,
    compute_discrete_set_arrays,
    np_scores_discrete,
    run_np_discrete_static,
    run_np_discrete_aci,
    run_np_continuous_static,
    run_np_continuous_aci,
)

OUT_DIR = r"d:\谷歌\反重力\第五篇\results_phase2"
os.makedirs(OUT_DIR, exist_ok=True)


def per_series_sums(arr_1d: dict[str, np.ndarray], y_2d: np.ndarray) -> dict[str, np.ndarray]:
    N, T = y_2d.shape
    z_m = y_2d == 0.0
    p_m = y_2d > 0.0
    return {
        "cnt_z": z_m.sum(axis=1).astype(np.float64),
        "cnt_p": p_m.sum(axis=1).astype(np.float64),
        "cnt_all": np.full(N, float(T), dtype=np.float64),
        "cov_p": (arr_1d["covered"].reshape(N, T) * p_m).sum(axis=1),
        "w_z": (arr_1d["width"].reshape(N, T) * z_m).sum(axis=1),
        "far_z": (arr_1d["far_zero"].reshape(N, T) * z_m).sum(axis=1),
        "wink": arr_1d["winkler"].reshape(N, T).sum(axis=1),
        "nv49": arr_1d["nv49"].reshape(N, T).sum(axis=1),
    }


def interp_series_at_cov(sweep: list[dict[str, np.ndarray]], target: float = 0.90) -> tuple[dict[str, np.ndarray], bool, float]:
    pts = []
    for s in sweep:
        cp = float(s["cov_p"].sum() / max(s["cnt_p"].sum(), 1e-12))
        pts.append((cp, s))
    pts.sort(key=lambda x: x[0])
    # Find tightest bracket [lo, hi] around target
    below = [p for p in pts if p[0] <= target]
    above = [p for p in pts if p[0] >= target]
    if below and above:
        lo_cp, lo_s = below[-1]
        hi_cp, hi_s = above[0]
        if abs(hi_cp - lo_cp) < 1e-12:
            return lo_s, True, lo_cp
        w = (target - lo_cp) / (hi_cp - lo_cp)
        out = {}
        for k in lo_s:
            out[k] = (1.0 - w) * lo_s[k] + w * hi_s[k]
        actual_cp = float(out["cov_p"].sum() / max(out["cnt_p"].sum(), 1e-12))
        return out, True, actual_cp
    # Closest available point
    cp_c, s_c = min(pts, key=lambda x: abs(x[0] - target))
    return s_c, False, cp_c


def run_paired_bootstrap() -> pd.DataFrame:
    base_alphas = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
    np_alphas = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
    n_boot = 1000
    rows = []

    datasets = load_all_datasets(include_optional=True)
    for Y, cfg in datasets:
        name = cfg["name"]
        N, T = Y.shape
        is_disc = cfg["is_discrete"]
        t_start = max(max(cfg["lags"]), max(cfg["windows"]))
        t_tr_end = max(t_start + 12, int(T * 0.50))
        t_cal_end = max(t_tr_end + 8, int(T * 0.75))
        y_cal = Y[:, t_tr_end:t_cal_end]
        y_te = Y[:, t_cal_end:]
        y_flat = y_te.reshape(-1)
        zrs = (Y[:, :t_cal_end] == 0).mean(axis=1)
        bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)

        print(f"\n[Paired Bootstrap] Fitting GBDT seed=42 on {name} ({N}x{T})...", flush=True)
        base = fit_predict_gbdt_full(
            Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
            include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=is_disc,
            k_exact=12, seed=42, max_train_rows=180000, fit_all_quantiles=True,
        )
        mu_cal, mu_te = base["mu_marg"][:, t_tr_end:t_cal_end], base["mu_marg"][:, t_cal_end:]
        p_cal, p_te = base["p_hat"][:, t_tr_end:t_cal_end], base["p_hat"][:, t_cal_end:]
        z_thr = conformal_quantile(p_cal[y_cal == 0], 0.99) if (y_cal == 0).any() else 1.0
        hz_te = (p_te <= z_thr).reshape(-1)

        sweeps: dict[str, list[dict[str, np.ndarray]]] = {
            "PerSeries-SplitCP-1S": [],
            "MondrianPi0-LogCQR": [],
            "Hurdle-PureDensity-Set": [],
            "NP-Hurdle-Wz-Env": [],
        }

        for a_nom in base_alphas:
            # PerSeries-SplitCP-1S
            hi_ps = np.zeros_like(y_te)
            for i in range(N):
                qi = conformal_quantile(y_cal[i] - mu_cal[i], 1.0 - a_nom)
                hi_ps[i] = np.maximum(0.0, mu_te[i] + qi)
            arr = compute_interval_arrays(y_flat, np.zeros_like(y_flat), hi_ps.reshape(-1), alpha=0.10)
            sweeps["PerSeries-SplitCP-1S"].append(per_series_sums(arr, y_te))

            # MondrianPi0-LogCQR
            tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
            ly_c = np.log1p(np.maximum(y_cal, 0.0))
            lql_cl = np.log1p(np.maximum(base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], 0.0))
            lqh_cl = np.log1p(np.maximum(base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end], 0.0))
            lql_tl = np.log1p(np.maximum(base[f"lqlo_{tag}"][:, t_cal_end:], 0.0))
            lqh_tl = np.log1p(np.maximum(base[f"lqhi_{tag}"][:, t_cal_end:], 0.0))
            lo_lc, hi_lc = np.zeros_like(y_te), np.zeros_like(y_te)
            for b in range(len(PI0_LABELS)):
                idx = np.flatnonzero(bin_idx == b)
                if len(idx):
                    sc_b = np.maximum(lql_cl[idx] - ly_c[idx], ly_c[idx] - lqh_cl[idx]).reshape(-1)
                    qb = conformal_quantile(sc_b, 1.0 - a_nom)
                    lt = np.expm1(np.maximum(0.0, lql_tl[idx] - qb))
                    ht = np.expm1(np.maximum(0.0, lqh_tl[idx] + qb))
                    lo_lc[idx], hi_lc[idx] = lt, np.maximum(lt, ht)
            arr = compute_interval_arrays(y_flat, lo_lc.reshape(-1), hi_lc.reshape(-1), alpha=0.10)
            sweeps["MondrianPi0-LogCQR"].append(per_series_sums(arr, y_te))

        if is_disc:
            fp_cal = extract_fplus_slice(base, N, t_tr_end, t_cal_end)
            fp_te = extract_fplus_slice(base, N, t_cal_end, T)
            sc_wz_c = np_scores_discrete(p_cal, fp_cal, "w_zero")
            sc_wz_t = np_scores_discrete(p_te, fp_te, "w_zero")
            sc_fp_c = np_scores_discrete(p_cal, fp_cal, "f_plus")
            sc_fp_t = np_scores_discrete(p_te, fp_te, "f_plus")
            for a_nom in np_alphas:
                inc_w = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                arr_w = compute_discrete_set_arrays(y_flat, inc_w.reshape(-1, base["y_max_grid"]), hz_te,
                                                    alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                sweeps["NP-Hurdle-Wz-Env"].append(per_series_sums(arr_w, y_te))
                inc_f = run_np_discrete_static(y_cal, sc_fp_c, sc_fp_t, alpha=a_nom)
                arr_f = compute_discrete_set_arrays(y_flat, inc_f.reshape(-1, base["y_max_grid"]), hz_te,
                                                    alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=False)
                sweeps["Hurdle-PureDensity-Set"].append(per_series_sums(arr_f, y_te))
        else:
            lm_c, lm_t = base["lmu"][:, t_tr_end:t_cal_end], base["lmu"][:, t_cal_end:]
            ls_c, ls_t = base["lsig"][:, t_tr_end:t_cal_end], base["lsig"][:, t_cal_end:]
            for a_nom in np_alphas:
                l, h, _ = run_np_continuous_static(y_cal, p_cal, lm_c, ls_c, p_te, lm_t, ls_t,
                                                   alpha=a_nom, objective="w_zero", as_envelope=True)
                arr_w = compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10)
                sweeps["NP-Hurdle-Wz-Env"].append(per_series_sums(arr_w, y_te))
                l, h, hz = run_np_continuous_static(y_cal, p_cal, lm_c, ls_c, p_te, lm_t, ls_t,
                                                    alpha=a_nom, objective="f_plus", as_envelope=False)
                arr_f = compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1))
                sweeps["Hurdle-PureDensity-Set"].append(per_series_sums(arr_f, y_te))

        ours, ours_br, ours_cp = interp_series_at_cov(sweeps["NP-Hurdle-Wz-Env"], 0.90)
        rng = np.random.default_rng(42)
        idx_b = rng.integers(0, N, size=(n_boot, N))

        for bname in ["PerSeries-SplitCP-1S", "MondrianPi0-LogCQR", "Hurdle-PureDensity-Set"]:
            base_s, base_br, base_cp = interp_series_at_cov(sweeps[bname], 0.90)
            cz_b = np.maximum(ours["cnt_z"][idx_b].sum(axis=1), 1e-12)
            wz_o_pt = float(ours["w_z"].sum() / max(ours["cnt_z"].sum(), 1e-12))
            wz_b_pt = float(base_s["w_z"].sum() / max(base_s["cnt_z"].sum(), 1e-12))
            wz_o_bs = ours["w_z"][idx_b].sum(axis=1) / cz_b
            wz_b_bs = base_s["w_z"][idx_b].sum(axis=1) / cz_b
            dwz = wz_o_bs - wz_b_bs
            pct = 100.0 * (1.0 - wz_o_bs / np.maximum(wz_b_bs, 1e-12))

            fz_o_pt = float(ours["far_z"].sum() / max(ours["cnt_z"].sum(), 1e-12))
            fz_b_pt = float(base_s["far_z"].sum() / max(base_s["cnt_z"].sum(), 1e-12))
            dfz = (ours["far_z"][idx_b].sum(axis=1) - base_s["far_z"][idx_b].sum(axis=1)) / cz_b

            row = {
                "dataset": name,
                "baseline": bname,
                "ours_br": ours_br,
                "base_br": base_br,
                "ours_cov": ours_cp,
                "base_cov": base_cp,
                "ours_wz": wz_o_pt,
                "base_wz": wz_b_pt,
                "delta_wz": wz_o_pt - wz_b_pt,
                "delta_wz_lo": float(np.quantile(dwz, 0.025)),
                "delta_wz_hi": float(np.quantile(dwz, 0.975)),
                "pct_red": 100.0 * (1.0 - wz_o_pt / max(wz_b_pt, 1e-12)),
                "pct_red_lo": float(np.quantile(pct, 0.025)),
                "pct_red_hi": float(np.quantile(pct, 0.975)),
                "ours_far": fz_o_pt,
                "base_far": fz_b_pt,
                "delta_far": fz_o_pt - fz_b_pt,
                "delta_far_lo": float(np.quantile(dfz, 0.025)),
                "delta_far_hi": float(np.quantile(dfz, 0.975)),
            }
            rows.append(row)
            print(
                f"  vs {bname:22s} br={base_br!s:5s} dW={row['delta_wz']:+.3f} "
                f"[{row['delta_wz_lo']:+.3f}, {row['delta_wz_hi']:+.3f}] "
                f"red={row['pct_red']:+.1f}% [{row['pct_red_lo']:+.1f}, {row['pct_red_hi']:+.1f}] "
                f"dFAR={row['delta_far']:+.3f} [{row['delta_far_lo']:+.3f}, {row['delta_far_hi']:+.3f}]",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "paired_matched90_bootstrap.csv"), index=False)
    return df


def run_regime_shift_ablation() -> pd.DataFrame:
    rows = []

    # (a) Real physical seasonal shift: SolarHourly (summer -> winter)
    Y, cfg = load_solar_hourly(last_hours=4392)
    N, T = Y.shape
    t_start = max(max(cfg["lags"]), max(cfg["windows"]))
    t_tr_end = max(t_start + 12, int(T * 0.50))
    t_cal_end = max(t_tr_end + 8, int(T * 0.75))
    y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
    T_te = y_te.shape[1]
    zrs = (Y[:, :t_cal_end] == 0).mean(axis=1)
    bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
    print(f"\n[Regime Shift (a)] SolarHourly ({N}x{T}, T_te={T_te}) summer->winter...", flush=True)
    b = fit_predict_gbdt_full(
        Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
        include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=False,
        k_exact=12, seed=42, max_train_rows=180000, fit_all_quantiles=False,
    )
    p_c, p_t = b["p_hat"][:, t_tr_end:t_cal_end], b["p_hat"][:, t_cal_end:]
    lm_c, lm_t = b["lmu"][:, t_tr_end:t_cal_end], b["lmu"][:, t_cal_end:]
    ls_c, ls_t = b["lsig"][:, t_tr_end:t_cal_end], b["lsig"][:, t_cal_end:]
    te_hours = np.arange(t_cal_end, T) % 24
    mask_all = np.ones_like(y_te, dtype=bool)
    mask_late = np.zeros_like(y_te, dtype=bool); mask_late[:, T_te // 2:] = True
    mask_day = np.broadcast_to((te_hours >= 5) & (te_hours <= 18), (N, T_te)).copy()

    configs = [
        ("Static (gamma=0)", "static", True, 0.0, 500),
        ("Cal-Clock (gamma=0.02)", "cal", False, 0.02, 500),
        ("Cal-Clock (gamma=0.05)", "cal", False, 0.05, 500),
        ("Event-Clock (gamma=0.02)", "ev", True, 0.02, 500),
        ("Event-Clock (gamma=0.05)", "ev", True, 0.05, 500),
    ]
    for mode, as_env in [("Set", False), ("Env", True)]:
        for lbl, kind, ec, gam, mlen in configs:
            if kind == "static":
                l, h, hz = run_np_continuous_static(
                    y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t,
                    alpha=0.10, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=as_env,
                )
            else:
                l, h, hz = run_np_continuous_aci(
                    y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t,
                    alpha=0.10, gamma=gam, max_pos_buf=mlen, objective="w_zero",
                    strat_cal=bin_idx, strat_te=bin_idx, as_envelope=as_env, event_clock=ec,
                )
            arr = compute_interval_arrays(y_te.reshape(-1), l.reshape(-1), h.reshape(-1),
                                          alpha=0.10, has_zero_atom=(None if as_env else hz.reshape(-1)))
            cov = arr["covered"].reshape(N, T_te)
            wz = arr["width"].reshape(N, T_te)
            r = {"setting": f"SolarHourly-{mode}", "variant": lbl}
            for sname, sm in [("all", mask_all), ("late", mask_late), ("day", mask_day)]:
                pm = sm & (y_te > 0)
                zm = sm & (y_te == 0)
                r[f"cov_pos_{sname}"] = float(cov[pm].mean()) if pm.any() else np.nan
                r[f"w_zero_{sname}"] = float(wz[zm].mean()) if zm.any() else np.nan
            rows.append(r)
            print(f"  Solar-{mode} {lbl:25s} all={r['cov_pos_all']:.3f} late={r['cov_pos_late']:.3f} day={r['cov_pos_day']:.3f} W0={r['w_zero_all']:.3f}", flush=True)

    # (b) Controlled abrupt regime shift + synchronized zero streaks (L=20)
    print("\n[Regime Shift (b)] Synthetic abrupt shift (+0.8 log-mean, +0.2 log-std) + L=20 zero streaks...", flush=True)
    rng = np.random.default_rng(42)
    Ns, Tc, Tt = 120, 400, 600
    Tt_tot = Tc + Tt
    # Synchronized pattern: 20 quiet zero steps followed by 5 active steps (pi0 = 0.80)
    t_mod = np.arange(Tt_tot) % 25
    active_t = t_mod >= 20
    # True occurrence prob: 0 during quiet streak, 0.90 during burst
    p_true = np.broadcast_to(np.where(active_t, 0.90, 0.0)[None, :], (Ns, Tt_tot)).copy()
    # Slight forecaster noise so p_hat is realistic and in (0, 1)
    p_hat = np.clip(np.where(active_t, 0.85, 0.02)[None, :] + rng.normal(0.0, 0.01, (Ns, Tt_tot)), 0.005, 0.995)
    # Stationarity in Cal; abrupt upward magnitude shift at test t=200 (global index Tc+200)
    shift_mask = np.arange(Tt_tot) >= (Tc + 200)
    true_mu = np.broadcast_to(np.where(shift_mask, 1.8, 1.0)[None, :], (Ns, Tt_tot)).copy()
    true_sig = np.broadcast_to(np.where(shift_mask, 0.70, 0.50)[None, :], (Ns, Tt_tot)).copy()
    # Forecaster keeps pre-shift baseline parameters (simulating sudden unmodeled drift!)
    hat_mu = np.full((Ns, Tt_tot), 1.0, dtype=np.float64)
    hat_sig = np.full((Ns, Tt_tot), 0.50, dtype=np.float64)

    y_bin = (rng.random((Ns, Tt_tot)) < p_true).astype(np.float64)
    y_pos = np.exp(true_mu + true_sig * rng.normal(size=(Ns, Tt_tot)))
    Ys = np.where(y_bin > 0.5, y_pos, 0.0)
    yc_s, yt_s = Ys[:, :Tc], Ys[:, Tc:]
    pc_s, pt_s = p_hat[:, :Tc], p_hat[:, Tc:]
    mc_s, mt_s = hat_mu[:, :Tc], hat_mu[:, Tc:]
    sc_s, st_s = hat_sig[:, :Tc], hat_sig[:, Tc:]
    b_s = np.zeros(Ns, dtype=np.int32)

    m_pre = np.zeros((Ns, Tt), dtype=bool); m_pre[:, :200] = True
    m_post = np.zeros((Ns, Tt), dtype=bool); m_post[:, 200:] = True
    m_late = np.zeros((Ns, Tt), dtype=bool); m_late[:, 400:] = True
    m_all_s = np.ones((Ns, Tt), dtype=bool)

    for lbl, kind, ec, gam, mlen in [
        ("Static (gamma=0)", "static", True, 0.0, 300),
        ("Cal-Clock (gamma=0.02)", "cal", False, 0.02, 300),
        ("Cal-Clock (gamma=0.05)", "cal", False, 0.05, 300),
        ("Event-Clock (gamma=0.02)", "ev", True, 0.02, 300),
        ("Event-Clock (gamma=0.05)", "ev", True, 0.05, 300),
    ]:
        if kind == "static":
            l, h, hz = run_np_continuous_static(
                yc_s, pc_s, mc_s, sc_s, pt_s, mt_s, st_s,
                alpha=0.10, objective="w_zero", strat_cal=b_s, strat_te=b_s, as_envelope=False,
            )
        else:
            l, h, hz = run_np_continuous_aci(
                yc_s, pc_s, mc_s, sc_s, yt_s, pt_s, mt_s, st_s,
                alpha=0.10, gamma=gam, max_pos_buf=mlen, objective="w_zero",
                strat_cal=b_s, strat_te=b_s, as_envelope=False, event_clock=ec,
            )
        arr = compute_interval_arrays(yt_s.reshape(-1), l.reshape(-1), h.reshape(-1),
                                      alpha=0.10, has_zero_atom=hz.reshape(-1))
        cov = arr["covered"].reshape(Ns, Tt)
        wz = arr["width"].reshape(Ns, Tt)
        r = {"setting": "Synthetic-Shift-L20", "variant": lbl}
        for sname, sm in [("all", m_all_s), ("pre", m_pre), ("post", m_post), ("late", m_late)]:
            pm = sm & (yt_s > 0)
            zm = sm & (yt_s == 0)
            r[f"cov_pos_{sname}"] = float(cov[pm].mean()) if pm.any() else np.nan
            r[f"w_zero_{sname}"] = float(wz[zm].mean()) if zm.any() else np.nan
        rows.append(r)
        print(
            f"  Synth-Shift {lbl:25s} pre={r['cov_pos_pre']:.3f} post={r['cov_pos_post']:.3f} "
            f"late={r['cov_pos_late']:.3f} all={r['cov_pos_all']:.3f} W0={r['w_zero_all']:.3f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "ablation_regime_shift.csv"), index=False)
    return df


if __name__ == "__main__":
    run_paired_bootstrap()
    run_regime_shift_ablation()
    print("\n[NEUROCOMPUTING EXTRAS COMPLETE]", flush=True)
