"""Round 10 checks:
- N2: Add stratified NP-Pi0-Hurdle-Wz-Env to RainDaily dry-day threshold sensitivity
      (matching rev2_experiments.py lines 698-750 verbatim: GBDT seed=42, <0.1/<0.2/<0.5/<1.0 mm)
      plus verify exact existing columns.
- 4.3: Verify SolarHourly positive test events falling in daytime 05:00-18:00.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
sys.path.insert(0, os.path.dirname(__file__))

from phase2_runner import load_rain_daily, load_solar_hourly, PI0_BINS, PI0_LABELS
from phase2_models import fit_predict_gbdt_full
from phase2_conformal import conformal_quantile, compute_interval_arrays, run_np_continuous_static
from rev1_experiments import posonly_cqr_pi0
from rev2_experiments import li2026_opt_pi0, interp_total_at_cov

OUT_DIR = r"d:\谷歌\反重力\第五篇\results_rev10"
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    # 4.3: Verify ALL SolarHourly positive test events are in 05:00-18:00
    Ys, cfgs = load_solar_hourly(last_hours=4392)
    Ns, Ts = Ys.shape
    ts_ = max(max(cfgs["lags"]), max(cfgs["windows"]))
    ttr_ = max(ts_ + 12, int(Ts * 0.50))
    tca_ = max(ttr_ + 8, int(Ts * 0.75))
    yte_s = Ys[:, tca_:]
    hrs = np.arange(tca_, Ts) % 24
    dm = np.broadcast_to(np.isin(hrs, cfgs["day_hours"])[None, :], yte_s.shape)
    n_pos_all = int((yte_s > 0).sum())
    n_pos_day = int((dm & (yte_s > 0)).sum())
    n_pos_night = int((~dm & (yte_s > 0)).sum())
    print(f"[4.3 SolarHourly] n_pos_all={n_pos_all}, n_pos_day={n_pos_day}, n_pos_night={n_pos_night}")

    # N2: RainDaily dry-day threshold sensitivity with stratified NP-Pi0-Hurdle-Wz-Env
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
        zt = conformal_quantile(p_c[yc == 0], 0.99)
        hzt = (p_t <= zt).reshape(-1)
        yf = yt.reshape(-1)
        pm, zm = yf > 0, yf == 0
        rr = {"threshold_mm": lbl, "test_zero_rate": float((yt == 0).mean())}
        for mn in ["SplitCP-1S", "PosOnly-Pi0-LogCQR", "Li2026-Opt-LogCQR", "NP-Pi0-Hurdle-Wz-Env", "NP-Hurdle-Wz-Env"]:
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
                elif mn == "NP-Pi0-Hurdle-Wz-Env":
                    l, h, _ = run_np_continuous_static(yc, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=b_idx, strat_te=b_idx, as_envelope=True)
                    arr = compute_interval_arrays(yf, l.reshape(-1), h.reshape(-1), alpha=0.10)
                else:
                    l, h, _ = run_np_continuous_static(yc, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=True)
                    arr = compute_interval_arrays(yf, l.reshape(-1), h.reshape(-1), alpha=0.10)
                cps.append(float(arr["covered"][pm].mean()))
                wzs.append(float(arr["width"][zm].mean()))
                fzs.append(float(arr["far_zero"][zm].mean()))
            wz, _, _ = interp_total_at_cov(np.array(cps), np.array(wzs), np.array(fzs), 0.90)
            rr[f"{mn}_wz"] = wz
        r_rows.append(rr)
        print(f"  {lbl}mm z_te={rr['test_zero_rate']:.3f} SplitCP={rr['SplitCP-1S_wz']:.3f} PosLog={rr['PosOnly-Pi0-LogCQR_wz']:.3f} LiOpt={rr['Li2026-Opt-LogCQR_wz']:.3f} NP-pi0={rr['NP-Pi0-Hurdle-Wz-Env_wz']:.3f} NP-glob={rr['NP-Hurdle-Wz-Env_wz']:.3f}", flush=True)
    df = pd.DataFrame(r_rows)
    df.to_csv(os.path.join(OUT_DIR, "n2_rain_thresholds_strat.csv"), index=False)
    print("\nDONE ROUND 10 CHECKS.")


if __name__ == "__main__":
    main()
