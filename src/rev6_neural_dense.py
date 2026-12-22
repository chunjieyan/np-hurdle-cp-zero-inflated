"""Round 6 Neural Dense-Grid Runner (N1 for DLinear & PatchTST):
Matches Table 4's exact dense alpha grid (step 0.005 on [0.02, 0.15] plus 0.005/0.01/0.015
for baselines; step 0.01 on [0.02, 0.25] for NP methods) across all 5 datasets x 2 neural
backbones x 3 seeds, outputting results_rev6/n1_neural_dense_sweep.csv.
"""
from __future__ import annotations
import gc
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
sys.path.insert(0, os.path.dirname(__file__))

from phase2_runner import load_all_datasets, extract_fplus_slice, PI0_BINS, PI0_LABELS
from phase2_models import fit_predict_torch_hurdle
from phase2_conformal import (
    conformal_quantile, compute_interval_arrays, compute_discrete_set_arrays,
    np_scores_discrete, run_np_discrete_static, run_np_continuous_static,
)
from rev1_experiments import posonly_splitcp, posonly_cqr_pi0, li2026_twostage_pi0
from rev2_experiments import li2026_opt_pi0
from rev3_experiments import zero_mask

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev6")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    t_all = time.time()
    dense_bl = [0.005, 0.01, 0.015] + [round(0.02 + 0.005 * j, 3) for j in range(27)]
    dense_np = [round(0.02 + 0.01 * j, 2) for j in range(24)]
    seeds = (42, 123, 2026)
    rows = []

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
        zm_m = (prim_mask & zero_mask(y_te)).reshape(-1)
        pm_m = (prim_mask & (y_te > 0.0)).reshape(-1)

        for bb in ("DLinear", "PatchTST"):
            arch = "dlinear" if bb == "DLinear" else "patchtst"
            for sd in seeds:
                t0 = time.time()
                base = fit_predict_torch_hurdle(
                    Y, arch=arch, t_tr_end=t_tr_end, seq_len=cfg["seq_len"], horizon=1,
                    include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=is_disc,
                    k_exact=12, epochs=12, batch_size=512, lr=2e-3, seed=sd, max_train_samples=180000,
                )
                p_c, p_t = base["p_hat"][:, t_tr_end:t_cal_end], base["p_hat"][:, t_cal_end:]
                mu_c, mu_t = base["mu_marg"][:, t_tr_end:t_cal_end], base["mu_marg"][:, t_cal_end:]
                lm_c, lm_t = base["lmu"][:, t_tr_end:t_cal_end], base["lmu"][:, t_cal_end:]
                ls_c, ls_t = base["lsig"][:, t_tr_end:t_cal_end], base["lsig"][:, t_cal_end:]
                mup_c = np.exp(np.clip(lm_c + 0.5 * ls_c ** 2, -20.0, 15.0))
                mup_t = np.exp(np.clip(lm_t + 0.5 * ls_t ** 2, -20.0, 15.0))
                z_thr = conformal_quantile(p_c[zero_mask(y_cal)], 0.99) if zero_mask(y_cal).any() else 1.0
                hz_te = (p_t <= z_thr).reshape(-1)

                def rec(meth, a_nom, arr):
                    rows.append({
                        "dataset": name, "backbone": bb, "seed": sd, "method": meth, "alpha_nom": a_nom,
                        "cov_pos": float(arr["covered"][pm_m].mean()),
                        "w_zero": float(arr["width"][zm_m].mean()),
                        "far_zero": float(arr["far_zero"][zm_m].mean()),
                    })

                for a_nom in dense_bl:
                    tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                    lql_c, lqh_c = base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end]
                    lql_t, lqh_t = base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:]
                    pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                    pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]

                    hp1 = np.zeros_like(y_te)
                    for i in range(N):
                        hp1[i] = np.maximum(0.0, mu_t[i] + conformal_quantile(y_cal[i] - mu_c[i], 1.0 - a_nom))
                    rec("PerSeries-SplitCP-1S", a_nom, compute_interval_arrays(y_flat, np.zeros_like(y_flat), hp1.reshape(-1), alpha=0.10))

                    lp, hp = posonly_splitcp(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx=bin_idx)
                    rec("PosOnly-Pi0-SplitCP", a_nom, compute_interval_arrays(y_flat, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                    ll, hl = posonly_cqr_pi0(y_cal, lql_c, lqh_c, y_te, lql_t, lqh_t, a_nom, bin_idx, log_scale=True)
                    rec("PosOnly-Pi0-LogCQR", a_nom, compute_interval_arrays(y_flat, ll.reshape(-1), hl.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                    la, ha = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="abs")
                    rec("Li2026-Opt-Abs", a_nom, compute_interval_arrays(y_flat, la.reshape(-1), ha.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                    lo_, ho_ = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="logcqr")
                    rec("Li2026-Opt-LogCQR", a_nom, compute_interval_arrays(y_flat, lo_.reshape(-1), ho_.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                    ln, hn = li2026_twostage_pi0(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom, bin_idx)
                    rec("TwoStage-Naive-Half", a_nom, compute_interval_arrays(y_flat, ln.reshape(-1), hn.reshape(-1), alpha=0.10, has_zero_atom=hz_te))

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
                        rec("PureDensity-Pi0", a_nom, compute_discrete_set_arrays(y_flat, inc_f.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=False))
                        inc_s = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                        rec("NP-Pi0-Hurdle-Wz-Env", a_nom, compute_discrete_set_arrays(y_flat, inc_s.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=True))
                        inc_u = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                        rec("NP-Hurdle-Wz-Env", a_nom, compute_discrete_set_arrays(y_flat, inc_u.reshape(-1, ym), hz_te, alpha=0.10, y_max_grid=ym, as_envelope=True))
                    del fp_c, fp_t, sc_wz_c, sc_wz_t, sc_fp_c, sc_fp_t
                else:
                    for a_nom in dense_np:
                        l, h, hz = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="f_plus", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=False)
                        rec("PureDensity-Pi0", a_nom, compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1)))
                        ls_, hs_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                        rec("NP-Pi0-Hurdle-Wz-Env", a_nom, compute_interval_arrays(y_flat, ls_.reshape(-1), hs_.reshape(-1), alpha=0.10))
                        lu_, hu_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=True)
                        rec("NP-Hurdle-Wz-Env", a_nom, compute_interval_arrays(y_flat, lu_.reshape(-1), hu_.reshape(-1), alpha=0.10))

                del base
                gc.collect()
                print(f"  [{name} {bb} s={sd}] {time.time()-t0:.1f}s", flush=True)

        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "n1_neural_dense_sweep.csv"), index=False)

    print(f"\nALL REV6 NEURAL DENSE CHECKS DONE in {time.time()-t_all:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
