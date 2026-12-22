"""Round 4 Neural Stratified Runner (R1 Scheme A + 3.10):
Computes stratified static NP-Pi0-Hurdle-W0-Env & -Set (full alpha sweep) and
Li2026-Opt-LogCQR (alpha=0.10 stratum coverage for Table 3 / 3.10) on DLinear
and PatchTST-tiny (3 seeds each, all 5 datasets) using PyTorch CUDA.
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
from rev2_experiments import li2026_opt_pi0
from rev3_experiments import zero_mask

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev4")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    datasets = load_all_datasets()
    np_grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
    seeds = (42, 123, 2026)
    rows_sweep = []
    rows_strata = []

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
        zrs = zero_mask(Y[:, :t_cal_end]).mean(axis=1)
        bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
        prim_mask = np.ones((N, T_te), dtype=bool)
        if "day_hours" in cfg:
            hrs = np.arange(t_cal_end, T) % 24
            prim_mask = np.broadcast_to(np.isin(hrs, cfg["day_hours"])[None, :], (N, T_te)).copy()
        zm_m = (prim_mask & zero_mask(y_te)).reshape(-1)
        pm_m = (prim_mask & (y_te > 0.0)).reshape(-1)
        mm_m = prim_mask.reshape(-1)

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
                lm_c, lm_t = base["lmu"][:, t_tr_end:t_cal_end], base["lmu"][:, t_cal_end:]
                ls_c, ls_t = base["lsig"][:, t_tr_end:t_cal_end], base["lsig"][:, t_cal_end:]
                mup_c = np.exp(np.clip(lm_c + 0.5 * ls_c ** 2, -20.0, 15.0))
                mup_t = np.exp(np.clip(lm_t + 0.5 * ls_t ** 2, -20.0, 15.0))
                z_thr = conformal_quantile(p_c[zero_mask(y_cal)], 0.99) if zero_mask(y_cal).any() else 1.0
                hz_te = (p_t <= z_thr).reshape(-1)

                def rec_st(m, arr):
                    c2 = arr["covered"].reshape(N, T_te)
                    for b, bl in enumerate(PI0_LABELS):
                        bm = np.zeros((N, T_te), dtype=bool); bm[bin_idx == b, :] = True
                        pmb = bm & (y_te > 0.0)
                        if pmb.any():
                            rows_strata.append({"dataset": name, "backbone": bb, "seed": sd, "method": m, "stratum": bl, "n_pos": int(pmb.sum()), "cov_pos": float(c2[pmb].mean())})

                # Li2026-Opt-LogCQR at alpha=0.10 for Table 3 (3.10)
                lo_, ho_ = li2026_opt_pi0(
                    y_cal, p_c, mup_c, base["pqlo_90"][:, t_tr_end:t_cal_end], base["pqhi_90"][:, t_tr_end:t_cal_end],
                    y_te, p_t, mup_t, base["pqlo_90"][:, t_cal_end:], base["pqhi_90"][:, t_cal_end:],
                    0.10, bin_idx, score_type="logcqr",
                )
                rec_st("Li2026-Opt-LogCQR", compute_interval_arrays(y_flat, lo_.reshape(-1), ho_.reshape(-1), alpha=0.10, has_zero_atom=hz_te))

                if is_disc:
                    fp_c, fp_t = extract_fplus_slice(base, N, t_tr_end, t_cal_end), extract_fplus_slice(base, N, t_cal_end, T)
                    sc_c, sc_t = np_scores_discrete(p_c, fp_c, "w_zero"), np_scores_discrete(p_t, fp_t, "w_zero")
                    for a_nom in np_grid:
                        inc = run_np_discrete_static(y_cal, sc_c, sc_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                        ae = compute_discrete_set_arrays(y_flat, inc.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                        rows_sweep.append({"dataset": name, "backbone": bb, "seed": sd, "method": "NP-Pi0-Hurdle-Wz-Env", "alpha_nom": a_nom, "cov_pos": float(ae["covered"][pm_m].mean()), "w_all": float(ae["width"][mm_m].mean()), "w_zero": float(ae["width"][zm_m].mean()), "w_pos": float(ae["width"][pm_m].mean()), "far_zero": float(ae["far_zero"][zm_m].mean()), "winkler_all": float(ae["winkler"][mm_m].mean()), "nv_cost_49": float(ae["nv49"][mm_m].mean())})
                        if abs(a_nom - 0.10) < 1e-6:
                            rec_st("NP-Pi0-Hurdle-Wz-Env", ae)
                else:
                    for a_nom in np_grid:
                        le, he, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                        ae = compute_interval_arrays(y_flat, le.reshape(-1), he.reshape(-1), alpha=0.10)
                        rows_sweep.append({"dataset": name, "backbone": bb, "seed": sd, "method": "NP-Pi0-Hurdle-Wz-Env", "alpha_nom": a_nom, "cov_pos": float(ae["covered"][pm_m].mean()), "w_all": float(ae["width"][mm_m].mean()), "w_zero": float(ae["width"][zm_m].mean()), "w_pos": float(ae["width"][pm_m].mean()), "far_zero": float(ae["far_zero"][zm_m].mean()), "winkler_all": float(ae["winkler"][mm_m].mean()), "nv_cost_49": float(ae["nv49"][mm_m].mean())})
                        if abs(a_nom - 0.10) < 1e-6:
                            rec_st("NP-Pi0-Hurdle-Wz-Env", ae)

                print(f"  [{name} {bb} s={sd}] {time.time()-t0:.1f}s", flush=True)
                del base
                if is_disc:
                    del fp_c, fp_t, sc_c, sc_t
                gc.collect()
        # Incremental checkpoint save!
        pd.DataFrame(rows_sweep).to_csv(os.path.join(OUT_DIR, "r1a_neural_strat_sweep.csv"), index=False)
        pd.DataFrame(rows_strata).to_csv(os.path.join(OUT_DIR, "r1a_neural_strat_alpha10.csv"), index=False)

    print(f"\nALL ROUND 4 NEURAL STRATIFIED RESULTS SAVED TO {OUT_DIR}")


if __name__ == "__main__":
    main()
