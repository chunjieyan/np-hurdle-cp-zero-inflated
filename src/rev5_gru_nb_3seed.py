"""Round 5 standalone 3-seed PyTorch GRU-NB runner (item 4.2).
Adds PosOnly-Pi0-LogCQR, Li2026-Opt-Abs, and Li2026-Opt-LogCQR using exact truncated-NB
positive conditional quantiles and positive conditional mean, across seeds {42, 123, 2026}
on M5 and USGSQuakes.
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
from scipy.special import gammaln
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=UserWarning)
sys.path.insert(0, os.path.dirname(__file__))

from phase2_runner import load_all_datasets, PI0_BINS, PI0_LABELS
from phase2_conformal import (
    conformal_quantile, compute_interval_arrays, compute_discrete_set_arrays,
    np_scores_discrete, run_np_discrete_static,
)
from rev1_experiments import posonly_splitcp, posonly_cqr_pi0
from rev2_experiments import li2026_opt_pi0
from rev3_experiments import zero_mask
from rev4_fast_gbdt import interp_pareto_adj, GRUNegBin, nb_log_pmf_torch

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev5")
os.makedirs(OUT_DIR, exist_ok=True)


def nb_pmf_chunked(mu: np.ndarray, r: np.ndarray, y_max: int, chunk: int = 25000):
    M = len(mu)
    ys = np.arange(1, y_max + 1, dtype=np.float32)
    p_pos = np.empty(M, dtype=np.float32)
    f_plus = np.empty((M, y_max), dtype=np.float32)
    gl_y = gammaln(ys + 1.0).astype(np.float32)
    for st in range(0, M, chunk):
        ed = min(M, st + chunk)
        m_ = np.maximum(mu[st:ed], 1e-5).astype(np.float32)[:, None]
        r_ = np.maximum(r[st:ed], 0.05).astype(np.float32)[:, None]
        lr = np.log(r_)
        lrm = np.log(r_ + m_)
        lm = np.log(m_)
        log_p0 = r_ * (lr - lrm)
        p0 = np.clip(np.exp(np.clip(log_p0, -40.0, 0.0)), 1e-7, 1.0 - 1e-7)
        p_pos[st:ed] = (1.0 - p0)[:, 0]
        lp = gammaln(ys[None, :] + r_) - gammaln(r_) - gl_y[None, :] + r_ * (lr - lrm) + ys[None, :] * (lm - lrm)
        pmf = np.exp(np.clip(lp, -40.0, 0.0))
        s = np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
        f_plus[st:ed] = pmf / s
    return p_pos, f_plus


def pmf_quantiles_and_mean(f_plus: np.ndarray, levels: tuple[float, ...], chunk: int = 50000):
    """Exact positive-conditional truncated-NB quantiles & mean over 1..y_max."""
    N, T, K = f_plus.shape
    fp2 = f_plus.reshape(-1, K)
    M = fp2.shape[0]
    ys = np.arange(1, K + 1, dtype=np.float32)
    qs = {lv: np.empty(M, dtype=np.float32) for lv in levels}
    mu_pos = np.empty(M, dtype=np.float32)
    for st in range(0, M, chunk):
        ed = min(M, st + chunk)
        blk = fp2[st:ed]
        mu_pos[st:ed] = blk @ ys
        cdf = np.cumsum(blk, axis=1)
        for lv in levels:
            idx = np.argmax(cdf >= lv, axis=1)
            qs[lv][st:ed] = (idx + 1).astype(np.float32)
    return {lv: v.reshape(N, T) for lv, v in qs.items()}, mu_pos.reshape(N, T)


def run_gru_nb_seed(Y: np.ndarray, name: str, seq_len: int = 28, seed: int = 42, epochs: int = 10):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, T = Y.shape
    t_tr_end = int(T * 0.50)
    t_cal_end = int(T * 0.75)
    y_max = int(max(22, min(120, math.ceil(1.5 * float(Y[:, :t_tr_end].max())))))
    zrs = zero_mask(Y[:, :t_cal_end]).mean(axis=1)
    bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
    Y_l = np.log1p(np.maximum(Y, 0.0)).astype(np.float32)
    Y_ind = (Y > 0.0).astype(np.float32)
    s_dow = np.sin(2.0 * math.pi * np.arange(T, dtype=np.float32) / 7.0)
    rng = np.random.default_rng(seed)
    n_pairs = min(100000, N * (t_tr_end - seq_len))
    ii_s = rng.integers(0, N, size=n_pairs)
    tt_s = rng.integers(seq_len, t_tr_end, size=n_pairs)
    X_tr = np.empty((n_pairs, seq_len, 3), dtype=np.float32)
    y_tr = Y[ii_s, tt_s].astype(np.float32)
    for k in range(n_pairs):
        i, t = ii_s[k], tt_s[k]
        X_tr[k, :, 0] = Y_l[i, t - seq_len:t]
        X_tr[k, :, 1] = Y_ind[i, t - seq_len:t]
        X_tr[k, :, 2] = s_dow[t - seq_len:t]

    model = GRUNegBin(in_dim=3, hidden=48).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n_pairs)
        for st in range(0, n_pairs, 512):
            b = perm[st:st + 512]
            mu, r = model(torch.from_numpy(X_tr[b]).to(device))
            loss = -nb_log_pmf_torch(torch.from_numpy(y_tr[b]).to(device), mu, r).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    del X_tr, y_tr
    gc.collect()

    model.eval()

    def pred_range(t0_, t1_):
        nt = t1_ - t0_
        mu_o = np.empty((N, nt), dtype=np.float32)
        r_o = np.empty((N, nt), dtype=np.float32)
        with torch.no_grad():
            for ti, t in enumerate(range(t0_, t1_)):
                xb = np.empty((N, seq_len, 3), dtype=np.float32)
                xb[:, :, 0] = Y_l[:, t - seq_len:t]
                xb[:, :, 1] = Y_ind[:, t - seq_len:t]
                xb[:, :, 2] = s_dow[None, t - seq_len:t]
                m_, r_ = model(torch.from_numpy(xb).to(device))
                mu_o[:, ti] = m_.cpu().numpy()
                r_o[:, ti] = r_.cpu().numpy()
        return mu_o, r_o

    mu_c, r_c = pred_range(t_tr_end, t_cal_end)
    mu_t, r_t = pred_range(t_cal_end, T)
    y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
    Tc, Tt = y_cal.shape[1], y_te.shape[1]
    p_c, fp_c = nb_pmf_chunked(mu_c.reshape(-1), r_c.reshape(-1), y_max)
    p_c = p_c.reshape(N, Tc)
    fp_c = fp_c.reshape(N, Tc, y_max)
    p_t, fp_t = nb_pmf_chunked(mu_t.reshape(-1), r_t.reshape(-1), y_max)
    p_t = p_t.reshape(N, Tt)
    fp_t = fp_t.reshape(N, Tt, y_max)
    auc = float(roc_auc_score((y_te > 0).reshape(-1), p_t.reshape(-1)))

    # Positive conditional truncated-NB quantiles & positive mean
    levels = (0.01, 0.025, 0.05, 0.95, 0.975, 0.99)
    qc, mup_c = pmf_quantiles_and_mean(fp_c, levels)
    qt, mup_t = pmf_quantiles_and_mean(fp_t, levels)

    sc_wz_c = np_scores_discrete(p_c, fp_c, "w_zero")
    sc_wz_t = np_scores_discrete(p_t, fp_t, "w_zero")
    sc_fp_c = np_scores_discrete(p_c, fp_c, "f_plus")
    sc_fp_t = np_scores_discrete(p_t, fp_t, "f_plus")
    z_thr = conformal_quantile(p_c[zero_mask(y_cal)], 0.99)
    hz_te = (p_t <= z_thr).reshape(-1)
    y_flat = y_te.reshape(-1)
    pm = y_flat > 0
    zm = y_flat == 0

    bl_grid = [0.005, 0.01, 0.015] + [round(0.02 + 0.005 * j, 3) for j in range(27)]
    np_grid = [round(0.02 + 0.01 * j, 2) for j in range(24)]
    q_map = {"98": (0.01, 0.99), "95": (0.025, 0.975), "90": (0.05, 0.95)}

    rows_sweep = []
    specs = [
        ("PosOnly-Pi0-SplitCP", bl_grid),
        ("PosOnly-Pi0-LogCQR", bl_grid),
        ("Li2026-Opt-LogCQR", bl_grid),
        ("PureDensity-Pi0", np_grid),
        ("NP-Pi0-Hurdle-Wz-Env", np_grid),
        ("NP-Hurdle-Wz-Env", np_grid),
    ]
    for meth, grid in specs:
        for a_nom in grid:
            tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
            qlo_lv, qhi_lv = q_map[tag]
            if meth == "PosOnly-Pi0-SplitCP":
                lp, hp = posonly_splitcp(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx=bin_idx)
                ar = compute_interval_arrays(y_flat, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
            elif meth == "PosOnly-Pi0-LogCQR":
                lp, hp = posonly_cqr_pi0(y_cal, qc[qlo_lv], qc[qhi_lv], y_te, qt[qlo_lv], qt[qhi_lv], a_nom, bin_idx, log_scale=True)
                ar = compute_interval_arrays(y_flat, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
            elif meth == "Li2026-Opt-LogCQR":
                lp, hp = li2026_opt_pi0(y_cal, p_c, mup_c, qc[qlo_lv], qc[qhi_lv], y_te, p_t, mup_t, qt[qlo_lv], qt[qhi_lv], a_nom, bin_idx, score_type="logcqr")
                ar = compute_interval_arrays(y_flat, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
            elif meth == "PureDensity-Pi0":
                inc = run_np_discrete_static(y_cal, sc_fp_c, sc_fp_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                ar = compute_discrete_set_arrays(y_flat, inc.reshape(-1, y_max), hz_te, alpha=0.10, y_max_grid=y_max, as_envelope=False)
            elif meth == "NP-Pi0-Hurdle-Wz-Env":
                inc = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                ar = compute_discrete_set_arrays(y_flat, inc.reshape(-1, y_max), hz_te, alpha=0.10, y_max_grid=y_max, as_envelope=True)
            else:
                inc = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                ar = compute_discrete_set_arrays(y_flat, inc.reshape(-1, y_max), hz_te, alpha=0.10, y_max_grid=y_max, as_envelope=True)
            rows_sweep.append({
                "dataset": name, "backbone": "GRU-NB", "seed": seed, "auc": auc,
                "method": meth, "alpha_nom": a_nom,
                "cov_pos": float(ar["covered"][pm].mean()),
                "w_zero": float(ar["width"][zm].mean()),
                "far_zero": float(ar["far_zero"][zm].mean()),
            })

    del fp_c, fp_t, sc_wz_c, sc_wz_t, sc_fp_c, sc_fp_t, qc, qt, mup_c, mup_t
    gc.collect()
    print(f"  [{name} GRU-NB s={seed}] AUC={auc:.3f} done in {time.time()-t0:.1f}s", flush=True)
    return rows_sweep


def main():
    seeds = (42, 123, 2026)
    all_sweeps = []
    for Y, cfg in load_all_datasets():
        name = cfg["name"]
        if name not in ("M5", "USGSQuakes"):
            continue
        for sd in seeds:
            all_sweeps.extend(run_gru_nb_seed(Y, name, seq_len=cfg["seq_len"], seed=sd, epochs=10))
            pd.DataFrame(all_sweeps).to_csv(os.path.join(OUT_DIR, "r42_gru_nb_3seed_sweep.csv"), index=False)

    df = pd.DataFrame(all_sweeps)
    agg_rows = []
    for (ds, meth), sub in df.groupby(["dataset", "method"]):
        s = sub.groupby("alpha_nom", as_index=False)[["cov_pos", "w_zero", "far_zero", "auc"]].mean().sort_values("alpha_nom")
        wz, fz, br = interp_pareto_adj(s["cov_pos"].to_numpy(), s["w_zero"].to_numpy(), s["far_zero"].to_numpy(), 0.90)
        # Per-seed std of interpolated w_zero
        sd_vals = []
        for sd_, g_ in sub.groupby("seed"):
            gs = g_.sort_values("alpha_nom")
            w_s, _, _ = interp_pareto_adj(gs["cov_pos"].to_numpy(), gs["w_zero"].to_numpy(), gs["far_zero"].to_numpy(), 0.90)
            sd_vals.append(w_s)
        agg_rows.append({
            "dataset": ds, "backbone": "GRU-NB", "method": meth,
            "auc_mean": float(sub.groupby("seed")["auc"].first().mean()),
            "w_zero": wz, "w_zero_std": float(np.std(sd_vals, ddof=1)) if len(sd_vals) > 1 else 0.0,
            "far_zero": fz, "bracketed": br, "n_seeds": int(sub["seed"].nunique()),
        })
    out_agg = pd.DataFrame(agg_rows)
    out_agg.to_csv(os.path.join(OUT_DIR, "r42_gru_nb_3seed.csv"), index=False)
    print(out_agg.to_string(index=False))
    print("\nALL R42 3-SEED GRU-NB DONE.")


if __name__ == "__main__":
    main()
