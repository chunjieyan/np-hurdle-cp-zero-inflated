"""Standalone low-RAM Round 4 runner for R3 (k_exact in {6,12,24}) and
Minor #3 (native PyTorch GRU-NB / DeepAR-style Negative Binomial model) on M5 & USGSQuakes.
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
from phase2_runner import load_all_datasets, extract_fplus_slice, PI0_BINS, PI0_LABELS
from phase2_models import fit_predict_gbdt_full
from phase2_conformal import (
    conformal_quantile, compute_interval_arrays, compute_discrete_set_arrays,
    np_scores_discrete, run_np_discrete_static,
)
from rev1_experiments import posonly_splitcp
from rev3_experiments import zero_mask
from rev4_fast_gbdt import interp_pareto_adj, GRUNegBin, nb_log_pmf_torch

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev4")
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
        lr = np.log(r_); lrm = np.log(r_ + m_); lm = np.log(m_)
        log_p0 = r_ * (lr - lrm)
        p0 = np.clip(np.exp(np.clip(log_p0, -40.0, 0.0)), 1e-7, 1.0 - 1e-7)
        p_pos[st:ed] = (1.0 - p0)[:, 0]
        lp = gammaln(ys[None, :] + r_) - gammaln(r_) - gl_y[None, :] + r_ * (lr - lrm) + ys[None, :] * (lm - lrm)
        pmf = np.exp(np.clip(lp, -40.0, 0.0))
        s = np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
        f_plus[st:ed] = pmf / s
    return p_pos, f_plus


def run_gru_nb(Y: np.ndarray, name: str, seq_len: int = 28, seed: int = 42, epochs: int = 10):
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, T = Y.shape
    t_tr_end = int(T * 0.50); t_cal_end = int(T * 0.75)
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
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sched.step()
    del X_tr, y_tr; gc.collect()

    model.eval()
    def pred_range(t0_, t1_):
        nt = t1_ - t0_
        mu_o = np.empty((N, nt), dtype=np.float32)
        r_o = np.empty((N, nt), dtype=np.float32)
        with torch.no_grad():
            for ti, t in enumerate(range(t0_, t1_)):
                xb = np.empty((N, seq_len, 3), dtype=np.float32)
                xb[:, :, 0] = Y_l[:, t - seq_len:t]; xb[:, :, 1] = Y_ind[:, t - seq_len:t]; xb[:, :, 2] = s_dow[None, t - seq_len:t]
                m_, r_ = model(torch.from_numpy(xb).to(device))
                mu_o[:, ti] = m_.cpu().numpy(); r_o[:, ti] = r_.cpu().numpy()
        return mu_o, r_o

    mu_c, r_c = pred_range(t_tr_end, t_cal_end)
    mu_t, r_t = pred_range(t_cal_end, T)
    y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
    Tc, Tt = y_cal.shape[1], y_te.shape[1]
    p_c, fp_c = nb_pmf_chunked(mu_c.reshape(-1), r_c.reshape(-1), y_max)
    p_c = p_c.reshape(N, Tc); fp_c = fp_c.reshape(N, Tc, y_max)
    p_t, fp_t = nb_pmf_chunked(mu_t.reshape(-1), r_t.reshape(-1), y_max)
    p_t = p_t.reshape(N, Tt); fp_t = fp_t.reshape(N, Tt, y_max)
    auc = float(roc_auc_score((y_te > 0).reshape(-1), p_t.reshape(-1)))

    sc_wz_c = np_scores_discrete(p_c, fp_c, "w_zero"); sc_wz_t = np_scores_discrete(p_t, fp_t, "w_zero")
    sc_fp_c = np_scores_discrete(p_c, fp_c, "f_plus"); sc_fp_t = np_scores_discrete(p_t, fp_t, "f_plus")
    z_thr = conformal_quantile(p_c[zero_mask(y_cal)], 0.99); hz_te = (p_t <= z_thr).reshape(-1)
    y_flat = y_te.reshape(-1); pm = y_flat > 0; zm = y_flat == 0
    rows = []
    for meth, grid in [
        ("PosOnly-Pi0-SplitCP", [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]),
        ("PureDensity-Pi0", [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]),
        ("NP-Pi0-Hurdle-Wz-Env", [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]),
        ("NP-Hurdle-Wz-Env", [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]),
    ]:
        cps, wzs, fzs = [], [], []
        for a_nom in grid:
            if meth == "PosOnly-Pi0-SplitCP":
                lp, hp = posonly_splitcp(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx=bin_idx)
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
            cps.append(float(ar["covered"][pm].mean())); wzs.append(float(ar["width"][zm].mean())); fzs.append(float(ar["far_zero"][zm].mean()))
        wz, fz, br = interp_pareto_adj(cps, wzs, fzs, 0.90)
        rows.append({"dataset": name, "backbone": "GRU-NB", "auc": auc, "method": meth, "w_zero": wz, "far_zero": fz, "bracketed": br})
    del fp_c, fp_t, sc_wz_c, sc_wz_t, sc_fp_c, sc_fp_t; gc.collect()
    print(f"  [{name} GRU-NB] AUC={auc:.3f} done in {time.time()-t0:.1f}s", flush=True)
    return rows


def main():
    rows_k = []
    rows_nb = []
    np_grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
    for Y, cfg in load_all_datasets():
        name = cfg["name"]
        if name not in ("M5", "USGSQuakes"):
            continue
        N, T = Y.shape
        t_start = max(max(cfg["lags"]), max(cfg["windows"]))
        t_tr_end = max(t_start + 12, int(T * 0.50))
        t_cal_end = max(t_tr_end + 8, int(T * 0.75))
        y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
        y_flat = y_te.reshape(-1); pm = y_flat > 0; zm = y_flat == 0
        zrs = zero_mask(Y[:, :t_cal_end]).mean(axis=1)
        bi = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)

        kes = (6, 12, 24) if name == "M5" else (6, 12, 16)
        for ke in kes:
            t0 = time.time()
            try:
                bk = fit_predict_gbdt_full(
                    Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
                    include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=True,
                    k_exact=ke, seed=42, max_train_rows=180000, fit_all_quantiles=False,
                )
            except ValueError as e:
                print(f"  [{name} k_exact={ke}] SKIPPED ({e})", flush=True)
                continue
            fpc = extract_fplus_slice(bk, N, t_tr_end, t_cal_end)
            fpt = extract_fplus_slice(bk, N, t_cal_end, T)
            pc, pt = bk["p_hat"][:, t_tr_end:t_cal_end], bk["p_hat"][:, t_cal_end:]
            swc, swt = np_scores_discrete(pc, fpc, "w_zero"), np_scores_discrete(pt, fpt, "w_zero")
            zk = conformal_quantile(pc[zero_mask(y_cal)], 0.99); hzk = (pt <= zk).reshape(-1)
            ym = bk["y_max_grid"]
            for m_lbl, strat in [("NP-Pi0-Hurdle-Wz-Env", True), ("NP-Hurdle-Wz-Env", False)]:
                cps, wzs, fzs = [], [], []
                for a_nom in np_grid:
                    inc = run_np_discrete_static(y_cal, swc, swt, alpha=a_nom, strat_cal=(bi if strat else None), strat_te=(bi if strat else None))
                    ar = compute_discrete_set_arrays(y_flat, inc.reshape(-1, ym), hzk, alpha=0.10, y_max_grid=ym, as_envelope=True)
                    cps.append(float(ar["covered"][pm].mean())); wzs.append(float(ar["width"][zm].mean())); fzs.append(float(ar["far_zero"][zm].mean()))
                wz, fz, br = interp_pareto_adj(cps, wzs, fzs, 0.90)
                rows_k.append({"dataset": name, "k_exact": ke, "method": m_lbl, "w_zero": wz, "far_zero": fz, "bracketed": br})
            del bk, fpc, fpt, swc, swt; gc.collect()
            print(f"  [{name} k_exact={ke}] done in {time.time()-t0:.1f}s", flush=True)

        rows_nb.extend(run_gru_nb(Y, name, seq_len=cfg["seq_len"], seed=42, epochs=10))
        pd.DataFrame(rows_k).to_csv(os.path.join(OUT_DIR, "r3_k_exact_ablation.csv"), index=False)
        pd.DataFrame(rows_nb).to_csv(os.path.join(OUT_DIR, "r3_gru_nb_results.csv"), index=False)

    print("ALL R3 (k_exact + GRU-NB) DONE.")


if __name__ == "__main__":
    main()
