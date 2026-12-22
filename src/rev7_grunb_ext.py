"""Round 7 item 4.4: Test extending GRU-NB PosOnly-Pi0-LogCQR alpha grid up to 0.25 (and 0.30)
across 3 seeds on M5 and USGSQuakes to confirm whether it brackets 0.900 or stays flat at y=1 ties.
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
import torch

warnings.filterwarnings("ignore", category=UserWarning)
sys.path.insert(0, os.path.dirname(__file__))

from phase2_runner import load_all_datasets, PI0_BINS, PI0_LABELS
from phase2_conformal import conformal_quantile, compute_interval_arrays
from rev1_experiments import posonly_cqr_pi0
from rev3_experiments import zero_mask
from rev4_fast_gbdt import GRUNegBin, nb_log_pmf_torch
from rev5_gru_nb_3seed import nb_pmf_chunked, pmf_quantiles_and_mean

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev7")
os.makedirs(OUT_DIR, exist_ok=True)


def run_ext(Y, name, seq_len, seed, epochs=10):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, T = Y.shape
    t_tr_end, t_cal_end = int(T * 0.50), int(T * 0.75)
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

    def pred(t0_, t1_):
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
                mu_o[:, ti] = m_.cpu().numpy(); r_o[:, ti] = r_.cpu().numpy()
        return mu_o, r_o

    mu_c, r_c = pred(t_tr_end, t_cal_end)
    mu_t, r_t = pred(t_cal_end, T)
    y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
    p_c, fp_c = nb_pmf_chunked(mu_c.reshape(-1), r_c.reshape(-1), y_max)
    p_t, fp_t = nb_pmf_chunked(mu_t.reshape(-1), r_t.reshape(-1), y_max)
    p_c = p_c.reshape(N, y_cal.shape[1]); fp_c = fp_c.reshape(N, y_cal.shape[1], y_max)
    p_t = p_t.reshape(N, y_te.shape[1]); fp_t = fp_t.reshape(N, y_te.shape[1], y_max)
    qc, _ = pmf_quantiles_and_mean(fp_c, (0.05, 0.95))
    qt, _ = pmf_quantiles_and_mean(fp_t, (0.05, 0.95))
    z_thr = conformal_quantile(p_c[zero_mask(y_cal)], 0.99)
    hz_te = (p_t <= z_thr).reshape(-1)
    yf = y_te.reshape(-1); pm = yf > 0; zm = yf == 0
    rows = []
    for a_nom in (0.10, 0.15, 0.18, 0.20, 0.22, 0.25, 0.30, 0.35):
        lp, hp = posonly_cqr_pi0(y_cal, qc[0.05], qc[0.95], y_te, qt[0.05], qt[0.95], a_nom, bin_idx, log_scale=True)
        ar = compute_interval_arrays(yf, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
        rows.append({"dataset": name, "seed": seed, "alpha_nom": a_nom, "cov_pos": float(ar["covered"][pm].mean()), "w_zero": float(ar["width"][zm].mean())})
    del fp_c, fp_t, qc, qt; gc.collect()
    return rows


def main():
    rows = []
    for Y, cfg in load_all_datasets():
        if cfg["name"] not in ("M5", "USGSQuakes"):
            continue
        for sd in (42, 123, 2026):
            rows.extend(run_ext(Y, cfg["name"], cfg["seq_len"], sd, epochs=10))
            print(f"  [{cfg['name']} s={sd}] done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "r44_grunb_poslogcqr_ext.csv"), index=False)
    print(df.groupby(["dataset", "alpha_nom"])[["cov_pos", "w_zero"]].mean().round(4))
    print("DONE 4.4.")


if __name__ == "__main__":
    main()
