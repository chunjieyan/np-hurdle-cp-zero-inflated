"""GBDT, GRU-NB, and diagnostic experiments:
Paired bootstraps, global-vs-global checks, per-stratum diagnostics, and k_exact ablations:
- R1-A: GBDT 3-seed paired cluster & block bootstrap (B=1,000) for STRATIFIED
        NP-Pi0-Hurdle-W0-Env vs all 6 stratified baselines.
- R1-B: GBDT 3-seed GLOBAL (unstratified) PosOnly-SplitCP, PosOnly-LogCQR,
        Li2026-Opt-LogCQR-Global, PureDensity vs unstratified NP-Hurdle-W0-Env.
- R2:   3-seed Li2026-Opt-Abs & -LogCQR per-stratum Cov_+ with n_cal1, n_cal2,
        n_test, fallback flags, and Wilson 95% binomial CIs (+ Naive-Half & NP-Pi0).
- R3:   k_exact in {6, 12, 24} ablation on M5 & USGSQuakes (GBDT s42);
        plus native PyTorch autoregressive GRU-NB (DeepAR-style Negative Binomial
        likelihood, zero separate hurdle head, zero k_exact cutoff!) on M5 & USGSQuakes.
- R4:   Matched Cov_+ ~ 0.900 surprise-event audit across ALL 5 methods
        (including UNSTRATIFIED NP-Hurdle-W0-Env!) with fine alpha selection so
        SolarHourly is compared at matched Cov_+ = 0.900 (not 0.90 vs 0.92).
- R5:   Batch-size-scaled EC-ACI-Event: gamma/|P_t| and gamma/sqrt(|P_t|)
        (Exact & Stab) across all 5 datasets.
- 3.6:  USGSQuakes TwoStage-Naive-Half dense alpha grid + save 1,000 cluster draws
        for fig5_usgs_bootstrap_hist.pdf.
- 3.8:  M5 unstratified random 1,500-SKU sample with Li2026-Opt-LogCQR & NP-Pi0-Env.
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
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, os.path.dirname(__file__))
from phase2_runner import load_all_datasets, extract_fplus_slice, PI0_BINS, PI0_LABELS
from run_pilot import load_m5_sample
from phase2_models import fit_predict_gbdt_full
from phase2_conformal import (
    SortedBuffer, conformal_quantile, compute_interval_arrays, compute_discrete_set_arrays,
    np_scores_discrete, lognormal_pdf, continuous_np_weight, lognormal_np_superlevel_interval,
    run_np_discrete_static, run_np_continuous_static,
)
from rev1_experiments import (
    lognormal_np_superlevel_exact, posonly_splitcp, posonly_cqr_pi0, li2026_twostage_pi0,
)
from rev2_experiments import li2026_opt_pi0
from rev3_experiments import (
    zero_mask, time_since_last_pos, run_np_phat_mondrian_discrete, run_np_phat_mondrian_continuous,
)

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev4")
os.makedirs(OUT_DIR, exist_ok=True)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return (max(0.0, ctr - rad), min(1.0, ctr + rad))


def interp_pareto_adj(cp, wz, fz=None, target: float = 0.90):
    cp = np.asarray(cp, dtype=float)
    wz = np.asarray(wz, dtype=float)
    fz = np.zeros_like(wz) if fz is None else np.asarray(fz, dtype=float)
    best = None
    for i in range(len(cp) - 1):
        c0, c1 = cp[i], cp[i + 1]
        if (c0 <= target <= c1) or (c1 <= target <= c0):
            if abs(c1 - c0) < 1e-12:
                wv, fv = float(wz[i]), float(fz[i])
            else:
                t = (target - c0) / (c1 - c0)
                wv = float((1.0 - t) * wz[i] + t * wz[i + 1])
                fv = float((1.0 - t) * fz[i] + t * fz[i + 1])
            if best is None or wv < best[0]:
                best = (wv, fv, True)
    if best is not None:
        return best
    ic = int(np.argmin(np.abs(cp - target)))
    return float(wz[ic]), float(fz[ic]), False


# ---------------------------------------------------------------------------
# R1-B: Global (unstratified) baselines for apples-to-apples global check
# ---------------------------------------------------------------------------

def posonly_splitcp_global(y_cal, mu_c, y_te, mu_t, a_nom):
    pm = y_cal > 0.0
    q = conformal_quantile(np.abs(y_cal[pm] - mu_c[pm]), 1.0 - a_nom)
    return np.maximum(0.0, mu_t - q), np.maximum(0.0, mu_t + q)


def posonly_logcqr_global(y_cal, ql_c, qh_c, y_te, ql_t, qh_t, a_nom):
    pm = y_cal > 0.0
    yc = np.log1p(np.maximum(y_cal[pm], 0.0))
    lc = np.log1p(np.maximum(ql_c[pm], 0.0))
    hc = np.log1p(np.maximum(qh_c[pm], 0.0))
    q = conformal_quantile(np.maximum(lc - yc, yc - hc), 1.0 - a_nom)
    lt = np.log1p(np.maximum(ql_t, 0.0))
    ht = np.log1p(np.maximum(qh_t, 0.0))
    lo = np.expm1(np.maximum(0.0, lt - q))
    hi = np.maximum(lo, np.expm1(np.maximum(0.0, ht + q)))
    return lo, hi


def li2026_opt_global(y_cal, p_cal, ql_c, qh_c, y_te, p_te, ql_t, qh_t, a_nom,
                      r_grid=(0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)):
    N, T_cal = y_cal.shape
    t_mid = max(2, T_cal // 2)
    yc1, pc1 = y_cal[:, :t_mid], p_cal[:, :t_mid]
    yc2, pc2 = y_cal[:, t_mid:], p_cal[:, t_mid:]
    yc_l = np.log1p(np.maximum(y_cal, 0.0))
    lc_l = np.log1p(np.maximum(ql_c, 0.0))
    hc_l = np.log1p(np.maximum(qh_c, 0.0))
    sc2 = np.maximum(lc_l[:, t_mid:] - yc_l[:, t_mid:], yc_l[:, t_mid:] - hc_l[:, t_mid:])
    p1v = pc1[yc1 > 0.0]
    p2p, s2p = pc2[yc2 > 0.0], sc2[yc2 > 0.0]
    z2 = yc2 == 0.0
    best = (float("inf"), -1.0, 0.0)
    for r in r_grid:
        tau = -1.0 if r == 0.0 else float(np.quantile(p1v, r))
        act2_p = p2p >= tau
        p_act = float(act2_p.mean()) if len(act2_p) else 0.0
        if (p_act < (1.0 - a_nom) and r > 0.0) or act2_p.sum() < 5:
            continue
        a2 = 1.0 - min(1.0, (1.0 - a_nom) / max(p_act, 1e-12))
        q = conformal_quantile(s2p[act2_p], 1.0 - a2)
        act2_z = pc2[z2] >= tau
        if act2_z.any():
            l2 = np.expm1(np.maximum(0.0, lc_l[:, t_mid:][z2][act2_z] - q))
            h2 = np.maximum(l2, np.expm1(np.maximum(0.0, hc_l[:, t_mid:][z2][act2_z] + q)))
            wz = float((h2 - l2).sum() / max(z2.sum(), 1))
        else:
            wz = 0.0
        if wz < best[0]:
            best = (wz, tau, q)
    lt = np.log1p(np.maximum(ql_t, 0.0))
    ht = np.log1p(np.maximum(qh_t, 0.0))
    lb = np.expm1(np.maximum(0.0, lt - best[2]))
    hb = np.maximum(lb, np.expm1(np.maximum(0.0, ht + best[2])))
    act = p_te >= best[1]
    return np.where(act, lb, 1.0), np.where(act, hb, 0.0)


# ---------------------------------------------------------------------------
# R5: Batch-size-scaled EC-ACI-Event (gamma / |P_t| and gamma / sqrt(|P_t|))
# ---------------------------------------------------------------------------

def run_ec_aci_event_scaled_discrete(y_cal, sc_cal, y_te, sc_te, bin_idx, scale_mode="invB",
                                     alpha=0.10, gamma0=0.05, max_pos_buf=500, stab=False):
    N, T_te, ymax = sc_te.shape
    cov = np.zeros((N, T_te), dtype=np.float64)
    step_means = []
    ii_c, tt_c = np.nonzero(y_cal > 0.0)
    yi_c = np.clip(y_cal[ii_c, tt_c].astype(np.int64) - 1, 0, ymax - 1)
    obs_c = sc_cal[ii_c, tt_c, yi_c]
    wz_sum, n_z = 0.0, 0
    hi_ev, hi_st = np.nan, np.nan
    for g in sorted(set(bin_idx.tolist())):
        it = np.flatnonzero(bin_idx == g)
        it_set = set(it.tolist())
        vals = [float(obs_c[q]) for q in range(len(ii_c)) if int(ii_c[q]) in it_set]
        if len(vals) < 5:
            vals = obs_c.tolist()
        buf = SortedBuffer(vals, max_len=max_pos_buf)
        alpha_t = float(alpha)
        g_ev, g_st = [], []
        for t in range(T_te):
            if alpha_t <= 0.0:
                thr = max(buf.lower_quantile(0.005), 1e-12) if (stab and len(buf)) else 0.0
            elif alpha_t >= 1.0:
                thr = float("inf")
            else:
                k_i = int(math.floor((len(buf) + 1) * alpha_t))
                thr = (max(buf.lower_quantile(0.005), 1e-12) if stab else 0.0) if k_i <= 0 else buf.sorted[min(k_i - 1, len(buf) - 1)]
            inc_t = sc_te[it, t, :] >= thr
            yt = y_te[it, t]
            zm = yt == 0.0
            if zm.any():
                if thr <= 0.0:
                    wz_sum += float(ymax * zm.sum())
                else:
                    for rz in inc_t[zm]:
                        nz = np.flatnonzero(rz)
                        wz_sum += float(nz[-1] + 1) if len(nz) else 0.0
                n_z += int(zm.sum())
            pos_now = np.flatnonzero(yt > 0.0)
            if len(pos_now):
                m_b = len(pos_now)
                g_eff = gamma0 / m_b if scale_mode == "invB" else gamma0 / math.sqrt(m_b)
                evs = []
                for pi in pos_now:
                    yi = min(max(int(yt[pi]) - 1, 0), ymax - 1)
                    ok = 1.0 if (thr <= 0.0 or (np.isfinite(thr) and inc_t[pi, yi])) else 0.0
                    cov[it[pi], t] = ok
                    evs.append(ok)
                g_st.append(float(np.mean(evs))); step_means.append(float(np.mean(evs)))
                g_ev.extend(evs)
                # Batch update with scaled step size g_eff per event -> exact sum g_eff * (alpha - e_i)
                for pi, ok in zip(pos_now, evs):
                    alpha_t = alpha_t + g_eff * (alpha - (1.0 - ok))
                    yi = min(max(int(yt[pi]) - 1, 0), ymax - 1)
                    buf.append(float(sc_te[it[pi], t, yi]))
        if g == len(PI0_LABELS) - 1 and g_ev:
            hi_ev, hi_st = float(np.mean(g_ev)), float(np.mean(g_st))
    return {
        "event_cov": float(cov[y_te > 0.0].mean()),
        "step_cov": float(np.mean(step_means)),
        "w_zero_fin": wz_sum / max(n_z, 1),
        "inf_frac": 0.0,
        "hi_ev": hi_ev, "hi_st": hi_st,
    }


def run_ec_aci_event_scaled_continuous(y_cal, p_cal, lm_cal, ls_cal, y_te, p_te, lm_te, ls_te, bin_idx,
                                       scale_mode="invB", alpha=0.10, gamma0=0.05, max_pos_buf=500, stab=False, as_envelope=True):
    w_c = continuous_np_weight(p_cal, "w_zero"); w_t = continuous_np_weight(p_te, "w_zero")
    sc_c = w_c * lognormal_pdf(y_cal, lm_cal, ls_cal); sc_t = w_t * lognormal_pdf(y_te, lm_te, ls_te)
    N, T_te = y_te.shape
    cov = np.zeros((N, T_te), dtype=np.float64)
    step_means = []
    wz_fin, n_zfin, n_inf, n_z = 0.0, 0, 0, 0
    hi_ev, hi_st = np.nan, np.nan
    for g in sorted(set(bin_idx.tolist())):
        it = np.flatnonzero(bin_idx == g)
        vals = sc_c[it][y_cal[it] > 0.0]
        if len(vals) < 5:
            vals = sc_c[y_cal > 0.0]
        buf = SortedBuffer(vals, max_len=max_pos_buf)
        alpha_t = float(alpha)
        g_ev, g_st = [], []
        for t in range(T_te):
            if alpha_t <= 0.0:
                thr = max(buf.lower_quantile(0.005), 1e-12) if (stab and len(buf)) else 0.0
            elif alpha_t >= 1.0:
                thr = float("inf")
            else:
                k_i = int(math.floor((len(buf) + 1) * alpha_t))
                thr = (max(buf.lower_quantile(0.005), 1e-12) if stab else 0.0) if k_i <= 0 else buf.sorted[min(k_i - 1, len(buf) - 1)]
            lt, ht, at = (lognormal_np_superlevel_interval if stab else lognormal_np_superlevel_exact)(lm_te[it, t], ls_te[it, t], w_t[it, t], thr)
            lo_v, hi_v = (np.zeros_like(ht), np.where(at, ht, 0.0)) if as_envelope else (lt, ht)
            yt = y_te[it, t]
            zm = yt == 0.0
            if zm.any():
                wv = np.where(hi_v >= lo_v, hi_v - lo_v, 0.0)[zm]
                fin = np.isfinite(wv)
                wz_fin += float(wv[fin].sum()); n_zfin += int(fin.sum())
                n_inf += int((~fin).sum()); n_z += int(zm.sum())
            pos_now = np.flatnonzero(yt > 0.0)
            if len(pos_now):
                m_b = len(pos_now)
                g_eff = gamma0 / m_b if scale_mode == "invB" else gamma0 / math.sqrt(m_b)
                evs = []
                for pi in pos_now:
                    if thr <= 0.0 and not stab: ok = 1.0
                    elif not np.isfinite(thr): ok = 0.0
                    elif as_envelope: ok = 1.0 if yt[pi] <= hi_v[pi] else 0.0
                    else: ok = 1.0 if (hi_v[pi] >= lo_v[pi] and lo_v[pi] <= yt[pi] <= hi_v[pi]) else 0.0
                    cov[it[pi], t] = ok
                    evs.append(ok)
                g_st.append(float(np.mean(evs))); step_means.append(float(np.mean(evs)))
                g_ev.extend(evs)
                for pi, ok in zip(pos_now, evs):
                    alpha_t = alpha_t + g_eff * (alpha - (1.0 - ok))
                    buf.append(float(sc_t[it[pi], t]))
        if g == len(PI0_LABELS) - 1 and g_ev:
            hi_ev, hi_st = float(np.mean(g_ev)), float(np.mean(g_st))
    return {
        "event_cov": float(cov[y_te > 0.0].mean()),
        "step_cov": float(np.mean(step_means)),
        "w_zero_fin": wz_fin / max(n_zfin, 1),
        "inf_frac": n_inf / max(n_z, 1),
        "hi_ev": hi_ev, "hi_st": hi_st,
    }


# ---------------------------------------------------------------------------
# Minor #3 + R3: Native Probabilistic Deep Model (PyTorch GRU-NB / DeepAR-NB)
# ---------------------------------------------------------------------------

class GRUNegBin(nn.Module):
    """Autoregressive GRU outputting native Negative Binomial (mu, alpha_disp) parameters.
    Zero separate hurdle classifier, zero discrete k_exact cutoff!
    P(Y=0) = (r / (r + mu))^r, r = 1/alpha_disp; f_+(y) = NB(y | mu, r) / (1 - NB(0)).
    """
    def __init__(self, in_dim: int = 3, hidden: int = 48):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head_mu = nn.Linear(hidden, 1)
        self.head_r = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        h_last = h[:, -1, :]
        mu = F.softplus(self.head_mu(h_last)).squeeze(-1) + 1e-4
        r = F.softplus(self.head_r(h_last)).squeeze(-1) + 0.05
        return mu, r


def nb_log_pmf_torch(y: torch.Tensor, mu: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    return (
        torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1.0)
        + r * (torch.log(r + eps) - torch.log(r + mu + eps))
        + y * (torch.log(mu + eps) - torch.log(r + mu + eps))
    )


def nb_pmf_grid_np(mu: np.ndarray, r: np.ndarray, y_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact p_hat = 1 - NB(0) and positive-conditioned PMF f_+(1..y_max)."""
    from scipy.special import gammaln
    ys = np.arange(1, y_max + 1, dtype=np.float64)  # (K,)
    mu_ = np.maximum(mu, 1e-5)[:, None]
    r_ = np.maximum(r, 0.05)[:, None]
    log_p0 = r_ * (np.log(r_) - np.log(r_ + mu_))
    p0 = np.clip(np.exp(np.clip(log_p0, -60.0, 0.0)), 1e-9, 1.0 - 1e-9)
    p_pos = (1.0 - p0)[:, 0]
    log_pmf = (
        gammaln(ys[None, :] + r_) - gammaln(r_) - gammaln(ys[None, :] + 1.0)
        + r_ * (np.log(r_) - np.log(r_ + mu_))
        + ys[None, :] * (np.log(mu_) - np.log(r_ + mu_))
    )
    pmf = np.exp(np.clip(log_pmf, -60.0, 0.0))
    # Normalize over 1..y_max conditional on Y>0 (absorb tiny tail > y_max into last bin)
    s = pmf.sum(axis=1, keepdims=True)
    f_plus = pmf / np.maximum(s, 1e-12)
    return p_pos, f_plus


def run_gru_nb_experiment(Y: np.ndarray, name: str, seq_len: int = 28, seed: int = 42, epochs: int = 10):
    """Train native GRU-NB on Train, calibrate on Cal, evaluate NP-Pi0-Hurdle-W0-Env vs
    PosOnly-Pi0-SplitCP vs PureDensity-Pi0 at matched Cov_+=0.900 on Test!"""
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, T = Y.shape
    t_tr_end = int(T * 0.50); t_cal_end = int(T * 0.75)
    y_max = int(max(22, min(160, math.ceil(1.5 * float(Y[:, :t_tr_end].max())))))
    zrs = zero_mask(Y[:, :t_cal_end]).mean(axis=1)
    bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)

    # Build sliding windows: [log1p(y), 1(y>0), sin/cos(2pi*t/7)]
    Y_l = np.log1p(np.maximum(Y, 0.0)).astype(np.float32)
    Y_ind = (Y > 0.0).astype(np.float32)
    t_idx = np.arange(T, dtype=np.float32)
    s_dow = np.sin(2.0 * math.pi * t_idx / 7.0)
    # Assemble (N, T - seq_len, seq_len, 3) lazily for Train sample & batched inference
    tr_ts = np.arange(seq_len, t_tr_end)
    rng = np.random.default_rng(seed)
    # Cap training pairs at 100k for fast RTX 3050 Ti execution (~1 min!)
    all_pairs = [(i, t) for i in range(N) for t in tr_ts]
    if len(all_pairs) > 100000:
        sel = rng.choice(len(all_pairs), size=100000, replace=False)
        pairs = [all_pairs[k] for k in sel]
    else:
        pairs = all_pairs
    X_tr = np.empty((len(pairs), seq_len, 3), dtype=np.float32)
    y_tr = np.empty(len(pairs), dtype=np.float32)
    for idx_k, (i, t) in enumerate(pairs):
        sl = slice(t - seq_len, t)
        X_tr[idx_k, :, 0] = Y_l[i, sl]
        X_tr[idx_k, :, 1] = Y_ind[i, sl]
        X_tr[idx_k, :, 2] = s_dow[sl]
        y_tr[idx_k] = float(Y[i, t])

    model = GRUNegBin(in_dim=3, hidden=48).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 512
    n_tr = len(y_tr)
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(n_tr)
        for st in range(0, n_tr, bs):
            b = perm[st:st + bs]
            xb = torch.from_numpy(X_tr[b]).to(device)
            yb = torch.from_numpy(y_tr[b]).to(device)
            mu, r = model(xb)
            loss = -nb_log_pmf_torch(yb, mu, r).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    # Predict on Cal & Test
    model.eval()
    def pred_range(t0, t1):
        nt = t1 - t0
        mu_o = np.zeros((N, nt), dtype=np.float64)
        r_o = np.ones((N, nt), dtype=np.float64)
        with torch.no_grad():
            for ti, t in enumerate(range(t0, t1)):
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
    T_cal, T_te = y_cal.shape[1], y_te.shape[1]

    p_c, fp_c = nb_pmf_grid_np(mu_c.reshape(-1), r_c.reshape(-1), y_max)
    p_c = p_c.reshape(N, T_cal); fp_c = fp_c.reshape(N, T_cal, y_max)
    p_t, fp_t = nb_pmf_grid_np(mu_t.reshape(-1), r_t.reshape(-1), y_max)
    p_t = p_t.reshape(N, T_te); fp_t = fp_t.reshape(N, T_te, y_max)

    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score((y_te > 0).reshape(-1), p_t.reshape(-1)))

    sc_wz_c, sc_wz_t = np_scores_discrete(p_c, fp_c, "w_zero"), np_scores_discrete(p_t, fp_t, "w_zero")
    sc_fp_c, sc_fp_t = np_scores_discrete(p_c, fp_c, "f_plus"), np_scores_discrete(p_t, fp_t, "f_plus")
    z_thr = conformal_quantile(p_c[zero_mask(y_cal)], 0.99)
    hz_te = (p_t <= z_thr).reshape(-1)
    y_flat = y_te.reshape(-1)
    pm = y_flat > 0.0; zm = y_flat == 0.0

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
                arr = compute_interval_arrays(y_flat, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
            elif meth == "PureDensity-Pi0":
                inc = run_np_discrete_static(y_cal, sc_fp_c, sc_fp_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                arr = compute_discrete_set_arrays(y_flat, inc.reshape(-1, y_max), hz_te, alpha=0.10, y_max_grid=y_max, as_envelope=False)
            elif meth == "NP-Pi0-Hurdle-Wz-Env":
                inc = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                arr = compute_discrete_set_arrays(y_flat, inc.reshape(-1, y_max), hz_te, alpha=0.10, y_max_grid=y_max, as_envelope=True)
            else:
                inc = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                arr = compute_discrete_set_arrays(y_flat, inc.reshape(-1, y_max), hz_te, alpha=0.10, y_max_grid=y_max, as_envelope=True)
            cps.append(float(arr["covered"][pm].mean()))
            wzs.append(float(arr["width"][zm].mean()))
            fzs.append(float(arr["far_zero"][zm].mean()))
        wz, fz, br = interp_pareto_adj(cps, wzs, fzs, 0.90)
        rows.append({"dataset": name, "backbone": "GRU-NB", "auc": auc, "method": meth, "w_zero": wz, "far_zero": fz, "bracketed": br})
    return rows


def main():
    datasets = load_all_datasets()
    np_grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
    a_grid = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
    seeds = (42, 123, 2026)

    rows_boot_r1a = []
    rows_global_r1b = []
    rows_r2 = []
    rows_r3_k = []
    rows_r3_grunb = []
    rows_r4_phat = []
    rows_r4_gap = []
    rows_r5 = []
    rows_36_dense = []

    for Y, cfg in datasets:
        name = cfg["name"]
        N, T = Y.shape
        is_disc = bool(cfg["is_discrete"])
        t_start = max(max(cfg["lags"]), max(cfg["windows"]))
        t_tr_end = max(t_start + 12, int(T * 0.50))
        t_cal_end = max(t_tr_end + 8, int(T * 0.75))
        y_cal, y_te = Y[:, t_tr_end:t_cal_end], Y[:, t_cal_end:]
        y_flat = y_te.reshape(-1)
        T_cal, T_te = y_cal.shape[1], y_te.shape[1]
        t_mid = max(2, T_cal // 2)
        zrs = zero_mask(Y[:, :t_cal_end]).mean(axis=1)
        bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
        prim_mask = np.ones((N, T_te), dtype=bool)
        if "day_hours" in cfg:
            hrs = np.arange(t_cal_end, T) % 24
            prim_mask = np.broadcast_to(np.isin(hrs, cfg["day_hours"])[None, :], (N, T_te)).copy()
        blk_len = 3 if cfg["freq"] == "monthly" else (24 if cfg["freq"] == "hourly" else 14)
        gap_te = time_since_last_pos(Y, t_cal_end)

        boot_store = {
            m: {s: [] for s in seeds} for m in [
                "NP-Pi0-Hurdle-Wz-Env", "PosOnly-Pi0-SplitCP", "PosOnly-Pi0-LogCQR",
                "Li2026-Opt-Abs", "Li2026-Opt-LogCQR", "TwoStage-Naive-Half", "PureDensity-Pi0",
            ]
        }
        dense_store = {"NP-Hurdle-Wz-Env": {s: [] for s in seeds}, "TwoStage-Naive-Half": {s: [] for s in seeds}} if name == "USGSQuakes" else None
        r2_accum = {}  # (method, bin_label) -> [k_sum, n_sum, n_cal1, n_cal2, fallback_cnt]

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
            zm2 = prim_mask & zero_mask(y_te); pm2 = prim_mask & (y_te > 0.0)
            zm_m, pm_m = zm2.reshape(-1), pm2.reshape(-1)

            def push_boot(m, arr):
                boot_store[m][sd].append({
                    "scz": zm2.sum(axis=1).astype(float), "scp": pm2.sum(axis=1).astype(float),
                    "scovp": (arr["covered"].reshape(N, T_te) * pm2).sum(axis=1),
                    "swz": (arr["width"].reshape(N, T_te) * zm2).sum(axis=1),
                    "tcz": zm2.sum(axis=0).astype(float), "tcp": pm2.sum(axis=0).astype(float),
                    "tcovp": (arr["covered"].reshape(N, T_te) * pm2).sum(axis=0),
                    "twz": (arr["width"].reshape(N, T_te) * zm2).sum(axis=0),
                })

            def acc_r2(m, arr):
                cov2 = arr["covered"].reshape(N, T_te)
                for b, bl in enumerate(PI0_LABELS):
                    ic = np.flatnonzero(bin_idx == b)
                    if not len(ic): continue
                    n_c1 = int((y_cal[ic, :t_mid] > 0).sum())
                    n_c2 = int((y_cal[ic, t_mid:] > 0).sum())
                    pm_b = y_te[ic] > 0
                    nt = int(pm_b.sum())
                    if nt == 0: continue
                    kt = int(round(float(cov2[ic][pm_b].sum())))
                    fb = 1 if (n_c1 < 15 or n_c2 < 15) else 0
                    if (m, bl) not in r2_accum:
                        r2_accum[(m, bl)] = [0, 0, n_c1, n_c2, fb, 0]
                    r2_accum[(m, bl)][0] += kt
                    r2_accum[(m, bl)][1] += nt
                    r2_accum[(m, bl)][5] += 1

            # Baseline sweeps + R1-B global baselines
            for a_nom in a_grid:
                tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                lql_c, lqh_c = base[f"lqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"lqhi_{tag}"][:, t_tr_end:t_cal_end]
                lql_t, lqh_t = base[f"lqlo_{tag}"][:, t_cal_end:], base[f"lqhi_{tag}"][:, t_cal_end:]
                pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]

                lp, hp = posonly_splitcp(y_cal, mu_c, y_te, mu_t, a_nom, bin_idx=bin_idx)
                push_boot("PosOnly-Pi0-SplitCP", compute_interval_arrays(y_flat, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                ll, hl = posonly_cqr_pi0(y_cal, lql_c, lqh_c, y_te, lql_t, lqh_t, a_nom, bin_idx, log_scale=True)
                push_boot("PosOnly-Pi0-LogCQR", compute_interval_arrays(y_flat, ll.reshape(-1), hl.reshape(-1), alpha=0.10, has_zero_atom=hz_te))
                la, ha = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="abs")
                aa = compute_interval_arrays(y_flat, la.reshape(-1), ha.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                push_boot("Li2026-Opt-Abs", aa)
                lo_, ho_ = li2026_opt_pi0(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="logcqr")
                ao = compute_interval_arrays(y_flat, lo_.reshape(-1), ho_.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                push_boot("Li2026-Opt-LogCQR", ao)
                ln, hn = li2026_twostage_pi0(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom, bin_idx)
                an = compute_interval_arrays(y_flat, ln.reshape(-1), hn.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                push_boot("TwoStage-Naive-Half", an)
                if abs(a_nom - 0.10) < 1e-6:
                    acc_r2("Li2026-Opt-Abs", aa); acc_r2("Li2026-Opt-LogCQR", ao); acc_r2("TwoStage-Naive-Half", an)

                # R1-B global unstratified baselines
                lg, hg = posonly_splitcp_global(y_cal, mu_c, y_te, mu_t, a_nom)
                ag = compute_interval_arrays(y_flat, lg.reshape(-1), hg.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                rows_global_r1b.append({"dataset": name, "seed": sd, "method": "PosOnly-SplitCP-Global", "alpha_nom": a_nom, "cov_pos": float(ag["covered"][pm_m].mean()), "w_zero": float(ag["width"][zm_m].mean())})
                lgl, hgl = posonly_logcqr_global(y_cal, lql_c, lqh_c, y_te, lql_t, lqh_t, a_nom)
                agl = compute_interval_arrays(y_flat, lgl.reshape(-1), hgl.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                rows_global_r1b.append({"dataset": name, "seed": sd, "method": "PosOnly-LogCQR-Global", "alpha_nom": a_nom, "cov_pos": float(agl["covered"][pm_m].mean()), "w_zero": float(agl["width"][zm_m].mean())})
                lgo, hgo = li2026_opt_global(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom)
                ago = compute_interval_arrays(y_flat, lgo.reshape(-1), hgo.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                rows_global_r1b.append({"dataset": name, "seed": sd, "method": "Li2026-Opt-LogCQR-Global", "alpha_nom": a_nom, "cov_pos": float(ago["covered"][pm_m].mean()), "w_zero": float(ago["width"][zm_m].mean())})

            if is_disc:
                fp_c, fp_t = extract_fplus_slice(base, N, t_tr_end, t_cal_end), extract_fplus_slice(base, N, t_cal_end, T)
                sc_wz_c, sc_wz_t = np_scores_discrete(p_c, fp_c, "w_zero"), np_scores_discrete(p_t, fp_t, "w_zero")
                sc_fp_c, sc_fp_t = np_scores_discrete(p_c, fp_c, "f_plus"), np_scores_discrete(p_t, fp_t, "f_plus")
                for a_nom in np_grid:
                    inc_f = run_np_discrete_static(y_cal, sc_fp_c, sc_fp_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                    push_boot("PureDensity-Pi0", compute_discrete_set_arrays(y_flat, inc_f.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=False))
                    inc_fg = run_np_discrete_static(y_cal, sc_fp_c, sc_fp_t, alpha=a_nom)
                    afg = compute_discrete_set_arrays(y_flat, inc_fg.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=False)
                    rows_global_r1b.append({"dataset": name, "seed": sd, "method": "PureDensity-Global", "alpha_nom": a_nom, "cov_pos": float(afg["covered"][pm_m].mean()), "w_zero": float(afg["width"][zm_m].mean())})
                    inc_s = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                    as_ = compute_discrete_set_arrays(y_flat, inc_s.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                    push_boot("NP-Pi0-Hurdle-Wz-Env", as_)
                    if abs(a_nom - 0.10) < 1e-6:
                        acc_r2("NP-Pi0-Hurdle-Wz-Env", as_)
                    inc_u = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                    au = compute_discrete_set_arrays(y_flat, inc_u.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                    rows_global_r1b.append({"dataset": name, "seed": sd, "method": "NP-Hurdle-Wz-Env-Global", "alpha_nom": a_nom, "cov_pos": float(au["covered"][pm_m].mean()), "w_zero": float(au["width"][zm_m].mean())})
            else:
                for a_nom in np_grid:
                    l, h, hz = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="f_plus", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=False)
                    push_boot("PureDensity-Pi0", compute_interval_arrays(y_flat, l.reshape(-1), h.reshape(-1), alpha=0.10, has_zero_atom=hz.reshape(-1)))
                    lg_, hg_, hzg = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="f_plus", as_envelope=False)
                    afg = compute_interval_arrays(y_flat, lg_.reshape(-1), hg_.reshape(-1), alpha=0.10, has_zero_atom=hzg.reshape(-1))
                    rows_global_r1b.append({"dataset": name, "seed": sd, "method": "PureDensity-Global", "alpha_nom": a_nom, "cov_pos": float(afg["covered"][pm_m].mean()), "w_zero": float(afg["width"][zm_m].mean())})
                    ls_, hs_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                    as_ = compute_interval_arrays(y_flat, ls_.reshape(-1), hs_.reshape(-1), alpha=0.10)
                    push_boot("NP-Pi0-Hurdle-Wz-Env", as_)
                    if abs(a_nom - 0.10) < 1e-6:
                        acc_r2("NP-Pi0-Hurdle-Wz-Env", as_)
                    lu_, hu_, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", as_envelope=True)
                    au = compute_interval_arrays(y_flat, lu_.reshape(-1), hu_.reshape(-1), alpha=0.10)
                    rows_global_r1b.append({"dataset": name, "seed": sd, "method": "NP-Hurdle-Wz-Env-Global", "alpha_nom": a_nom, "cov_pos": float(au["covered"][pm_m].mean()), "w_zero": float(au["width"][zm_m].mean())})

            # 3.6: USGSQuakes dense alpha grid (step 0.005)
            if name == "USGSQuakes":
                dense_a = [round(0.03 + 0.005 * j, 3) for j in range(17)]  # 0.030 .. 0.110
                for a_nom in dense_a:
                    tag = "95" if a_nom <= 0.06 else "90"
                    pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                    pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]
                    ln, hn = li2026_twostage_pi0(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom, bin_idx)
                    an = compute_interval_arrays(y_flat, ln.reshape(-1), hn.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                    dense_store["TwoStage-Naive-Half"][sd].append({"scz": zm2.sum(axis=1).astype(float), "scp": pm2.sum(axis=1).astype(float), "scovp": (an["covered"].reshape(N, T_te)*pm2).sum(axis=1), "swz": (an["width"].reshape(N, T_te)*zm2).sum(axis=1)})
                    inc_u = run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a_nom)
                    au = compute_discrete_set_arrays(y_flat, inc_u.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                    dense_store["NP-Hurdle-Wz-Env"][sd].append({"scz": zm2.sum(axis=1).astype(float), "scp": pm2.sum(axis=1).astype(float), "scovp": (au["covered"].reshape(N, T_te)*pm2).sum(axis=1), "swz": (au["width"].reshape(N, T_te)*zm2).sum(axis=1)})

            # Seed 42 rich diagnostics: R3 (k_exact), R4 (matched 0.900 surprise audit), R5 (scaled EC-ACI-Event)
            if sd == 42:
                # R4: Fine alpha search so EVERY method hits pooled Cov_+ in prim_mask closest to 0.900!
                def best_at_90(fn, cand_alphas):
                    best = None
                    for a_c in cand_alphas:
                        arr_c = fn(a_c)
                        cv_p = float(arr_c["covered"][pm_m].mean())
                        diff = abs(cv_p - 0.900)
                        if best is None or diff < best[0]:
                            best = (diff, a_c, cv_p, arr_c)
                    return best[1], best[2], best[3]

                cands_np = [round(0.05 + 0.01 * j, 2) for j in range(22)] if name == "SolarHourly" else [0.06, 0.08, 0.09, 0.10, 0.11, 0.12]
                cands_bl = [round(0.05 + 0.01 * j, 2) for j in range(13)] if name == "SolarHourly" else [0.06, 0.08, 0.09, 0.10, 0.11, 0.12]

                if is_disc:
                    a_u, c_u, arr_u = best_at_90(lambda a: compute_discrete_set_arrays(y_flat, run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a).reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True), cands_np)
                    a_s, c_s, arr_s = best_at_90(lambda a: compute_discrete_set_arrays(y_flat, run_np_discrete_static(y_cal, sc_wz_c, sc_wz_t, alpha=a, strat_cal=bin_idx, strat_te=bin_idx).reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True), cands_np)
                    a_m, c_m, arr_m = best_at_90(lambda a: compute_discrete_set_arrays(y_flat, run_np_phat_mondrian_discrete(y_cal, p_c, sc_wz_c, p_t, sc_wz_t, alpha=a, n_bins=5).reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True), cands_np)
                else:
                    a_u, c_u, arr_u = best_at_90(lambda a: compute_interval_arrays(y_flat, run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a, objective="w_zero", as_envelope=True)[0].reshape(-1), run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a, objective="w_zero", as_envelope=True)[1].reshape(-1), alpha=0.10), cands_np)
                    a_s, c_s, arr_s = best_at_90(lambda a: compute_interval_arrays(y_flat, run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)[0].reshape(-1), run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)[1].reshape(-1), alpha=0.10), cands_np)
                    a_m, c_m, arr_m = best_at_90(lambda a: compute_interval_arrays(y_flat, run_np_phat_mondrian_continuous(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a, n_bins=5)[0].reshape(-1), run_np_phat_mondrian_continuous(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a, n_bins=5)[1].reshape(-1), alpha=0.10), cands_np)

                lql_c90, lqh_c90 = base["lqlo_90"][:, t_tr_end:t_cal_end], base["lqhi_90"][:, t_tr_end:t_cal_end]
                lql_t90, lqh_t90 = base["lqlo_90"][:, t_cal_end:], base["lqhi_90"][:, t_cal_end:]
                pql_c90, pqh_c90 = base["pqlo_90"][:, t_tr_end:t_cal_end], base["pqhi_90"][:, t_tr_end:t_cal_end]
                pql_t90, pqh_t90 = base["pqlo_90"][:, t_cal_end:], base["pqhi_90"][:, t_cal_end:]
                a_pl, c_pl, arr_pl = best_at_90(lambda a: compute_interval_arrays(y_flat, posonly_cqr_pi0(y_cal, lql_c90, lqh_c90, y_te, lql_t90, lqh_t90, a, bin_idx, log_scale=True)[0].reshape(-1), posonly_cqr_pi0(y_cal, lql_c90, lqh_c90, y_te, lql_t90, lqh_t90, a, bin_idx, log_scale=True)[1].reshape(-1), alpha=0.10, has_zero_atom=hz_te), cands_bl)
                a_li, c_li, arr_li = best_at_90(lambda a: compute_interval_arrays(y_flat, li2026_opt_pi0(y_cal, p_c, mup_c, pql_c90, pqh_c90, y_te, p_t, mup_t, pql_t90, pqh_t90, a, bin_idx, score_type="logcqr")[0].reshape(-1), li2026_opt_pi0(y_cal, p_c, mup_c, pql_c90, pqh_c90, y_te, p_t, mup_t, pql_t90, pqh_t90, a, bin_idx, score_type="logcqr")[1].reshape(-1), alpha=0.10, has_zero_atom=hz_te), cands_bl)

                p_pos_t = p_t.reshape(-1)[pm_m]
                qe = np.quantile(p_pos_t, [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
                p_sl = [("D1", p_pos_t <= qe[1]), ("Q1", p_pos_t <= qe[2]), ("Q3", (p_pos_t > qe[3]) & (p_pos_t <= qe[4])), ("Q5", p_pos_t > qe[5])]
                g_pos = gap_te.reshape(-1)[pm_m]
                g_sl = [("gap=1", g_pos == 1), ("gap=6-20", (g_pos >= 6) & (g_pos <= 20)), ("gap>20", g_pos > 20)]
                for ml, au_, cu_, aru_ in [
                    ("NP-Hurdle-Wz-Env (unstrat)", a_u, c_u, arr_u),
                    ("NP-Pi0-Hurdle-Wz-Env", a_s, c_s, arr_s),
                    ("NP-pHat-Mondrian-Env", a_m, c_m, arr_m),
                    ("PosOnly-Pi0-LogCQR", a_pl, c_pl, arr_pl),
                    ("Li2026-Opt-LogCQR", a_li, c_li, arr_li),
                ]:
                    cv = aru_["covered"][pm_m]
                    wz_v = float(aru_["width"][zm_m].mean())
                    for sl, sm in p_sl:
                        rows_r4_phat.append({"dataset": name, "method": ml, "alpha_used": au_, "overall_cov": cu_, "w_zero": wz_v, "bucket": sl, "cov_pos": float(cv[sm].mean()) if sm.any() else np.nan})
                    for gl, gm in g_sl:
                        rows_r4_gap.append({"dataset": name, "method": ml, "alpha_used": au_, "overall_cov": cu_, "bucket": gl, "cov_pos": float(cv[gm].mean()) if gm.any() else np.nan})

                # R5: Scaled EC-ACI-Event (invB & invSqrtB, Exact & Stab)
                for smode in ("invB", "invSqrtB"):
                    for stab_f in (False, True):
                        mlbl = f"EC-ACI-Event-{smode}-{'Stab' if stab_f else 'Exact'}"
                        if is_disc:
                            out = run_ec_aci_event_scaled_discrete(y_cal, sc_wz_c, y_te, sc_wz_t, bin_idx, scale_mode=smode, alpha=0.10, gamma0=0.05, stab=stab_f)
                            rows_r5.append({"dataset": name, "mode": "Env", "method": mlbl, **out})
                        else:
                            modes_e = [("Set", False), ("Env", True)] if name == "SolarHourly" else [("Env", True)]
                            for md, ae in modes_e:
                                out = run_ec_aci_event_scaled_continuous(y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t, bin_idx, scale_mode=smode, alpha=0.10, gamma0=0.05, stab=stab_f, as_envelope=ae)
                                rows_r5.append({"dataset": name, "mode": md, "method": mlbl, **out})

                # R3: k_exact & GRU-NB moved to standalone rev4_grunb_kexact.py to avoid peak RAM spikes on M5

            # Free large M5 arrays before next seed!
            for _v in ("base", "fp_c", "fp_t", "sc_wz_c", "sc_wz_t", "sc_fp_c", "sc_fp_t"):
                if _v in locals():
                    del locals()[_v]
            gc.collect()
            print(f"  [{name} GBDT s={sd}] {time.time()-t0:.1f}s", flush=True)

        # Save R2 stats
        for (m, bl), (ks, ns, nc1, nc2, fb, nsd) in sorted(r2_accum.items()):
            lo_w, hi_w = wilson_ci(ks, ns)
            rows_r2.append({
                "dataset": name, "method": m, "stratum": bl, "n_cal1": nc1, "n_cal2": nc2,
                "fallback": bool(fb), "n_test_3seed": ns, "n_test_1seed": ns // max(nsd, 1),
                "cov_pos": ks / max(ns, 1), "ci_lo": lo_w, "ci_hi": hi_w,
            })

        # R1-A: 3-seed paired bootstrap for STRATIFIED NP-Pi0-Hurdle-Wz-Env
        rng = np.random.default_rng(42)
        n_boot = 1000
        for bmode in ("cluster_3seed", "block_3seed"):
            if bmode == "cluster_3seed":
                idx_b = rng.integers(0, N, size=(n_boot, N))
                def curve(mn):
                    na = len(boot_store[mn][seeds[0]])
                    cp_p, wz_p = np.zeros(na), np.zeros(na)
                    cp_b, wz_b = np.zeros((n_boot, na)), np.zeros((n_boot, na))
                    for ai in range(na):
                        cz = sum(boot_store[mn][s][ai]["scz"] for s in seeds); cp = sum(boot_store[mn][s][ai]["scp"] for s in seeds)
                        vp = sum(boot_store[mn][s][ai]["scovp"] for s in seeds); wz = sum(boot_store[mn][s][ai]["swz"] for s in seeds)
                        cp_p[ai] = vp.sum()/cp.sum(); wz_p[ai] = wz.sum()/cz.sum()
                        cp_b[:,ai] = vp[idx_b].sum(axis=1)/np.maximum(cp[idx_b].sum(axis=1),1e-12)
                        wz_b[:,ai] = wz[idx_b].sum(axis=1)/np.maximum(cz[idx_b].sum(axis=1),1e-12)
                    return cp_p, wz_p, cp_b, wz_b
            else:
                n_blk = max(1, int(math.ceil(T_te / blk_len)))
                starts = rng.integers(0, max(1, T_te - blk_len + 1), size=(n_boot, n_blk))
                idx_t = (starts[:, :, None] + np.arange(blk_len)[None, None, :]).reshape(n_boot, -1)[:, :T_te]
                def curve(mn):
                    na = len(boot_store[mn][seeds[0]])
                    cp_p, wz_p = np.zeros(na), np.zeros(na)
                    cp_b, wz_b = np.zeros((n_boot, na)), np.zeros((n_boot, na))
                    for ai in range(na):
                        cz = sum(boot_store[mn][s][ai]["tcz"] for s in seeds); cp = sum(boot_store[mn][s][ai]["tcp"] for s in seeds)
                        vp = sum(boot_store[mn][s][ai]["tcovp"] for s in seeds); wz = sum(boot_store[mn][s][ai]["twz"] for s in seeds)
                        cp_p[ai] = vp.sum()/cp.sum(); wz_p[ai] = wz.sum()/cz.sum()
                        cp_b[:,ai] = vp[idx_t].sum(axis=1)/np.maximum(cp[idx_t].sum(axis=1),1e-12)
                        wz_b[:,ai] = wz[idx_t].sum(axis=1)/np.maximum(cz[idx_t].sum(axis=1),1e-12)
                    return cp_p, wz_p, cp_b, wz_b
            ocp, owz, ocpb, owzb = curve("NP-Pi0-Hurdle-Wz-Env")
            ow_pt, _, o_br = interp_pareto_adj(ocp, owz, target=0.90)
            ow_v = np.array([interp_pareto_adj(ocpb[j], owzb[j], target=0.90)[0] for j in range(n_boot)])
            for bn in ["PosOnly-Pi0-SplitCP", "PosOnly-Pi0-LogCQR", "Li2026-Opt-Abs", "Li2026-Opt-LogCQR", "TwoStage-Naive-Half", "PureDensity-Pi0"]:
                bcp, bwz, bcpb, bwzb = curve(bn)
                bw_pt, _, b_br = interp_pareto_adj(bcp, bwz, target=0.90)
                res_j = [interp_pareto_adj(bcpb[j], bwzb[j], target=0.90) for j in range(n_boot)]
                bw_v = np.array([x[0] for x in res_j])
                br_f = float(np.mean([x[2] for x in res_j]))
                dw = ow_v - bw_v
                rows_boot_r1a.append({
                    "dataset": name, "boot_type": bmode, "baseline": bn,
                    "ours_br": o_br, "base_br": b_br, "base_br_frac": br_f,
                    "ours_wz": ow_pt, "base_wz": bw_pt, "delta_wz": ow_pt - bw_pt,
                    "delta_wz_lo": float(np.quantile(dw, 0.025)), "delta_wz_hi": float(np.quantile(dw, 0.975)),
                })

        # 3.6: Save dense & sparse USGSQuakes TwoStage-Naive-Half cluster bootstrap draws
        if dense_store is not None:
            rng_u = np.random.default_rng(42)
            idx_u = rng_u.integers(0, N, size=(1000, N))
            def c_u(store, mn):
                na = len(store[mn][seeds[0]])
                cp_b, wz_b = np.zeros((1000, na)), np.zeros((1000, na))
                cp_p, wz_p = np.zeros(na), np.zeros(na)
                for ai in range(na):
                    cz = sum(store[mn][s][ai]["scz"] for s in seeds); cp = sum(store[mn][s][ai]["scp"] for s in seeds)
                    vp = sum(store[mn][s][ai]["scovp"] for s in seeds); wz = sum(store[mn][s][ai]["swz"] for s in seeds)
                    cp_p[ai] = vp.sum()/cp.sum(); wz_p[ai] = wz.sum()/cz.sum()
                    cp_b[:,ai] = vp[idx_u].sum(axis=1)/np.maximum(cp[idx_u].sum(axis=1),1e-12)
                    wz_b[:,ai] = wz[idx_u].sum(axis=1)/np.maximum(cz[idx_u].sum(axis=1),1e-12)
                return cp_p, wz_p, cp_b, wz_b
            # Coarse (boot_store)
            ocp, owz, ocpb, owzb = c_u(boot_store, "NP-Pi0-Hurdle-Wz-Env")  # compare coarse unstrat in old? Save both!
            bcp, bwz, bcpb, bwzb = c_u(boot_store, "TwoStage-Naive-Half")
            # Dense
            docp, dowz, docpb, dowzb = c_u(dense_store, "NP-Hurdle-Wz-Env")
            dbcp, dbwz, dbcpb, dbwzb = c_u(dense_store, "TwoStage-Naive-Half")
            ow_d, _, _ = interp_pareto_adj(docp, dowz, target=0.90)
            bw_d, _, _ = interp_pareto_adj(dbcp, dbwz, target=0.90)
            dw_dense = np.array([interp_pareto_adj(docpb[j], dowzb[j])[0] - interp_pareto_adj(dbcpb[j], dbwzb[j])[0] for j in range(1000)])
            np.savez(os.path.join(OUT_DIR, "usgs_naive_half_draws.npz"),
                     dw_dense=dw_dense, pt_dense=(ow_d - bw_d),
                     d_lo=np.quantile(dw_dense, 0.025), d_hi=np.quantile(dw_dense, 0.975),
                     ow_d=ow_d, bw_d=bw_d)
            rows_36_dense.append({
                "point_dense": ow_d - bw_d, "ow_dense": ow_d, "bw_dense": bw_d,
                "ci_lo": float(np.quantile(dw_dense, 0.025)), "ci_hi": float(np.quantile(dw_dense, 0.975)),
            })
            print(f"  [3.6 USGS Dense] ow={ow_d:.3f} bw={bw_d:.3f} dw={ow_d-bw_d:+.3f} [{np.quantile(dw_dense,0.025):+.3f}, {np.quantile(dw_dense,0.975):+.3f}]", flush=True)

        # Incremental checkpoint save per dataset!
        pd.DataFrame(rows_boot_r1a).to_csv(os.path.join(OUT_DIR, "r1a_gbdt_strat_bootstrap.csv"), index=False)
        pd.DataFrame(rows_global_r1b).to_csv(os.path.join(OUT_DIR, "r1b_global_baselines.csv"), index=False)
        pd.DataFrame(rows_r2).to_csv(os.path.join(OUT_DIR, "r2_strata_3seed_ci.csv"), index=False)
        pd.DataFrame(rows_r4_phat).to_csv(os.path.join(OUT_DIR, "r4_matched90_phat.csv"), index=False)
        pd.DataFrame(rows_r4_gap).to_csv(os.path.join(OUT_DIR, "r4_matched90_gap.csv"), index=False)
        pd.DataFrame(rows_r5).to_csv(os.path.join(OUT_DIR, "r5_scaled_event_aci.csv"), index=False)
        if rows_36_dense:
            pd.DataFrame(rows_36_dense).to_csv(os.path.join(OUT_DIR, "r36_usgs_dense.csv"), index=False)
        del boot_store, dense_store
        gc.collect()

    # 3.8: M5 unstratified random 1,500-SKU sample with Li2026-Opt-LogCQR & NP-Pi0-Hurdle-Wz-Env
    print("\n=== [3.8] M5 Unstratified Random Sample (seed 123) ===", flush=True)
    Y_m5r, _ = load_m5_sample(n_series=1500, n_days=730, seed=123)
    N, T = Y_m5r.shape
    t_tr, t_cal = int(0.50 * T), int(0.75 * T)
    yc, yt = Y_m5r[:, t_tr:t_cal], Y_m5r[:, t_cal:]
    yf = yt.reshape(-1)
    zrs = zero_mask(Y_m5r[:, :t_cal]).mean(axis=1)
    bi = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
    bm = fit_predict_gbdt_full(Y_m5r, t_tr_end=t_tr, lags=(1,2,3,7,14,28), windows=(7,28), horizon=1,
                               include_dow=True, period=7, is_discrete=True, k_exact=12, seed=42, max_train_rows=180000, fit_all_quantiles=True)
    pc, pt = bm["p_hat"][:, t_tr:t_cal], bm["p_hat"][:, t_cal:]
    muc, mut = bm["mu_marg"][:, t_tr:t_cal], bm["mu_marg"][:, t_cal:]
    lmc, lmt = bm["lmu"][:, t_tr:t_cal], bm["lmu"][:, t_cal:]
    lsc, lst = bm["lsig"][:, t_tr:t_cal], bm["lsig"][:, t_cal:]
    mupc = np.exp(np.clip(lmc + 0.5*lsc**2, -20.0, 15.0)); mupt = np.exp(np.clip(lmt + 0.5*lst**2, -20.0, 15.0))
    zthr = conformal_quantile(pc[zero_mask(yc)], 0.99); hzt = (pt <= zthr).reshape(-1)
    fpc = extract_fplus_slice(bm, N, t_tr, t_cal); fpt = extract_fplus_slice(bm, N, t_cal, T)
    swc, swt = np_scores_discrete(pc, fpc, "w_zero"), np_scores_discrete(pt, fpt, "w_zero")
    pm_, zm_ = yf > 0, yf == 0
    rows_38 = []
    for meth in ["SplitCP-1S", "PosOnly-Pi0-SplitCP", "PosOnly-Pi0-LogCQR", "Li2026-Opt-LogCQR", "NP-Pi0-Hurdle-Wz-Env", "NP-Hurdle-Wz-Env"]:
        grid = np_grid if meth.startswith("NP") else a_grid
        cps, wzs, fzs = [], [], []
        for a_nom in grid:
            if meth == "SplitCP-1S":
                hp = np.zeros_like(yt)
                for i in range(N): hp[i] = np.maximum(0.0, mut[i] + conformal_quantile(yc[i] - muc[i], 1.0 - a_nom))
                ar = compute_interval_arrays(yf, np.zeros_like(yf), hp.reshape(-1), alpha=0.10)
            elif meth == "PosOnly-Pi0-SplitCP":
                lp, hp = posonly_splitcp(yc, muc, yt, mut, a_nom, bin_idx=bi)
                ar = compute_interval_arrays(yf, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hzt)
            elif meth == "PosOnly-Pi0-LogCQR":
                tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                lp, hp = posonly_cqr_pi0(yc, bm[f"lqlo_{tag}"][:, t_tr:t_cal], bm[f"lqhi_{tag}"][:, t_tr:t_cal], yt, bm[f"lqlo_{tag}"][:, t_cal:], bm[f"lqhi_{tag}"][:, t_cal:], a_nom, bi, log_scale=True)
                ar = compute_interval_arrays(yf, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hzt)
            elif meth == "Li2026-Opt-LogCQR":
                tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                lp, hp = li2026_opt_pi0(yc, pc, mupc, bm[f"pqlo_{tag}"][:, t_tr:t_cal], bm[f"pqhi_{tag}"][:, t_tr:t_cal], yt, pt, mupt, bm[f"pqlo_{tag}"][:, t_cal:], bm[f"pqhi_{tag}"][:, t_cal:], a_nom, bi, score_type="logcqr")
                ar = compute_interval_arrays(yf, lp.reshape(-1), hp.reshape(-1), alpha=0.10, has_zero_atom=hzt)
            else:
                st_b = bi if meth.startswith("NP-Pi0") else None
                inc = run_np_discrete_static(yc, swc, swt, alpha=a_nom, strat_cal=st_b, strat_te=st_b)
                ar = compute_discrete_set_arrays(yf, inc.reshape(-1, bm["y_max_grid"]), hzt, alpha=0.10, y_max_grid=bm["y_max_grid"], as_envelope=True)
            cps.append(float(ar["covered"][pm_].mean())); wzs.append(float(ar["width"][zm_].mean())); fzs.append(float(ar["far_zero"][zm_].mean()))
        wz, fz, br = interp_pareto_adj(cps, wzs, fzs, 0.90)
        rows_38.append({"method": meth, "test_pi0": float((yt == 0).mean()), "w_zero": wz, "far_zero": fz, "bracketed": br})

    pd.DataFrame(rows_boot_r1a).to_csv(os.path.join(OUT_DIR, "r1a_gbdt_strat_bootstrap.csv"), index=False)
    pd.DataFrame(rows_global_r1b).to_csv(os.path.join(OUT_DIR, "r1b_global_baselines.csv"), index=False)
    pd.DataFrame(rows_r2).to_csv(os.path.join(OUT_DIR, "r2_strata_3seed_ci.csv"), index=False)
    pd.DataFrame(rows_38).to_csv(os.path.join(OUT_DIR, "r38_m5_random.csv"), index=False)
    print(f"\nALL ROUND 4 GBDT/GRU-NB EXPERIMENTS SAVED TO {OUT_DIR}")


if __name__ == "__main__":
    main()
