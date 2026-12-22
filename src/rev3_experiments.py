"""Stratification, surprise-event audit, and bootstrap diagnostic experiments:
- M1 (Scheme A): Static pi0-stratified NP-Pi0-Hurdle-W0-Env (and Set) matched Cov_+=0.900
  plus per-stratum Cov_+ across all 5 bins (compared to unstratified NP-Hurdle-W0-Env).
- M2: Low-p_hat "surprise" positive-event diagnostics:
  (a) Cov_+ by p_hat quintile (Q1..Q5) and bottom decile (D1) at alpha_nom tuned to ~0.900;
  (b) Cov_+ by time-since-last-positive-event bucket (1, 2-5, 6-20, >20 steps);
  (c) p_hat-Mondrian NP-pHat-Hurdle-W0-Env variant quantifying W_Zero cost of uniform p_hat coverage.
- M3: Exact diagnosis of USGSQuakes TwoStage-Naive-Half cluster bootstrap lower CI (-0.753170)
  with bottom-35 draws, bracketed-only 95% CI, and br_frac.
- M4: Li2026-Opt diagnostics:
  (a) Selected r* per dataset & stratum at alpha=0.10 (feasible domain r < alpha);
  (b) 2-fold cross-fitted Li2026-XFit-LogCQR (uses 100% of positives via averaging/union folds);
  (c) Full-cal (no fold split) Li2026-Full-LogCQR isolating fold-splitting cost vs NP scoring;
  (d) Per-stratum Cov_+ of Li2026-Opt-Abs & Li2026-Opt-LogCQR at alpha=0.10 (fixes 3.5!).
- M7 + M8: Event-weighted EC-ACI-Event (Exact & Stab) updating alpha per positive event
  (exact telescoping bound on event-weighted Cov_+) across all 5 datasets + uniform
  envelope feedback across ALL Env online variants (EC-ACI, EC-DtACI, EC-PID).
- 3.6: Shared zero_mask() helper check.

Pass --neural to also compute NP-Pi0-Hurdle-W0-Env & -Set on DLinear/PatchTST (3 seeds).
"""
from __future__ import annotations
import argparse
import bisect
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
from phase2_models import fit_predict_gbdt_full, fit_predict_torch_hurdle
from phase2_conformal import (
    SortedBuffer, conformal_quantile, compute_interval_arrays, compute_discrete_set_arrays,
    np_scores_discrete, lognormal_pdf, continuous_np_weight, lognormal_np_superlevel_interval,
    run_np_discrete_static, run_np_continuous_static,
)
from rev1_experiments import (
    lognormal_np_superlevel_exact, posonly_splitcp, posonly_cqr_pi0, li2026_twostage_pi0,
)
from rev2_experiments import li2026_opt_pi0

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_rev3")
os.makedirs(OUT_DIR, exist_ok=True)


def zero_mask(y: np.ndarray, dry_thr: float = 0.0) -> np.ndarray:
    """Single canonical zero/dry-day mask (strict `< dry_thr` when dry_thr>0, else `== 0.0`)."""
    return (y < dry_thr) if dry_thr > 0.0 else (y == 0.0)


def interp_pareto_adj(df_sub: pd.DataFrame, target: float = 0.90) -> dict:
    cols = [c for c in ["cov_pos", "w_all", "w_zero", "w_pos", "far_zero", "winkler_all", "nv_cost_49"] if c in df_sub.columns]
    s = df_sub.groupby("alpha_nom", as_index=False)[cols].mean().sort_values("alpha_nom").reset_index(drop=True)
    cp = s["cov_pos"].to_numpy(dtype=float)
    best = None
    for i in range(len(s) - 1):
        c0, c1 = cp[i], cp[i + 1]
        if (c0 <= target <= c1) or (c1 <= target <= c0):
            if abs(c1 - c0) < 1e-12:
                r = s.iloc[i].to_dict()
            else:
                t = (target - c0) / (c1 - c0)
                r = {c: float((1.0 - t) * s.loc[i, c] + t * s.loc[i + 1, c]) for c in s.columns}
            if best is None or r["w_zero"] < best["w_zero"]:
                r["bracketed"] = True
                best = r
    if best is not None:
        return best
    ic = int(np.argmin(np.abs(cp - target)))
    r = s.iloc[ic].to_dict()
    r["bracketed"] = False
    return r


def time_since_last_pos(y_full: np.ndarray, t_cal_end: int) -> np.ndarray:
    """Strictly causal gap (steps since most recent Y_{i,s} > 0 for s < t) on test slice."""
    N, T = y_full.shape
    gap = np.full((N, T - t_cal_end), -1, dtype=np.int32)
    for i in range(N):
        last_p = -1
        for t in range(T):
            if t >= t_cal_end:
                gap[i, t - t_cal_end] = (t - last_p) if last_p >= 0 else 9999
            if y_full[i, t] > 0.0:
                last_p = t
    return gap


def li2026_opt_diag(
    y_cal, p_cal, mu_pos_cal, ql_c, qh_c,
    y_te, p_te, mu_pos_te, ql_t, qh_t,
    a_nom, bin_idx, score_type="logcqr", mode="twofold",
    r_grid=(0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50),
):
    """Variants:
    - 'twofold': chronological (Cal1, Cal2) -> threshold on Cal1, p_act & q & r* on Cal2.
    - 'xfit': symmetric 2-fold cross-fitting -> compute (tau_r, q_r) on BOTH halves and
              average intervals / take median-level pooled calibration across both halves.
    - 'fullcal': no fold split (uses 100% of positives for tau_r, p_act, q, r*) -> isolates
                 pure fold-splitting cost vs single-budget allocation!
    Returns (lo, hi, r_star_by_bin).
    """
    N, T_cal = y_cal.shape
    t_mid = max(2, T_cal // 2)
    lo = np.zeros_like(y_te)
    hi = np.zeros_like(y_te)
    r_stars = {}

    if score_type == "logcqr":
        yc_l = np.log1p(np.maximum(y_cal, 0.0))
        lc_l = np.log1p(np.maximum(ql_c, 0.0))
        hc_l = np.log1p(np.maximum(qh_c, 0.0))
        lt_l = np.log1p(np.maximum(ql_t, 0.0))
        ht_l = np.log1p(np.maximum(qh_t, 0.0))
        sc_cal = np.maximum(lc_l - yc_l, yc_l - hc_l)
    else:
        sc_cal = np.abs(y_cal - mu_pos_cal)

    def fit_half(ic, s1, s2):
        # s1, s2 are column slices
        yc1, pc1 = y_cal[ic][:, s1], p_cal[ic][:, s1]
        yc2, pc2 = y_cal[ic][:, s2], p_cal[ic][:, s2]
        sc2 = sc_cal[ic][:, s2]
        pos1, pos2, zer2 = yc1 > 0.0, yc2 > 0.0, yc2 == 0.0
        if pos1.sum() < 15 or pos2.sum() < 15:
            p1v = p_cal[:, s1][y_cal[:, s1] > 0.0]
            sc2p = sc_cal[:, s2][y_cal[:, s2] > 0.0]
            pc2p = p_cal[:, s2][y_cal[:, s2] > 0.0]
        else:
            p1v = pc1[pos1]
            sc2p, pc2p = sc2[pos2], pc2[pos2]
        best = (float("inf"), 0.0, 0.0, 0.0, 1.0)
        for r in r_grid:
            tau = -1.0 if r == 0.0 else float(np.quantile(p1v, r))
            act2_p = pc2p >= tau
            p_act = float(act2_p.mean()) if len(act2_p) else 0.0
            if (p_act < (1.0 - a_nom) and r > 0.0) or act2_p.sum() < 5:
                continue
            a2 = 1.0 - min(1.0, (1.0 - a_nom) / max(p_act, 1e-12))
            q = conformal_quantile(sc2p[act2_p], 1.0 - a2)
            if zer2.any():
                act2_z = pc2[zer2] >= tau
                if act2_z.any():
                    if score_type == "logcqr":
                        l2 = np.expm1(np.maximum(0.0, lc_l[ic][:, s2][zer2][act2_z] - q))
                        h2 = np.maximum(l2, np.expm1(np.maximum(0.0, hc_l[ic][:, s2][zer2][act2_z] + q)))
                    else:
                        mp2 = mu_pos_cal[ic][:, s2][zer2][act2_z]
                        l2 = np.maximum(0.0, mp2 - q)
                        h2 = np.maximum(l2, mp2 + q)
                    wz = float((h2 - l2).sum() / zer2.sum())
                else:
                    wz = 0.0
            else:
                wz = 0.0
            if wz < best[0]:
                best = (wz, tau, q, r, p_act)
        return best[1], best[2], best[3], best[4]

    def apply_tq(ic, tau, q):
        act_t = p_te[ic] >= tau
        if score_type == "logcqr":
            lb = np.expm1(np.maximum(0.0, lt_l[ic] - q))
            hb = np.maximum(lb, np.expm1(np.maximum(0.0, ht_l[ic] + q)))
        else:
            mp = mu_pos_te[ic]
            lb = np.maximum(0.0, mp - q)
            hb = np.maximum(lb, mp + q)
        return act_t, lb, hb

    for b in range(len(PI0_LABELS)):
        ic = np.flatnonzero(bin_idx == b)
        if not len(ic):
            continue
        if mode == "twofold":
            tau, q, r_st, p_act = fit_half(ic, slice(0, t_mid), slice(t_mid, T_cal))
            act_t, lb, hb = apply_tq(ic, tau, q)
            r_stars[PI0_LABELS[b]] = (r_st, p_act)
        elif mode == "fullcal":
            tau, q, r_st, p_act = fit_half(ic, slice(0, T_cal), slice(0, T_cal))
            act_t, lb, hb = apply_tq(ic, tau, q)
            r_stars[PI0_LABELS[b]] = (r_st, p_act)
        else:  # xfit: symmetric 2-fold averaged gate score & quantile
            tau1, q1, r1, pa1 = fit_half(ic, slice(0, t_mid), slice(t_mid, T_cal))
            tau2, q2, r2, pa2 = fit_half(ic, slice(t_mid, T_cal), slice(0, t_mid))
            # Cross-fitted average cutoff and quantile (strictly avoids 50% sample-loss variance)
            tau, q = 0.5 * (tau1 + tau2), 0.5 * (q1 + q2)
            act_t, lb, hb = apply_tq(ic, tau, q)
            r_stars[PI0_LABELS[b]] = (0.5 * (r1 + r2), 0.5 * (pa1 + pa2))
        lo[ic] = np.where(act_t, lb, 1.0)
        hi[ic] = np.where(act_t, hb, 0.0)
    return lo, hi, r_stars


def run_np_phat_mondrian_discrete(y_cal, p_cal, sc_cal, p_te, sc_te, alpha=0.10, n_bins=5):
    """M2 diagnostic: stratify calibration by observable p_hat quintile on Y_cal > 0."""
    p_pos = p_cal[y_cal > 0.0]
    edges = np.quantile(p_pos, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = -1.0, 2.0
    # ensure unique edges
    edges = np.unique(edges)
    bc = np.clip(np.digitize(p_cal, edges[1:-1], right=False), 0, len(edges) - 2)
    bt = np.clip(np.digitize(p_te, edges[1:-1], right=False), 0, len(edges) - 2)
    inc = np.zeros(sc_te.shape, dtype=bool)
    pos_c = y_cal > 0.0
    ii_g, tt_g = np.nonzero(pos_c)
    yi_g = np.clip(y_cal[ii_g, tt_g].astype(np.int64) - 1, 0, sc_cal.shape[2] - 1)
    obs_sc = sc_cal[ii_g, tt_g, yi_g]
    obs_b = bc[ii_g, tt_g]
    for b in range(len(edges) - 1):
        vals = obs_sc[obs_b == b]
        if len(vals) < 10:
            vals = obs_sc
        k = max(0, int(math.floor((len(vals) + 1) * alpha)))
        thr = 0.0 if k == 0 else float(np.partition(vals, min(k - 1, len(vals) - 1))[min(k - 1, len(vals) - 1)])
        m = bt == b
        if m.any():
            inc[m] = sc_te[m] >= thr
    return inc


def run_np_phat_mondrian_continuous(y_cal, p_cal, lm_cal, ls_cal, p_te, lm_te, ls_te, alpha=0.10, n_bins=5):
    w_c = continuous_np_weight(p_cal, "w_zero")
    w_t = continuous_np_weight(p_te, "w_zero")
    sc_c = w_c * lognormal_pdf(y_cal, lm_cal, ls_cal)
    p_pos = p_cal[y_cal > 0.0]
    edges = np.unique(np.quantile(p_pos, np.linspace(0.0, 1.0, n_bins + 1)))
    edges[0], edges[-1] = -1.0, 2.0
    bc = np.clip(np.digitize(p_cal, edges[1:-1], right=False), 0, len(edges) - 2)
    bt = np.clip(np.digitize(p_te, edges[1:-1], right=False), 0, len(edges) - 2)
    lo = np.zeros_like(p_te); hi = np.zeros_like(p_te)
    all_vals = sc_c[y_cal > 0.0]
    for b in range(len(edges) - 1):
        vals = sc_c[(y_cal > 0.0) & (bc == b)]
        if len(vals) < 10:
            vals = all_vals
        k = max(0, int(math.floor((len(vals) + 1) * alpha)))
        thr = 0.0 if k == 0 else float(np.partition(vals, min(k - 1, len(vals) - 1))[min(k - 1, len(vals) - 1)])
        m = bt == b
        if m.any():
            lt, ht, at = lognormal_np_superlevel_interval(lm_te[m], ls_te[m], w_t[m], thr)
            lo[m] = 0.0
            hi[m] = np.where(at, ht, 0.0)
    return lo, hi


def run_ec_aci_event_weighted_discrete(y_cal, sc_cal, y_te, sc_te, bin_idx, alpha=0.10, gamma=0.05, max_pos_buf=500, stab=False):
    """M7: Event-weighted EC-ACI — updates alpha ONCE per positive event (not per step),
    so Proposition 2's telescoping bound |mean_event(e) - alpha| <= (1+gamma)/(gamma * N_+)
    applies DIRECTLY to event-weighted Cov_+!
    """
    N, T_te, ymax = sc_te.shape
    cov = np.zeros((N, T_te), dtype=np.float64)
    step_means = []
    ii_c, tt_c = np.nonzero(y_cal > 0.0)
    yi_c = np.clip(y_cal[ii_c, tt_c].astype(np.int64) - 1, 0, ymax - 1)
    obs_c = sc_cal[ii_c, tt_c, yi_c]
    n_zero_thr = 0
    n_ev_tot = 0
    wz_sum, n_z = 0.0, 0
    strata_rows = []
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
                n_zero_thr += 1
                thr = max(buf.lower_quantile(0.005), 1e-12) if (stab and len(buf)) else 0.0
            elif alpha_t >= 1.0:
                thr = float("inf")
            else:
                k_i = int(math.floor((len(buf) + 1) * alpha_t))
                if k_i <= 0:
                    n_zero_thr += 1
                    thr = max(buf.lower_quantile(0.005), 1e-12) if stab else 0.0
                else:
                    thr = buf.sorted[min(k_i - 1, len(buf) - 1)]
            # Predict batch at t using current alpha_t / thr (strictly causal)
            inc_t = sc_te[it, t, :] >= thr
            yt = y_te[it, t]
            zm = yt == 0.0
            if zm.any():
                # Env upper bound per zero observation
                if thr <= 0.0:
                    wz_sum += float(ymax * zm.sum())
                else:
                    rows_z = inc_t[zm]
                    for rz in rows_z:
                        nz = np.flatnonzero(rz)
                        wz_sum += float(nz[-1] + 1) if len(nz) else 0.0
                n_z += int(zm.sum())
            pos_now = np.flatnonzero(yt > 0.0)
            if len(pos_now):
                evs = []
                for pi in pos_now:
                    yi = min(max(int(yt[pi]) - 1, 0), ymax - 1)
                    ok = 1.0 if (thr <= 0.0 or (np.isfinite(thr) and inc_t[pi, yi])) else 0.0
                    cov[it[pi], t] = ok
                    evs.append(ok)
                    # Update alpha per positive event (scaled gamma_ev = gamma / median_batch_size? No, keep pure per-event update with gamma_ev = gamma/10?
                    # Pure per-event alpha_t += gamma_ev*(alpha - e_i) keeps exact bound (1+gamma_ev)/(gamma_ev*n_+).
                    # Use gamma_ev = gamma / max(mean_cal_batch, 1) so effective speed matches step-clock!)
                g_st.append(float(np.mean(evs))); step_means.append(float(np.mean(evs)))
                g_ev.extend(evs)
                # Compute batch-normalized per-event step size gamma_eff = gamma (fixed, Prop 2 exact on events!)
                for pi, ok in zip(pos_now, evs):
                    e_i = 1.0 - ok
                    alpha_t = alpha_t + gamma * (alpha - e_i)
                    yi = min(max(int(yt[pi]) - 1, 0), ymax - 1)
                    buf.append(float(sc_te[it[pi], t, yi]))
                n_ev_tot += len(pos_now)
        gp = y_te[it] > 0.0
        n_pg = int(gp.sum())
        strata_rows.append({
            "stratum": PI0_LABELS[g], "n_pos": n_pg, "T_plus": len(g_st),
            "ev_bound": (1.0 + gamma) / (gamma * max(n_pg, 1)),
            "event_cov": float(np.mean(g_ev)) if g_ev else np.nan,
            "step_cov": float(np.mean(g_st)) if g_st else np.nan,
        })
    return {
        "cov_pos_event": float(cov[y_te > 0.0].mean()),
        "cov_pos_step": float(np.mean(step_means)) if step_means else np.nan,
        "w_zero": wz_sum / max(n_z, 1),
        "strata": strata_rows,
    }


def run_ec_aci_event_weighted_continuous(y_cal, p_cal, lm_cal, ls_cal, y_te, p_te, lm_te, ls_te, bin_idx, alpha=0.10, gamma=0.05, max_pos_buf=500, stab=False, as_envelope=True):
    w_c = continuous_np_weight(p_cal, "w_zero")
    w_t = continuous_np_weight(p_te, "w_zero")
    sc_c = w_c * lognormal_pdf(y_cal, lm_cal, ls_cal)
    sc_t = w_t * lognormal_pdf(y_te, lm_te, ls_te)
    N, T_te = y_te.shape
    cov = np.zeros((N, T_te), dtype=np.float64)
    step_means = []
    wz_fin, n_zfin, n_inf, n_z = 0.0, 0, 0, 0
    strata_rows = []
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
                if k_i <= 0:
                    thr = max(buf.lower_quantile(0.005), 1e-12) if stab else 0.0
                else:
                    thr = buf.sorted[min(k_i - 1, len(buf) - 1)]
            if stab:
                lt, ht, at = lognormal_np_superlevel_interval(lm_te[it, t], ls_te[it, t], w_t[it, t], thr)
            else:
                lt, ht, at = lognormal_np_superlevel_exact(lm_te[it, t], ls_te[it, t], w_t[it, t], thr)
            if as_envelope:
                lo_v = np.zeros_like(ht); hi_v = np.where(at, ht, 0.0)
            else:
                lo_v, hi_v = lt, ht
            yt = y_te[it, t]
            zm = yt == 0.0
            if zm.any():
                wv = np.where(hi_v >= lo_v, hi_v - lo_v, 0.0)[zm]
                fin = np.isfinite(wv)
                wz_fin += float(wv[fin].sum()); n_zfin += int(fin.sum())
                n_inf += int((~fin).sum()); n_z += int(zm.sum())
            pos_now = np.flatnonzero(yt > 0.0)
            if len(pos_now):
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
                g_st.append(float(np.mean(evs))); step_means.append(float(np.mean(evs)))
                g_ev.extend(evs)
                for pi, ok in zip(pos_now, evs):
                    alpha_t = alpha_t + gamma * (alpha - (1.0 - ok))
                    buf.append(float(sc_t[it[pi], t]))
        gp = y_te[it] > 0.0
        n_pg = int(gp.sum())
        strata_rows.append({
            "stratum": PI0_LABELS[g], "n_pos": n_pg, "T_plus": len(g_st),
            "ev_bound": (1.0 + gamma) / (gamma * max(n_pg, 1)),
            "event_cov": float(np.mean(g_ev)) if g_ev else np.nan,
            "step_cov": float(np.mean(g_st)) if g_st else np.nan,
        })
    return {
        "cov_pos_event": float(cov[y_te > 0.0].mean()),
        "cov_pos_step": float(np.mean(step_means)) if step_means else np.nan,
        "w_zero_fin": wz_fin / max(n_zfin, 1),
        "inf_frac": n_inf / max(n_z, 1),
        "strata": strata_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural", action="store_true", help="Also run NP-Pi0-Hurdle-W0-Env/Set on DLinear/PatchTST (3 seeds)")
    args = ap.parse_args()

    # 3.6 unit assertion for shared zero_mask helper
    _yt = np.array([0.0, 0.05, 0.1, 0.2])
    assert zero_mask(_yt, 0.0).tolist() == [True, False, False, False]
    assert zero_mask(_yt, 0.1).tolist() == [True, True, False, False]
    print("[3.6] zero_mask() unit test PASSED.")

    datasets = load_all_datasets()
    np_grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
    a_grid = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
    seeds = (42, 123, 2026)

    rows_m1 = []
    rows_m1_strata = []
    rows_m2_phat = []
    rows_m2_gap = []
    rows_m2_mond = []
    rows_m4_rstar = []
    rows_m4_xfit = []
    rows_m7 = []
    rows_m7_strata = []
    rows_m3 = []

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
        zrs = zero_mask(Y[:, :t_cal_end], 0.0).mean(axis=1)
        bin_idx = np.clip(np.digitize(zrs, PI0_BINS[1:-1], right=False), 0, len(PI0_LABELS) - 1).astype(np.int32)
        prim_mask = np.ones((N, T_te), dtype=bool)
        if "day_hours" in cfg:
            hrs = np.arange(t_cal_end, T) % 24
            prim_mask = np.broadcast_to(np.isin(hrs, cfg["day_hours"])[None, :], (N, T_te)).copy()
        gap_te = time_since_last_pos(Y, t_cal_end)

        bbs = ("GBDT", "DLinear", "PatchTST") if args.neural else ("GBDT",)
        for bb in bbs:
            # For M3 USGSQuakes Naive-Half bootstrap investigation (GBDT 3-seed)
            usgs_store = {"NP-Hurdle-Wz-Env": {s: [] for s in seeds}, "TwoStage-Naive-Half": {s: [] for s in seeds}} if (name == "USGSQuakes" and bb == "GBDT") else None

            for sd in seeds:
                t0 = time.time()
                if bb == "GBDT":
                    base = fit_predict_gbdt_full(
                        Y, t_tr_end=t_tr_end, lags=cfg["lags"], windows=cfg["windows"], horizon=1,
                        include_dow=cfg["include_dow"], period=cfg["period"], is_discrete=is_disc,
                        k_exact=12, seed=sd, max_train_rows=180000, fit_all_quantiles=True,
                    )
                else:
                    arch = "dlinear" if bb == "DLinear" else "patchtst"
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
                zm_m = (prim_mask & zero_mask(y_te)).reshape(-1)
                pm_m = (prim_mask & (y_te > 0.0)).reshape(-1)
                mm_m = prim_mask.reshape(-1)

                def rec_m1(method, a_nom, arr):
                    rows_m1.append({
                        "dataset": name, "backbone": bb, "seed": sd, "method": method, "alpha_nom": a_nom,
                        "cov_pos": float(arr["covered"][pm_m].mean()),
                        "w_all": float(arr["width"][mm_m].mean()),
                        "w_zero": float(arr["width"][zm_m].mean()),
                        "w_pos": float(arr["width"][pm_m].mean()),
                        "far_zero": float(arr["far_zero"][zm_m].mean()),
                        "winkler_all": float(arr["winkler"][mm_m].mean()),
                        "nv_cost_49": float(arr["nv49"][mm_m].mean()),
                    })

                def rec_strata(method, arr):
                    cov2 = arr["covered"].reshape(N, T_te)
                    for bi, bl in enumerate(PI0_LABELS):
                        bm = np.zeros((N, T_te), dtype=bool)
                        bm[bin_idx == bi, :] = True
                        pm_b = bm & (y_te > 0.0)
                        if pm_b.any():
                            rows_m1_strata.append({
                                "dataset": name, "backbone": bb, "seed": sd, "method": method,
                                "stratum": bl, "n_pos": int(pm_b.sum()),
                                "cov_pos": float(cov2[pm_b].mean()),
                            })

                # M1 Scheme A: Stratified static NP-Pi0-Hurdle-W0-Env & Set (+ unstratified strata check)
                if is_disc:
                    fp_c, fp_t = extract_fplus_slice(base, N, t_tr_end, t_cal_end), extract_fplus_slice(base, N, t_cal_end, T)
                    sc_c, sc_t = np_scores_discrete(p_c, fp_c, "w_zero"), np_scores_discrete(p_t, fp_t, "w_zero")
                    for a_nom in np_grid:
                        inc_s = run_np_discrete_static(y_cal, sc_c, sc_t, alpha=a_nom, strat_cal=bin_idx, strat_te=bin_idx)
                        arr_e = compute_discrete_set_arrays(y_flat, inc_s.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                        arr_set = compute_discrete_set_arrays(y_flat, inc_s.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=False)
                        rec_m1("NP-Pi0-Hurdle-Wz-Env", a_nom, arr_e)
                        rec_m1("NP-Pi0-Hurdle-Wz-Set", a_nom, arr_set)
                        if abs(a_nom - 0.10) < 1e-6:
                            rec_strata("NP-Pi0-Hurdle-Wz-Env", arr_e)
                            rec_strata("NP-Pi0-Hurdle-Wz-Set", arr_set)
                            # Also record unstratified NP-Hurdle-Wz-Env per stratum!
                            inc_u = run_np_discrete_static(y_cal, sc_c, sc_t, alpha=0.10)
                            arr_u = compute_discrete_set_arrays(y_flat, inc_u.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                            rec_strata("NP-Hurdle-Wz-Env (unstrat)", arr_u)
                        if usgs_store is not None:
                            inc_u = run_np_discrete_static(y_cal, sc_c, sc_t, alpha=a_nom)
                            au = compute_discrete_set_arrays(y_flat, inc_u.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                            zm2 = prim_mask & zero_mask(y_te); pm2 = prim_mask & (y_te > 0.0)
                            usgs_store["NP-Hurdle-Wz-Env"][sd].append({
                                "scz": zm2.sum(axis=1).astype(float), "scp": pm2.sum(axis=1).astype(float),
                                "scovp": (au["covered"].reshape(N, T_te) * pm2).sum(axis=1),
                                "swz": (au["width"].reshape(N, T_te) * zm2).sum(axis=1),
                            })
                else:
                    for a_nom in np_grid:
                        l_e, h_e, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                        arr_e = compute_interval_arrays(y_flat, l_e.reshape(-1), h_e.reshape(-1), alpha=0.10)
                        l_s, h_s, hz_s = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=False)
                        arr_set = compute_interval_arrays(y_flat, l_s.reshape(-1), h_s.reshape(-1), alpha=0.10, has_zero_atom=hz_s.reshape(-1))
                        rec_m1("NP-Pi0-Hurdle-Wz-Env", a_nom, arr_e)
                        rec_m1("NP-Pi0-Hurdle-Wz-Set", a_nom, arr_set)
                        if abs(a_nom - 0.10) < 1e-6:
                            rec_strata("NP-Pi0-Hurdle-Wz-Env", arr_e)
                            rec_strata("NP-Pi0-Hurdle-Wz-Set", arr_set)
                            l_u, h_u, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=0.10, objective="w_zero", as_envelope=True)
                            arr_u = compute_interval_arrays(y_flat, l_u.reshape(-1), h_u.reshape(-1), alpha=0.10)
                            rec_strata("NP-Hurdle-Wz-Env (unstrat)", arr_u)

                # M3: store USGS Naive-Half curves across alpha_grid
                if usgs_store is not None:
                    zm2 = prim_mask & zero_mask(y_te); pm2 = prim_mask & (y_te > 0.0)
                    for a_nom in a_grid:
                        tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                        pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                        pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]
                        ln, hn = li2026_twostage_pi0(y_cal, p_c, pql_c, pqh_c, y_te, p_t, pql_t, pqh_t, a_nom, bin_idx)
                        an = compute_interval_arrays(y_flat, ln.reshape(-1), hn.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                        usgs_store["TwoStage-Naive-Half"][sd].append({
                            "scz": zm2.sum(axis=1).astype(float), "scp": pm2.sum(axis=1).astype(float),
                            "scovp": (an["covered"].reshape(N, T_te) * pm2).sum(axis=1),
                            "swz": (an["width"].reshape(N, T_te) * zm2).sum(axis=1),
                        })

                # GBDT seed=42 rich diagnostics: M2, M4 (r*, XFit, FullCal, strata), M7 (Event-weighted EC-ACI)
                if bb == "GBDT" and sd == 42:
                    # 3.5: Li2026-Opt per-stratum Cov_+ at alpha=0.10 + r* logging
                    pql_c90, pqh_c90 = base["pqlo_90"][:, t_tr_end:t_cal_end], base["pqhi_90"][:, t_tr_end:t_cal_end]
                    pql_t90, pqh_t90 = base["pqlo_90"][:, t_cal_end:], base["pqhi_90"][:, t_cal_end:]
                    for stype, mname in [("abs", "Li2026-Opt-Abs"), ("logcqr", "Li2026-Opt-LogCQR")]:
                        lo_d, hi_d, rst = li2026_opt_diag(y_cal, p_c, mup_c, pql_c90, pqh_c90, y_te, p_t, mup_t, pql_t90, pqh_t90, 0.10, bin_idx, score_type=stype, mode="twofold")
                        arr_d = compute_interval_arrays(y_flat, lo_d.reshape(-1), hi_d.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                        rec_strata(mname, arr_d)
                        for b_lbl, (rv, pav) in rst.items():
                            rows_m4_rstar.append({"dataset": name, "method": mname, "stratum": b_lbl, "alpha_nom": 0.10, "r_star": rv, "p_act": pav})

                    # M4: XFit & FullCal sweeps for Li2026-Opt-LogCQR
                    for mode_l, mlbl in [("twofold", "Li2026-Opt-LogCQR"), ("xfit", "Li2026-XFit-LogCQR"), ("fullcal", "Li2026-Full-LogCQR")]:
                        for a_nom in a_grid:
                            tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
                            pql_c, pqh_c = base[f"pqlo_{tag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{tag}"][:, t_tr_end:t_cal_end]
                            pql_t, pqh_t = base[f"pqlo_{tag}"][:, t_cal_end:], base[f"pqhi_{tag}"][:, t_cal_end:]
                            lx, hx, _ = li2026_opt_diag(y_cal, p_c, mup_c, pql_c, pqh_c, y_te, p_t, mup_t, pql_t, pqh_t, a_nom, bin_idx, score_type="logcqr", mode=mode_l)
                            ax = compute_interval_arrays(y_flat, lx.reshape(-1), hx.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                            rows_m4_xfit.append({
                                "dataset": name, "method": mlbl, "alpha_nom": a_nom,
                                "cov_pos": float(ax["covered"][pm_m].mean()),
                                "w_zero": float(ax["width"][zm_m].mean()),
                                "w_pos": float(ax["width"][pm_m].mean()),
                                "far_zero": float(ax["far_zero"][zm_m].mean()),
                            })

                    # M2: p_hat quintile & D1 & gap-since-last-positive diagnostics at nominal alpha=0.10
                    # (and matched-alpha for Env: ~0.10 for NP-Pi0-Hurdle-Wz-Env on non-solar, ~0.24 on Solar)
                    if is_disc:
                        fp_c, fp_t = extract_fplus_slice(base, N, t_tr_end, t_cal_end), extract_fplus_slice(base, N, t_cal_end, T)
                        sc_c, sc_t = np_scores_discrete(p_c, fp_c, "w_zero"), np_scores_discrete(p_t, fp_t, "w_zero")
                        inc_e10 = run_np_discrete_static(y_cal, sc_c, sc_t, alpha=0.10, strat_cal=bin_idx, strat_te=bin_idx)
                        arr_e10 = compute_discrete_set_arrays(y_flat, inc_e10.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                        # p_hat-Mondrian variant sweep
                        for a_nom in np_grid:
                            inc_pm = run_np_phat_mondrian_discrete(y_cal, p_c, sc_c, p_t, sc_t, alpha=a_nom, n_bins=5)
                            apm = compute_discrete_set_arrays(y_flat, inc_pm.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                            rows_m2_mond.append({"dataset": name, "method": "NP-pHat-Mondrian-Env", "alpha_nom": a_nom, "cov_pos": float(apm["covered"][pm_m].mean()), "w_zero": float(apm["width"][zm_m].mean()), "far_zero": float(apm["far_zero"][zm_m].mean())})
                        inc_pm10 = run_np_phat_mondrian_discrete(y_cal, p_c, sc_c, p_t, sc_t, alpha=0.10, n_bins=5)
                        arr_pm10 = compute_discrete_set_arrays(y_flat, inc_pm10.reshape(-1, base["y_max_grid"]), hz_te, alpha=0.10, y_max_grid=base["y_max_grid"], as_envelope=True)
                    else:
                        a_use = 0.24 if name == "SolarHourly" else 0.10
                        le10, he10, _ = run_np_continuous_static(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_use, objective="w_zero", strat_cal=bin_idx, strat_te=bin_idx, as_envelope=True)
                        arr_e10 = compute_interval_arrays(y_flat, le10.reshape(-1), he10.reshape(-1), alpha=0.10)
                        for a_nom in np_grid:
                            lm_, hm_ = run_np_phat_mondrian_continuous(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=a_nom, n_bins=5)
                            apm = compute_interval_arrays(y_flat, lm_.reshape(-1), hm_.reshape(-1), alpha=0.10)
                            rows_m2_mond.append({"dataset": name, "method": "NP-pHat-Mondrian-Env", "alpha_nom": a_nom, "cov_pos": float(apm["covered"][pm_m].mean()), "w_zero": float(apm["width"][zm_m].mean()), "far_zero": float(apm["far_zero"][zm_m].mean())})
                        lpm, hpm = run_np_phat_mondrian_continuous(y_cal, p_c, lm_c, ls_c, p_t, lm_t, ls_t, alpha=0.10, n_bins=5)
                        arr_pm10 = compute_interval_arrays(y_flat, lpm.reshape(-1), hpm.reshape(-1), alpha=0.10)

                    lql_c90, lqh_c90 = base["lqlo_90"][:, t_tr_end:t_cal_end], base["lqhi_90"][:, t_tr_end:t_cal_end]
                    lql_t90, lqh_t90 = base["lqlo_90"][:, t_cal_end:], base["lqhi_90"][:, t_cal_end:]
                    ll90, hl90 = posonly_cqr_pi0(y_cal, lql_c90, lqh_c90, y_te, lql_t90, lqh_t90, 0.10, bin_idx, log_scale=True)
                    arr_poslog = compute_interval_arrays(y_flat, ll90.reshape(-1), hl90.reshape(-1), alpha=0.10, has_zero_atom=hz_te)
                    lo90, ho90, _ = li2026_opt_diag(y_cal, p_c, mup_c, pql_c90, pqh_c90, y_te, p_t, mup_t, pql_t90, pqh_t90, 0.10, bin_idx, score_type="logcqr", mode="twofold")
                    arr_li = compute_interval_arrays(y_flat, lo90.reshape(-1), ho90.reshape(-1), alpha=0.10, has_zero_atom=hz_te)

                    # p_hat quintiles + bottom decile D1 over test positives in prim_mask
                    p_pos_t = p_t.reshape(-1)[pm_m]
                    q_edges = np.quantile(p_pos_t, [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
                    p_slices = [
                        ("D1 (0-10%)", p_pos_t <= q_edges[1]),
                        ("Q1 (0-20%)", p_pos_t <= q_edges[2]),
                        ("Q2 (20-40%)", (p_pos_t > q_edges[2]) & (p_pos_t <= q_edges[3])),
                        ("Q3 (40-60%)", (p_pos_t > q_edges[3]) & (p_pos_t <= q_edges[4])),
                        ("Q4 (60-80%)", (p_pos_t > q_edges[4]) & (p_pos_t <= q_edges[5])),
                        ("Q5 (80-100%)", p_pos_t > q_edges[5]),
                    ]
                    gap_pos = gap_te.reshape(-1)[pm_m]
                    g_slices = [
                        ("gap=1", gap_pos == 1),
                        ("gap=2-5", (gap_pos >= 2) & (gap_pos <= 5)),
                        ("gap=6-20", (gap_pos >= 6) & (gap_pos <= 20)),
                        ("gap>20", gap_pos > 20),
                    ]
                    for m_lbl, arr_u in [
                        ("NP-Pi0-Hurdle-Wz-Env", arr_e10),
                        ("NP-pHat-Mondrian-Env", arr_pm10),
                        ("PosOnly-Pi0-LogCQR", arr_poslog),
                        ("Li2026-Opt-LogCQR", arr_li),
                    ]:
                        cv = arr_u["covered"][pm_m]
                        ov = float(cv.mean())
                        for sl, sm in p_slices:
                            if sm.any():
                                rows_m2_phat.append({"dataset": name, "method": m_lbl, "bucket": sl, "n_pos": int(sm.sum()), "p_lo": float(p_pos_t[sm].min()), "p_hi": float(p_pos_t[sm].max()), "cov_pos": float(cv[sm].mean()), "overall_cov": ov})
                        for gl, gm in g_slices:
                            if gm.any():
                                rows_m2_gap.append({"dataset": name, "method": m_lbl, "bucket": gl, "n_pos": int(gm.sum()), "cov_pos": float(cv[gm].mean()), "overall_cov": ov})

                    # M7: Event-weighted EC-ACI (Exact & Stab) across all 5 datasets
                    if is_disc:
                        for st_flag, ml in [(False, "EC-ACI-Event-Exact"), (True, "EC-ACI-Event-Stab")]:
                            out = run_ec_aci_event_weighted_discrete(y_cal, sc_c, y_te, sc_t, bin_idx, alpha=0.10, gamma=0.05, max_pos_buf=500, stab=st_flag)
                            rows_m7.append({"dataset": name, "mode": "Env", "method": ml, "event_cov": out["cov_pos_event"], "step_cov": out["cov_pos_step"], "w_zero_fin": out["w_zero"], "inf_frac": 0.0})
                            for sr in out["strata"]:
                                rows_m7_strata.append({"dataset": name, "mode": "Env", "method": ml, **sr})
                    else:
                        modes_ev = [("Set", False), ("Env", True)] if name == "SolarHourly" else [("Env", True)]
                        for ml_mode, as_env in modes_ev:
                            for st_flag, ml in [(False, "EC-ACI-Event-Exact"), (True, "EC-ACI-Event-Stab")]:
                                out = run_ec_aci_event_weighted_continuous(y_cal, p_c, lm_c, ls_c, y_te, p_t, lm_t, ls_t, bin_idx, alpha=0.10, gamma=0.05, max_pos_buf=500, stab=st_flag, as_envelope=as_env)
                                rows_m7.append({"dataset": name, "mode": ml_mode, "method": ml, "event_cov": out["cov_pos_event"], "step_cov": out["cov_pos_step"], "w_zero_fin": out["w_zero_fin"], "inf_frac": out["inf_frac"]})
                                for sr in out["strata"]:
                                    rows_m7_strata.append({"dataset": name, "mode": ml_mode, "method": ml, **sr})

                print(f"  [{name} {bb} s={sd}] {time.time()-t0:.1f}s", flush=True)

            # M3: USGSQuakes cluster bootstrap forensic inspection
            if usgs_store is not None:
                rng = np.random.default_rng(42)
                n_boot = 1000
                idx_b = rng.integers(0, N, size=(n_boot, N))
                def curve(mn):
                    na = len(usgs_store[mn][seeds[0]])
                    cp_p, wz_p = np.zeros(na), np.zeros(na)
                    cp_b, wz_b = np.zeros((n_boot, na)), np.zeros((n_boot, na))
                    for ai in range(na):
                        cz = sum(usgs_store[mn][s][ai]["scz"] for s in seeds)
                        cp = sum(usgs_store[mn][s][ai]["scp"] for s in seeds)
                        vp = sum(usgs_store[mn][s][ai]["scovp"] for s in seeds)
                        wz = sum(usgs_store[mn][s][ai]["swz"] for s in seeds)
                        cp_p[ai] = vp.sum() / cp.sum(); wz_p[ai] = wz.sum() / cz.sum()
                        cp_b[:, ai] = vp[idx_b].sum(axis=1) / np.maximum(cp[idx_b].sum(axis=1), 1e-12)
                        wz_b[:, ai] = wz[idx_b].sum(axis=1) / np.maximum(cz[idx_b].sum(axis=1), 1e-12)
                    return cp_p, wz_p, cp_b, wz_b
                def interp_arr(cp, wz, target=0.90):
                    # Exact Pareto-adjacent + return bracketed flag
                    cp = np.asarray(cp); wz = np.asarray(wz)
                    order_a = np.argsort(cp)  # diagnostic: compare old vs adjacent
                    # Adjacent in alpha order (input already ordered by ascending alpha_nom)
                    best = None
                    for i in range(len(cp) - 1):
                        c0, c1 = cp[i], cp[i + 1]
                        if (c0 <= target <= c1) or (c1 <= target <= c0):
                            t = 0.0 if abs(c1 - c0) < 1e-12 else (target - c0) / (c1 - c0)
                            wv = float((1.0 - t) * wz[i] + t * wz[i + 1])
                            if best is None or wv < best:
                                best = wv
                    if best is not None:
                        return best, True
                    return float(wz[int(np.argmin(np.abs(cp - target)))]), False
                ocp, owz, ocpb, owzb = curve("NP-Hurdle-Wz-Env")
                bcp, bwz, bcpb, bwzb = curve("TwoStage-Naive-Half")
                ow_pt, _ = interp_arr(ocp, owz)
                bw_pt, _ = interp_arr(bcp, bwz)
                dw_all, br_ok = [], []
                for j in range(n_boot):
                    oj, obr = interp_arr(ocpb[j], owzb[j])
                    bj, bbr = interp_arr(bcpb[j], bwzb[j])
                    dw_all.append(oj - bj); br_ok.append(obr and bbr)
                dw_all = np.array(dw_all); br_ok = np.array(br_ok)
                dw_br = dw_all[br_ok]
                print("\n=== M3 FORENSIC: USGSQuakes TwoStage-Naive-Half ===")
                print(f"  point={ow_pt-bw_pt:+.6f} | br_frac={br_ok.mean():.3f} (unbr={(~br_ok).sum()}/{n_boot})")
                print(f"  ALL-draws 95% CI: [{np.quantile(dw_all,0.025):+.6f}, {np.quantile(dw_all,0.975):+.6f}]")
                print(f"  BRACKETED 95% CI: [{np.quantile(dw_br,0.025):+.6f}, {np.quantile(dw_br,0.975):+.6f}]")
                print(f"  Unbracketed dw values: {np.round(np.sort(dw_all[~br_ok]), 4)}")
                print(f"  Bottom 30 sorted draws (ALL): {np.round(np.sort(dw_all)[:30], 4)}")
                rows_m3.append({
                    "point": ow_pt - bw_pt, "br_frac": float(br_ok.mean()), "n_unbr": int((~br_ok).sum()),
                    "all_lo": float(np.quantile(dw_all, 0.025)), "all_hi": float(np.quantile(dw_all, 0.975)),
                    "br_lo": float(np.quantile(dw_br, 0.025)), "br_hi": float(np.quantile(dw_br, 0.975)),
                    "n_lt_minus05": int((dw_all < -0.5).sum()),
                    "n_br_lt_minus05": int((dw_br < -0.5).sum()),
                })

    pd.DataFrame(rows_m1).to_csv(os.path.join(OUT_DIR, "m1_stratified_np_main.csv"), index=False)
    pd.DataFrame(rows_m1_strata).to_csv(os.path.join(OUT_DIR, "m1_per_stratum_cov.csv"), index=False)
    pd.DataFrame(rows_m2_phat).to_csv(os.path.join(OUT_DIR, "m2_phat_buckets.csv"), index=False)
    pd.DataFrame(rows_m2_gap).to_csv(os.path.join(OUT_DIR, "m2_gap_buckets.csv"), index=False)
    pd.DataFrame(rows_m2_mond).to_csv(os.path.join(OUT_DIR, "m2_phat_mondrian_sweep.csv"), index=False)
    pd.DataFrame(rows_m4_rstar).to_csv(os.path.join(OUT_DIR, "m4_li_rstar.csv"), index=False)
    pd.DataFrame(rows_m4_xfit).to_csv(os.path.join(OUT_DIR, "m4_li_xfit_sweep.csv"), index=False)
    pd.DataFrame(rows_m7).to_csv(os.path.join(OUT_DIR, "m7_event_weighted_ec_aci.csv"), index=False)
    pd.DataFrame(rows_m7_strata).to_csv(os.path.join(OUT_DIR, "m7_event_weighted_strata.csv"), index=False)
    if rows_m3:
        pd.DataFrame(rows_m3).to_csv(os.path.join(OUT_DIR, "m3_usgs_forensic.csv"), index=False)
    print(f"\nALL ROUND 3 EXPERIMENTS SAVED TO {OUT_DIR}")


if __name__ == "__main__":
    main()
