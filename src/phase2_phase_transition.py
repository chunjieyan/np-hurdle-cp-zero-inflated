"""Controlled synthetic ROC-AUC x pi0 Phase-Transition Map (exact theory check).

Sweeps true zero rate pi0 in [0.30, 0.50, 0.65, 0.80, 0.90, 0.95] and
occurrence predictability ROC-AUC in [0.50, 0.60, 0.70, 0.80, 0.88, 0.94, 0.98],
comparing at exact Cov_Pos = 0.900:
  - NP-Hurdle-Wz (optimal for W_Zero)
  - NP-Hurdle-Wa (optimal for W_All)
  - EC-Hurdle-BinaryGate (optimal for FAR_Zero)
  - Hurdle-PureDensity (f_+(y|x) only, ignores p_hat)
  - Marginal-SplitCP-1S (matched Cov_Pos=0.900)
Saves results_phase2/phase_transition_grid.csv.
"""
from __future__ import annotations
import math
import os
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

OUT_DIR = r"d:\谷歌\反重力\第五篇\results_phase2"
os.makedirs(OUT_DIR, exist_ok=True)


def solve_sep_for_auc(target_auc: float) -> float:
    """For Z ~ N(0,1), P(Y=1|Z) = sigmoid(b0 + s*Z), find s >= 0 hitting target AUC."""
    if target_auc <= 0.501:
        return 0.0
    # Gaussian separation approximation: AUC = Phi(d / sqrt(2))
    return float(brentq(lambda s: s, 0.0, 1.0)) if False else float(max(0.0, math.sqrt(2.0) * norm.ppf(min(target_auc, 0.995))))


def simulate_cell(pi0: float, target_auc: float, n_cal: int = 40000, n_te: int = 40000, alpha: float = 0.10, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n_tot = n_cal + n_te
    # Latent Gaussian signal controlling exact ROC-AUC
    z = rng.normal(size=n_tot)
    # Use logit model P(Y>0 | Z) = sigmoid(b0 + s*Z) where s calibrated so empirical AUC == target_auc
    s_init = 0.0 if target_auc <= 0.505 else norm.ppf(min(target_auc, 0.995)) * 1.9

    def sample_probs(s: float):
        # Solve b0 so mean(sigmoid(b0 + s*z)) == 1 - pi0
        lo, hi = -15.0, 15.0
        target_p = 1.0 - pi0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            mp = float(np.mean(1.0 / (1.0 + np.exp(-(mid + s * z)))))
            if mp < target_p:
                lo = mid
            else:
                hi = mid
        b0 = 0.5 * (lo + hi)
        return 1.0 / (1.0 + np.exp(-(b0 + s * z)))

    if target_auc <= 0.505:
        s = 0.0
    else:
        # Exact binary search on s using fixed draws for monotonicity
        u_fix = rng.random(min(n_tot, 25000))
        z_sub = z[:len(u_fix)]
        def auc_of_s(sv: float) -> float:
            # Solve b0 quickly
            lo, hi = -15.0, 15.0
            tp = 1.0 - pi0
            for _ in range(30):
                m = 0.5 * (lo + hi)
                if np.mean(1.0 / (1.0 + np.exp(-(m + sv * z_sub)))) < tp:
                    lo = m
                else:
                    hi = m
            pr = 1.0 / (1.0 + np.exp(-(0.5 * (lo + hi) + sv * z_sub)))
            yb = (u_fix < pr).astype(np.int32)
            if yb.sum() < 5 or yb.sum() > len(yb) - 5:
                return 0.5
            return float(roc_auc_score(yb, pr))
        lo_s, hi_s = 0.0, 12.0
        for _ in range(18):
            ms = 0.5 * (lo_s + hi_s)
            if auc_of_s(ms) < target_auc:
                lo_s = ms
            else:
                hi_s = ms
        s = 0.5 * (lo_s + hi_s)

    p_true = sample_probs(s)
    y_bin = (rng.random(n_tot) < p_true).astype(np.int32)
    # Positive magnitude: LogNormal(lmu(z), 0.7^2) — mild realistic heteroscedastic positive demand
    lmu = 1.0 + 0.25 * z
    lsig = np.full(n_tot, 0.7)
    y_pos = np.exp(lmu + lsig * rng.normal(size=n_tot))
    y = np.where(y_bin == 1, y_pos, 0.0)

    p_c, p_t = p_true[:n_cal], p_true[n_cal:]
    lm_c, lm_t = lmu[:n_cal], lmu[n_cal:]
    ls_c, ls_t = lsig[:n_cal], lsig[n_cal:]
    y_c, y_t = y[:n_cal], y[n_cal:]
    pos_c = y_c > 0
    pos_t = y_t > 0
    zero_t = ~pos_t
    emp_auc = float(roc_auc_score(y_bin[n_cal:], p_t))

    # Helper: exact LogNormal PDF
    def pdf(yv, lm, ls):
        ys = np.maximum(yv, 1e-12)
        zz = (np.log(ys) - lm) / ls
        return np.exp(-0.5 * zz * zz) / (ys * ls * math.sqrt(2.0 * math.pi))

    def eval_np(w_c, w_t, env=False):
        sc_c = (w_c * pdf(y_c, lm_c, ls_c))[pos_c]
        k = max(1, min(len(sc_c), int(math.floor((len(sc_c) + 1) * alpha))))
        thr = float(np.partition(sc_c, k - 1)[k - 1])
        log_te = np.log(max(thr, 1e-300)) - np.log(np.maximum(w_t, 1e-12))
        l_max = -lm_t + 0.5 * ls_t ** 2 - np.log(ls_t * math.sqrt(2.0 * math.pi))
        margin = l_max - log_te
        act = margin >= 0.0
        delta = ls_t * np.sqrt(np.maximum(2.0 * margin, 0.0))
        u_star = lm_t - ls_t ** 2
        lo_t = np.where(act, np.exp(u_star - delta), 1.0)
        hi_t = np.where(act, np.exp(u_star + delta), 0.0)
        if env:
            w_z = float(hi_t[zero_t].mean())
            cov_p = float((y_t[pos_t] <= hi_t[pos_t]).mean())
            w_all = float(hi_t.mean())
        else:
            w_z = float(np.where(act[zero_t], hi_t[zero_t] - lo_t[zero_t], 0.0).mean())
            cov_p = float((act[pos_t] & (y_t[pos_t] >= lo_t[pos_t]) & (y_t[pos_t] <= hi_t[pos_t])).mean())
            w_all = float(np.where(act, hi_t - lo_t, 0.0).mean())
        far_z = float(act[zero_t].mean())
        return {"cov_pos": cov_p, "w_zero": w_z, "w_all": w_all, "far_zero": far_z}

    r_wz = eval_np(p_c / np.maximum(1 - p_c, 1e-5), p_t / np.maximum(1 - p_t, 1e-5), env=False)
    r_wz_e = eval_np(p_c / np.maximum(1 - p_c, 1e-5), p_t / np.maximum(1 - p_t, 1e-5), env=True)
    r_wa = eval_np(p_c, p_t, env=False)
    r_fp = eval_np(np.ones_like(p_c), np.ones_like(p_t), env=False)
    # Binary gate (EC-Hurdle with alpha1=0.05, alpha2=0.05) -> FAR_Zero optimizer
    p_pos_c = np.sort(p_c[pos_c])
    tau = float(p_pos_c[max(0, int(math.floor((len(p_pos_c) + 1) * (alpha * 0.5))) - 1)])
    act_bg = p_t >= tau
    r_bg_far = float(act_bg[zero_t].mean())
    # Stage-2 upper quantile for binary gate (alpha2 = 0.05)
    z_q = (np.log(y_c[pos_c]) - lm_c[pos_c]) / ls_c[pos_c]
    q_up = float(np.quantile(z_q, 1.0 - alpha * 0.5))
    hi_bg = np.where(act_bg, np.exp(lm_t + q_up * ls_t), 0.0)
    r_bg_wz = float(hi_bg[zero_t].mean())

    # Naive SplitCP-1S at nominal alpha=0.10 (shows Theorem 1 collapse!)
    mu_marg_c = p_c * np.exp(lm_c + 0.5 * ls_c ** 2)
    mu_marg_t = p_t * np.exp(lm_t + 0.5 * ls_t ** 2)
    sc_m = y_c - mu_marg_c
    qm = float(np.quantile(sc_m, 1.0 - alpha))
    hi_m = np.maximum(0.0, mu_marg_t + qm)
    cov_pos_scp = float((y_t[pos_t] <= hi_m[pos_t]).mean())

    # Matched SplitCP-1S at Cov_Pos = 0.900 (oracle alpha on positive calibration!)
    qm_pos = float(np.quantile(sc_m[pos_c], 1.0 - alpha))
    hi_mp = np.maximum(0.0, mu_marg_t + qm_pos)
    wz_scp_match = float(hi_mp[zero_t].mean())
    far_scp_match = float((hi_mp[zero_t] > 0.0).mean())

    return {
        "pi0_target": pi0,
        "auc_target": target_auc,
        "auc_actual": emp_auc,
        "scp_nominal_cov_pos": cov_pos_scp,
        "thm1_bound": max(0.0, 1.0 - alpha / (1.0 - pi0)),
        "wz_w_zero": r_wz["w_zero"],
        "wz_env_w_zero": r_wz_e["w_zero"],
        "wz_far_zero": r_wz["far_zero"],
        "wz_w_all": r_wz["w_all"],
        "wa_w_all": r_wa["w_all"],
        "fp_w_zero": r_fp["w_zero"],
        "bg_far_zero": r_bg_far,
        "bg_w_zero": r_bg_wz,
        "scp_match_w_zero": wz_scp_match,
        "scp_match_far_zero": far_scp_match,
        "wzero_red_vs_fp_pct": 100.0 * (1.0 - r_wz["w_zero"] / max(r_fp["w_zero"], 1e-12)),
        "wzero_red_vs_scp_pct": 100.0 * (1.0 - r_wz_e["w_zero"] / max(wz_scp_match, 1e-12)),
        "far_red_vs_fp_pp": 100.0 * (r_fp["far_zero"] - r_wz["far_zero"]),
        "far_red_bg_pp": 100.0 * (far_scp_match - r_bg_far),
    }


def main():
    pi0s = [0.30, 0.50, 0.65, 0.80, 0.90, 0.95]
    aucs = [0.50, 0.60, 0.70, 0.80, 0.88, 0.94, 0.98]
    rows = []
    for p0 in pi0s:
        for au in aucs:
            r = simulate_cell(p0, au, seed=42)
            rows.append(r)
            print(
                f"pi0={p0:.2f} AUC={r['auc_actual']:.3f} | "
                f"SCP_nom={r['scp_nominal_cov_pos']:.3f} (Thm1={r['thm1_bound']:.2f}) | "
                f"Wz_red_vs_PureF+={r['wzero_red_vs_fp_pct']:5.1f}% | "
                f"WzEnv_red_vs_SCP={r['wzero_red_vs_scp_pct']:5.1f}% | "
                f"BG_FAR={r['bg_far_zero']:.3f}"
            )
    df = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, "phase_transition_grid.csv")
    df.to_csv(out, index=False)
    print("Saved:", out)


if __name__ == "__main__":
    main()
