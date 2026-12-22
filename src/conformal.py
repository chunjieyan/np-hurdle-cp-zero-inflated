"""Strictly causal conformal prediction wrappers for intermittent / zero-inflated series.

All methods predict at time t using ONLY calibration data (t < t_test_start)
and previously observed outcomes Y_{<t}. Zero test-time label leakage.
"""
from __future__ import annotations
import numpy as np


def conformal_quantile(scores: np.ndarray, q: float) -> float:
    """Finite-sample conservative conformal quantile (handles ties conservatively)."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return 0.0
    if q <= 0.0:
        return float(np.min(s))
    if q >= 1.0:
        return float(np.max(s))
    k = int(np.ceil((n + 1) * q))
    k = min(max(k, 1), n)
    return float(np.sort(s)[k - 1])


def evaluate_intervals(
    y: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float = 0.1,
    has_zero_atom: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate marginal & event-conditional coverage, width, Winkler, and Newsvendor cost.

    If has_zero_atom is provided (boolean array), represents prediction set S_t = {0} U [lo_t, hi_t]
    when has_zero_atom[t] is True (or [lo_t, hi_t] when False); for empty positive band set
    (lo_t > hi_t), set is just {0}. Width counts continuous band length max(0, hi - lo).
    """
    y = np.asarray(y, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)

    pos_band_valid = hi >= lo
    in_band = pos_band_valid & (y >= lo) & (y <= hi)
    if has_zero_atom is not None:
        has_zero_atom = np.asarray(has_zero_atom, dtype=bool)
        covered = in_band | (has_zero_atom & (y == 0.0))
        width = np.where(pos_band_valid, np.maximum(0.0, hi - lo), 0.0)
        # For zero-set union with positive band, upper bound for operational stockout/alarm is hi if active else 0
        eff_hi = np.where(pos_band_valid, hi, 0.0)
        eff_lo = np.where(has_zero_atom, 0.0, np.where(pos_band_valid, lo, 0.0))
        winkler = width + (2.0 / alpha) * (
            np.where(covered, 0.0, np.where(y > eff_hi, y - eff_hi, np.where(y < eff_lo, eff_lo - y, 0.0)))
        )
        false_alarm_zero = pos_band_valid & (hi > 0.0)
    else:
        covered = in_band
        width = np.maximum(0.0, hi - lo)
        eff_hi = hi
        winkler = (
            width
            + (2.0 / alpha) * np.maximum(0.0, lo - y)
            + (2.0 / alpha) * np.maximum(0.0, y - hi)
        )
        false_alarm_zero = hi > 0.0

    # Newsvendor cost at service levels 0.90 (b/h=9), 0.95 (b/h=19), 0.98 (b/h=49)
    h_cost = 1.0
    b_cost = (1.0 - alpha) / alpha
    nv_cost = h_cost * np.maximum(0.0, eff_hi - y) + b_cost * np.maximum(0.0, y - eff_hi)
    nv_cost_19 = h_cost * np.maximum(0.0, eff_hi - y) + 19.0 * np.maximum(0.0, y - eff_hi)
    nv_cost_49 = h_cost * np.maximum(0.0, eff_hi - y) + 49.0 * np.maximum(0.0, y - eff_hi)

    zero_mask = y == 0.0
    pos_mask = y > 0.0

    out = {
        "n": int(len(y)),
        "zero_rate": float(zero_mask.mean()) if len(y) else np.nan,
        "cov_all": float(covered.mean()) if len(y) else np.nan,
        "cov_zero": float(covered[zero_mask].mean()) if zero_mask.any() else np.nan,
        "cov_pos": float(covered[pos_mask].mean()) if pos_mask.any() else np.nan,
        "w_all": float(width.mean()) if len(y) else np.nan,
        "w_zero": float(width[zero_mask].mean()) if zero_mask.any() else np.nan,
        "w_pos": float(width[pos_mask].mean()) if pos_mask.any() else np.nan,
        "far_zero": float(false_alarm_zero[zero_mask].mean()) if zero_mask.any() else np.nan,
        "winkler_all": float(winkler.mean()) if len(y) else np.nan,
        "winkler_zero": float(winkler[zero_mask].mean()) if zero_mask.any() else np.nan,
        "winkler_pos": float(winkler[pos_mask].mean()) if pos_mask.any() else np.nan,
        "nv_cost": float(nv_cost.mean()) if len(y) else np.nan,
        "nv_cost_19": float(nv_cost_19.mean()) if len(y) else np.nan,
        "nv_cost_49": float(nv_cost_49.mean()) if len(y) else np.nan,
        "eff_hi_zero": float(eff_hi[zero_mask].mean()) if zero_mask.any() else np.nan,
        "eff_hi_pos": float(eff_hi[pos_mask].mean()) if pos_mask.any() else np.nan,
    }
    return out


def run_split_cp(
    y_cal: np.ndarray, yhat_cal: np.ndarray, yhat_te: np.ndarray, alpha: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric Split CP clipped to [0, inf)."""
    q = conformal_quantile(np.abs(y_cal - yhat_cal), 1.0 - alpha)
    lo = np.maximum(0.0, yhat_te - q)
    hi = np.maximum(0.0, yhat_te + q)
    return lo, hi


def run_split_cp_onesided(
    y_cal: np.ndarray, yhat_cal: np.ndarray, yhat_te: np.ndarray, alpha: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided upper conformal interval [0, max(0, yhat + q_{1-alpha}(y - yhat))]."""
    q = conformal_quantile(y_cal - yhat_cal, 1.0 - alpha)
    lo = np.zeros_like(yhat_te)
    hi = np.maximum(0.0, yhat_te + q)
    return lo, hi


def run_cqr_split(
    y_cal: np.ndarray,
    qlo_cal: np.ndarray,
    qhi_cal: np.ndarray,
    qlo_te: np.ndarray,
    qhi_te: np.ndarray,
    alpha: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Conformalized Quantile Regression (Romano et al. 2019), clipped to [0, inf)."""
    scores = np.maximum(qlo_cal - y_cal, y_cal - qhi_cal)
    q = conformal_quantile(scores, 1.0 - alpha)
    lo = np.maximum(0.0, qlo_te - q)
    hi = np.maximum(lo, np.maximum(0.0, qhi_te + q))
    return lo, hi


def run_aci_series(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    y_te: np.ndarray,
    yhat_te: np.ndarray,
    alpha: float = 0.1,
    gamma: float = 0.05,
    onesided: bool = True,
    max_window: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive Conformal Inference (Gibbs & Candes 2021) on a single 1D series."""
    if onesided:
        buf = list((y_cal - yhat_cal)[-max_window:])
    else:
        buf = list(np.abs(y_cal - yhat_cal)[-max_window:])

    alpha_t = alpha
    n_te = len(y_te)
    lo = np.zeros(n_te, dtype=np.float64)
    hi = np.zeros(n_te, dtype=np.float64)

    for t in range(n_te):
        if alpha_t <= 0.0:
            q = float(np.max(buf)) if buf else 0.0
            # Infinite safeguard mapped to empirical max observed residual (or 2x max)
            hi_t = max(0.0, yhat_te[t] + max(q, 0.0))
            lo_t = 0.0 if onesided else max(0.0, yhat_te[t] - max(q, 0.0))
        elif alpha_t >= 1.0:
            lo_t = max(0.0, yhat_te[t])
            hi_t = lo_t
        else:
            q = conformal_quantile(np.asarray(buf), 1.0 - alpha_t)
            if onesided:
                lo_t = 0.0
                hi_t = max(0.0, yhat_te[t] + q)
            else:
                lo_t = max(0.0, yhat_te[t] - q)
                hi_t = max(lo_t, yhat_te[t] + q)

        lo[t] = lo_t
        hi[t] = hi_t

        err = 0.0 if (lo_t <= y_te[t] <= hi_t) else 1.0
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err), 0.0, 1.0))

        sc = (y_te[t] - yhat_te[t]) if onesided else abs(y_te[t] - yhat_te[t])
        buf.append(sc)
        if len(buf) > max_window:
            buf.pop(0)

    return lo, hi


def run_agaci_series(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    y_te: np.ndarray,
    yhat_te: np.ndarray,
    alpha: float = 0.1,
    gammas: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2),
    onesided: bool = True,
    max_window: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """AgACI (Zaffran et al. 2022): online Bernstein/EW pinball aggregation over step sizes."""
    K = len(gammas)
    if onesided:
        buf = list((y_cal - yhat_cal)[-max_window:])
    else:
        buf = list(np.abs(y_cal - yhat_cal)[-max_window:])

    alpha_k = np.full(K, alpha, dtype=np.float64)
    # Track cumulative pinball loss regret (exponentially weighted forecaster)
    cum_loss = np.zeros(K, dtype=np.float64)
    eta = 1.0

    n_te = len(y_te)
    lo = np.zeros(n_te, dtype=np.float64)
    hi = np.zeros(n_te, dtype=np.float64)

    for t in range(n_te):
        shifted = cum_loss - np.min(cum_loss)
        w = np.exp(-eta * shifted)
        w /= np.sum(w)

        hi_k = np.zeros(K, dtype=np.float64)
        lo_k = np.zeros(K, dtype=np.float64)
        arr_buf = np.asarray(buf)
        for k in range(K):
            ak = alpha_k[k]
            if ak <= 0.0:
                q = float(np.max(arr_buf)) if len(arr_buf) else 0.0
                hi_k[k] = max(0.0, yhat_te[t] + max(q, 0.0))
                lo_k[k] = 0.0 if onesided else max(0.0, yhat_te[t] - max(q, 0.0))
            elif ak >= 1.0:
                lo_k[k] = max(0.0, yhat_te[t])
                hi_k[k] = lo_k[k]
            else:
                q = conformal_quantile(arr_buf, 1.0 - ak)
                if onesided:
                    lo_k[k] = 0.0
                    hi_k[k] = max(0.0, yhat_te[t] + q)
                else:
                    lo_k[k] = max(0.0, yhat_te[t] - q)
                    hi_k[k] = max(lo_k[k], yhat_te[t] + q)

        lo_t = float(np.sum(w * lo_k))
        hi_t = float(np.sum(w * hi_k))
        lo[t] = lo_t
        hi[t] = hi_t

        # Observe y_te[t] and update experts via pinball loss on alpha_k
        err_k = 1.0 - ((lo_k <= y_te[t]) & (y_te[t] <= hi_k)).astype(np.float64)
        # Standard AgACI tracks realized quantile level beta_t = P_emp(sc <= current_sc)
        sc = (y_te[t] - yhat_te[t]) if onesided else abs(y_te[t] - yhat_te[t])
        beta_t = float(np.mean(arr_buf > sc)) if len(arr_buf) else 0.5
        diff = beta_t - alpha_k
        # Pinball loss of predicting alpha_k for beta_t at level alpha
        pinball = np.where(diff >= 0, alpha * diff, (1.0 - alpha) * (-diff))
        cum_loss += pinball

        alpha_k = np.clip(alpha_k + np.asarray(gammas) * (alpha - err_k), 0.0, 1.0)
        buf.append(sc)
        if len(buf) > max_window:
            buf.pop(0)

    return lo, hi


def run_ec_hurdle_conformal(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    mu_pos_cal: np.ndarray,
    pq_lo_cal: np.ndarray | None,
    pq_hi_cal: np.ndarray | None,
    p_te: np.ndarray,
    mu_pos_te: np.ndarray,
    pq_lo_te: np.ndarray | None,
    pq_hi_te: np.ndarray | None,
    alpha: float = 0.1,
    alpha_split: float = 0.5,
    mode: str = "set",
    use_pos_cqr: bool = True,
    fallback_y_cal: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Event-Conditional Hurdle Conformal Prediction (EC-Hurdle, leakage-free).

    Separately calibrates on positive calibration events (Y_k > 0):
      - Stage 1 (Occurrence activation): tau_act = 1 - Q_{1-alpha1}(1 - p_k | Y_k > 0)
        so P(p_t >= tau_act | Y_t > 0) >= 1 - alpha1 under exchangeability of positives.
      - Stage 2 (Positive magnitude band): [L_t^+, U_t^+] calibrated strictly on Y_k > 0
        at level 1 - alpha2 (using Stage-2 CQR or one-sided residual).

    Modes:
      - "set": returns union prediction set {0 if p_t <= tau_zero} U ([L_t^+, U_t^+] if p_t >= tau_act)
      - "envelope": returns single convex interval [0, U_t^+] if p_t >= tau_act else [0, 0]
      - "envelope_always_pos": ignores Stage 1 gating (always outputs [0, U_t^+]) — ablation baseline
    """
    alpha1 = alpha * alpha_split
    alpha2 = alpha * (1.0 - alpha_split)

    pos_cal = y_cal > 0
    zero_cal = y_cal == 0
    if pos_cal.sum() < 5:
        # Rare edge fallback: use pooled calibration if available
        if fallback_y_cal is not None:
            pos_mu_q = conformal_quantile(fallback_y_cal[fallback_y_cal > 0], 1.0 - alpha)
        else:
            pos_mu_q = 0.0
        lo = np.zeros_like(p_te)
        hi = np.full_like(p_te, pos_mu_q)
        return lo, hi, (np.ones_like(p_te, dtype=bool) if mode == "set" else None)

    # Stage 1: occurrence threshold calibrated on Y_k > 0
    if mode == "envelope_always_pos":
        active_te = np.ones_like(p_te, dtype=bool)
        q_pos_level = 1.0 - alpha  # all budget to magnitude
    else:
        r_pos = 1.0 - p_cal[pos_cal]
        r_thr = conformal_quantile(r_pos, 1.0 - alpha1)
        tau_act = 1.0 - r_thr
        active_te = p_te >= tau_act
        q_pos_level = 1.0 - alpha2

    # Optional zero-atom threshold (calibrated on Y_k == 0 at mild level 0.02 so Cov_Zero stays high)
    if mode == "set":
        if zero_cal.sum() >= 5:
            z_thr = conformal_quantile(p_cal[zero_cal], 0.98)
            has_zero = p_te <= z_thr
        else:
            has_zero = np.ones_like(p_te, dtype=bool)
    else:
        has_zero = None

    # Stage 2: magnitude band calibrated strictly on Y_k > 0
    y_p = y_cal[pos_cal]
    if use_pos_cqr and pq_lo_cal is not None and pq_hi_cal is not None:
        # One-sided upper bound if mode != "set" (inventory envelope), two-sided if "set"
        if mode == "set":
            sc_p = np.maximum(pq_lo_cal[pos_cal] - y_p, y_p - pq_hi_cal[pos_cal])
            q_m = conformal_quantile(sc_p, q_pos_level)
            lo_pos = np.maximum(0.0, pq_lo_te - q_m)
            hi_pos = np.maximum(lo_pos, np.maximum(0.0, pq_hi_te + q_m))
        else:
            sc_p = y_p - pq_hi_cal[pos_cal]
            q_m = conformal_quantile(sc_p, q_pos_level)
            lo_pos = np.zeros_like(p_te)
            hi_pos = np.maximum(0.0, pq_hi_te + q_m)
    else:
        if mode == "set":
            sc_p = np.abs(y_p - mu_pos_cal[pos_cal])
            q_m = conformal_quantile(sc_p, q_pos_level)
            lo_pos = np.maximum(0.0, mu_pos_te - q_m)
            hi_pos = np.maximum(lo_pos, np.maximum(0.0, mu_pos_te + q_m))
        else:
            sc_p = y_p - mu_pos_cal[pos_cal]
            q_m = conformal_quantile(sc_p, q_pos_level)
            lo_pos = np.zeros_like(p_te)
            hi_pos = np.maximum(0.0, mu_pos_te + q_m)

    if mode == "set":
        # Empty positive band encoded as lo > hi (1.0, 0.0)
        lo = np.where(active_te, lo_pos, 1.0)
        hi = np.where(active_te, hi_pos, 0.0)
        # Safety: never emit completely empty set
        empty = (~has_zero) & (~active_te)
        has_zero = has_zero | empty
        return lo, hi, has_zero
    else:
        lo = np.zeros_like(p_te)
        hi = np.where(active_te, hi_pos, 0.0)
        return lo, hi, None


def run_ec_hurdle_marginal_routed(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    mu_pos_cal: np.ndarray,
    p_te: np.ndarray,
    mu_pos_te: np.ndarray,
    alpha: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Naive hurdle-to-marginal-CP baseline: uses hurdle point prediction p_hat * mu_pos
    wrapped in standard one-sided marginal conformal prediction (no positive conditioning)."""
    yhat_cal = p_cal * mu_pos_cal
    yhat_te = p_te * mu_pos_te
    return run_split_cp_onesided(y_cal, yhat_cal, yhat_te, alpha=alpha)
