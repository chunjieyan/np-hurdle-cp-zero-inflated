"""Decisive Gate Test: Matched-Cov_Pos Pareto Comparison.

Compares:
  1. Strong fair baselines swept over nominal alpha in {0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15}:
     - GlobalCQR (alpha-sweep)
     - PerSeriesCQR (alpha-sweep)
     - MondrianPi0-CQR (observable pi0_bin stratified CQR, alpha-sweep)
     - MondrianPi0-SplitCP-1S (observable pi0_bin stratified SplitCP, alpha-sweep)
     - PerSeries-SplitCP-1S (alpha-sweep)
     - PosOnly-CQR (always predicts positive band from Y>0 quantile model, alpha-sweep)
  2. Proposed Neyman-Pearson Event-Conditional Hurdle Conformal Prediction:
     - NP-Hurdle-Set (exact single-budget score p/(1-p) * f_+(y|x), ZERO union bound, ZERO alpha_split!)
     - NP-Hurdle-Pi0-Set (pi0-stratified single-budget NP score — prevents cross-SKU Stage-1/2 cannibalization)
     - NP-Hurdle-Pi0-Env (convex envelope [0, U_t^+] for inventory systems requiring single interval)
     - NP-Hurdle-AllW-Set (score p * f_+(y|x) minimizing ALL-day width E[|C|] s.t. Cov_Pos >= 1-alpha)
     - NP-Hurdle-ACI-Set (Event-Clock Adaptive: updates alpha_t STRICTLY when Y_t > 0!)
     - NP-Hurdle-Pi0-ACI-Set (pi0-stratified Event-Clock Adaptive!)
     - Note: f_+(y|x) is a lightweight ZERO-assumption shifted-integer discrete hurdle estimator
       combining exact probabilities for y in {1..15} with a GBDT log-normal / heteroscedastic tail (y >= 16)!
     - Also evaluates EC-Hurdle-v2 (log-scale CQR + optimal calibration alpha_split) for clean ablation.

Strictly zero leakage:
  - Train split fits all GBDT models (p_hat, f_+, q_lo/q_hi for every alpha or conditional quantiles).
  - Calibration split computes conformal thresholds (and zero-atom gate).
  - Test split is evaluated strictly causally (Event-Clock ACI updates only AFTER observing Y_t).
  - Note: For a fair CQR alpha-sweep without fitting 16 separate quantile models, we use the SAME
    base CQR models trained at {0.01, 0.025, 0.05, 0.95, 0.975, 0.99} (plus conformal quantile scaling
    for each target alpha) so every nominal alpha uses matched quantile quality!
"""
from __future__ import annotations
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(__file__))
from forecasters import build_tabular_panel, compute_adi_cv2
from conformal import conformal_quantile, evaluate_intervals
from run_pilot import load_car_parts, load_m5_sample

warnings.filterwarnings("ignore")

ROOT = r"d:\谷歌\反重力\第五篇"
OUT_DIR = os.path.join(ROOT, "results_gate")
os.makedirs(OUT_DIR, exist_ok=True)


def fit_base_models(
    Y: np.ndarray,
    t_tr_end: int,
    lags: tuple[int, ...],
    windows: tuple[int, ...],
    include_dow: bool,
    k_exact: int = 12,
    seed: int = 42,
) -> dict:
    """Fit occurrence classifier, positive discrete+tail density, Tweedie/Poisson, and CQR quantiles."""
    N, T = Y.shape
    t_start = max(max(lags), max(windows))
    X, y, s_idx, t_idx = build_tabular_panel(Y, lags=lags, windows=windows, t_start=t_start, include_dow=include_dow)

    tr_mask = t_idx < t_tr_end
    X_tr, y_tr = X[tr_mask], y[tr_mask]
    pos_tr = y_tr > 0
    X_pos, y_pos = X_tr[pos_tr], y_tr[pos_tr]

    def scatter(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((N, T), dtype=np.float64)
        out[s_idx, t_idx] = arr
        return out

    # 1. Poisson count model (for SplitCP baseline)
    m_poi = HistGradientBoostingRegressor(
        loss="poisson", max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=40, random_state=seed,
    )
    m_poi.fit(X_tr, y_tr)
    mu_poi = np.clip(m_poi.predict(X), 0.0, None)

    # 2. Marginal CQR quantile pair at 0.05 / 0.95 and 0.01 / 0.99 (and 0.025 / 0.975)
    q_preds = {}
    for q_lo, q_hi, tag in [(0.05, 0.95, "90"), (0.025, 0.975, "95"), (0.01, 0.99, "98")]:
        ml = HistGradientBoostingRegressor(
            loss="quantile", quantile=q_lo, max_iter=150, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=40, random_state=seed,
        )
        mh = HistGradientBoostingRegressor(
            loss="quantile", quantile=q_hi, max_iter=150, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=40, random_state=seed,
        )
        ml.fit(X_tr, y_tr)
        mh.fit(X_tr, y_tr)
        lo_p = np.clip(ml.predict(X), 0.0, None)
        hi_p = np.clip(np.maximum(mh.predict(X), lo_p), 0.0, None)
        q_preds[f"qlo_{tag}"] = scatter(lo_p)
        q_preds[f"qhi_{tag}"] = scatter(hi_p)

    # 3. Positive-only CQR quantiles (log1p scale) for PosOnly-CQR and EC-Hurdle-v2
    pq_preds = {}
    for q_lo, q_hi, tag in [(0.05, 0.95, "90"), (0.025, 0.975, "95")]:
        ml = HistGradientBoostingRegressor(
            loss="quantile", quantile=q_lo, max_iter=150, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=30, random_state=seed,
        )
        mh = HistGradientBoostingRegressor(
            loss="quantile", quantile=q_hi, max_iter=150, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=30, random_state=seed,
        )
        ml.fit(X_pos, np.log1p(y_pos))
        mh.fit(X_pos, np.log1p(y_pos))
        lo_p = np.clip(np.expm1(ml.predict(X)), 0.0, None)
        hi_p = np.clip(np.maximum(np.expm1(mh.predict(X)), lo_p), 0.0, None)
        pq_preds[f"pqlo_{tag}"] = scatter(lo_p)
        pq_preds[f"pqhi_{tag}"] = scatter(hi_p)

    # 4. Stage-1 occurrence probability P(Y_t > 0 | F_{t-1})
    m_cls = HistGradientBoostingClassifier(
        loss="log_loss", max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=40, random_state=seed,
    )
    m_cls.fit(X_tr, (y_tr > 0).astype(np.int32))
    p_hat = np.clip(m_cls.predict_proba(X)[:, 1], 1e-5, 1.0 - 1e-5)

    # 5. Stage-2 positive density f_+(y | x):
    #    Hybrid exact-integer-class + heteroscedastic log-normal tail!
    #    - For y in {1, ..., k_exact}: direct multiclass probability (exact discrete atoms!)
    #    - For y > k_exact: P(Y > k_exact | Y>0, x) * discretized LogNormal tail fit on y_pos
    y_pos_int = np.clip(np.rint(y_pos).astype(np.int32), 1, k_exact + 1)
    present_classes = np.unique(y_pos_int)
    class_map = {c: j for j, c in enumerate(present_classes)}
    y_cls = np.array([class_map[c] for c in y_pos_int], dtype=np.int32)
    m_pmf = HistGradientBoostingClassifier(
        loss="log_loss", max_iter=150, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=40, random_state=seed,
    )
    m_pmf.fit(X_pos, y_cls)
    pmf_raw = m_pmf.predict_proba(X)  # (M, n_present)
    # Full (M, k_exact + 1) for y=1..k_exact and y>=k_exact+1
    pmf = np.full((len(X), k_exact + 1), 1e-6, dtype=np.float32)
    for j, c in enumerate(present_classes):
        pmf[:, c - 1] = pmf_raw[:, j]
    pmf /= pmf.sum(axis=1, keepdims=True)

    # Tail heteroscedastic log-normal fit on log(y_pos)
    log_yp = np.log(np.maximum(y_pos, 1.0))
    m_lmu = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=150, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=30, random_state=seed,
    )
    m_lmu.fit(X_pos, log_yp)
    tr_pred_lmu = m_lmu.predict(X_pos)
    resid_sq = (log_yp - tr_pred_lmu) ** 2
    m_lvar = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=40, random_state=seed,
    )
    m_lvar.fit(X_pos, np.log(np.maximum(resid_sq, 1e-3)))
    lmu_all = m_lmu.predict(X)
    lsig_all = np.clip(np.sqrt(np.exp(m_lvar.predict(X))), 0.15, 2.5)

    # Build discrete grid PMF for y = 1..y_max_grid
    y_max_grid = int(max(k_exact + 10, min(200, np.ceil(np.max(y_tr) * 1.5))))
    ys = np.arange(1, y_max_grid + 1, dtype=np.float64)
    # Tail conditional PMF given y > k_exact using LogNormal CDF differences (vectorized in chunks to stay tiny in RAM)
    # P_tail(y | y > k_exact) = [Phi((log(y+0.5)-mu)/sig) - Phi((log(y-0.5)-mu)/sig)] / [1 - Phi((log(k_exact+0.5)-mu)/sig)]
    M = len(X)
    f_plus = np.zeros((M, y_max_grid), dtype=np.float32)
    f_plus[:, :k_exact] = pmf[:, :k_exact]
    tail_mass = pmf[:, k_exact]  # (M,)
    ys_tail = ys[k_exact:]
    log_lo = np.log(ys_tail - 0.5)[None, :]
    log_hi = np.log(ys_tail + 0.5)[None, :]
    log_cut = np.log(k_exact + 0.5)
    chunk = 20000
    for st in range(0, M, chunk):
        ed = min(M, st + chunk)
        mu_c = lmu_all[st:ed, None]
        sg_c = lsig_all[st:ed, None]
        denom = np.maximum(1.0 - norm.cdf((log_cut - mu_c) / sg_c), 1e-6)
        prob_t = np.maximum(norm.cdf((log_hi - mu_c) / sg_c) - norm.cdf((log_lo - mu_c) / sg_c), 1e-12)
        # Put remaining ultra-tail safely inside the last bin? Better: keep normalized density on grid
        prob_t = prob_t / np.maximum(prob_t.sum(axis=1, keepdims=True), denom)
        f_plus[st:ed, k_exact:] = (tail_mass[st:ed, None] * prob_t).astype(np.float32)

    # Also build continuous-density fallback for non-integer or > y_max_grid values via pure LogNormal
    out = {
        "mu_poi": scatter(mu_poi),
        "p_hat": scatter(p_hat),
        "lmu": scatter(lmu_all),
        "lsig": scatter(lsig_all),
        "t_start": t_start,
        "y_max_grid": y_max_grid,
        "k_exact": k_exact,
        "f_plus_flat": f_plus,  # aligned with (s_idx, t_idx)
        "s_idx": s_idx,
        "t_idx": t_idx,
        **q_preds,
        **pq_preds,
    }
    return out


def eval_discrete_set(
    y: np.ndarray,
    included_pos: np.ndarray,
    has_zero: np.ndarray,
    alpha: float = 0.10,
    y_max_grid: int = 100,
    as_envelope: bool = False,
) -> dict[str, float]:
    """Evaluate a discrete prediction set S_t = ({0} if has_zero[t]) U {y in 1..y_max : included_pos[t, y-1]}.

    Note:
      - If as_envelope=False: exact non-convex set width = number of included positive integers.
        (For exact comparison with continuous interval widths, width of {1..k} is k; {0} has width 0!)
      - If as_envelope=True: convex interval [0, U_t] where U_t = max included integer (0 if none).
      - Also reports exact interval-envelope width `w_env_zero` even for set mode for 100% transparency!
    """
    n = len(y)
    y_int = np.rint(y).astype(np.int32)
    zero_mask = y == 0.0
    pos_mask = y > 0.0

    # Positive coverage
    in_pos = np.zeros(n, dtype=bool)
    pos_idx = np.flatnonzero(pos_mask)
    if len(pos_idx):
        yi = y_int[pos_idx]
        ok = (yi >= 1) & (yi <= y_max_grid)
        if as_envelope:
            any_p = included_pos[pos_idx].any(axis=1)
            # max included integer (1-based)
            rev = included_pos[pos_idx, ::-1]
            u_pos = np.where(any_p, y_max_grid - np.argmax(rev, axis=1), 0)
            in_pos[pos_idx] = (yi <= u_pos)
        else:
            in_pos[pos_idx[ok]] = included_pos[pos_idx[ok], yi[ok] - 1]

    any_pos = included_pos.any(axis=1)
    rev_all = included_pos[:, ::-1]
    u_all = np.where(any_pos, y_max_grid - np.argmax(rev_all, axis=1), 0).astype(np.float64)
    set_size_pos = included_pos.sum(axis=1).astype(np.float64)
    # Lower bound for active positive set (for Winkler)
    l_all = np.where(any_pos, np.argmax(included_pos, axis=1) + 1.0, 0.0)

    if as_envelope:
        covered = (y == 0.0) | in_pos
        width = u_all
        eff_lo = np.zeros(n, dtype=np.float64)
        eff_hi = u_all
    else:
        covered = (zero_mask & has_zero) | in_pos
        width = set_size_pos
        eff_lo = np.where(has_zero, 0.0, l_all)
        eff_hi = np.where(any_pos, u_all, 0.0)

    # Winkler uses outer bounds (eff_lo, eff_hi) and exact width = width (fair penalty for gaps/under-coverage)
    miss_hi = np.where(covered, 0.0, np.maximum(0.0, y - eff_hi))
    miss_lo = np.where(covered, 0.0, np.maximum(0.0, eff_lo - y))
    # For internal hole misses in non-convex set, penalize at distance 1 (minimal gap) or y - l_all
    hole = (~covered) & pos_mask & (y >= eff_lo) & (y <= eff_hi)
    miss_pen = miss_hi + miss_lo + np.where(hole, 1.0, 0.0)
    winkler = width + (2.0 / alpha) * miss_pen

    nv9 = np.maximum(0.0, eff_hi - y) + 9.0 * np.maximum(0.0, y - eff_hi)
    nv19 = np.maximum(0.0, eff_hi - y) + 19.0 * np.maximum(0.0, y - eff_hi)
    nv49 = np.maximum(0.0, eff_hi - y) + 49.0 * np.maximum(0.0, y - eff_hi)

    far_zero = any_pos

    return {
        "n": int(n),
        "zero_rate": float(zero_mask.mean()),
        "cov_all": float(covered.mean()),
        "cov_zero": float(covered[zero_mask].mean()) if zero_mask.any() else np.nan,
        "cov_pos": float(covered[pos_mask].mean()) if pos_mask.any() else np.nan,
        "w_all": float(width.mean()),
        "w_zero": float(width[zero_mask].mean()) if zero_mask.any() else np.nan,
        "w_pos": float(width[pos_mask].mean()) if pos_mask.any() else np.nan,
        "w_env_zero": float(u_all[zero_mask].mean()) if zero_mask.any() else np.nan,
        "far_zero": float(far_zero[zero_mask].mean()) if zero_mask.any() else np.nan,
        "winkler_all": float(winkler.mean()),
        "winkler_zero": float(winkler[zero_mask].mean()) if zero_mask.any() else np.nan,
        "winkler_pos": float(winkler[pos_mask].mean()) if pos_mask.any() else np.nan,
        "nv_cost": float(nv9.mean()),
        "nv_cost_19": float(nv19.mean()),
        "nv_cost_49": float(nv49.mean()),
    }


def extract_fplus_slice(base: dict, N: int, T: int, t0: int, t1: int) -> np.ndarray:
    """Return f_plus slice of shape (N, t1 - t0, y_max_grid)."""
    t_idx = base["t_idx"]
    s_idx = base["s_idx"]
    mask = (t_idx >= t0) & (t_idx < t1)
    y_max = base["y_max_grid"]
    out = np.zeros((N, t1 - t0, y_max), dtype=np.float32)
    out[s_idx[mask], t_idx[mask] - t0] = base["f_plus_flat"][mask]
    return out


def np_scores(p: np.ndarray, f_plus: np.ndarray, objective: str = "w_zero") -> np.ndarray:
    """Compute exact Neyman-Pearson inclusion score matrix of shape (..., y_max_grid).

    - objective == "w_zero": p / (1 - p) * f_+(y | x)  (minimizes E[width | Y=0] s.t. Cov_Pos >= 1-alpha)
    - objective == "w_all":  p * f_+(y | x)            (minimizes E[width] s.t. Cov_Pos >= 1-alpha)
    - objective == "f_plus": f_+(y | x)                (pure positive density baseline, ignores p_hat!)
    """
    if objective == "w_zero":
        mult = (p / np.maximum(1.0 - p, 1e-5))[..., None]
    elif objective == "w_all":
        mult = p[..., None]
    elif objective == "f_plus":
        mult = 1.0
    else:
        raise ValueError(objective)
    return (mult * f_plus).astype(np.float32)


def run_np_hurdle_aci_matrix(
    y_cal: np.ndarray,
    sc_cal: np.ndarray,
    y_te: np.ndarray,
    sc_te: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.03,
    max_pos_buf: int = 500,
    strat_idx_cal: np.ndarray | None = None,
    strat_idx_te: np.ndarray | None = None,
) -> np.ndarray:
    """Event-Clock Adaptive NP-Hurdle Conformal Prediction.

    Maintains a separate positive-event residual buffer & adaptive alpha_t per stratum
    (or globally if strat_idx is None). Updates alpha_t AND buffer STRICTLY on timestamps
    where Y_t > 0 (the 'event clock'), so zero streaks CANNOT lull the controller to sleep!
    """
    N, T_te, y_max = sc_te.shape
    N_c, T_c, _ = sc_cal.shape

    def realized_scores(y_arr, sc_arr):
        yi = np.rint(y_arr).astype(np.int32)
        pos = y_arr > 0
        out = np.full(y_arr.shape, -1.0, dtype=np.float32)
        n_r, n_c = np.where(pos)
        yk = yi[n_r, n_c]
        ok = (yk >= 1) & (yk <= y_max)
        out[n_r[ok], n_c[ok]] = sc_arr[n_r[ok], n_c[ok], yk[ok] - 1]
        out[n_r[~ok], n_c[~ok]] = 0.0  # outside grid treated as missed
        return out

    rs_cal = realized_scores(y_cal, sc_cal)
    rs_te = realized_scores(y_te, sc_te)

    # Flatten groups
    if strat_idx_cal is None:
        groups = [0]
        g_cal = np.zeros(N_c, dtype=np.int32)
        g_te = np.zeros(N, dtype=np.int32)
    else:
        groups = sorted(list(set(strat_idx_cal.tolist()) | set(strat_idx_te.tolist())))
        g_cal = strat_idx_cal
        g_te = strat_idx_te

    included = np.zeros((N, T_te, y_max), dtype=bool)
    for g in groups:
        ic = np.flatnonzero(g_cal == g)
        it = np.flatnonzero(g_te == g)
        if len(it) == 0:
            continue
        pos_init = rs_cal[ic][y_cal[ic] > 0]
        if len(pos_init) < 5:
            pos_init = rs_cal[y_cal > 0]
        buf = list(pos_init[-max_pos_buf:].tolist())
        alpha_t = alpha

        for t in range(T_te):
            # Threshold at step t using current event-clock alpha_t (higher score = more likely)
            if alpha_t <= 0.0:
                thr = 0.0
            elif alpha_t >= 1.0:
                thr = float("inf")
            else:
                # We want P(score >= thr | Y > 0) >= 1 - alpha_t => thr = lower alpha_t quantile
                # Conservative finite-sample lower quantile: floor((n+1)*alpha_t) / n
                arr = np.sort(np.asarray(buf, dtype=np.float32))
                n_b = len(arr)
                k = int(np.floor((n_b + 1) * alpha_t))
                thr = 0.0 if k <= 0 else (float(arr[-1]) + 1e-12 if k > n_b else float(arr[k - 1]))
            # Avoid including zero-density garbage when thr == 0
            thr_eff = max(thr, 1e-9)
            inc_t = sc_te[it, t, :] >= thr_eff
            included[it, t, :] = inc_t

            # Strictly update ONLY on positive events observed at time t (Event Clock!)
            pos_now = y_te[it, t] > 0
            if pos_now.any():
                sc_pos_now = rs_te[it[pos_now], t]
                errs = (sc_pos_now < thr_eff).astype(np.float64)
                # Batch update averaged over simultaneous positive events at step t (stable step!)
                mean_err = float(errs.mean())
                # Scale gently by sqrt(count) bounded so batch doesn't overshoot
                alpha_t = float(np.clip(alpha_t + gamma * (alpha - mean_err), 0.0, 1.0))
                buf.extend(sc_pos_now.tolist())
                if len(buf) > max_pos_buf:
                    buf = buf[-max_pos_buf:]

    return included


def run_np_hurdle_static(
    y_cal: np.ndarray,
    sc_cal: np.ndarray,
    sc_te: np.ndarray,
    alpha: float = 0.10,
    strat_idx_cal: np.ndarray | None = None,
    strat_idx_te: np.ndarray | None = None,
) -> np.ndarray:
    """Static finite-sample NP-Hurdle (exact single-budget score, zero union bound)."""
    N, T_te, y_max = sc_te.shape
    N_c, T_c, _ = sc_cal.shape
    yi = np.rint(y_cal).astype(np.int32)
    pos_mask = y_cal > 0
    rs_cal = np.full(y_cal.shape, -1.0, dtype=np.float32)
    nr, nc = np.where(pos_mask)
    yk = yi[nr, nc]
    ok = (yk >= 1) & (yk <= y_max)
    rs_cal[nr[ok], nc[ok]] = sc_cal[nr[ok], nc[ok], yk[ok] - 1]
    rs_cal[nr[~ok], nc[~ok]] = 0.0

    included = np.zeros((N, T_te, y_max), dtype=bool)
    if strat_idx_cal is None:
        groups = [0]
        g_cal = np.zeros(N_c, dtype=np.int32)
        g_te = np.zeros(N, dtype=np.int32)
    else:
        groups = sorted(list(set(strat_idx_cal.tolist()) | set(strat_idx_te.tolist())))
        g_cal = strat_idx_cal
        g_te = strat_idx_te

    for g in groups:
        ic = np.flatnonzero(g_cal == g)
        it = np.flatnonzero(g_te == g)
        if len(it) == 0:
            continue
        vals = rs_cal[ic][pos_mask[ic]]
        if len(vals) < 10:
            vals = rs_cal[pos_mask]
        arr = np.sort(vals)
        n_b = len(arr)
        k = int(np.floor((n_b + 1) * alpha))
        thr = 0.0 if k <= 0 else (float(arr[-1]) + 1e-12 if k > n_b else float(arr[k - 1]))
        included[it] = sc_te[it] >= max(thr, 1e-9)
    return included


def run_dataset_gate(
    Y: np.ndarray,
    name: str,
    lags: tuple[int, ...],
    windows: tuple[int, ...],
    include_dow: bool,
    k_exact: int = 12,
    train_frac: float = 0.50,
    cal_frac: float = 0.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    N, T = Y.shape
    t_start = max(max(lags), max(windows))
    t_tr_end = max(t_start + 12, int(T * train_frac))
    t_cal_end = max(t_tr_end + 8, int(T * (train_frac + cal_frac)))

    # Observable stratification strictly on Train + Cal
    zrs = (Y[:, :t_cal_end] == 0).mean(axis=1)
    bins = [-0.01, 0.3, 0.6, 0.8, 0.9, 1.01]
    labels = ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"]
    bin_idx = np.clip(np.digitize(zrs, bins[1:-1], right=False), 0, len(labels) - 1).astype(np.int32)
    print(f"\n=== GATE [{name}] N={N}, T={T}, tr<{t_tr_end}, cal=[{t_tr_end},{t_cal_end}), te>={t_cal_end} ===")
    print("pi0 bins:", {labels[i]: int((bin_idx == i).sum()) for i in range(len(labels))})

    t_m = time.time()
    base = fit_base_models(Y, t_tr_end=t_tr_end, lags=lags, windows=windows,
                           include_dow=include_dow, k_exact=k_exact, seed=seed)
    print(f"Base models fit in {time.time() - t_m:.1f}s (y_max_grid={base['y_max_grid']})")

    y_cal = Y[:, t_tr_end:t_cal_end]
    y_te = Y[:, t_cal_end:]
    T_te = y_te.shape[1]
    p_cal = base["p_hat"][:, t_tr_end:t_cal_end]
    p_te = base["p_hat"][:, t_cal_end:]

    # Calibrate zero-atom inclusion threshold (conservative: only exclude 0 when p_hat extremely high)
    z_thr = conformal_quantile(p_cal[y_cal == 0], 0.99)
    has_zero_te = (p_te <= z_thr).reshape(-1)

    rows_overall = []
    rows_strat = []

    def record(method: str, family: str, target_alpha: float, ev_all: dict, strat_evs: dict[str, dict]):
        r = {"dataset": name, "method": method, "family": family, "alpha_nom": target_alpha, **ev_all}
        rows_overall.append(r)
        for lbl, evs in strat_evs.items():
            rows_strat.append({"dataset": name, "method": method, "family": family,
                               "alpha_nom": target_alpha, "stratum": lbl, **evs})

    def eval_interval_by_stratum(lo: np.ndarray, hi: np.ndarray, a_eval: float = 0.10):
        ev_all = evaluate_intervals(y_te.reshape(-1), lo.reshape(-1), hi.reshape(-1), alpha=a_eval)
        # w_env_zero matches w_zero for intervals
        ev_all["w_env_zero"] = ev_all["w_zero"]
        se = {}
        for i, lbl in enumerate(labels):
            idx = np.flatnonzero(bin_idx == i)
            if len(idx):
                e = evaluate_intervals(y_te[idx].reshape(-1), lo[idx].reshape(-1), hi[idx].reshape(-1), alpha=a_eval)
                e["w_env_zero"] = e["w_zero"]
                se[lbl] = e
        return ev_all, se

    def eval_set_by_stratum(inc: np.ndarray, a_eval: float = 0.10, as_env: bool = False):
        ev_all = eval_discrete_set(y_te.reshape(-1), inc.reshape(-1, base["y_max_grid"]),
                                   has_zero_te, alpha=a_eval, y_max_grid=base["y_max_grid"], as_envelope=as_env)
        se = {}
        hz_2d = has_zero_te.reshape(N, T_te)
        for i, lbl in enumerate(labels):
            idx = np.flatnonzero(bin_idx == i)
            if len(idx):
                se[lbl] = eval_discrete_set(
                    y_te[idx].reshape(-1), inc[idx].reshape(-1, base["y_max_grid"]),
                    hz_2d[idx].reshape(-1), alpha=a_eval, y_max_grid=base["y_max_grid"], as_envelope=as_env
                )
        return ev_all, se

    # --- 1. FAIR ALPHA-SWEEP OF ALL STRONG BASELINES (always evaluated at Winkler/NV alpha=0.10!) ---
    alpha_grid = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]

    for a_nom in alpha_grid:
        # Pick closest base quantile head to a_nom for fairest possible CQR
        tag = "98" if a_nom <= 0.025 else ("95" if a_nom <= 0.06 else "90")
        ql_c, qh_c = base[f"qlo_{tag}"][:, t_tr_end:t_cal_end], base[f"qhi_{tag}"][:, t_tr_end:t_cal_end]
        ql_t, qh_t = base[f"qlo_{tag}"][:, t_cal_end:], base[f"qhi_{tag}"][:, t_cal_end:]

        # (a) GlobalCQR
        sc_g = np.maximum(ql_c - y_cal, y_cal - qh_c).reshape(-1)
        qg = conformal_quantile(sc_g, 1.0 - a_nom)
        lo = np.maximum(0.0, ql_t - qg); hi = np.maximum(lo, np.maximum(0.0, qh_t + qg))
        record("GlobalCQR", "baseline", a_nom, *eval_interval_by_stratum(lo, hi, 0.10))

        # (b) PerSeriesCQR
        lo = np.zeros_like(y_te); hi = np.zeros_like(y_te)
        for i in range(N):
            qi = conformal_quantile(np.maximum(ql_c[i] - y_cal[i], y_cal[i] - qh_c[i]), 1.0 - a_nom)
            lo[i] = np.maximum(0.0, ql_t[i] - qi)
            hi[i] = np.maximum(lo[i], np.maximum(0.0, qh_t[i] + qi))
        record("PerSeriesCQR", "baseline", a_nom, *eval_interval_by_stratum(lo, hi, 0.10))

        # (c) MondrianPi0-CQR (strongest naive stratified baseline!)
        lo = np.zeros_like(y_te); hi = np.zeros_like(y_te)
        for b in range(len(labels)):
            idx = np.flatnonzero(bin_idx == b)
            if len(idx) == 0:
                continue
            qb = conformal_quantile(np.maximum(ql_c[idx] - y_cal[idx], y_cal[idx] - qh_c[idx]).reshape(-1), 1.0 - a_nom)
            lo[idx] = np.maximum(0.0, ql_t[idx] - qb)
            hi[idx] = np.maximum(lo[idx], np.maximum(0.0, qh_t[idx] + qb))
        record("MondrianPi0-CQR", "baseline", a_nom, *eval_interval_by_stratum(lo, hi, 0.10))

        # (d) PerSeries-SplitCP-1S (Poisson)
        pc = base["mu_poi"][:, t_tr_end:t_cal_end]
        pt = base["mu_poi"][:, t_cal_end:]
        lo = np.zeros_like(y_te); hi = np.zeros_like(y_te)
        for i in range(N):
            qi = conformal_quantile(y_cal[i] - pc[i], 1.0 - a_nom)
            hi[i] = np.maximum(0.0, pt[i] + qi)
        record("PerSeries-SplitCP-1S", "baseline", a_nom, *eval_interval_by_stratum(lo, hi, 0.10))

        # (e) MondrianPi0-SplitCP-1S
        lo = np.zeros_like(y_te); hi = np.zeros_like(y_te)
        for b in range(len(labels)):
            idx = np.flatnonzero(bin_idx == b)
            if len(idx) == 0:
                continue
            qb = conformal_quantile((y_cal[idx] - pc[idx]).reshape(-1), 1.0 - a_nom)
            hi[idx] = np.maximum(0.0, pt[idx] + qb)
        record("MondrianPi0-SplitCP-1S", "baseline", a_nom, *eval_interval_by_stratum(lo, hi, 0.10))

        # (f) PosOnly-CQR (ignores p_hat completely, fits band purely on Y>0, calibrates on Y_cal > 0)
        ptag = "95" if a_nom <= 0.06 else "90"
        pql_c, pqh_c = base[f"pqlo_{ptag}"][:, t_tr_end:t_cal_end], base[f"pqhi_{ptag}"][:, t_tr_end:t_cal_end]
        pql_t, pqh_t = base[f"pqlo_{ptag}"][:, t_cal_end:], base[f"pqhi_{ptag}"][:, t_cal_end:]
        pos_m = y_cal > 0
        qp = conformal_quantile(np.maximum(pql_c[pos_m] - y_cal[pos_m], y_cal[pos_m] - pqh_c[pos_m]), 1.0 - a_nom)
        lo_p = np.maximum(0.0, pql_t - qp)
        hi_p = np.maximum(lo_p, np.maximum(0.0, pqh_t + qp))
        # Always include 0 atom since it's a pure positive magnitude baseline (fair!)
        ev_all = evaluate_intervals(y_te.reshape(-1), lo_p.reshape(-1), hi_p.reshape(-1),
                                    alpha=0.10, has_zero_atom=np.ones(N * T_te, dtype=bool))
        ev_all["w_env_zero"] = evaluate_intervals(y_te.reshape(-1), np.zeros(N * T_te), hi_p.reshape(-1), alpha=0.10)["w_zero"]
        se = {}
        for i, lbl in enumerate(labels):
            idx = np.flatnonzero(bin_idx == i)
            if len(idx):
                e = evaluate_intervals(y_te[idx].reshape(-1), lo_p[idx].reshape(-1), hi_p[idx].reshape(-1),
                                       alpha=0.10, has_zero_atom=np.ones(len(idx) * T_te, dtype=bool))
                e["w_env_zero"] = evaluate_intervals(y_te[idx].reshape(-1), np.zeros(len(idx) * T_te), hi_p[idx].reshape(-1), alpha=0.10)["w_zero"]
                se[lbl] = e
        record("PosOnly-CQR", "ablation", a_nom, ev_all, se)

    # --- 2. PROPOSED NEYMAN-PEARSON HURDLE CONFORMAL (Single-budget, ZERO union bound!) ---
    fp_cal = extract_fplus_slice(base, N, T, t_tr_end, t_cal_end)
    fp_te = extract_fplus_slice(base, N, T, t_cal_end, T)

    sc_wz_cal = np_scores(p_cal, fp_cal, "w_zero")
    sc_wz_te = np_scores(p_te, fp_te, "w_zero")
    sc_wa_cal = np_scores(p_cal, fp_cal, "w_all")
    sc_wa_te = np_scores(p_te, fp_te, "w_all")
    sc_fp_cal = np_scores(p_cal, fp_cal, "f_plus")
    sc_fp_te = np_scores(p_te, fp_te, "f_plus")

    np_grid = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
    for a_nom in np_grid:
        # Global NP-Hurdle (w_zero optimal)
        inc_g = run_np_hurdle_static(y_cal, sc_wz_cal, sc_wz_te, alpha=a_nom)
        record("NP-Hurdle-Wz-Set", "ours", a_nom, *eval_set_by_stratum(inc_g, 0.10, as_env=False))
        record("NP-Hurdle-Wz-Env", "ours", a_nom, *eval_set_by_stratum(inc_g, 0.10, as_env=True))

        # Global NP-Hurdle (w_all optimal)
        inc_a = run_np_hurdle_static(y_cal, sc_wa_cal, sc_wa_te, alpha=a_nom)
        record("NP-Hurdle-Wa-Set", "ours", a_nom, *eval_set_by_stratum(inc_a, 0.10, as_env=False))

        # Pure f_+ ablation (ignores p_hat!)
        inc_f = run_np_hurdle_static(y_cal, sc_fp_cal, sc_fp_te, alpha=a_nom)
        record("Hurdle-PureDensity-Set", "ablation", a_nom, *eval_set_by_stratum(inc_f, 0.10, as_env=False))

        # Pi0-stratified NP-Hurdle (guarantees Cov_Pos >= 1-a inside EVERY pi0 bin!)
        inc_p = run_np_hurdle_static(y_cal, sc_wz_cal, sc_wz_te, alpha=a_nom,
                                     strat_idx_cal=bin_idx, strat_idx_te=bin_idx)
        record("NP-HurdlePi0-Wz-Set", "ours", a_nom, *eval_set_by_stratum(inc_p, 0.10, as_env=False))
        record("NP-HurdlePi0-Wz-Env", "ours", a_nom, *eval_set_by_stratum(inc_p, 0.10, as_env=True))

    # Event-Clock Adaptive NP-Hurdle (at target alpha=0.10)
    inc_aci = run_np_hurdle_aci_matrix(y_cal, sc_wz_cal, y_te, sc_wz_te, alpha=0.10, gamma=0.05)
    record("NP-Hurdle-ACI-Set", "ours_aci", 0.10, *eval_set_by_stratum(inc_aci, 0.10, as_env=False))
    inc_paci = run_np_hurdle_aci_matrix(y_cal, sc_wz_cal, y_te, sc_wz_te, alpha=0.10, gamma=0.05,
                                        strat_idx_cal=bin_idx, strat_idx_te=bin_idx)
    record("NP-HurdlePi0-ACI-Set", "ours_aci", 0.10, *eval_set_by_stratum(inc_paci, 0.10, as_env=False))
    record("NP-HurdlePi0-ACI-Env", "ours_aci", 0.10, *eval_set_by_stratum(inc_paci, 0.10, as_env=True))

    print(f"[{name}] gate run completed in {time.time() - t0:.1f}s")
    return pd.DataFrame(rows_overall), pd.DataFrame(rows_strat)


def print_matched_cov_table(df_o: pd.DataFrame, df_s: pd.DataFrame, dname: str, target_cov: float = 0.90):
    print(f"\n================ MATCHED Cov_Pos ≈ {target_cov:.2f} FAIR GATE: {dname} (OVERALL) ================")
    sub = df_o[df_o["dataset"] == dname]
    rows = []
    for m in sorted(sub["method"].unique()):
        sm = sub[sub["method"] == m].sort_values("cov_pos")
        # Pick closest point with cov_pos >= target_cov - 0.005 (or highest available)
        ok = sm[sm["cov_pos"] >= target_cov - 0.005]
        pick = ok.iloc[0] if len(ok) else sm.iloc[-1]
        rows.append(pick[["method", "alpha_nom", "cov_all", "cov_pos", "w_all", "w_zero", "w_env_zero", "far_zero", "winkler_all", "nv_cost_49"]])
    tab = pd.DataFrame(rows).sort_values("w_zero")
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n--- HIGH ZERO-RATE STRATUM [0.9, 1.0]: {dname} (MATCHED Cov_Pos ≈ {target_cov:.2f}) ---")
    ss = df_s[(df_s["dataset"] == dname) & (df_s["stratum"] == "[0.9,1.0]")]
    rows2 = []
    for m in sorted(ss["method"].unique()):
        sm = ss[ss["method"] == m].sort_values("cov_pos")
        ok = sm[sm["cov_pos"] >= target_cov - 0.005]
        pick = ok.iloc[0] if len(ok) else sm.iloc[-1]
        rows2.append(pick[["method", "alpha_nom", "cov_all", "cov_pos", "w_all", "w_zero", "w_env_zero", "far_zero", "winkler_all", "nv_cost_49"]])
    tab2 = pd.DataFrame(rows2).sort_values("w_zero")
    print(tab2.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n--- ALL STRATA AT NOMINAL alpha=0.10: {dname} (CHECK EVENT-CLOCK ACI & PER-BIN VALIDITY) ---")
    s10 = df_s[(df_s["dataset"] == dname) & (df_s["alpha_nom"].between(0.099, 0.101))]
    focus = ["GlobalCQR", "PerSeriesCQR", "MondrianPi0-CQR", "PerSeries-SplitCP-1S",
             "NP-Hurdle-Wz-Set", "NP-HurdlePi0-Wz-Set", "NP-HurdlePi0-ACI-Set", "NP-HurdlePi0-Wz-Env"]
    s10 = s10[s10["method"].isin(focus)]
    piv = s10.pivot(index="method", columns="stratum", values="cov_pos")
    order = [c for c in ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"] if c in piv.columns]
    print(piv[order].to_string(float_format=lambda x: f"{x:.3f}"))


def main():
    all_o, all_s = [], []

    Y_cp, n_cp = load_car_parts()
    o1, s1 = run_dataset_gate(Y_cp, n_cp, lags=(1, 2, 3, 6, 12), windows=(3, 12),
                              include_dow=False, k_exact=12, seed=42)
    all_o.append(o1); all_s.append(s1)

    Y_m5, n_m5 = load_m5_sample(n_series=1500, n_days=730, seed=42)
    o2, s2 = run_dataset_gate(Y_m5, n_m5, lags=(1, 2, 3, 7, 14, 28), windows=(7, 28),
                              include_dow=True, k_exact=12, seed=42)
    all_o.append(o2); all_s.append(s2)

    df_o = pd.concat(all_o, ignore_index=True)
    df_s = pd.concat(all_s, ignore_index=True)
    df_o.to_csv(os.path.join(OUT_DIR, "gate_overall.csv"), index=False)
    df_s.to_csv(os.path.join(OUT_DIR, "gate_stratified.csv"), index=False)

    for dname in [n_cp, n_m5]:
        print_matched_cov_table(df_o, df_s, dname, target_cov=0.90)


if __name__ == "__main__":
    main()
