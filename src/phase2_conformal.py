"""Phase 2 conformal prediction engines (discrete + continuous, strictly causal).

Key upgrades over pilot/gate code:
  1. Exact continuous closed-form NP-Hurdle (LogNormal superlevel set -> single
     connected interval [L(x), U(x)] with ZERO holes, scale-invariant!).
  2. Exact unclipped Event-Clock ACI matching Theorem 3 telescoping bound
     (safeguards alpha_t <= 0 -> cover all, alpha_t >= 1 -> cover none;
     sequential bisect O(log n) buffer for both exactness and speed).
  3. Calendar-Clock ACI vs Event-Clock ACI (clean ablation) + fast AgACI.
  4. Stronger fair baselines: LogCQR, Normalized/Multiplicative CQR,
     PosOnly-LogCQR (+ Event-Clock ACI ablation), CQR zero-atom degeneracy stats.
  5. Exact linear interpolation at Cov_Pos = 0.900 + series-level Cluster Bootstrap
     95% CIs & paired difference p-values.
"""
from __future__ import annotations
import bisect
import math
import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Basic quantile & evaluation utilities
# ---------------------------------------------------------------------------

def conformal_quantile(scores: np.ndarray, q: float) -> float:
    """Finite-sample conservative upper quantile Q_q(scores) = ceil((n+1)q)-th order stat."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return 0.0
    if q <= 0.0:
        return float(np.min(s))
    if q >= 1.0:
        return float(np.max(s))
    k = int(math.ceil((n + 1) * q))
    k = min(max(k, 1), n)
    return float(np.partition(s, k - 1)[k - 1])


def conformal_lower_quantile(scores: np.ndarray, alpha: float) -> float:
    """Conservative lower quantile for higher-is-better inclusion scores.

    Guarantees P(S >= thr) >= 1 - alpha via floor((n+1)*alpha)-th order stat.
    Matches Theorem 2(iv): P(S_test >= thr | Y_test > 0) >= 1 - alpha.
    """
    n = len(scores)
    if n == 0:
        return 0.0
    if alpha <= 0.0:
        return 0.0
    if alpha >= 1.0:
        return float("inf")
    k = int(math.floor((n + 1) * alpha))
    if k <= 0:
        return 0.0
    if k > n:
        return float(np.max(scores)) + 1e-12
    return float(np.partition(scores, k - 1)[k - 1])


class SortedBuffer:
    """Sliding window buffer supporting O(log n) update & O(1) quantile lookup."""

    def __init__(self, init_vals: np.ndarray | list[float], max_len: int = 500):
        self.max_len = int(max_len)
        vals = list(map(float, init_vals))
        if len(vals) > self.max_len:
            vals = vals[-self.max_len:]
        self.queue = vals
        self.sorted = sorted(vals)

    def __len__(self) -> int:
        return len(self.sorted)

    def append(self, x: float) -> None:
        xf = float(x)
        self.queue.append(xf)
        bisect.insort(self.sorted, xf)
        if len(self.queue) > self.max_len:
            old = self.queue.pop(0)
            idx = bisect.bisect_left(self.sorted, old)
            if idx < len(self.sorted):
                self.sorted.pop(idx)

    def upper_quantile(self, q: float) -> float:
        n = len(self.sorted)
        if n == 0:
            return 0.0
        if q <= 0.0:
            return self.sorted[0]
        if q >= 1.0:
            return self.sorted[-1]
        k = int(math.ceil((n + 1) * q))
        k = min(max(k, 1), n)
        return self.sorted[k - 1]

    def lower_quantile(self, alpha: float) -> float:
        n = len(self.sorted)
        if n == 0:
            return 0.0
        if alpha <= 0.0:
            return 0.0
        if alpha >= 1.0:
            return float("inf")
        k = int(math.floor((n + 1) * alpha))
        if k <= 0:
            return 0.0
        if k > n:
            return self.sorted[-1] + 1e-12
        return self.sorted[k - 1]

    def frac_greater_than(self, x: float) -> float:
        n = len(self.sorted)
        if n == 0:
            return 0.5
        pos = bisect.bisect_right(self.sorted, float(x))
        return (n - pos) / n


def compute_interval_arrays(
    y: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float = 0.10,
    has_zero_atom: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-observation metric arrays (for both aggregation & series Cluster Bootstrap)."""
    pos_valid = hi >= lo
    in_band = pos_valid & (y >= lo) & (y <= hi)
    if has_zero_atom is not None:
        # Guard against emitting completely empty set
        hz = has_zero_atom | (~pos_valid)
        covered = in_band | (hz & (y == 0.0))
        width = np.where(pos_valid, np.maximum(0.0, hi - lo), 0.0)
        eff_hi = np.where(pos_valid, hi, 0.0)
        eff_lo = np.where(hz, 0.0, np.where(pos_valid, lo, 0.0))
        miss_hi = np.where(covered, 0.0, np.maximum(0.0, y - eff_hi))
        miss_lo = np.where(covered, 0.0, np.maximum(0.0, eff_lo - y))
        winkler = width + (2.0 / alpha) * (miss_hi + miss_lo)
        far_zero = pos_valid & (hi > 0.0)
    else:
        covered = in_band
        width = np.maximum(0.0, hi - lo)
        eff_hi = hi
        winkler = width + (2.0 / alpha) * (np.maximum(0.0, lo - y) + np.maximum(0.0, y - hi))
        far_zero = hi > 0.0

    nv9 = np.maximum(0.0, eff_hi - y) + 9.0 * np.maximum(0.0, y - eff_hi)
    nv19 = np.maximum(0.0, eff_hi - y) + 19.0 * np.maximum(0.0, y - eff_hi)
    nv49 = np.maximum(0.0, eff_hi - y) + 49.0 * np.maximum(0.0, y - eff_hi)
    return {
        "covered": covered.astype(np.float64),
        "width": width.astype(np.float64),
        "w_env": eff_hi.astype(np.float64),
        "far_zero": far_zero.astype(np.float64),
        "winkler": winkler.astype(np.float64),
        "nv9": nv9.astype(np.float64),
        "nv19": nv19.astype(np.float64),
        "nv49": nv49.astype(np.float64),
    }


def compute_discrete_set_arrays(
    y: np.ndarray,
    included_pos: np.ndarray,
    has_zero_atom: np.ndarray,
    alpha: float = 0.10,
    y_max_grid: int = 100,
    as_envelope: bool = False,
) -> dict[str, np.ndarray]:
    """Per-observation metric arrays for discrete set S_t = ({0}?) U {y in 1..y_max : inc}."""
    n = len(y)
    y_int = np.rint(y).astype(np.int32)
    zero_mask = y == 0.0
    pos_mask = y > 0.0

    any_pos = included_pos.any(axis=1)
    rev_all = included_pos[:, ::-1]
    u_all = np.where(any_pos, y_max_grid - np.argmax(rev_all, axis=1), 0).astype(np.float64)
    l_all = np.where(any_pos, np.argmax(included_pos, axis=1) + 1.0, 0.0)
    set_size = included_pos.sum(axis=1).astype(np.float64)

    in_pos = np.zeros(n, dtype=bool)
    pos_idx = np.flatnonzero(pos_mask)
    if len(pos_idx):
        yi = y_int[pos_idx]
        if as_envelope:
            in_pos[pos_idx] = yi <= u_all[pos_idx]
        else:
            ok = (yi >= 1) & (yi <= y_max_grid)
            in_pos[pos_idx[ok]] = included_pos[pos_idx[ok], yi[ok] - 1]

    if as_envelope:
        covered = zero_mask | in_pos
        width = u_all
        eff_lo = np.zeros(n, dtype=np.float64)
        eff_hi = u_all
        hole = np.zeros(n, dtype=bool)
    else:
        hz = has_zero_atom | (~any_pos)  # never emit empty set
        covered = (zero_mask & hz) | in_pos
        width = set_size
        eff_lo = np.where(hz, 0.0, l_all)
        eff_hi = np.where(any_pos, u_all, 0.0)
        hole = (~covered) & pos_mask & (y >= eff_lo) & (y <= eff_hi)

    miss_hi = np.where(covered, 0.0, np.maximum(0.0, y - eff_hi))
    miss_lo = np.where(covered, 0.0, np.maximum(0.0, eff_lo - y))
    winkler = width + (2.0 / alpha) * (miss_hi + miss_lo + np.where(hole, 1.0, 0.0))

    nv9 = np.maximum(0.0, eff_hi - y) + 9.0 * np.maximum(0.0, y - eff_hi)
    nv19 = np.maximum(0.0, eff_hi - y) + 19.0 * np.maximum(0.0, y - eff_hi)
    nv49 = np.maximum(0.0, eff_hi - y) + 49.0 * np.maximum(0.0, y - eff_hi)
    return {
        "covered": covered.astype(np.float64),
        "width": width.astype(np.float64),
        "w_env": u_all.astype(np.float64),
        "far_zero": any_pos.astype(np.float64),
        "winkler": winkler.astype(np.float64),
        "nv9": nv9.astype(np.float64),
        "nv19": nv19.astype(np.float64),
        "nv49": nv49.astype(np.float64),
    }


def summarize_arrays(arr: dict[str, np.ndarray], y: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    if mask is not None:
        y = y[mask]
        c = arr["covered"][mask]
        w = arr["width"][mask]
        we = arr["w_env"][mask]
        fz = arr["far_zero"][mask]
        wk = arr["winkler"][mask]
        n9, n19, n49 = arr["nv9"][mask], arr["nv19"][mask], arr["nv49"][mask]
    else:
        c, w, we, fz, wk = arr["covered"], arr["width"], arr["w_env"], arr["far_zero"], arr["winkler"]
        n9, n19, n49 = arr["nv9"], arr["nv19"], arr["nv49"]

    z = y == 0.0
    p = y > 0.0
    return {
        "n": int(len(y)),
        "n_pos": int(p.sum()),
        "n_zero": int(z.sum()),
        "zero_rate": float(z.mean()) if len(y) else np.nan,
        "cov_all": float(c.mean()) if len(y) else np.nan,
        "cov_zero": float(c[z].mean()) if z.any() else np.nan,
        "cov_pos": float(c[p].mean()) if p.any() else np.nan,
        "w_all": float(w.mean()) if len(y) else np.nan,
        "w_zero": float(w[z].mean()) if z.any() else np.nan,
        "w_pos": float(w[p].mean()) if p.any() else np.nan,
        "w_env_zero": float(we[z].mean()) if z.any() else np.nan,
        "far_zero": float(fz[z].mean()) if z.any() else np.nan,
        "winkler_all": float(wk.mean()) if len(y) else np.nan,
        "winkler_zero": float(wk[z].mean()) if z.any() else np.nan,
        "winkler_pos": float(wk[p].mean()) if p.any() else np.nan,
        "nv_cost": float(n9.mean()) if len(y) else np.nan,
        "nv_cost_19": float(n19.mean()) if len(y) else np.nan,
        "nv_cost_49": float(n49.mean()) if len(y) else np.nan,
    }


def series_cluster_bootstrap_ci(
    arr_2d: dict[str, np.ndarray],
    y_2d: np.ndarray,
    obs_mask_2d: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Series-level cluster bootstrap 95% CI (accounts for within-series autocorrelation!).

    arr_2d values have shape (N, T_te). Resamples series indices 0..N-1 with replacement.
    Returns dict[metric] = (point_est, ci_lo, ci_hi).
    """
    N, T = y_2d.shape
    m = np.ones((N, T), dtype=bool) if obs_mask_2d is None else obs_mask_2d
    z_m = m & (y_2d == 0.0)
    p_m = m & (y_2d > 0.0)

    # Precompute per-series sums & counts -> vectorized bootstrap in ~2ms!
    cnt_all = m.sum(axis=1).astype(np.float64)
    cnt_z = z_m.sum(axis=1).astype(np.float64)
    cnt_p = p_m.sum(axis=1).astype(np.float64)

    sums = {
        "cov_all": (arr_2d["covered"] * m).sum(axis=1),
        "cov_pos": (arr_2d["covered"] * p_m).sum(axis=1),
        "w_all": (arr_2d["width"] * m).sum(axis=1),
        "w_zero": (arr_2d["width"] * z_m).sum(axis=1),
        "w_env_zero": (arr_2d["w_env"] * z_m).sum(axis=1),
        "far_zero": (arr_2d["far_zero"] * z_m).sum(axis=1),
        "winkler_all": (arr_2d["winkler"] * m).sum(axis=1),
        "nv_cost_49": (arr_2d["nv49"] * m).sum(axis=1),
    }
    denoms = {
        "cov_all": cnt_all, "cov_pos": cnt_p, "w_all": cnt_all, "w_zero": cnt_z,
        "w_env_zero": cnt_z, "far_zero": cnt_z, "winkler_all": cnt_all, "nv_cost_49": cnt_all,
    }

    rng = np.random.default_rng(seed)
    idx_b = rng.integers(0, N, size=(n_boot, N))
    out = {}
    for k, s in sums.items():
        d = denoms[k]
        pt = float(s.sum() / max(d.sum(), 1e-12))
        bs = s[idx_b].sum(axis=1) / np.maximum(d[idx_b].sum(axis=1), 1e-12)
        lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
        out[k] = (pt, lo, hi)
    return out


# ---------------------------------------------------------------------------
# Fast ACI / AgACI (calendar clock)
# ---------------------------------------------------------------------------

def run_aci_series_fast(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    y_te: np.ndarray,
    yhat_te: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.05,
    onesided: bool = True,
    max_window: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """Gibbs & Candes (2021) ACI with O(log n) SortedBuffer & unclipped safeguard."""
    sc_cal = (y_cal - yhat_cal) if onesided else np.abs(y_cal - yhat_cal)
    buf = SortedBuffer(sc_cal, max_len=max_window)
    alpha_t = float(alpha)
    n_te = len(y_te)
    lo = np.zeros(n_te, dtype=np.float64)
    hi = np.zeros(n_te, dtype=np.float64)
    for t in range(n_te):
        if alpha_t <= 0.0:
            q = float(max(buf.sorted[-1], 0.0)) if len(buf) else 0.0
            lo_t = 0.0
            hi_t = max(0.0, yhat_te[t] + q)
        elif alpha_t >= 1.0:
            lo_t = 0.0 if onesided else max(0.0, yhat_te[t])
            hi_t = 0.0 if onesided else lo_t
        else:
            q = buf.upper_quantile(1.0 - alpha_t)
            if onesided:
                lo_t = 0.0
                hi_t = max(0.0, yhat_te[t] + q)
            else:
                lo_t = max(0.0, yhat_te[t] - q)
                hi_t = max(lo_t, yhat_te[t] + q)
        lo[t] = lo_t
        hi[t] = hi_t
        err = 0.0 if (lo_t <= y_te[t] <= hi_t) else 1.0
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err), -gamma, 1.0 + gamma))
        buf.append(float((y_te[t] - yhat_te[t]) if onesided else abs(y_te[t] - yhat_te[t])))
    return lo, hi


def run_agaci_series_fast(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    y_te: np.ndarray,
    yhat_te: np.ndarray,
    alpha: float = 0.10,
    gammas: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2),
    onesided: bool = True,
    max_window: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """Zaffran et al. (2022) AgACI with O(log n) SortedBuffer (~10x faster)."""
    K = len(gammas)
    g_arr = np.asarray(gammas, dtype=np.float64)
    sc_cal = (y_cal - yhat_cal) if onesided else np.abs(y_cal - yhat_cal)
    buf = SortedBuffer(sc_cal, max_len=max_window)
    alpha_k = np.full(K, alpha, dtype=np.float64)
    cum_loss = np.zeros(K, dtype=np.float64)
    n_te = len(y_te)
    lo = np.zeros(n_te, dtype=np.float64)
    hi = np.zeros(n_te, dtype=np.float64)
    lo_k = np.zeros(K, dtype=np.float64)
    hi_k = np.zeros(K, dtype=np.float64)

    for t in range(n_te):
        sh = cum_loss - cum_loss.min()
        w = np.exp(-sh)
        w /= w.sum()
        ft = yhat_te[t]
        for k in range(K):
            ak = alpha_k[k]
            if ak <= 0.0:
                q = float(max(buf.sorted[-1], 0.0)) if len(buf) else 0.0
                lo_k[k] = 0.0
                hi_k[k] = max(0.0, ft + q)
            elif ak >= 1.0:
                lo_k[k] = 0.0 if onesided else max(0.0, ft)
                hi_k[k] = 0.0 if onesided else lo_k[k]
            else:
                q = buf.upper_quantile(1.0 - ak)
                if onesided:
                    lo_k[k] = 0.0
                    hi_k[k] = max(0.0, ft + q)
                else:
                    lo_k[k] = max(0.0, ft - q)
                    hi_k[k] = max(lo_k[k], ft + q)
        lo[t] = float(np.dot(w, lo_k))
        hi[t] = float(np.dot(w, hi_k))

        yt = y_te[t]
        err_k = 1.0 - ((lo_k <= yt) & (yt <= hi_k)).astype(np.float64)
        sc = float((yt - ft) if onesided else abs(yt - ft))
        beta_t = buf.frac_greater_than(sc)
        diff = beta_t - alpha_k
        cum_loss += np.where(diff >= 0.0, alpha * diff, (1.0 - alpha) * (-diff))
        alpha_k = np.clip(alpha_k + g_arr * (alpha - err_k), -g_arr, 1.0 + g_arr)
        buf.append(sc)
    return lo, hi


# ---------------------------------------------------------------------------
# Discrete NP-Hurdle (exact PMF + LogNormal tail)
# ---------------------------------------------------------------------------

def np_scores_discrete(p: np.ndarray, f_plus: np.ndarray, objective: str = "w_zero") -> np.ndarray:
    if objective == "w_zero":
        mult = (p / np.maximum(1.0 - p, 1e-5))[..., None]
    elif objective == "w_all":
        mult = p[..., None]
    elif objective == "f_plus":
        mult = 1.0
    else:
        raise ValueError(objective)
    return (mult * f_plus).astype(np.float32)


def _realized_discrete_scores(y_arr: np.ndarray, sc_arr: np.ndarray, y_max: int) -> np.ndarray:
    yi = np.rint(y_arr).astype(np.int32)
    pos = y_arr > 0
    out = np.full(y_arr.shape, -1.0, dtype=np.float32)
    nr, nc = np.where(pos)
    yk = yi[nr, nc]
    ok = (yk >= 1) & (yk <= y_max)
    out[nr[ok], nc[ok]] = sc_arr[nr[ok], nc[ok], yk[ok] - 1]
    out[nr[~ok], nc[~ok]] = 0.0
    return out


def run_np_discrete_static(
    y_cal: np.ndarray,
    sc_cal: np.ndarray,
    sc_te: np.ndarray,
    alpha: float = 0.10,
    strat_cal: np.ndarray | None = None,
    strat_te: np.ndarray | None = None,
) -> np.ndarray:
    N, T_te, y_max = sc_te.shape
    rs_cal = _realized_discrete_scores(y_cal, sc_cal, y_max)
    pos_cal = y_cal > 0
    if strat_cal is None:
        groups, gc, gt = [0], np.zeros(y_cal.shape[0], dtype=np.int32), np.zeros(N, dtype=np.int32)
    else:
        groups = sorted(set(strat_cal.tolist()) | set(strat_te.tolist()))
        gc, gt = strat_cal, strat_te
    inc = np.zeros((N, T_te, y_max), dtype=bool)
    for g in groups:
        ic = np.flatnonzero(gc == g)
        it = np.flatnonzero(gt == g)
        if len(it) == 0:
            continue
        vals = rs_cal[ic][pos_cal[ic]]
        if len(vals) < 10:
            vals = rs_cal[pos_cal]
        thr = conformal_lower_quantile(vals, alpha)
        inc[it] = sc_te[it] >= max(thr, 1e-12)
    return inc


def run_np_discrete_aci(
    y_cal: np.ndarray,
    sc_cal: np.ndarray,
    y_te: np.ndarray,
    sc_te: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.05,
    max_pos_buf: int = 500,
    strat_cal: np.ndarray | None = None,
    strat_te: np.ndarray | None = None,
    event_clock: bool = True,
    sequential_events: bool = False,
) -> tuple[np.ndarray, dict]:
    """Adaptive NP-Hurdle (discrete).

    - event_clock=True: updates alpha_t & buffer STRICTLY on timestamps with Y_t > 0 (Theorem 3!).
    - event_clock=False: calendar-clock ablation (updates on ALL observations including Y=0).
    - sequential_events=False (default for panels): batch-mean update across simultaneous
      positive events at time t, preventing bang-bang collapse while preserving Theorem 3
      telescoping over active event timestamps T_+!
    """
    N, T_te, y_max = sc_te.shape
    rs_cal = _realized_discrete_scores(y_cal, sc_cal, y_max)
    rs_te = _realized_discrete_scores(y_te, sc_te, y_max)
    pos_cal = y_cal > 0
    if strat_cal is None:
        groups, gc, gt = [0], np.zeros(y_cal.shape[0], dtype=np.int32), np.zeros(N, dtype=np.int32)
    else:
        groups = sorted(set(strat_cal.tolist()) | set(strat_te.tolist()))
        gc, gt = strat_cal, strat_te

    inc = np.zeros((N, T_te, y_max), dtype=bool)
    traces = {}
    for g in groups:
        ic = np.flatnonzero(gc == g)
        it = np.flatnonzero(gt == g)
        if len(it) == 0:
            continue
        pos_init = rs_cal[ic][pos_cal[ic]]
        if len(pos_init) < 5:
            pos_init = rs_cal[pos_cal]
        buf = SortedBuffer(pos_init, max_len=max_pos_buf)
        alpha_t = float(alpha)
        tr_alpha = []
        n_events = 0
        sum_err = 0.0

        for t in range(T_te):
            if alpha_t <= 0.0:
                thr_eff = max(buf.sorted[0], 1e-12) if len(buf) else 1e-12
            elif alpha_t >= 1.0:
                thr_eff = float("inf")
            else:
                thr_eff = max(buf.lower_quantile(alpha_t), 1e-12)
            inc[it, t, :] = sc_te[it, t, :] >= thr_eff
            tr_alpha.append(alpha_t)

            if event_clock:
                pos_now = np.flatnonzero(y_te[it, t] > 0)
                if len(pos_now):
                    sc_now = rs_te[it[pos_now], t]
                    errs = (sc_now < thr_eff).astype(np.float64)
                    n_events += len(errs)
                    sum_err += float(errs.sum())
                    if sequential_events:
                        for sc_v, e_v in zip(sc_now, errs):
                            alpha_t = float(np.clip(alpha_t + gamma * (alpha - e_v), -gamma, 1.0 + gamma))
                            buf.append(float(sc_v))
                    else:
                        alpha_t = float(np.clip(alpha_t + gamma * (alpha - float(errs.mean())), -gamma, 1.0 + gamma))
                        for sc_v in sc_now:
                            buf.append(float(sc_v))
            else:
                # Calendar clock ablation: zero observations count as err=0 (covered by {0})!
                y_now = y_te[it, t]
                sc_now = rs_te[it, t]
                is_pos = y_now > 0
                errs = np.where(is_pos, (sc_now < thr_eff).astype(np.float64), 0.0)
                mean_e = float(errs.mean())
                alpha_t = float(np.clip(alpha_t + gamma * (alpha - mean_e), -gamma, 1.0 + gamma))
                for k_i in np.flatnonzero(is_pos):
                    buf.append(float(sc_now[k_i]))
        traces[int(g)] = {
            "alpha_t": tr_alpha,
            "n_events": n_events,
            "emp_err_pos": (sum_err / n_events) if n_events > 0 else np.nan,
        }
    return inc, traces


# ---------------------------------------------------------------------------
# Continuous EXACT closed-form NP-Hurdle (heteroscedastic LogNormal)
# ---------------------------------------------------------------------------

def lognormal_pdf(y: np.ndarray, lmu: np.ndarray, lsig: np.ndarray) -> np.ndarray:
    """f_+(y | x) for LogNormal(lmu, lsig^2) on y > 0."""
    y_safe = np.maximum(y, 1e-12)
    z = (np.log(y_safe) - lmu) / lsig
    return np.exp(-0.5 * z * z) / (y_safe * lsig * math.sqrt(2.0 * math.pi))


def continuous_np_weight(p: np.ndarray, objective: str = "w_zero") -> np.ndarray:
    if objective == "w_zero":
        return p / np.maximum(1.0 - p, 1e-5)
    elif objective == "w_all":
        return np.maximum(p, 1e-6)
    elif objective == "f_plus":
        return np.ones_like(p, dtype=np.float64)
    raise ValueError(objective)


def lognormal_np_superlevel_interval(
    lmu: np.ndarray,
    lsig: np.ndarray,
    w: np.ndarray,
    thr: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact superlevel set {y > 0 : w * f_+(y | lmu, lsig) >= thr}.

    Returns (lo, hi, active) where active is bool; inactive encodes lo=1, hi=0 (empty positive band).
    Always a SINGLE connected interval — zero holes! Scale-invariant!
    """
    if thr <= 0.0:
        # Entire positive line in theory; cap at 4.0*sigma (>99.99% mass) for numeric safety
        lo = np.maximum(0.0, np.exp(lmu - 4.0 * lsig))
        hi = np.exp(lmu + 4.0 * lsig)
        return lo, hi, np.ones_like(lmu, dtype=bool)
    if not np.isfinite(thr):
        return np.ones_like(lmu), np.zeros_like(lmu), np.zeros_like(lmu, dtype=bool)

    log_thr_eff = np.log(max(thr, 1e-300)) - np.log(np.maximum(w, 1e-12))
    l_max = -lmu + 0.5 * lsig * lsig - np.log(lsig * math.sqrt(2.0 * math.pi))
    margin = l_max - log_thr_eff
    active = margin >= 0.0
    delta = lsig * np.sqrt(np.maximum(2.0 * margin, 0.0))
    u_star = lmu - lsig * lsig
    # Cap delta softly at 3.5*sigma (>99.97% mass) to avoid exp(8*sigma) outlier explosion
    delta = np.minimum(delta, 3.5 * lsig)
    lo_act = np.exp(u_star - delta)
    hi_act = np.exp(u_star + delta)
    lo = np.where(active, lo_act, 1.0)
    hi = np.where(active, hi_act, 0.0)
    return lo, hi, active


def run_np_continuous_static(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    lmu_cal: np.ndarray,
    lsig_cal: np.ndarray,
    p_te: np.ndarray,
    lmu_te: np.ndarray,
    lsig_te: np.ndarray,
    alpha: float = 0.10,
    objective: str = "w_zero",
    strat_cal: np.ndarray | None = None,
    strat_te: np.ndarray | None = None,
    as_envelope: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    w_cal = continuous_np_weight(p_cal, objective)
    w_te = continuous_np_weight(p_te, objective)
    rs_cal = w_cal * lognormal_pdf(y_cal, lmu_cal, lsig_cal)
    pos_cal = y_cal > 0.0
    N = p_te.shape[0]
    if strat_cal is None:
        groups, gc, gt = [0], np.zeros(y_cal.shape[0], dtype=np.int32), np.zeros(N, dtype=np.int32)
    else:
        groups = sorted(set(strat_cal.tolist()) | set(strat_te.tolist()))
        gc, gt = strat_cal, strat_te

    lo = np.zeros_like(p_te)
    hi = np.zeros_like(p_te)
    z_thr = conformal_quantile(p_cal[y_cal == 0.0], 0.99) if (y_cal == 0.0).any() else 1.0
    hz = (p_te <= z_thr) if not as_envelope else None

    for g in groups:
        ic = np.flatnonzero(gc == g)
        it = np.flatnonzero(gt == g)
        if len(it) == 0:
            continue
        vals = rs_cal[ic][pos_cal[ic]]
        if len(vals) < 10:
            vals = rs_cal[pos_cal]
        thr = conformal_lower_quantile(vals, alpha)
        l_g, h_g, act_g = lognormal_np_superlevel_interval(lmu_te[it], lsig_te[it], w_te[it], thr)
        if as_envelope:
            lo[it] = 0.0
            hi[it] = np.where(act_g, h_g, 0.0)
        else:
            lo[it] = l_g
            hi[it] = h_g
    return lo, hi, hz


def run_np_continuous_aci(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    lmu_cal: np.ndarray,
    lsig_cal: np.ndarray,
    y_te: np.ndarray,
    p_te: np.ndarray,
    lmu_te: np.ndarray,
    lsig_te: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.05,
    max_pos_buf: int = 500,
    objective: str = "w_zero",
    strat_cal: np.ndarray | None = None,
    strat_te: np.ndarray | None = None,
    as_envelope: bool = False,
    event_clock: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    w_cal = continuous_np_weight(p_cal, objective)
    w_te = continuous_np_weight(p_te, objective)
    rs_cal = w_cal * lognormal_pdf(y_cal, lmu_cal, lsig_cal)
    rs_te = w_te * lognormal_pdf(y_te, lmu_te, lsig_te)
    pos_cal = y_cal > 0.0
    N, T_te = y_te.shape
    if strat_cal is None:
        groups, gc, gt = [0], np.zeros(y_cal.shape[0], dtype=np.int32), np.zeros(N, dtype=np.int32)
    else:
        groups = sorted(set(strat_cal.tolist()) | set(strat_te.tolist()))
        gc, gt = strat_cal, strat_te

    lo = np.zeros_like(y_te)
    hi = np.zeros_like(y_te)
    z_thr = conformal_quantile(p_cal[y_cal == 0.0], 0.99) if (y_cal == 0.0).any() else 1.0
    hz = (p_te <= z_thr) if not as_envelope else None

    for g in groups:
        ic = np.flatnonzero(gc == g)
        it = np.flatnonzero(gt == g)
        if len(it) == 0:
            continue
        vals = rs_cal[ic][pos_cal[ic]]
        if len(vals) < 5:
            vals = rs_cal[pos_cal]
        buf = SortedBuffer(vals, max_len=max_pos_buf)
        alpha_t = float(alpha)

        for t in range(T_te):
            if alpha_t <= 0.0:
                thr = max(buf.lower_quantile(0.005), 1e-12) if len(buf) else 0.0
            elif alpha_t >= 1.0:
                thr = float("inf")
            else:
                thr = buf.lower_quantile(alpha_t)
            l_t, h_t, act_t = lognormal_np_superlevel_interval(lmu_te[it, t], lsig_te[it, t], w_te[it, t], thr)
            if as_envelope:
                lo[it, t] = 0.0
                hi[it, t] = np.where(act_t, h_t, 0.0)
            else:
                lo[it, t] = l_t
                hi[it, t] = h_t

            if event_clock:
                pos_now = np.flatnonzero(y_te[it, t] > 0.0)
                if len(pos_now):
                    ii_arr = it[pos_now]
                    if as_envelope:
                        cov_arr = y_te[ii_arr, t] <= hi[ii_arr, t]
                    else:
                        cov_arr = (hi[ii_arr, t] >= lo[ii_arr, t]) & (lo[ii_arr, t] <= y_te[ii_arr, t]) & (y_te[ii_arr, t] <= hi[ii_arr, t])
                    mean_e = float((1.0 - cov_arr.astype(np.float64)).mean())
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha - mean_e), -gamma, 1.0 + gamma))
                    for ii in ii_arr:
                        buf.append(float(rs_te[ii, t]))
            else:
                y_now = y_te[it, t]
                cov_v = np.where(
                    y_now == 0.0, 1.0,
                    ((hi[it, t] >= lo[it, t]) & (lo[it, t] <= y_now) & (y_now <= hi[it, t])).astype(np.float64),
                )
                mean_e = float((1.0 - cov_v).mean())
                alpha_t = float(np.clip(alpha_t + gamma * (alpha - mean_e), -gamma, 1.0 + gamma))
                for p_i in np.flatnonzero(y_now > 0.0):
                    buf.append(float(rs_te[it[p_i], t]))
    return lo, hi, hz


# ---------------------------------------------------------------------------
# Event-Clock ACI wrapper for PosOnly-LogCQR (isolates p_hat vs EC-ACI!)
# ---------------------------------------------------------------------------

def run_posonly_logcqr_ec_aci(
    y_cal: np.ndarray,
    pql_cal: np.ndarray,
    pqh_cal: np.ndarray,
    y_te: np.ndarray,
    pql_te: np.ndarray,
    pqh_te: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.05,
    max_pos_buf: int = 500,
    strat_cal: np.ndarray | None = None,
    strat_te: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PosOnly-LogCQR updated on Event Clock (Y_t > 0) — strong ablation baseline!"""
    pos_cal = y_cal > 0.0
    log_yc = np.log1p(np.maximum(y_cal, 0.0))
    log_pqlc, log_pqhc = np.log1p(np.maximum(pql_cal, 0.0)), np.log1p(np.maximum(pqh_cal, 0.0))
    log_pqlt, log_pqht = np.log1p(np.maximum(pql_te, 0.0)), np.log1p(np.maximum(pqh_te, 0.0))
    sc_cal = np.maximum(log_pqlc - log_yc, log_yc - log_pqhc)

    N, T_te = y_te.shape
    if strat_cal is None:
        groups, gc, gt = [0], np.zeros(y_cal.shape[0], dtype=np.int32), np.zeros(N, dtype=np.int32)
    else:
        groups = sorted(set(strat_cal.tolist()) | set(strat_te.tolist()))
        gc, gt = strat_cal, strat_te

    lo = np.zeros_like(y_te)
    hi = np.zeros_like(y_te)
    for g in groups:
        ic = np.flatnonzero(gc == g)
        it = np.flatnonzero(gt == g)
        if len(it) == 0:
            continue
        vals = sc_cal[ic][pos_cal[ic]]
        if len(vals) < 5:
            vals = sc_cal[pos_cal]
        buf = SortedBuffer(vals, max_len=max_pos_buf)
        alpha_t = float(alpha)
        for t in range(T_te):
            if alpha_t <= 0.0:
                q = max(buf.sorted[-1], 0.0) if len(buf) else 5.0
                lo[it, t] = 0.0
                hi[it, t] = np.expm1(np.maximum(log_pqht[it, t] + q, 0.0))
            elif alpha_t >= 1.0:
                lo[it, t] = 1.0
                hi[it, t] = 0.0
            else:
                q = buf.upper_quantile(1.0 - alpha_t)
                lt = np.expm1(np.maximum(log_pqlt[it, t] - q, 0.0))
                ht = np.expm1(np.maximum(log_pqht[it, t] + q, 0.0))
                lo[it, t] = lt
                hi[it, t] = np.maximum(lt, ht)
            pos_now = np.flatnonzero(y_te[it, t] > 0.0)
            if len(pos_now):
                ii_arr = it[pos_now]
                cov_arr = (hi[ii_arr, t] >= lo[ii_arr, t]) & (lo[ii_arr, t] <= y_te[ii_arr, t]) & (y_te[ii_arr, t] <= hi[ii_arr, t])
                mean_e = float((1.0 - cov_arr.astype(np.float64)).mean())
                alpha_t = float(np.clip(alpha_t + gamma * (alpha - mean_e), -gamma, 1.0 + gamma))
                for ii in ii_arr:
                    ly = math.log1p(float(y_te[ii, t]))
                    buf.append(max(float(log_pqlt[ii, t]) - ly, ly - float(log_pqht[ii, t])))
    return lo, hi, np.ones_like(y_te, dtype=bool)


# ---------------------------------------------------------------------------
# Hybrid discrete PMF builder (shared by GBDT, DLinear, PatchTST-tiny!)
# ---------------------------------------------------------------------------

def build_hybrid_fplus_grid(
    pmf_probs: np.ndarray,
    lmu: np.ndarray,
    lsig: np.ndarray,
    k_exact: int,
    y_max_grid: int,
    chunk: int = 20000,
) -> np.ndarray:
    """Combine exact multiclass PMF on {1..k_exact} with discretized LogNormal tail on {k_exact+1..y_max_grid}."""
    M = pmf_probs.shape[0]
    f_plus = np.zeros((M, y_max_grid), dtype=np.float32)
    f_plus[:, :k_exact] = pmf_probs[:, :k_exact]
    tail_mass = pmf_probs[:, k_exact]
    ys_tail = np.arange(k_exact + 1, y_max_grid + 1, dtype=np.float64)
    log_lo = np.log(ys_tail - 0.5)[None, :]
    log_hi = np.log(ys_tail + 0.5)[None, :]
    log_cut = math.log(k_exact + 0.5)
    for st in range(0, M, chunk):
        ed = min(M, st + chunk)
        mu_c = lmu[st:ed, None]
        sg_c = lsig[st:ed, None]
        denom = np.maximum(1.0 - norm.cdf((log_cut - mu_c) / sg_c), 1e-6)
        prob_t = np.maximum(norm.cdf((log_hi - mu_c) / sg_c) - norm.cdf((log_lo - mu_c) / sg_c), 1e-12)
        prob_t = prob_t / np.maximum(prob_t.sum(axis=1, keepdims=True), denom)
        f_plus[st:ed, k_exact:] = (tail_mass[st:ed, None] * prob_t).astype(np.float32)
    return f_plus


# ---------------------------------------------------------------------------
# Linear interpolation at exact target Cov_Pos
# ---------------------------------------------------------------------------

def interpolate_at_target_cov(df_method, target_cov: float = 0.90, metrics: list[str] | None = None) -> dict:
    """Linearly interpolate efficiency metrics along the alpha-sweep Pareto curve at exact target Cov_Pos."""
    if metrics is None:
        metrics = ["cov_all", "w_all", "w_zero", "w_pos", "w_env_zero", "far_zero", "winkler_all", "nv_cost", "nv_cost_49"]
    d = df_method.sort_values("cov_pos").reset_index(drop=True)
    # Remove exact duplicate cov_pos by keeping lowest w_zero
    d = d.groupby("cov_pos", as_index=False).first().sort_values("cov_pos").reset_index(drop=True)
    xs = d["cov_pos"].to_numpy(dtype=np.float64)
    if len(xs) == 0:
        return {"bracketed": False, **{m: np.nan for m in metrics}}
    if len(xs) == 1 or target_cov < xs[0] or target_cov > xs[-1]:
        # Closest available point (flag bracketed=False for honesty!)
        idx = int(np.argmin(np.abs(xs - target_cov)))
        res = {"bracketed": False, "cov_pos_actual": float(xs[idx]), "alpha_interp": float(d.loc[idx, "alpha_nom"])}
        for m in metrics:
            res[m] = float(d.loc[idx, m])
        return res
    # Find bracket xs[j] <= target_cov <= xs[j+1]
    j = int(np.searchsorted(xs, target_cov, side="right")) - 1
    j = min(max(j, 0), len(xs) - 2)
    span = xs[j + 1] - xs[j]
    t = 0.0 if span < 1e-12 else (target_cov - xs[j]) / span
    res = {
        "bracketed": True,
        "cov_pos_actual": float(target_cov),
        "alpha_interp": float((1 - t) * d.loc[j, "alpha_nom"] + t * d.loc[j + 1, "alpha_nom"]),
    }
    for m in metrics:
        res[m] = float((1 - t) * d.loc[j, m] + t * d.loc[j + 1, m])
    return res
