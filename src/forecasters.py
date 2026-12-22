"""Lightweight intermittent/zero-inflated time series forecasters.

All methods are strictly causal: forecasts for t > split use only history <= t - 1
(or global parameters fit strictly on train split).
"""
from __future__ import annotations
import numpy as np


def compute_adi_cv2(y: np.ndarray) -> tuple[float, float, str, float]:
    """Compute Syntetos-Boylan ADI, CV^2, quadrant, and zero rate on a 1D series."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    if n == 0:
        return np.inf, 0.0, "lumpy", 1.0
    pos = y[y > 0]
    n_pos = len(pos)
    zero_rate = float(1.0 - n_pos / n)
    if n_pos == 0:
        return np.inf, 0.0, "lumpy", 1.0
    adi = float(n / n_pos)
    if n_pos < 2 or pos.mean() <= 0:
        cv2 = 0.0
    else:
        cv2 = float((pos.std(ddof=1) / pos.mean()) ** 2)
    if adi < 1.32 and cv2 < 0.49:
        quad = "smooth"
    elif adi < 1.32 and cv2 >= 0.49:
        quad = "erratic"
    elif adi >= 1.32 and cv2 < 0.49:
        quad = "intermittent"
    else:
        quad = "lumpy"
    return adi, cv2, quad, zero_rate


def croston_sba_tsb_series(
    y: np.ndarray,
    alpha: float = 0.15,
    beta: float = 0.15,
    method: str = "sba",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-step-ahead strictly causal Croston / SBA / TSB filter.

    Returns (y_hat, p_hat, mu_pos_hat), each aligned so index t predicts y[t]
    using only y[0..t-1].
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    y_hat = np.zeros(n, dtype=np.float64)
    p_hat = np.zeros(n, dtype=np.float64)
    mu_hat = np.zeros(n, dtype=np.float64)

    pos_idx = np.flatnonzero(y > 0)
    if len(pos_idx) == 0:
        return y_hat, p_hat, mu_hat

    # Causal initialization from first positive observation once observed
    z = 0.0
    interval = 1.0
    prob = 0.0
    q = 1  # periods since last positive
    initialized = False

    for t in range(n):
        if not initialized:
            y_hat[t] = 0.0
            p_hat[t] = 0.0
            mu_hat[t] = 0.0
        else:
            if method == "croston":
                y_hat[t] = z / max(interval, 1e-8)
                p_hat[t] = np.clip(1.0 / max(interval, 1e-8), 1e-4, 1.0 - 1e-4)
                mu_hat[t] = z
            elif method == "sba":
                factor = 1.0 - alpha / 2.0
                y_hat[t] = factor * z / max(interval, 1e-8)
                p_hat[t] = np.clip(factor / max(interval, 1e-8), 1e-4, 1.0 - 1e-4)
                mu_hat[t] = z
            elif method == "tsb":
                y_hat[t] = prob * z
                p_hat[t] = np.clip(prob, 1e-4, 1.0 - 1e-4)
                mu_hat[t] = z
            else:
                raise ValueError(f"Unknown method: {method}")

        # Update state AFTER predicting y[t]
        yt = y[t]
        if not initialized:
            if yt > 0:
                z = yt
                interval = float(max(t + 1, 1))
                prob = 1.0 / interval
                q = 1
                initialized = True
        else:
            if yt > 0:
                z = alpha * yt + (1.0 - alpha) * z
                interval = alpha * q + (1.0 - alpha) * interval
                prob = beta * 1.0 + (1.0 - beta) * prob
                q = 1
            else:
                prob = (1.0 - beta) * prob
                q += 1

    return y_hat, p_hat, mu_hat


def build_tabular_panel(
    Y: np.ndarray,
    lags: tuple[int, ...] = (1, 2, 3, 7, 14, 28),
    windows: tuple[int, ...] = (7, 28),
    t_start: int = 28,
    include_dow: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal lag/rolling features from matrix Y of shape (N, T).

    Every feature at (i, t) depends strictly on Y[i, :t].
    Returns X (M, F), y (M,), s_idx (M,), t_idx (M,) flattened over t >= t_start.
    """
    N, T = Y.shape
    max_lag = max(max(lags), max(windows), t_start)
    if t_start < max(lags) or t_start < max(windows):
        t_start = max_lag

    feats = []
    times = np.arange(t_start, T)
    n_t = len(times)

    # Prefix sums for O(1) strictly causal rolling stats
    csum = np.concatenate([np.zeros((N, 1), dtype=np.float32), np.cumsum(Y, axis=1, dtype=np.float32)], axis=1)
    cpos = np.concatenate([np.zeros((N, 1), dtype=np.float32), np.cumsum((Y > 0).astype(np.float32), axis=1)], axis=1)
    csq = np.concatenate([np.zeros((N, 1), dtype=np.float32), np.cumsum(Y * Y, axis=1, dtype=np.float32)], axis=1)

    for lag in lags:
        feats.append(Y[:, times - lag].astype(np.float32))
        feats.append((Y[:, times - lag] > 0).astype(np.float32))

    for w in windows:
        s = csum[:, times] - csum[:, times - w]
        p = cpos[:, times] - cpos[:, times - w]
        sq = csq[:, times] - csq[:, times - w]
        mean = s / w
        var = np.maximum(sq / w - mean * mean, 0.0)
        nz_rate = p / w
        pos_mean = np.where(p > 0, s / np.maximum(p, 1.0), 0.0)
        feats.extend([mean, np.sqrt(var), nz_rate, pos_mean])

    # Time since last non-zero observation (capped), strictly causal
    last_gap = np.zeros((N, n_t), dtype=np.float32)
    cur_gap = np.full(N, 60.0, dtype=np.float32)
    # Warm up gap up to t_start - 1
    for t in range(t_start):
        pos = Y[:, t] > 0
        cur_gap = np.where(pos, 1.0, np.minimum(cur_gap + 1.0, 365.0))
    for k, t in enumerate(times):
        last_gap[:, k] = cur_gap
        pos = Y[:, t] > 0
        cur_gap = np.where(pos, 1.0, np.minimum(cur_gap + 1.0, 365.0))
    feats.append(np.log1p(last_gap))

    if include_dow:
        dow = (times % 7).astype(np.float32)
        feats.append(np.broadcast_to(np.sin(2 * np.pi * dow / 7.0), (N, n_t)).copy())
        feats.append(np.broadcast_to(np.cos(2 * np.pi * dow / 7.0), (N, n_t)).copy())

    # Expanding causal historical zero rate up to t - 1
    exp_nz = cpos[:, times] / np.maximum(times[None, :], 1.0)
    exp_mean = csum[:, times] / np.maximum(times[None, :], 1.0)
    feats.append(exp_nz.astype(np.float32))
    feats.append(exp_mean.astype(np.float32))

    # Stack (N, n_t, F) -> (N * n_t, F)
    X = np.stack(feats, axis=-1).reshape(-1, len(feats))
    y = Y[:, times].reshape(-1).astype(np.float32)
    s_idx = np.repeat(np.arange(N, dtype=np.int32), n_t)
    t_idx = np.tile(times.astype(np.int32), N)
    return X, y, s_idx, t_idx


def fit_predict_gbdt_hurdle(
    Y: np.ndarray,
    t_tr_end: int,
    lags: tuple[int, ...] = (1, 2, 3, 7, 14, 28),
    windows: tuple[int, ...] = (7, 28),
    include_dow: bool = True,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Train GBDT Count/Tweedie + Two-Stage Hurdle (Classifier + Pos Regressor + Quantiles)
    strictly on t < t_tr_end and predict on all t >= t_start.

    Uses LightGBM if installed, otherwise sklearn HistGradientBoosting (native OpenMP, LightGBM-equivalent).
    Returns dict of (N, T) arrays: tweedie, p_hat, mu_pos, q_lo, q_hi, pq_lo, pq_hi, t_start, backend.
    """
    N, T = Y.shape
    t_start = max(max(lags), max(windows))
    X, y, s_idx, t_idx = build_tabular_panel(Y, lags=lags, windows=windows, t_start=t_start, include_dow=include_dow)

    tr_mask = t_idx < t_tr_end
    X_tr, y_tr = X[tr_mask], y[tr_mask]
    pos_tr = y_tr > 0
    X_pos, y_pos = X_tr[pos_tr], y_tr[pos_tr]

    try:
        import lightgbm as lgb
        backend = "lightgbm"
        m_tw = lgb.LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.4, n_estimators=200,
            learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
            min_child_samples=40, random_state=seed, n_jobs=-1, verbose=-1,
        )
        m_cls = lgb.LGBMClassifier(
            objective="binary", n_estimators=200, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        m_pos = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=200, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        m_q05 = lgb.LGBMRegressor(
            objective="quantile", alpha=0.05, n_estimators=150, learning_rate=0.05,
            num_leaves=31, min_child_samples=40, random_state=seed, n_jobs=-1, verbose=-1,
        )
        m_q95 = lgb.LGBMRegressor(
            objective="quantile", alpha=0.95, n_estimators=150, learning_rate=0.05,
            num_leaves=31, min_child_samples=40, random_state=seed, n_jobs=-1, verbose=-1,
        )
        m_pq05 = lgb.LGBMRegressor(
            objective="quantile", alpha=0.05, n_estimators=150, learning_rate=0.05,
            num_leaves=31, min_child_samples=30, random_state=seed, n_jobs=-1, verbose=-1,
        )
        m_pq95 = lgb.LGBMRegressor(
            objective="quantile", alpha=0.95, n_estimators=150, learning_rate=0.05,
            num_leaves=31, min_child_samples=30, random_state=seed, n_jobs=-1, verbose=-1,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
        backend = "sklearn_hgb"
        # Poisson is exact Tweedie(p=1.0) suited for non-negative count data
        m_tw = HistGradientBoostingRegressor(
            loss="poisson", max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=40, random_state=seed,
        )
        m_cls = HistGradientBoostingClassifier(
            loss="log_loss", max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=40, random_state=seed,
        )
        m_pos = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=30, random_state=seed,
        )
        m_q05 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.05, max_iter=150, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=40, random_state=seed,
        )
        m_q95 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.95, max_iter=150, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=40, random_state=seed,
        )
        m_pq05 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.05, max_iter=150, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=30, random_state=seed,
        )
        m_pq95 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.95, max_iter=150, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=30, random_state=seed,
        )

    m_tw.fit(X_tr, y_tr)
    pred_tw = np.clip(m_tw.predict(X), 0.0, None)

    m_cls.fit(X_tr, (y_tr > 0).astype(np.int32))
    pred_p = np.clip(m_cls.predict_proba(X)[:, 1], 1e-5, 1.0 - 1e-5)

    m_pos.fit(X_pos, np.log1p(y_pos))
    pred_mu_pos = np.clip(np.expm1(m_pos.predict(X)), 1e-3, None)

    m_q05.fit(X_tr, y_tr)
    m_q95.fit(X_tr, y_tr)
    pred_q05 = np.clip(m_q05.predict(X), 0.0, None)
    pred_q95 = np.clip(np.maximum(m_q95.predict(X), pred_q05), 0.0, None)

    m_pq05.fit(X_pos, np.log1p(y_pos))
    m_pq95.fit(X_pos, np.log1p(y_pos))
    pred_pq05 = np.clip(np.expm1(m_pq05.predict(X)), 0.0, None)
    pred_pq95 = np.clip(np.maximum(np.expm1(m_pq95.predict(X)), pred_pq05), 0.0, None)

    def scatter(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((N, T), dtype=np.float64)
        out[s_idx, t_idx] = arr
        return out

    return {
        "tweedie": scatter(pred_tw),
        "p_hat": scatter(pred_p),
        "mu_pos": scatter(pred_mu_pos),
        "q_lo": scatter(pred_q05),
        "q_hi": scatter(pred_q95),
        "pq_lo": scatter(pred_pq05),
        "pq_hi": scatter(pred_pq95),
        "t_start": t_start,
        "backend": backend,
    }


fit_predict_lgbm_hurdle = fit_predict_gbdt_hurdle
