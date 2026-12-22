"""Phase 2 strictly causal multi-horizon forecasters (4 distinct model families):

  1. Classical Intermittent: TSB (online causal filter, parametric LogNormal + discrete hurdle).
  2. Tabular GBDT: sklearn HistGradientBoosting (Poisson + Quantiles + Classifier + Hybrid PMF / LogNormal).
  3. Deep Linear (PyTorch CUDA): DLinear-Hurdle multi-task (mean, marginal quantiles, pos quantiles, logit p, lmu/lsig, optional PMF).
  4. Deep Transformer (PyTorch CUDA): PatchTST-tiny-Hurdle multi-task (same outputs for exact apples-to-apples CP!).

Strict causality for ANY horizon h >= 1:
  To predict target Y[i, tau], ALL features / lookback windows depend STRICTLY on Y[i, :tau - h + 1].
  Training uses ONLY rows with target time tau < t_tr_end.
"""
from __future__ import annotations
import math
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from forecasters import croston_sba_tsb_series
from phase2_conformal import build_hybrid_fplus_grid


def build_causal_panel_h(
    Y: np.ndarray,
    lags: tuple[int, ...],
    windows: tuple[int, ...],
    horizon: int = 1,
    t_start: int | None = None,
    include_dow: bool = True,
    period: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Strictly causal tabular features for predicting Y[i, tau] from Y[i, :tau - horizon + 1].

    Returns (X, y, s_idx, tau_idx, tau_start).
    """
    N, T = Y.shape
    max_look = max(max(lags), max(windows))
    tau_start = (max_look + horizon - 1) if t_start is None else max(t_start, max_look + horizon - 1)
    taus = np.arange(tau_start, T)
    origins = taus - (horizon - 1)  # strictly Y[:, :origin] is observed!
    n_t = len(taus)

    csum = np.concatenate([np.zeros((N, 1), dtype=np.float32), np.cumsum(Y, axis=1, dtype=np.float32)], axis=1)
    cpos = np.concatenate([np.zeros((N, 1), dtype=np.float32), np.cumsum((Y > 0).astype(np.float32), axis=1)], axis=1)
    csq = np.concatenate([np.zeros((N, 1), dtype=np.float32), np.cumsum(Y * Y, axis=1, dtype=np.float32)], axis=1)

    feats = []
    for lag in lags:
        idx = origins - lag
        v = Y[:, idx].astype(np.float32)
        feats.append(v)
        feats.append((v > 0).astype(np.float32))

    for w in windows:
        s = csum[:, origins] - csum[:, origins - w]
        p = cpos[:, origins] - cpos[:, origins - w]
        sq = csq[:, origins] - csq[:, origins - w]
        mean = s / w
        var = np.maximum(sq / w - mean * mean, 0.0)
        nz = p / w
        pmean = np.where(p > 0, s / np.maximum(p, 1.0), 0.0)
        feats.extend([mean, np.sqrt(var), nz, pmean])

    # Strictly causal gap since last positive observed at origin - 1
    orig_start = int(origins[0])
    last_gap = np.zeros((N, n_t), dtype=np.float32)
    cur_gap = np.full(N, 60.0, dtype=np.float32)
    for t in range(orig_start):
        pos = Y[:, t] > 0
        cur_gap = np.where(pos, 1.0, np.minimum(cur_gap + 1.0, 365.0))
    for k, orig in enumerate(origins):
        last_gap[:, k] = cur_gap
        pos = Y[:, orig] > 0
        cur_gap = np.where(pos, 1.0, np.minimum(cur_gap + 1.0, 365.0))
    feats.append(np.log1p(last_gap))

    # Target-time calendar harmonics (deterministic & known ahead at forecast time!)
    if include_dow:
        cyc = (taus % period).astype(np.float32)
        feats.append(np.broadcast_to(np.sin(2.0 * np.pi * cyc / period), (N, n_t)).copy())
        feats.append(np.broadcast_to(np.cos(2.0 * np.pi * cyc / period), (N, n_t)).copy())
        if period == 24:
            # Also add 2nd harmonic for sharper sunrise/sunset shape
            feats.append(np.broadcast_to(np.sin(4.0 * np.pi * cyc / period), (N, n_t)).copy())
            feats.append(np.broadcast_to(np.cos(4.0 * np.pi * cyc / period), (N, n_t)).copy())

    # Expanding causal historical zero rate & mean up to origin - 1
    exp_nz = cpos[:, origins] / np.maximum(origins[None, :], 1.0)
    exp_mean = csum[:, origins] / np.maximum(origins[None, :], 1.0)
    feats.append(exp_nz.astype(np.float32))
    feats.append(exp_mean.astype(np.float32))

    # Series-scale log1p(exp_mean) helps GBDT separate intermittent levels cleanly
    X = np.stack(feats, axis=-1).reshape(-1, len(feats))
    y = Y[:, taus].reshape(-1).astype(np.float32)
    s_idx = np.repeat(np.arange(N, dtype=np.int32), n_t)
    tau_idx = np.tile(taus.astype(np.int32), N)
    return X, y, s_idx, tau_idx, tau_start


def _scatter(arr: np.ndarray, s_idx: np.ndarray, t_idx: np.ndarray, N: int, T: int) -> np.ndarray:
    out = np.zeros((N, T), dtype=np.float64)
    out[s_idx, t_idx] = arr
    return out


# ---------------------------------------------------------------------------
# 1. Classical TSB (online causal + horizon-shifted + parametric LogNormal/PMF)
# ---------------------------------------------------------------------------

def fit_predict_tsb_hurdle(
    Y: np.ndarray,
    t_tr_end: int,
    horizon: int = 1,
    is_discrete: bool = True,
    k_exact: int = 12,
    alpha_tsb: float = 0.15,
    beta_tsb: float = 0.15,
) -> dict:
    N, T = Y.shape
    y_hat = np.zeros((N, T), dtype=np.float64)
    p_hat = np.zeros((N, T), dtype=np.float64)
    mu_pos = np.zeros((N, T), dtype=np.float64)
    for i in range(N):
        yh, ph, mh = croston_sba_tsb_series(Y[i], alpha=alpha_tsb, beta=beta_tsb, method="tsb")
        # Shift by (horizon - 1): at target tau, use forecast issued at tau - (horizon - 1)
        if horizon == 1:
            y_hat[i], p_hat[i], mu_pos[i] = yh, ph, mh
        else:
            y_hat[i, horizon - 1:] = yh[:T - (horizon - 1)]
            p_hat[i, horizon - 1:] = ph[:T - (horizon - 1)]
            mu_pos[i, horizon - 1:] = mh[:T - (horizon - 1)]

    # Strictly causal Train prior for uninitialized TSB (before first positive observation)
    tr_pos = Y[:, :t_tr_end] > 0
    p_prior = float(np.clip(tr_pos.mean(), 0.02, 0.98))
    mu_prior = float(np.mean(Y[:, :t_tr_end][tr_pos])) if tr_pos.any() else 1.0
    uninit = p_hat <= 0.0
    p_hat = np.where(uninit, p_prior, p_hat)
    mu_pos = np.where(uninit | (mu_pos <= 0.0), mu_prior, mu_pos)
    y_hat = np.where(uninit, p_prior * mu_prior, y_hat)
    p_hat = np.clip(p_hat, 0.005, 0.995)

    # Fit 1D Platt recalibrator strictly on Train (stabilizes extreme TSB odds ratios!)
    from sklearn.linear_model import LogisticRegression
    logit_tr = np.log(p_hat[:, :t_tr_end] / (1.0 - p_hat[:, :t_tr_end])).reshape(-1, 1)
    ybin_tr = tr_pos.astype(np.int32).reshape(-1)
    if 10 < ybin_tr.sum() < len(ybin_tr) - 10:
        lr_cal = LogisticRegression(C=1.0, max_iter=200)
        if len(logit_tr) > 200000:
            rng_c = np.random.default_rng(42)
            pk = rng_c.choice(len(logit_tr), size=200000, replace=False)
            lr_cal.fit(logit_tr[pk], ybin_tr[pk])
        else:
            lr_cal.fit(logit_tr, ybin_tr)
        logit_all = np.log(p_hat / (1.0 - p_hat)).reshape(-1, 1)
        p_hat = np.clip(lr_cal.predict_proba(logit_all)[:, 1].reshape(N, T), 0.005, 0.995)

    # Fit global LogNormal log-residual scale strictly on Train positives
    y_tr_p = Y[:, :t_tr_end][tr_pos]
    mu_tr_p = np.maximum(mu_pos[:, :t_tr_end][tr_pos], 1e-3)
    log_resid = np.log(np.maximum(y_tr_p, 1e-6)) - np.log(mu_tr_p)
    lsig_global = float(np.clip(np.std(log_resid), 0.2, 2.0))
    lmu = np.log(np.maximum(mu_pos, 1e-3))
    lsig = np.full((N, T), lsig_global, dtype=np.float64)

    out = {
        "mu_marg": y_hat,
        "p_hat": p_hat,
        "lmu": lmu,
        "lsig": lsig,
        "t_start": horizon,
        "is_discrete": is_discrete,
        # Minimal quantile stubs using LogNormal / hurdle approximation for SplitCP & CQR comparisons
    }
    if is_discrete:
        # Build discrete LogNormal PMF grid on flattened indices >= t_start
        t_start = horizon
        taus = np.arange(t_start, T, dtype=np.int32)
        s_idx = np.repeat(np.arange(N, dtype=np.int32), len(taus))
        t_idx = np.tile(taus, N)
        y_max_grid = int(max(k_exact + 10, min(160, np.ceil(np.max(Y[:, :t_tr_end]) * 1.5))))
        from scipy.stats import norm
        M = len(s_idx)
        ys = np.arange(1, y_max_grid + 1, dtype=np.float64)
        log_lo = np.log(np.maximum(ys - 0.5, 1e-6))[None, :]
        log_hi = np.log(ys + 0.5)[None, :]
        f_plus = np.zeros((M, y_max_grid), dtype=np.float32)
        lmu_f = lmu[s_idx, t_idx]
        lsig_f = lsig[s_idx, t_idx]
        for st in range(0, M, 20000):
            ed = min(M, st + 20000)
            mc = lmu_f[st:ed, None]
            sc = lsig_f[st:ed, None]
            pr = np.maximum(norm.cdf((log_hi - mc) / sc) - norm.cdf((log_lo - mc) / sc), 1e-12)
            pr /= pr.sum(axis=1, keepdims=True)
            f_plus[st:ed] = pr.astype(np.float32)
        out["f_plus_flat"] = f_plus
        out["s_idx"] = s_idx
        out["t_idx"] = t_idx
        out["y_max_grid"] = y_max_grid
    return out


# ---------------------------------------------------------------------------
# 2. Tabular GBDT (Poisson / Quantile / Hurdle-Classifier / Hybrid PMF / LogNormal)
# ---------------------------------------------------------------------------

def fit_predict_gbdt_full(
    Y: np.ndarray,
    t_tr_end: int,
    lags: tuple[int, ...],
    windows: tuple[int, ...],
    horizon: int = 1,
    include_dow: bool = True,
    period: int = 7,
    is_discrete: bool = True,
    k_exact: int = 12,
    seed: int = 42,
    max_train_rows: int = 250000,
    fit_all_quantiles: bool = True,
) -> dict:
    N, T = Y.shape
    X, y, s_idx, t_idx, tau_start = build_causal_panel_h(
        Y, lags=lags, windows=windows, horizon=horizon, include_dow=include_dow, period=period
    )
    tr_mask = t_idx < t_tr_end
    X_tr, y_tr = X[tr_mask], y[tr_mask]

    # Deterministic subsample only for gigantic panels (e.g., Solar hourly) to keep runtime snappy
    rng = np.random.default_rng(seed)
    if len(X_tr) > max_train_rows:
        pick = rng.choice(len(X_tr), size=max_train_rows, replace=False)
        X_tr_fit, y_tr_fit = X_tr[pick], y_tr[pick]
    else:
        X_tr_fit, y_tr_fit = X_tr, y_tr

    pos_tr = y_tr_fit > 0
    X_pos, y_pos = X_tr_fit[pos_tr], y_tr_fit[pos_tr]

    out: dict = {"t_start": tau_start, "is_discrete": is_discrete, "s_idx": s_idx, "t_idx": t_idx}

    # Marginal mean (Poisson works for any non-negative Y including continuous via deviance!)
    m_poi = HistGradientBoostingRegressor(
        loss="poisson", max_iter=180, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=40, random_state=seed,
    )
    m_poi.fit(X_tr_fit, y_tr_fit)
    out["mu_marg"] = _scatter(np.clip(m_poi.predict(X), 0.0, None), s_idx, t_idx, N, T)

    # Occurrence probability P(Y_tau > 0 | F_{origin})
    m_cls = HistGradientBoostingClassifier(
        loss="log_loss", max_iter=180, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=40, random_state=seed,
    )
    m_cls.fit(X_tr_fit, (y_tr_fit > 0).astype(np.int32))
    out["p_hat"] = _scatter(np.clip(m_cls.predict_proba(X)[:, 1], 1e-5, 1.0 - 1e-5), s_idx, t_idx, N, T)

    # Positive magnitude heteroscedastic LogNormal (used by continuous NP-Hurdle & discrete tail!)
    y_floor = 1.0 if is_discrete else max(1e-4, float(np.quantile(y_pos, 0.005)) * 0.1)
    log_yp = np.log(np.maximum(y_pos, y_floor))
    m_lmu = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=150, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=30, random_state=seed,
    )
    m_lmu.fit(X_pos, log_yp)
    resid_sq = (log_yp - m_lmu.predict(X_pos)) ** 2
    m_lvar = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=40, random_state=seed,
    )
    m_lvar.fit(X_pos, np.log(np.maximum(resid_sq, 1e-4)))
    lmu_all = m_lmu.predict(X)
    lsig_all = np.clip(np.sqrt(np.exp(m_lvar.predict(X))), 0.10, 2.5)
    out["lmu"] = _scatter(lmu_all, s_idx, t_idx, N, T)
    out["lsig"] = _scatter(lsig_all, s_idx, t_idx, N, T)

    # Marginal quantiles (additive CQR, log-scale CQR, mult CQR)
    if fit_all_quantiles:
        for q_lo, q_hi, tag in [(0.05, 0.95, "90"), (0.025, 0.975, "95"), (0.01, 0.99, "98")]:
            ml = HistGradientBoostingRegressor(
                loss="quantile", quantile=q_lo, max_iter=140, learning_rate=0.05,
                max_leaf_nodes=31, min_samples_leaf=40, random_state=seed,
            )
            mh = HistGradientBoostingRegressor(
                loss="quantile", quantile=q_hi, max_iter=140, learning_rate=0.05,
                max_leaf_nodes=31, min_samples_leaf=40, random_state=seed,
            )
            ml.fit(X_tr_fit, y_tr_fit)
            mh.fit(X_tr_fit, y_tr_fit)
            lo_p = np.clip(ml.predict(X), 0.0, None)
            hi_p = np.clip(np.maximum(mh.predict(X), lo_p), 0.0, None)
            out[f"qlo_{tag}"] = _scatter(lo_p, s_idx, t_idx, N, T)
            out[f"qhi_{tag}"] = _scatter(hi_p, s_idx, t_idx, N, T)

        # Log1p marginal quantile head (for strong MondrianPi0-LogCQR baseline!)
        log_ytr = np.log1p(y_tr_fit)
        for q_lo, q_hi, tag in [(0.05, 0.95, "90"), (0.025, 0.975, "95"), (0.01, 0.99, "98")]:
            ml = HistGradientBoostingRegressor(
                loss="quantile", quantile=q_lo, max_iter=140, learning_rate=0.05,
                max_leaf_nodes=31, min_samples_leaf=40, random_state=seed,
            )
            mh = HistGradientBoostingRegressor(
                loss="quantile", quantile=q_hi, max_iter=140, learning_rate=0.05,
                max_leaf_nodes=31, min_samples_leaf=40, random_state=seed,
            )
            ml.fit(X_tr_fit, log_ytr)
            mh.fit(X_tr_fit, log_ytr)
            lo_p = np.clip(np.expm1(ml.predict(X)), 0.0, None)
            hi_p = np.clip(np.maximum(np.expm1(mh.predict(X)), lo_p), 0.0, None)
            out[f"lqlo_{tag}"] = _scatter(lo_p, s_idx, t_idx, N, T)
            out[f"lqhi_{tag}"] = _scatter(hi_p, s_idx, t_idx, N, T)

        # Positive-only log1p quantile head (for PosOnly-LogCQR & EC-Hurdle-v2!)
        for q_lo, q_hi, tag in [(0.05, 0.95, "90"), (0.025, 0.975, "95"), (0.01, 0.99, "98")]:
            ml = HistGradientBoostingRegressor(
                loss="quantile", quantile=q_lo, max_iter=140, learning_rate=0.05,
                max_leaf_nodes=31, min_samples_leaf=30, random_state=seed,
            )
            mh = HistGradientBoostingRegressor(
                loss="quantile", quantile=q_hi, max_iter=140, learning_rate=0.05,
                max_leaf_nodes=31, min_samples_leaf=30, random_state=seed,
            )
            ml.fit(X_pos, np.log1p(y_pos))
            mh.fit(X_pos, np.log1p(y_pos))
            lo_p = np.clip(np.expm1(ml.predict(X)), 0.0, None)
            hi_p = np.clip(np.maximum(np.expm1(mh.predict(X)), lo_p), 0.0, None)
            out[f"pqlo_{tag}"] = _scatter(lo_p, s_idx, t_idx, N, T)
            out[f"pqhi_{tag}"] = _scatter(hi_p, s_idx, t_idx, N, T)

    if is_discrete:
        y_pos_int = np.clip(np.rint(y_pos).astype(np.int32), 1, k_exact + 1)
        present = np.unique(y_pos_int)
        cmap = {c: j for j, c in enumerate(present)}
        y_cls = np.array([cmap[c] for c in y_pos_int], dtype=np.int32)
        m_pmf = HistGradientBoostingClassifier(
            loss="log_loss", max_iter=140, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=40, random_state=seed,
        )
        m_pmf.fit(X_pos, y_cls)
        pmf_raw = m_pmf.predict_proba(X)
        pmf = np.full((len(X), k_exact + 1), 1e-6, dtype=np.float32)
        for j, c in enumerate(present):
            pmf[:, c - 1] = pmf_raw[:, j]
        pmf /= pmf.sum(axis=1, keepdims=True)
        y_max_grid = int(max(k_exact + 10, min(160, np.ceil(np.max(y_tr_fit) * 1.5))))
        out["f_plus_flat"] = build_hybrid_fplus_grid(pmf, lmu_all, lsig_all, k_exact, y_max_grid)
        out["y_max_grid"] = y_max_grid
        out["k_exact"] = k_exact

    return out


# ---------------------------------------------------------------------------
# 3 & 4. PyTorch CUDA Deep Backbones: DLinear-Hurdle & PatchTST-tiny-Hurdle
# ---------------------------------------------------------------------------

if HAS_TORCH:
    def _pinball(pred: torch.Tensor, target: torch.Tensor, q: float) -> torch.Tensor:
        e = target - pred
        return torch.maximum(q * e, (q - 1.0) * e).mean()

    class DLinearHurdleNet(nn.Module):
        """DLinear (Zeng et al., AAAI 2023) with multi-task hurdle + quantile heads."""

        def __init__(self, seq_len: int, n_aux: int, is_discrete: bool, k_exact: int = 12, kernel: int = 7):
            super().__init__()
            self.kernel = min(kernel, seq_len if seq_len % 2 == 1 else max(1, seq_len - 1))
            pad = self.kernel // 2
            self.pad = pad
            self.avg = nn.AvgPool1d(self.kernel, stride=1)
            # Channels: log1p(y) + binary indicator (y>0)
            in_lin = seq_len * 2 + n_aux
            hid = 64
            self.lin_trend = nn.Linear(seq_len, hid)
            self.lin_seas = nn.Linear(seq_len, hid)
            self.lin_ind = nn.Linear(seq_len, 32)
            self.lin_aux = nn.Linear(n_aux, 16) if n_aux > 0 else None
            feat_dim = hid * 2 + 32 + (16 if n_aux > 0 else 0)
            self.shared = nn.Sequential(nn.GELU(), nn.Dropout(0.1), nn.Linear(feat_dim, 64), nn.GELU())
            self.head_mu = nn.Linear(64, 1)
            self.head_p = nn.Linear(64, 1)
            self.head_lmu = nn.Linear(64, 1)
            self.head_lsig = nn.Linear(64, 1)
            self.head_q = nn.Linear(64, 6)    # marginal quantiles (log1p): 0.01,0.025,0.05,0.95,0.975,0.99
            self.head_pq = nn.Linear(64, 6)   # positive quantiles (log1p): 0.01,0.025,0.05,0.95,0.975,0.99
            self.is_discrete = is_discrete
            self.head_pmf = nn.Linear(64, k_exact + 1) if is_discrete else None

        def forward(self, x_seq: torch.Tensor, x_ind: torch.Tensor, x_aux: torch.Tensor | None = None):
            # x_seq: (B, L) in log1p scale; x_ind: (B, L) binary
            s = x_seq.unsqueeze(1)
            front = s[:, :, :1].repeat(1, 1, self.pad)
            end = s[:, :, -1:].repeat(1, 1, self.pad)
            trend = self.avg(torch.cat([front, s, end], dim=2)).squeeze(1)
            seas = x_seq - trend
            parts = [self.lin_trend(trend), self.lin_seas(seas), self.lin_ind(x_ind)]
            if self.lin_aux is not None and x_aux is not None:
                parts.append(self.lin_aux(x_aux))
            h = self.shared(torch.cat(parts, dim=-1))
            mu = F.softplus(self.head_mu(h).squeeze(-1))
            logit_p = self.head_p(h).squeeze(-1)
            lmu = self.head_lmu(h).squeeze(-1)
            lsig = torch.clamp(F.softplus(self.head_lsig(h).squeeze(-1)) + 0.10, 0.10, 2.5)
            q_out = F.softplus(self.head_q(h))
            pq_out = F.softplus(self.head_pq(h))
            pmf_logits = self.head_pmf(h) if self.is_discrete else None
            return mu, logit_p, lmu, lsig, q_out, pq_out, pmf_logits

    class PatchTSTTinyHurdleNet(nn.Module):
        """PatchTST-tiny (Nie et al., ICLR 2023) with multi-task hurdle + quantile heads."""

        def __init__(self, seq_len: int, n_aux: int, is_discrete: bool, k_exact: int = 12,
                     patch_len: int = 6, stride: int = 3, d_model: int = 64, n_heads: int = 4, n_layers: int = 2):
            super().__init__()
            self.patch_len = min(patch_len, seq_len)
            self.stride = max(1, min(stride, self.patch_len))
            n_patches = (seq_len - self.patch_len) // self.stride + 1
            self.n_patches = n_patches
            self.proj = nn.Linear(self.patch_len * 2, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
            self.aux_proj = nn.Linear(n_aux, 16) if n_aux > 0 else None
            feat_dim = d_model + (16 if n_aux > 0 else 0)
            self.shared = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, 64), nn.GELU())
            self.head_mu = nn.Linear(64, 1)
            self.head_p = nn.Linear(64, 1)
            self.head_lmu = nn.Linear(64, 1)
            self.head_lsig = nn.Linear(64, 1)
            self.head_q = nn.Linear(64, 6)
            self.head_pq = nn.Linear(64, 6)
            self.is_discrete = is_discrete
            self.head_pmf = nn.Linear(64, k_exact + 1) if is_discrete else None

        def forward(self, x_seq: torch.Tensor, x_ind: torch.Tensor, x_aux: torch.Tensor | None = None):
            # Build overlapping patches of shape (B, n_patches, patch_len * 2)
            p1 = x_seq.unfold(dimension=1, size=self.patch_len, step=self.stride)
            p2 = x_ind.unfold(dimension=1, size=self.patch_len, step=self.stride)
            tok = self.proj(torch.cat([p1, p2], dim=-1)) + self.pos_emb
            z = self.encoder(tok)
            z_pool = 0.5 * z.mean(dim=1) + 0.5 * z[:, -1, :]
            if self.aux_proj is not None and x_aux is not None:
                z_pool = torch.cat([z_pool, self.aux_proj(x_aux)], dim=-1)
            h = self.shared(z_pool)
            mu = F.softplus(self.head_mu(h).squeeze(-1))
            logit_p = self.head_p(h).squeeze(-1)
            lmu = self.head_lmu(h).squeeze(-1)
            lsig = torch.clamp(F.softplus(self.head_lsig(h).squeeze(-1)) + 0.10, 0.10, 2.5)
            q_out = F.softplus(self.head_q(h))
            pq_out = F.softplus(self.head_pq(h))
            pmf_logits = self.head_pmf(h) if self.is_discrete else None
            return mu, logit_p, lmu, lsig, q_out, pq_out, pmf_logits


def fit_predict_torch_hurdle(
    Y: np.ndarray,
    t_tr_end: int,
    arch: str = "dlinear",
    seq_len: int = 28,
    horizon: int = 1,
    include_dow: bool = True,
    period: int = 7,
    is_discrete: bool = True,
    k_exact: int = 12,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 2e-3,
    seed: int = 42,
    max_train_samples: int = 180000,
    device: str | None = None,
) -> dict:
    """Train DLinear-Hurdle or PatchTST-tiny-Hurdle strictly on tau < t_tr_end (CUDA)."""
    assert HAS_TORCH, "PyTorch required"
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    N, T = Y.shape
    tau_start = seq_len + horizon - 1
    taus = np.arange(tau_start, T, dtype=np.int32)
    n_t = len(taus)

    Y_log = np.log1p(np.maximum(Y, 0.0)).astype(np.float32)
    Y_ind = (Y > 0.0).astype(np.float32)
    # Causal expanding zero rate & mean up to origin - 1
    csum = np.concatenate([np.zeros((N, 1), dtype=np.float32), np.cumsum(Y_log, axis=1, dtype=np.float32)], axis=1)
    cpos = np.concatenate([np.zeros((N, 1), dtype=np.float32), np.cumsum(Y_ind, axis=1, dtype=np.float32)], axis=1)

    origins = taus - (horizon - 1)
    aux_list = [
        (cpos[:, origins] / np.maximum(origins[None, :], 1.0)).astype(np.float32),
        (csum[:, origins] / np.maximum(origins[None, :], 1.0)).astype(np.float32),
    ]
    if include_dow:
        cyc = (taus % period).astype(np.float32)
        aux_list.append(np.broadcast_to(np.sin(2.0 * np.pi * cyc / period), (N, n_t)).copy())
        aux_list.append(np.broadcast_to(np.cos(2.0 * np.pi * cyc / period), (N, n_t)).copy())
        if period == 24:
            aux_list.append(np.broadcast_to(np.sin(4.0 * np.pi * cyc / period), (N, n_t)).copy())
            aux_list.append(np.broadcast_to(np.cos(4.0 * np.pi * cyc / period), (N, n_t)).copy())
    aux_3d = np.stack(aux_list, axis=-1)  # (N, n_t, n_aux)
    n_aux = aux_3d.shape[-1]

    # Build flat index arrays (s_idx, tau_idx) without materializing huge (N*n_t, L) RAM matrix!
    s_all = np.repeat(np.arange(N, dtype=np.int32), n_t)
    t_idx_all = np.tile(taus, N)
    rel_k = np.tile(np.arange(n_t, dtype=np.int32), N)
    tr_mask = t_idx_all < t_tr_end
    tr_s = s_all[tr_mask]
    tr_tau = t_idx_all[tr_mask]
    tr_rk = rel_k[tr_mask]

    rng = np.random.default_rng(seed)
    if len(tr_s) > max_train_samples:
        pick = rng.choice(len(tr_s), size=max_train_samples, replace=False)
        tr_s, tr_tau, tr_rk = tr_s[pick], tr_tau[pick], tr_rk[pick]

    # Keep base matrices on GPU (tiny: <20 MB!) for ultra-fast slicing
    Y_log_t = torch.from_numpy(Y_log).to(device)
    Y_ind_t = torch.from_numpy(Y_ind).to(device)
    Y_raw_t = torch.from_numpy(Y.astype(np.float32)).to(device)
    aux_t = torch.from_numpy(aux_3d).to(device)

    y_pos_tr = Y[tr_s, tr_tau]
    y_pos_tr = y_pos_tr[y_pos_tr > 0]
    y_floor = 1.0 if is_discrete else max(1e-4, float(np.quantile(y_pos_tr, 0.005)) * 0.1)

    if arch == "dlinear":
        model = DLinearHurdleNet(seq_len=seq_len, n_aux=n_aux, is_discrete=is_discrete, k_exact=k_exact).to(device)
    elif arch == "patchtst":
        pl = min(8 if seq_len >= 24 else 4, seq_len)
        st = max(1, pl // 2)
        model = PatchTSTTinyHurdleNet(seq_len=seq_len, n_aux=n_aux, is_discrete=is_discrete, k_exact=k_exact,
                                      patch_len=pl, stride=st, d_model=64, n_heads=4, n_layers=2).to(device)
    else:
        raise ValueError(arch)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    q_levels = [0.01, 0.025, 0.05, 0.95, 0.975, 0.99]
    offsets = torch.arange(seq_len, device=device)[None, :]  # (1, L)

    tr_s_t = torch.from_numpy(tr_s.astype(np.int64)).to(device)
    tr_tau_t = torch.from_numpy(tr_tau.astype(np.int64)).to(device)
    tr_rk_t = torch.from_numpy(tr_rk.astype(np.int64)).to(device)
    n_tr = len(tr_s)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for st in range(0, n_tr, batch_size):
            bi = perm[st:st + batch_size]
            bs = tr_s_t[bi]
            btau = tr_tau_t[bi]
            brk = tr_rk_t[bi]
            borig = btau - (horizon - 1) - seq_len
            bcols = borig[:, None] + offsets  # (B, L)
            x_seq = Y_log_t[bs[:, None], bcols]
            x_ind = Y_ind_t[bs[:, None], bcols]
            x_aux = aux_t[bs, brk]
            yb_raw = Y_raw_t[bs, btau]
            yb_log = Y_log_t[bs, btau]
            yb_pos = (yb_raw > 0.0)

            mu, logit_p, lmu, lsig, q_out, pq_out, pmf_logits = model(x_seq, x_ind, x_aux)
            # Loss 1: Marginal mean (smooth L1 in log1p) + BCE occurrence
            loss = F.smooth_l1_loss(mu, yb_log) + F.binary_cross_entropy_with_logits(logit_p, yb_pos.float())
            # Loss 2: Marginal quantiles in log1p
            q_loss = sum(_pinball(q_out[:, j], yb_log, ql) for j, ql in enumerate(q_levels)) / len(q_levels)
            loss = loss + q_loss
            # Loss 3: Positive-only LogNormal NLL + positive quantiles + optional exact PMF CE
            if yb_pos.any():
                log_yp = torch.log(torch.clamp(yb_raw[yb_pos], min=y_floor))
                lmu_p = lmu[yb_pos]
                lsig_p = lsig[yb_pos]
                nll = (0.5 * ((log_yp - lmu_p) / lsig_p) ** 2 + torch.log(lsig_p)).mean()
                pq_loss = sum(_pinball(pq_out[yb_pos, j], yb_log[yb_pos], ql) for j, ql in enumerate(q_levels)) / len(q_levels)
                loss = loss + 0.5 * nll + pq_loss
                if is_discrete and pmf_logits is not None:
                    yc = torch.clamp(torch.round(yb_raw[yb_pos]).long(), 1, k_exact + 1) - 1
                    loss = loss + 0.5 * F.cross_entropy(pmf_logits[yb_pos], yc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    # Batched causal inference over ALL (s_all, t_idx_all)
    model.eval()
    M = len(s_all)
    mu_p_out = np.zeros(M, dtype=np.float32)
    p_out = np.zeros(M, dtype=np.float32)
    lmu_out = np.zeros(M, dtype=np.float32)
    lsig_out = np.zeros(M, dtype=np.float32)
    q_np = np.zeros((M, 6), dtype=np.float32)
    pq_np = np.zeros((M, 6), dtype=np.float32)
    pmf_np = np.zeros((M, k_exact + 1), dtype=np.float32) if is_discrete else None

    s_all_t = torch.from_numpy(s_all.astype(np.int64)).to(device)
    t_all_t = torch.from_numpy(t_idx_all.astype(np.int64)).to(device)
    rk_all_t = torch.from_numpy(rel_k.astype(np.int64)).to(device)
    inf_bs = 4096
    with torch.no_grad():
        for st in range(0, M, inf_bs):
            ed = min(M, st + inf_bs)
            bs = s_all_t[st:ed]
            btau = t_all_t[st:ed]
            brk = rk_all_t[st:ed]
            borig = btau - (horizon - 1) - seq_len
            bcols = borig[:, None] + offsets
            x_seq = Y_log_t[bs[:, None], bcols]
            x_ind = Y_ind_t[bs[:, None], bcols]
            x_aux = aux_t[bs, brk]
            mu, logit_p, lmu, lsig, q_out, pq_out, pmf_logits = model(x_seq, x_ind, x_aux)
            mu_p_out[st:ed] = torch.expm1(mu).clamp(min=0.0).cpu().numpy()
            p_out[st:ed] = torch.sigmoid(logit_p).clamp(1e-5, 1.0 - 1e-5).cpu().numpy()
            lmu_out[st:ed] = lmu.cpu().numpy()
            lsig_out[st:ed] = lsig.cpu().numpy()
            q_np[st:ed] = torch.expm1(q_out).clamp(min=0.0).cpu().numpy()
            pq_np[st:ed] = torch.expm1(pq_out).clamp(min=0.0).cpu().numpy()
            if is_discrete and pmf_logits is not None:
                pmf_np[st:ed] = F.softmax(pmf_logits, dim=-1).cpu().numpy()

    # Enforce monotonic quantiles
    q_np = np.maximum.accumulate(q_np, axis=1)
    pq_np = np.maximum.accumulate(pq_np, axis=1)

    out: dict = {
        "mu_marg": _scatter(mu_p_out, s_all, t_idx_all, N, T),
        "p_hat": _scatter(p_out, s_all, t_idx_all, N, T),
        "lmu": _scatter(lmu_out, s_all, t_idx_all, N, T),
        "lsig": _scatter(np.clip(lsig_out, 0.10, 2.5), s_all, t_idx_all, N, T),
        "t_start": tau_start,
        "is_discrete": is_discrete,
        "s_idx": s_all,
        "t_idx": t_idx_all,
        "device": device,
    }
    for (jl, jh, tag) in [(2, 3, "90"), (1, 4, "95"), (0, 5, "98")]:
        out[f"qlo_{tag}"] = _scatter(q_np[:, jl], s_all, t_idx_all, N, T)
        out[f"qhi_{tag}"] = _scatter(q_np[:, jh], s_all, t_idx_all, N, T)
        out[f"lqlo_{tag}"] = out[f"qlo_{tag}"]
        out[f"lqhi_{tag}"] = out[f"qhi_{tag}"]
        out[f"pqlo_{tag}"] = _scatter(pq_np[:, jl], s_all, t_idx_all, N, T)
        out[f"pqhi_{tag}"] = _scatter(pq_np[:, jh], s_all, t_idx_all, N, T)

    if is_discrete and pmf_np is not None:
        y_max_grid = int(max(k_exact + 10, min(160, np.ceil(np.max(Y[:, :t_tr_end]) * 1.5))))
        out["f_plus_flat"] = build_hybrid_fplus_grid(pmf_np, lmu_out, np.clip(lsig_out, 0.10, 2.5), k_exact, y_max_grid)
        out["y_max_grid"] = y_max_grid
        out["k_exact"] = k_exact

    return out
