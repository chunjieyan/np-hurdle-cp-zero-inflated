"""Automated zero-leakage & mathematical-identity unit tests for Phase 2."""
from __future__ import annotations
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from phase2_conformal import (
    SortedBuffer,
    lognormal_pdf,
    lognormal_np_superlevel_interval,
    run_np_discrete_aci,
    np_scores_discrete,
)
from phase2_models import (
    build_causal_panel_h,
    fit_predict_tsb_hurdle,
    fit_predict_gbdt_full,
    fit_predict_torch_hurdle,
)


def test_sorted_buffer():
    rng = np.random.default_rng(0)
    vals = rng.normal(size=200).tolist()
    buf = SortedBuffer(vals, max_len=100)
    assert len(buf) == 100
    assert buf.sorted == sorted(buf.queue)
    for x in rng.normal(size=150):
        buf.append(float(x))
        assert buf.sorted == sorted(buf.queue)
        assert len(buf) == 100
    # Check frac_greater_than matches numpy
    arr = np.asarray(buf.queue)
    for thr in [-1.5, 0.0, 0.5, 2.0]:
        assert abs(buf.frac_greater_than(thr) - float((arr > thr).mean())) < 1e-12
    print("[PASS] SortedBuffer exactness & O(log n) invariants")


def test_lognormal_superlevel_exact():
    rng = np.random.default_rng(1)
    lmu = rng.uniform(-1.0, 3.0, size=500)
    lsig = rng.uniform(0.2, 1.5, size=500)
    w = rng.uniform(0.05, 10.0, size=500)
    thr = 0.08
    lo, hi, act = lognormal_np_superlevel_interval(lmu, lsig, w, thr)
    # Check exact equality w * f_+(lo) == thr and w * f_+(hi) == thr for interior active sets
    idx = np.flatnonzero(act)
    assert len(idx) > 20
    # Exclude clipped extreme tails
    f_lo = w[idx] * lognormal_pdf(lo[idx], lmu[idx], lsig[idx])
    f_hi = w[idx] * lognormal_pdf(hi[idx], lmu[idx], lsig[idx])
    max_err_lo = float(np.max(np.abs(f_lo - thr) / thr))
    max_err_hi = float(np.max(np.abs(f_hi - thr) / thr))
    assert max_err_lo < 1e-6 and max_err_hi < 1e-6, (max_err_lo, max_err_hi)
    # Check midpoint strictly > thr and outside points strictly < thr
    mid = np.exp(0.5 * (np.log(lo[idx]) + np.log(hi[idx])))
    assert np.all(w[idx] * lognormal_pdf(mid, lmu[idx], lsig[idx]) >= thr - 1e-9)
    assert np.all(w[idx] * lognormal_pdf(lo[idx] * 0.99, lmu[idx], lsig[idx]) <= thr + 1e-9)
    assert np.all(w[idx] * lognormal_pdf(hi[idx] * 1.01, lmu[idx], lsig[idx]) <= thr + 1e-9)
    # Check scale invariance: multiply y by c=17.3 => lmu += log(c), thr /= c => bounds * c
    c = 17.3
    lo2, hi2, act2 = lognormal_np_superlevel_interval(lmu + math.log(c), lsig, w, thr / c)
    assert np.array_equal(act, act2)
    assert np.max(np.abs(lo2[idx] - lo[idx] * c) / (lo[idx] * c)) < 1e-6
    assert np.max(np.abs(hi2[idx] - hi[idx] * c) / (hi[idx] * c)) < 1e-6
    print(f"[PASS] Continuous LogNormal NP superlevel exact (max rel err={max(max_err_lo, max_err_hi):.2e}, scale-invariant)")


def test_future_poisoning_zero_leakage():
    rng = np.random.default_rng(7)
    N, T = 40, 80
    Y = (rng.random((N, T)) < 0.35) * rng.integers(1, 6, size=(N, T))
    Y = Y.astype(np.float64)
    Y_p = Y.copy()
    t_cut = 60
    horizon = 3
    # Poison ALL Y at t >= t_cut - horizon + 1 = 58
    # Predictions for target tau == t_cut MUST be 100% invariant!
    poison_start = t_cut - horizon + 1
    Y_p[:, poison_start:] = 999.0

    # 1. Tabular features
    X1, _, s1, t1, _ = build_causal_panel_h(Y, lags=(1, 2, 7), windows=(3, 7), horizon=horizon, include_dow=True)
    X2, _, s2, t2, _ = build_causal_panel_h(Y_p, lags=(1, 2, 7), windows=(3, 7), horizon=horizon, include_dow=True)
    m = t1 <= t_cut
    assert np.allclose(X1[m], X2[m], atol=1e-7), "Tabular feature leak detected!"

    # 2. TSB hurdle
    o1 = fit_predict_tsb_hurdle(Y, t_tr_end=45, horizon=horizon, is_discrete=False)
    o2 = fit_predict_tsb_hurdle(Y_p, t_tr_end=45, horizon=horizon, is_discrete=False)
    assert np.allclose(o1["mu_marg"][:, :t_cut + 1], o2["mu_marg"][:, :t_cut + 1], atol=1e-9), "TSB leak!"
    assert np.allclose(o1["p_hat"][:, :t_cut + 1], o2["p_hat"][:, :t_cut + 1], atol=1e-9), "TSB p leak!"

    # 3. GBDT (fixed seed)
    g1 = fit_predict_gbdt_full(Y, t_tr_end=45, lags=(1, 2, 7), windows=(3, 7), horizon=horizon,
                               is_discrete=False, seed=42, fit_all_quantiles=False)
    g2 = fit_predict_gbdt_full(Y_p, t_tr_end=45, lags=(1, 2, 7), windows=(3, 7), horizon=horizon,
                               is_discrete=False, seed=42, fit_all_quantiles=False)
    assert np.allclose(g1["p_hat"][:, :t_cut + 1], g2["p_hat"][:, :t_cut + 1], atol=1e-7), "GBDT p leak!"
    assert np.allclose(g1["lmu"][:, :t_cut + 1], g2["lmu"][:, :t_cut + 1], atol=1e-7), "GBDT lmu leak!"

    # 4. PyTorch CUDA DLinear & PatchTST-tiny
    for arch in ("dlinear", "patchtst"):
        d1 = fit_predict_torch_hurdle(Y, t_tr_end=45, arch=arch, seq_len=14, horizon=horizon,
                                      is_discrete=False, epochs=2, batch_size=128, seed=42)
        d2 = fit_predict_torch_hurdle(Y_p, t_tr_end=45, arch=arch, seq_len=14, horizon=horizon,
                                      is_discrete=False, epochs=2, batch_size=128, seed=42)
        assert np.allclose(d1["p_hat"][:, :t_cut + 1], d2["p_hat"][:, :t_cut + 1], atol=1e-5), f"{arch} p leak!"
        assert np.allclose(d1["mu_marg"][:, :t_cut + 1], d2["mu_marg"][:, :t_cut + 1], atol=1e-5), f"{arch} mu leak!"
    print("[PASS] Future-poisoning zero-leakage test (Tabular + TSB + GBDT + DLinear + PatchTST, h=3)")


def test_theorem3_event_clock_bound():
    rng = np.random.default_rng(123)
    N, T_c, T_te, y_max = 10, 40, 200, 5
    # Severe distribution shift + 90% zero streaks on test!
    y_cal = ((rng.random((N, T_c)) < 0.5) * rng.integers(1, y_max + 1, size=(N, T_c))).astype(np.float64)
    y_te = ((rng.random((N, T_te)) < 0.12) * rng.integers(1, y_max + 1, size=(N, T_te))).astype(np.float64)
    p_cal = np.full((N, T_c), 0.5)
    p_te = np.full((N, T_te), 0.12)
    fp_cal = rng.dirichlet(np.ones(y_max), size=(N, T_c)).astype(np.float32)
    fp_te = rng.dirichlet(np.ones(y_max), size=(N, T_te)).astype(np.float32)
    sc_cal = np_scores_discrete(p_cal, fp_cal, "w_zero")
    sc_te = np_scores_discrete(p_te, fp_te, "w_zero")
    alpha = 0.10
    gamma = 0.03
    _, traces = run_np_discrete_aci(y_cal, sc_cal, y_te, sc_te, alpha=alpha, gamma=gamma,
                                    event_clock=True, sequential_events=True)
    tr = traces[0]
    K = tr["n_events"]
    err = tr["emp_err_pos"]
    bound = (1.0 + gamma) / (gamma * K)
    assert abs(err - alpha) <= bound + 1e-12, f"Theorem 3 violated: |{err:.4f}-{alpha}| > {bound:.4f}"
    print(f"[PASS] Theorem 3 Event-Clock ACI telescoping bound: K={K}, emp_err={err:.4f}, |err-a|={abs(err-alpha):.4f} <= {bound:.4f}")


if __name__ == "__main__":
    test_sorted_buffer()
    test_lognormal_superlevel_exact()
    test_future_poisoning_zero_leakage()
    test_theorem3_event_clock_bound()
    print("ALL UNIT TESTS PASSED.")
