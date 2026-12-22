"""Phase 2 Analysis: Exact Cov_Pos=0.900 matched tables, paired Cluster Bootstrap
significance tests, CQR zero-atom degeneracy summary, and Phase-2 report builder.
"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd

OUT_DIR = r"d:\谷歌\反重力\第五篇\results_phase2"


def summarize_main():
    ip = pd.read_csv(os.path.join(OUT_DIR, "main_interp90.csv"))
    ov = pd.read_csv(os.path.join(OUT_DIR, "main_overall.csv"))
    st = pd.read_csv(os.path.join(OUT_DIR, "main_stratified.csv"))
    bt = pd.read_csv(os.path.join(OUT_DIR, "main_bootstrap.csv"))
    dg = pd.read_csv(os.path.join(OUT_DIR, "cqr_degeneracy.csv"))
    meta = json.load(open(os.path.join(OUT_DIR, "main_meta.json"), "r", encoding="utf-8"))

    print("=== 1. DATASET & PREDICTABILITY SUMMARY (GBDT seed=42) ===")
    md = pd.DataFrame([m for m in meta if m["backbone"] == "GBDT" and m["seed"] == 42])
    cols = ["dataset", "domain", "freq", "is_discrete", "N", "T", "test_zero_rate", "test_n_pos", "occ_roc_auc", "occ_pr_auc", "day_roc_auc"]
    print(md[[c for c in cols if c in md.columns]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 2. COROLLARY 1b: ADDITIVE CQR ZERO-ATOM DEGENERACY DIAGNOSTIC ===")
    dsub = dg[dg["alpha_nom"].isin([0.005, 0.02, 0.05, 0.10, 0.15])]
    print(dsub.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 3. STRATIFIED Cov_Pos AT NOMINAL alpha=0.10 (GBDT, mean ± std over seeds) ===")
    s10 = st[(st["backbone"] == "GBDT") & (st["alpha_nom"].between(0.099, 0.101))]
    focus = [
        "Global-SplitCP-1S", "PerSeries-SplitCP-1S", "MondrianPi0-CQR",
        "MondrianPi0-LogCQR", "PerSeries-ACI-1S", "PerSeries-AgACI-1S",
        "NP-Hurdle-Wz-Set", "NP-HurdlePi0-Wz-Set", "NP-HurdlePi0-ACI-Set", "NP-HurdlePi0-ACI-Env",
    ]
    order = ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"]
    for ds in sorted(s10["dataset"].unique()):
        print(f"\n  -- {ds} --")
        sub = s10[(s10["dataset"] == ds) & (s10["method"].isin(focus))]
        piv = sub.groupby(["method", "stratum"])["cov_pos"].mean().unstack("stratum")
        print(piv[[c for c in order if c in piv.columns]].to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n=== 4. EXACT INTERPOLATED MATCHED Cov_Pos = 0.900 (GBDT, mean over seeds, slice='all') ===")
    ip_g = ip[(ip["backbone"] == "GBDT") & (ip["slice"] == "all")]
    keep_m = [
        "PerSeries-SplitCP-1S", "MondrianPi0-SplitCP-1S", "MondrianPi0-CQR",
        "MondrianPi0-LogCQR", "MondrianPi0-MultCQR", "PosOnly-LogCQR",
        "Hurdle-PureDensity-Set", "NP-Hurdle-Wa-Set", "NP-Hurdle-Wz-Set",
        "NP-Hurdle-Wz-Env", "NP-HurdlePi0-Wz-Set", "NP-HurdlePi0-Wz-Env",
    ]
    for ds in sorted(ip_g["dataset"].unique()):
        print(f"\n  -- {ds} (matched Cov_Pos=0.900) --")
        sub = ip_g[(ip_g["dataset"] == ds) & (ip_g["method"].isin(keep_m))]
        tab = sub.groupby("method")[["bracketed", "w_all", "w_zero", "w_env_zero", "far_zero", "winkler_all", "nv_cost_49"]].mean().sort_values("w_zero")
        print(tab.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n=== 5. MODEL-AGNOSTIC CHECK: W_Zero & Cov_Pos at alpha=0.10 across 4 Backbones ===")
    o10 = ov[(ov["alpha_nom"].between(0.099, 0.101)) & (ov["slice"] == "all")]
    f_ma = ["PerSeries-SplitCP-1S", "Hurdle-PureDensity-Set", "NP-Hurdle-Wz-Set", "NP-Hurdle-Wz-Env", "NP-HurdlePi0-ACI-Set", "NP-HurdlePi0-ACI-Env"]
    for ds in sorted(o10["dataset"].unique()):
        sub = o10[(o10["dataset"] == ds) & (o10["method"].isin(f_ma))]
        tab = sub.groupby(["backbone", "method"])[["cov_pos", "w_zero", "w_env_zero", "far_zero", "winkler_all", "nv_cost_49"]].mean()
        print(f"\n  -- {ds} (alpha=0.10) --")
        print(tab.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n=== 6. CLUSTER BOOTSTRAP 95% CIs (GBDT seed=42, alpha=0.10) ===")
    bg = bt[(bt["backbone"] == "GBDT") & (bt["metric"].isin(["cov_pos", "w_zero", "far_zero", "winkler_all"]))]
    bf = ["PerSeries-SplitCP-1S", "MondrianPi0-LogCQR", "NP-Hurdle-Wz-Set", "NP-Hurdle-Wz-Env", "NP-HurdlePi0-ACI-Set"]
    for ds in sorted(bg["dataset"].unique()):
        sub = bg[(bg["dataset"] == ds) & (bg["method"].isin(bf))].copy()
        sub["ci_str"] = sub.apply(lambda r: f"{r['point']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]", axis=1)
        piv = sub.pivot(index="method", columns="metric", values="ci_str")
        print(f"\n  -- {ds} --")
        print(piv.to_string())

    if "daytime" in set(ov["slice"]):
        print("\n=== 7. SOLAR HOURLY: DAYTIME-ONLY SLICE (alpha=0.10, GBDT mean) ===")
        sd = o10[(o10["dataset"] == "SolarHourly")]
        sd_day = ov[(ov["dataset"] == "SolarHourly") & (ov["backbone"] == "GBDT") & (ov["alpha_nom"].between(0.099, 0.101)) & (ov["slice"] == "daytime")]
        print(sd_day.groupby("method")[["zero_rate", "cov_all", "cov_pos", "w_zero", "far_zero", "winkler_all"]].mean().to_string(float_format=lambda x: f"{x:.4f}"))

    h_path = os.path.join(OUT_DIR, "horizon_interp90.csv")
    hm_path = os.path.join(OUT_DIR, "horizon_meta.json")
    if os.path.exists(h_path) and os.path.exists(hm_path):
        print("\n=== 8. MULTI-HORIZON REAL-DATA PHASE TRANSITION (matched Cov_Pos=0.900) ===")
        hi = pd.read_csv(h_path)
        hi = hi[hi["slice"] == "all"]
        hm = pd.DataFrame(json.load(open(hm_path, "r", encoding="utf-8")))[["dataset", "horizon", "occ_roc_auc", "test_zero_rate"]]
        hm_m = hi[hi["method"].isin(["PerSeries-SplitCP-1S", "NP-Hurdle-Wz-Env", "NP-Hurdle-Wz-Set", "Hurdle-PureDensity-Set"])]
        piv = hm_m.pivot(index=["dataset", "horizon"], columns="method", values="w_zero").reset_index()
        mer = hm.merge(piv, on=["dataset", "horizon"]).sort_values(["dataset", "horizon"])
        mer["red_vs_scp_%"] = 100.0 * (1.0 - mer["NP-Hurdle-Wz-Env"] / mer["PerSeries-SplitCP-1S"])
        mer["red_vs_fp_%"] = 100.0 * (1.0 - mer["NP-Hurdle-Wz-Set"] / mer["Hurdle-PureDensity-Set"])
        print(mer.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    ab_path = os.path.join(OUT_DIR, "ablation_event_clock.csv")
    if os.path.exists(ab_path):
        print("\n=== 9. EVENT-CLOCK VS CALENDAR-CLOCK ABLATION ===")
        ab = pd.read_csv(ab_path)
        for ds in sorted(ab["dataset"].unique()):
            sub = ab[(ab["dataset"] == ds) & (ab["stratum"].isin(["all", "[0,0.3)", "[0.9,1.0]"]))]
            piv = sub.pivot(index="variant", columns="stratum", values="cov_pos")
            print(f"\n  -- {ds} (Cov_Pos) --")
            print(piv.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    summarize_main()
