"""Generate Round 2 publication-ready vector PDF + PNG figures for Neurocomputing.
Fixes N7 & Minor #5/#8:
- pdf.fonttype = 42 + ps.fonttype = 42 + pure mathtext (cleanly embedded fonts).
- Fig. 1: Diagnostic Cov_+ across pi0 strata (with Prop. 1 bound, fair baselines added).
- Fig. 2: Updated Pareto frontiers using FAIR Cov_+ baselines (from results_rev2)
          and DAYTIME-ONLY slice for simulated SolarHourly.
- Fig. 3: Explicit "Oracle" label in suptitle/titles + renamed BinaryGate -> TwoStage-Naive.
- Fig. 4: Left panel updated to compare NP-Hurdle-W_0-Env vs. FAIR baseline
          PosOnly-pi0-LogCQR across GBDT/DLinear/PatchTST (daytime SolarHourly);
          Right panel shows EC-ACI vs Cal-Clock sensitivity with clean math labels.
"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"d:\谷歌\反重力\第五篇"
P2 = os.path.join(ROOT, "results_phase2")
R2 = os.path.join(ROOT, "results_rev2")
OUT = os.path.join(ROOT, "results_phase2")

plt.rcParams.update({
    "font.size": 10.8,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 9.6,
    "legend.fontsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 240,
})


def save_both(fig, stem: str):
    pdf = os.path.join(OUT, f"{stem}.pdf")
    png = os.path.join(OUT, f"{stem}.png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {pdf} & .png")


def ds_label(dname: str, day: bool = False) -> str:
    if dname == "SolarHourly":
        return "SolarHourly (sim., day)" if day else "SolarHourly (sim.)"
    return dname


def plot_fig1_collapse():
    sp_p2 = os.path.join(P2, "main_stratified.csv")
    sp_r1 = os.path.join(ROOT, "results_rev1", "fair_main_stratified.csv")
    if not os.path.exists(sp_p2):
        return
    d2 = pd.read_csv(sp_p2)
    d2 = d2[(d2["backbone"] == "GBDT") & (d2["horizon"] == 1) & (d2["alpha_nom"].between(0.099, 0.101))]
    d1 = pd.read_csv(sp_r1) if os.path.exists(sp_r1) else pd.DataFrame()
    if len(d1):
        d1 = d1[d1["backbone"] == "GBDT"]

    datasets = ["CarParts", "M5", "USGSQuakes", "SolarHourly", "RainDaily"]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.65 * len(datasets), 3.95), sharey=True, squeeze=False)
    order = ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"]
    mids = [0.15, 0.45, 0.70, 0.85, 0.95]

    styles = [
        ("p2", "PerSeries-SplitCP-1S", "#7f8c8d", "o", "--", "SplitCP-1S (marg.)"),
        ("p2", "MondrianPi0-LogCQR", "#e6ab02", "^", ":", r"Mond.-$\pi_0$ LogCQR (marg.)"),
        ("p2", "PerSeries-AgACI-1S", "#7570b3", "D", "--", "AgACI (cal. clock)"),
        ("r1", "PosOnly-Pi0-SplitCP", "#386cb0", "s", "-.", r"PosOnly-$\pi_0$-SplitCP"),
        ("r1", "PosOnly-Pi0-LogCQR", "#d95f02", "v", "-.", r"PosOnly-$\pi_0$-LogCQR"),
        ("p2", "NP-HurdlePi0-ACI-Env", "#005a32", "*", "-", r"NP-$\pi_0$-EC-ACI-Stab (Env)"),
    ]
    th_x = np.linspace(0.0, 0.98, 200)
    th_y = np.maximum(0.0, 1.0 - 0.10 / np.maximum(1.0 - th_x, 1e-6))

    for j, dname in enumerate(datasets):
        ax = axes[0, j]
        ax.plot(th_x, th_y, "k:", linewidth=1.8, label="Prop. 1 lower bound")
        ax.axhline(0.90, color="#2c3e50", linestyle="--", linewidth=1.0, alpha=0.65)
        is_single = (dname == "SolarHourly")
        for m_i, (src, meth, col, mk, ls, lbl) in enumerate(styles):
            df_u = d2 if src == "p2" else d1
            if len(df_u) == 0:
                continue
            sub = df_u[(df_u["dataset"] == dname) & (df_u["method"] == meth)]
            sm = sub.groupby("stratum")["cov_pos"].agg(["mean", "std"])
            xs, ys, es = [], [], []
            dodge = (m_i - (len(styles) - 1) / 2.0) * 0.036 if is_single else 0.0
            for s, xm in zip(order, mids):
                if s in sm.index and pd.notna(sm.loc[s, "mean"]):
                    xs.append(xm + dodge)
                    ys.append(float(sm.loc[s, "mean"]))
                    es.append(float(sm.loc[s, "std"]) if pd.notna(sm.loc[s, "std"]) else 0.0)
            if xs:
                ax.errorbar(xs, ys, yerr=es if max(es) > 0.003 else None, color=col, marker=mk,
                            linestyle=("none" if is_single else ls), linewidth=1.8,
                            markersize=(7.8 if is_single else 6.0), capsize=2.4, label=lbl)
        if is_single:
            ax.text(0.52, 0.05, r"All 137 series in $\hat{\pi}_0 \in [0.3,0.6)$" + "\n(horizontally dodged)",
                    ha="center", va="bottom", fontsize=8.1, color="#333333",
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#bbbbbb", alpha=0.90))
        ax.set_title(ds_label(dname))
        ax.set_xlabel(r"Observed $\hat{\pi}_0$ bin (Train+Cal)")
        if j == 0:
            ax.set_ylabel(r"$\mathrm{Cov}_+ = \mathbb{P}(Y \in C \mid Y > 0)$")
        ax.set_xlim(0.05, 1.0)
        ax.set_ylim(-0.04, 1.06)
        ax.grid(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, fontsize=9.5)
    plt.tight_layout()
    save_both(fig, "fig1_phase2_collapse_and_fix")


def plot_fig2_pareto_fair():
    fp_g = os.path.join(ROOT, "results_rev6", "n1_gbdt_dense_sweep.csv")
    if os.path.exists(fp_g):
        df = pd.read_csv(fp_g)
    else:
        fp = os.path.join(R2, "li2026_opt_and_secondary.csv")
        fp_s = os.path.join(ROOT, "results_rev3", "m1_stratified_np_main.csv")
        if not os.path.exists(fp):
            return
        df = pd.read_csv(fp)
        df = df[df["backbone"] == "GBDT"]
        if os.path.exists(fp_s):
            ds_ = pd.read_csv(fp_s)
            ds_ = ds_[(ds_["backbone"] == "GBDT") & (ds_["method"] == "NP-Pi0-Hurdle-Wz-Env")]
            df = pd.concat([df, ds_], ignore_index=True)
    agg = df.groupby(["dataset", "method", "alpha_nom"], as_index=False)[["cov_pos", "w_zero", "far_zero"]].mean()
    datasets = ["CarParts", "M5", "USGSQuakes", "SolarHourly", "RainDaily"]
    fig, axes = plt.subplots(2, len(datasets), figsize=(3.65 * len(datasets), 6.6), squeeze=False)
    curves = [
        ("PerSeries-SplitCP-1S", "#7f8c8d", "o", "--", "SplitCP-1S (marg.)"),
        ("PosOnly-Pi0-SplitCP", "#386cb0", "s", "-.", r"PosOnly-$\pi_0$-SplitCP"),
        ("PosOnly-Pi0-LogCQR", "#e6ab02", "^", "-.", r"PosOnly-$\pi_0$-LogCQR"),
        ("Li2026-Opt-Abs", "#984ea3", "v", ":", "Li2026-Opt-Abs"),
        ("Li2026-Opt-LogCQR", "#d95f02", "D", ":", "Li2026-Opt-LogCQR"),
        ("TwoStage-Naive-Half", "#e7298a", "<", ":", "TwoStage-Naive-Half"),
        ("PureDensity-Pi0", "#4daf4a", "x", ":", r"PureDensity-$\pi_0$ ($f_+$)"),
        ("NP-Pi0-Hurdle-Wz-Env", "#005a32", "h", "-", r"NP-$\pi_0$-Hurdle-$W_0$-Env (primary)"),
        ("NP-Hurdle-Wz-Env", "#2ca25f", "+", "--", r"NP-Hurdle-$W_0$-Env (global ref.)"),
    ]
    for j, dname in enumerate(datasets):
        sub = agg[agg["dataset"] == dname]
        for r_i, (metric, yl) in enumerate([("w_zero", r"$W_{\mathrm{Zero}}$ (lower better)"), ("far_zero", r"$\mathrm{FAR}_{\mathrm{Zero}}$ (lower better)")]):
            ax = axes[r_i, j]
            for m_i, (meth, col, mk, ls, lbl) in enumerate(curves):
                d = sub[sub["method"] == meth].sort_values("cov_pos")
                if len(d) >= 2:
                    yv = d[metric].to_numpy(dtype=float)
                    if metric == "far_zero":
                        yv = yv + np.where(yv > 0.995, (m_i - 4.0) * 0.0035, 0.0)
                    ax.plot(d["cov_pos"], yv, color=col, marker=mk, linestyle=ls, linewidth=1.7, markersize=4.1, markevery=max(1, len(d) // 10), alpha=0.92, label=lbl)
            ax.axvline(0.90, color="k", linestyle=":", linewidth=1.1, alpha=0.65)
            if r_i == 0:
                ax.set_title(ds_label(dname, day=True))
                ax.margins(y=0.10)
            else:
                ax.set_xlabel(r"$\mathrm{Cov}_+ = \mathbb{P}(Y \in C \mid Y > 0)$")
                ax.set_ylim(-0.04, 1.09)
            if j == 0:
                ax.set_ylabel(yl)
            ax.set_xlim(0.50, 1.015)
            ax.grid(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=5, frameon=False, fontsize=8.8)
    plt.tight_layout()
    save_both(fig, "fig2_phase2_pareto_matched")


def plot_fig3_oracle_map():
    pg_path = os.path.join(P2, "phase_transition_grid.csv")
    if not os.path.exists(pg_path):
        return
    pg = pd.read_csv(pg_path)
    piv_scp = pg.pivot(index="pi0_target", columns="auc_target", values="wzero_red_vs_scp_pct")
    piv_fp = pg.pivot(index="pi0_target", columns="auc_target", values="wzero_red_vs_fp_pct")
    piv_f = pg.pivot(index="pi0_target", columns="auc_target", values="bg_far_zero")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))
    panels = [
        (axes[0], piv_scp, "YlGn", r"Oracle: $W_{\mathrm{Zero}}$ red. vs. SplitCP (%)", "{:.0f}%", 0, 92, 60),
        (axes[1], piv_fp, "YlGn", r"Oracle: $W_{\mathrm{Zero}}$ red. vs. PureDensity $f_+$ (%)", "{:.0f}%", 0, 92, 60),
        (axes[2], piv_f, "RdYlGn_r", r"Oracle: $\mathrm{FAR}_{\mathrm{Zero}}$ (two-stage gate)", "{:.2f}", 0.05, 1.0, 0.78),
    ]
    for ax, piv, cmap, title, fmt, vmin, vmax, white_thr in panels:
        arr = piv.to_numpy()
        im = ax.imshow(arr, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{c:.2f}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{r:.2f}" for r in piv.index])
        ax.set_xlabel("Occurrence ROC-AUC")
        ax.set_ylabel(r"True zero rate ($\pi_0$)")
        ax.set_title(title, fontsize=10.8)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                v = arr[i, j]
                if "%" in fmt and abs(v) < 0.5:
                    v = 0.0
                tc = "white" if v > white_thr else "#111111"
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.0, color=tc, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    aucs_grid = np.asarray(piv_scp.columns, dtype=float)
    pi0s_grid = np.asarray(piv_scp.index, dtype=float)
    def to_xy(auc_v, pi0_v):
        return (
            float(np.interp(auc_v, aucs_grid, np.arange(len(aucs_grid)))),
            float(np.interp(pi0_v, pi0s_grid, np.arange(len(pi0s_grid)))),
        )
    label_data_pos = {
        "CarParts": (0.85, 3.48, "center"),
        "M5": (3.40, 1.48, "left"),
        "M5 h=14": (2.20, 1.48, "right"),
        "RainDaily": (3.45, 2.48, "center"),
        "RainDaily h=7": (1.80, 2.48, "right"),
        "USGSQuakes": (3.30, 3.48, "left"),
        "USGSQuakes h=7": (3.30, 4.48, "left"),
        "Solar(sim.)": (6.25, 2.48, "right"),
        "Solar(day)": (5.55, 0.48, "right"),
    }
    overlay_pts = []
    mm_p = os.path.join(P2, "main_meta.json")
    if os.path.exists(mm_p):
        mm = json.load(open(mm_p, "r", encoding="utf-8"))
        for m in mm:
            if m["backbone"] == "GBDT" and m["seed"] == 42 and m["horizon"] == 1:
                lbl = "Solar(sim.)" if m["dataset"] == "SolarHourly" else m["dataset"]
                overlay_pts.append((lbl, m["occ_roc_auc"], m["test_zero_rate"], "#111111"))
                if pd.notna(m.get("day_roc_auc")):
                    overlay_pts.append(("Solar(day)", m["day_roc_auc"], 0.302, "#c0392b"))
    hm_p = os.path.join(P2, "horizon_meta.json")
    if os.path.exists(hm_p):
        hm = json.load(open(hm_p, "r", encoding="utf-8"))
        for m in hm:
            lbl_h = f"{m['dataset']} h={m['horizon']}"
            if lbl_h in label_data_pos:
                overlay_pts.append((lbl_h, m["occ_roc_auc"], m["test_zero_rate"], "#1f618d"))
    for ax in axes:
        for lbl, au, p0, col in overlay_pts:
            p0_c = min(max(p0, float(pi0s_grid.min())), float(pi0s_grid.max()))
            au_c = min(max(au, float(aucs_grid.min())), float(aucs_grid.max()))
            x, y = to_xy(au_c, p0_c)
            tx, ty, ha = label_data_pos.get(lbl, (x - 0.3, y + 0.45, "right"))
            ax.scatter([x], [y], s=42, c=col, edgecolors="white", linewidths=0.9, zorder=5)
            ax.annotate(
                lbl, (x, y), xytext=(tx, ty), textcoords="data",
                fontsize=6.5, ha=ha, va="center", color="#111111",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.65, alpha=0.94),
                arrowprops=dict(arrowstyle="-", color=col, lw=0.75, shrinkA=0, shrinkB=2.5),
                zorder=6,
            )
    plt.tight_layout()
    save_both(fig, "fig3_phase2_phase_transition")


def plot_fig4_fair_gain_and_ablation():
    fp_g = os.path.join(ROOT, "results_rev6", "n1_gbdt_dense_sweep.csv")
    fp_n = os.path.join(ROOT, "results_rev6", "n1_neural_dense_sweep.csv")
    ab_path = os.path.join(P2, "ablation_event_clock.csv")
    if os.path.exists(fp_g) and os.path.exists(fp_n):
        cols = ["dataset", "backbone", "seed", "method", "alpha_nom", "cov_pos", "w_zero", "far_zero"]
        df = pd.concat([pd.read_csv(fp_g)[cols], pd.read_csv(fp_n)[cols]], ignore_index=True)
    else:
        fp = os.path.join(R2, "li2026_opt_and_secondary.csv")
        if not os.path.exists(fp):
            return
        df = pd.read_csv(fp)
        m1g = pd.read_csv(os.path.join(ROOT, "results_rev3", "m1_stratified_np_main.csv"))
        m1n = pd.read_csv(os.path.join(ROOT, "results_rev4", "r1a_neural_strat_sweep.csv"))
        df = pd.concat([df, m1g[m1g["method"] == "NP-Pi0-Hurdle-Wz-Env"], m1n], ignore_index=True)
    datasets = ["CarParts", "M5", "USGSQuakes", "SolarHourly", "RainDaily"]
    backbones = ["GBDT", "DLinear", "PatchTST"]
    b_cols = {"GBDT": "#1b9e77", "DLinear": "#386cb0", "PatchTST": "#d95f02"}

    def interp_wz(sub_df):
        s = sub_df.groupby("alpha_nom", as_index=False)[["cov_pos", "w_zero"]].mean().sort_values("alpha_nom").reset_index(drop=True)
        cp = s["cov_pos"].to_numpy(dtype=float)
        best = None
        for i in range(len(s) - 1):
            c0, c1 = cp[i], cp[i + 1]
            if (c0 <= 0.90 <= c1) or (c1 <= 0.90 <= c0):
                t = 0.0 if abs(c1 - c0) < 1e-12 else (0.90 - c0) / (c1 - c0)
                wv = float((1.0 - t) * s.loc[i, "w_zero"] + t * s.loc[i + 1, "w_zero"])
                if best is None or wv < best:
                    best = wv
        return best if best is not None else np.nan

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))
    ax = axes[0]
    x = np.arange(len(datasets))
    bw = 0.24
    for k, bb in enumerate(backbones):
        vals = []
        for ds in datasets:
            wo = interp_wz(df[(df["dataset"] == ds) & (df["backbone"] == bb) & (df["method"] == "NP-Pi0-Hurdle-Wz-Env")])
            wb = interp_wz(df[(df["dataset"] == ds) & (df["backbone"] == bb) & (df["method"] == "PosOnly-Pi0-LogCQR")])
            vals.append(100.0 * (1.0 - wo / wb) if (np.isfinite(wo) and np.isfinite(wb) and wb > 0) else np.nan)
        ax.bar(x + (k - 1.0) * bw, vals, width=bw, color=b_cols[bb],
               edgecolor="white", linewidth=0.7, label=bb, alpha=0.92)
    ax.axhline(0.0, color="k", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([ds_label(d, day=True) for d in datasets], rotation=15)
    ax.set_ylabel(r"$W_{\mathrm{Zero}}$ red. vs. PosOnly-$\pi_0$-LogCQR (%)")
    ax.set_title(r"NP-$\pi_0$-Hurdle-$W_0$-Env vs. PosOnly-$\pi_0$-LogCQR ($\mathrm{Cov}_+ = 0.90$)")
    ax.grid(True, axis="y")
    ax.legend(frameon=False, fontsize=9.2)

    ax = axes[1]
    if os.path.exists(ab_path):
        ab = pd.read_csv(ab_path)
        variants = ["static", "cal_clock_g0.02", "cal_clock_g0.05", "ev_clock_g0.005_b500",
                    "ev_clock_g0.01_b500", "ev_clock_g0.02_b500", "ev_clock_g0.05_b500"]
        vlbls = ["Static", r"Cal $\gamma$=0.02", r"Cal $\gamma$=0.05", r"EC $\gamma$=0.005", r"EC $\gamma$=0.01", r"EC $\gamma$=0.02", r"EC $\gamma$=0.05"]
        cases = [
            ("CarParts", "[0,0.3)", "#d95f02", "o", r"CarParts $\hat{\pi}_0 \in [0,0.3)$"),
            ("M5", "[0.9,1.0]", "#1b9e77", "s", r"M5 $\hat{\pi}_0 \in [0.9,1.0]$"),
            ("USGSQuakes", "[0.9,1.0]", "#7570b3", "D", r"USGSQuakes $\hat{\pi}_0 \in [0.9,1.0]$"),
            ("RainDaily", "[0.9,1.0]", "#386cb0", "^", r"RainDaily $\hat{\pi}_0 \in [0.9,1.0]$"),
        ]
        xv = np.arange(len(variants))
        for ds, st, col, mk, lbl in cases:
            sub = ab[(ab["dataset"] == ds) & (ab["stratum"] == st)].set_index("variant")
            ys = [float(sub.loc[v, "cov_pos"]) if v in sub.index else np.nan for v in variants]
            ax.plot(xv, ys, color=col, marker=mk, linewidth=1.9, markersize=6.4, label=lbl)
        ax.axhline(0.90, color="k", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xticks(xv)
        ax.set_xticklabels(vlbls, rotation=22, fontsize=9.0)
        ax.set_ylabel(r"$\mathrm{Cov}_+ = \mathbb{P}(Y \in C \mid Y > 0)$")
        ax.set_title("EC-ACI-Stab vs. Calendar-Clock ACI")
        ax.set_ylim(-0.02, 1.03)
        ax.grid(True)
        ax.legend(frameon=False, fontsize=8.8, loc="lower right")
    plt.tight_layout()
    save_both(fig, "fig4_phase2_model_agnostic_and_ablation")


if __name__ == "__main__":
    plot_fig1_collapse()
    plot_fig2_pareto_fair()
    plot_fig3_oracle_map()
    plot_fig4_fair_gain_and_ablation()
    print("ALL ROUND 2 FIGURES GENERATED.")
