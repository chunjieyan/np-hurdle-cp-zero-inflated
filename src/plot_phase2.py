"""Generate publication-quality vector PDF + PNG figures (Revision 1: Neurocomputing).
Fixes all reviewer visual comments:
- Larger publication-grade fonts legible at single-column journal width.
- Proper Matplotlib mathtext symbols (no dropped Unicode glyphs in PDF export).
- Consistent notation: Cov_+, W_Zero, FAR_Zero, \hat{\pi}_0.
- Fig. 3 adds the middle panel (W_Zero reduction vs PureDensity f_+) so every
  cited number in the text appears directly in the figure.
- Removes descriptive "Hawkes" tag from USGSQuakes and marks SolarHourly as simulated.

Run with base conda python (matplotlib 3.10.6):
  C:\\Users\\22112\\anaconda3\\python.exe src\\plot_phase2.py
"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = r"d:\谷歌\反重力\第五篇\results_phase2"
plt.rcParams.update({
    "font.size": 11.0,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25,
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
    "savefig.dpi": 240,
})


def save_both(fig, stem: str):
    pdf = os.path.join(OUT_DIR, f"{stem}.pdf")
    png = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {pdf} & .png")


def ds_label(dname: str) -> str:
    return "SolarHourly (sim.)" if dname == "SolarHourly" else dname


def plot_fig1_collapse():
    sp_path = os.path.join(OUT_DIR, "main_stratified.csv")
    if not os.path.exists(sp_path):
        return
    df = pd.read_csv(sp_path)
    df = df[(df["backbone"] == "GBDT") & (df["horizon"] == 1) & (df["alpha_nom"].between(0.099, 0.101))]
    datasets = [d for d in ["CarParts", "M5", "USGSQuakes", "SolarHourly", "RainDaily"] if d in set(df["dataset"])]
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(3.6 * n_ds, 3.9), sharey=True, squeeze=False)
    order = ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"]
    mids = [0.15, 0.45, 0.70, 0.85, 0.95]

    styles = [
        ("PerSeries-SplitCP-1S", "#7f8c8d", "o", "--", "PerSeries SplitCP-1S"),
        ("MondrianPi0-CQR", "#d95f02", "s", "--", r"Mondrian-$\pi_0$ CQR"),
        ("MondrianPi0-LogCQR", "#e6ab02", "^", ":", r"Mondrian-$\pi_0$ LogCQR"),
        ("PerSeries-AgACI-1S", "#7570b3", "D", "--", "AgACI (Calendar-Clock)"),
        ("NP-HurdlePi0-Wz-Set", "#1b9e77", "P", "-", r"NP-Hurdle-$\pi_0$ (Static)"),
        ("NP-HurdlePi0-ACI-Set", "#005a32", "*", "-", r"NP-Hurdle-$\pi_0$ + EC-ACI"),
    ]
    th_x = np.linspace(0.0, 0.98, 200)
    th_y = np.maximum(0.0, 1.0 - 0.10 / np.maximum(1.0 - th_x, 1e-6))

    for j, dname in enumerate(datasets):
        ax = axes[0, j]
        ax.plot(th_x, th_y, "k:", linewidth=1.8, label="Prop. 1 lower bound")
        ax.axhline(0.90, color="#2c3e50", linestyle="--", linewidth=1.0, alpha=0.65)
        sub = df[df["dataset"] == dname]
        is_single_bin = sub["stratum"].nunique() == 1
        for m_i, (meth, col, mk, ls, lbl) in enumerate(styles):
            sm = sub[sub["method"] == meth].groupby("stratum")["cov_pos"].agg(["mean", "std"])
            xs, ys, es = [], [], []
            dodge = (m_i - (len(styles) - 1) / 2.0) * 0.036 if is_single_bin else 0.0
            for s, xm in zip(order, mids):
                if s in sm.index and pd.notna(sm.loc[s, "mean"]):
                    xs.append(xm + dodge)
                    ys.append(float(sm.loc[s, "mean"]))
                    es.append(float(sm.loc[s, "std"]) if pd.notna(sm.loc[s, "std"]) else 0.0)
            if xs:
                ax.errorbar(xs, ys, yerr=es if max(es) > 0.003 else None, color=col, marker=mk,
                            linestyle=("none" if is_single_bin else ls), linewidth=1.8,
                            markersize=(8.0 if is_single_bin else 6.2), capsize=2.5, label=lbl)
        if is_single_bin:
            ax.text(0.52, 0.05, r"All 137 series in $\hat{\pi}_0 \in [0.3,0.6)$" + "\n(horizontally dodged)",
                    ha="center", va="bottom", fontsize=8.3, color="#333333",
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#bbbbbb", alpha=0.90))
        ax.set_title(ds_label(dname))
        ax.set_xlabel(r"Observed $\hat{\pi}_0$ bin (Train+Cal)")
        if j == 0:
            ax.set_ylabel(r"$\mathrm{Cov}_+ = \mathbb{P}(Y \in C \mid Y > 0)$")
        ax.set_xlim(0.05, 1.0)
        ax.set_ylim(-0.04, 1.06)
        ax.grid(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, fontsize=9.8)
    plt.tight_layout()
    save_both(fig, "fig1_phase2_collapse_and_fix")


def plot_fig2_pareto():
    p = os.path.join(OUT_DIR, "main_overall.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    df = df[(df["backbone"] == "GBDT") & (df["horizon"] == 1) & (df["slice"] == "all")]
    agg = df.groupby(["dataset", "method", "alpha_nom"], as_index=False)[["cov_pos", "w_zero", "w_env_zero", "far_zero", "winkler_all"]].mean()
    datasets = [d for d in ["CarParts", "M5", "USGSQuakes", "SolarHourly", "RainDaily"] if d in set(agg["dataset"])]
    n_ds = len(datasets)
    fig, axes = plt.subplots(2, n_ds, figsize=(3.6 * n_ds, 6.6), squeeze=False)
    curves = [
        ("PerSeries-SplitCP-1S", "#7f8c8d", "o", "--", "SplitCP-1S"),
        ("MondrianPi0-CQR", "#d95f02", "s", "--", r"Mondrian-$\pi_0$ CQR"),
        ("MondrianPi0-LogCQR", "#e6ab02", "^", ":", r"Mondrian-$\pi_0$ LogCQR"),
        ("MondrianPi0-MultCQR", "#a6761d", "v", ":", r"Mondrian-$\pi_0$ MultCQR"),
        ("PosOnly-LogCQR", "#7570b3", "D", "-.", "PosOnly-LogCQR"),
        ("Hurdle-PureDensity-Set", "#386cb0", "x", ":", r"PureDensity ($f_+$ only)"),
        ("NP-Hurdle-Wz-Set", "#1b9e77", "P", "-", r"NP-Hurdle-$W_0$-Set"),
        ("NP-Hurdle-Wz-Env", "#005a32", "h", "--", r"NP-Hurdle-$W_0$-Env"),
    ]
    for j, dname in enumerate(datasets):
        sub = agg[agg["dataset"] == dname]
        for r_i, (metric, yl) in enumerate([("w_zero", r"$W_{\mathrm{Zero}}$ ($\downarrow$ better)"), ("far_zero", r"$\mathrm{FAR}_{\mathrm{Zero}}$ ($\downarrow$ better)")]):
            ax = axes[r_i, j]
            for m_i, (meth, col, mk, ls, lbl) in enumerate(curves):
                d = sub[sub["method"] == meth].sort_values("cov_pos")
                if len(d) >= 2:
                    yv = d[metric].to_numpy(dtype=float)
                    if metric == "far_zero":
                        yv = yv + np.where(yv > 0.995, (m_i - 3.5) * 0.004, 0.0)
                    ax.plot(d["cov_pos"], yv, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.2, alpha=0.92, label=lbl)
            ax.axvline(0.90, color="k", linestyle=":", linewidth=1.1, alpha=0.65)
            if r_i == 0:
                ax.set_title(ds_label(dname))
                ax.margins(y=0.10)
            else:
                ax.set_xlabel(r"$\mathrm{Cov}_+ = \mathbb{P}(Y \in C \mid Y > 0)$")
                ax.set_ylim(-0.04, 1.09)
            if j == 0:
                ax.set_ylabel(yl)
            ax.set_xlim(0.45, 1.015)
            ax.grid(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=False, fontsize=9.8)
    plt.tight_layout()
    save_both(fig, "fig2_phase2_pareto_matched")


def plot_fig3_tradeoff_map():
    pg_path = os.path.join(OUT_DIR, "phase_transition_grid.csv")
    if not os.path.exists(pg_path):
        return
    pg = pd.read_csv(pg_path)
    piv_scp = pg.pivot(index="pi0_target", columns="auc_target", values="wzero_red_vs_scp_pct")
    piv_fp = pg.pivot(index="pi0_target", columns="auc_target", values="wzero_red_vs_fp_pct")
    piv_f = pg.pivot(index="pi0_target", columns="auc_target", values="bg_far_zero")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    panels = [
        (axes[0], piv_scp, "YlGn", r"$W_{\mathrm{Zero}}$ red. vs. SplitCP (%)", "{:.0f}%", 0, 92, 60),
        (axes[1], piv_fp, "YlGn", r"$W_{\mathrm{Zero}}$ red. vs. PureDensity $f_+$ (%)", "{:.0f}%", 0, 92, 60),
        (axes[2], piv_f, "RdYlGn_r", r"$\mathrm{FAR}_{\mathrm{Zero}}$: BinaryGate ($\downarrow$)", "{:.2f}", 0.05, 1.0, 0.78),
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
        ax.set_title(title, fontsize=11.0)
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
    mm_p = os.path.join(OUT_DIR, "main_meta.json")
    if os.path.exists(mm_p):
        mm = json.load(open(mm_p, "r", encoding="utf-8"))
        for m in mm:
            if m["backbone"] == "GBDT" and m["seed"] == 42 and m["horizon"] == 1:
                lbl = "Solar(sim.)" if m["dataset"] == "SolarHourly" else m["dataset"]
                overlay_pts.append((lbl, m["occ_roc_auc"], m["test_zero_rate"], "#111111"))
                if pd.notna(m.get("day_roc_auc")):
                    overlay_pts.append(("Solar(day)", m["day_roc_auc"], 0.302, "#c0392b"))
    hm_p = os.path.join(OUT_DIR, "horizon_meta.json")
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


def plot_fig4_model_agnostic_and_ablation():
    ip_path = os.path.join(OUT_DIR, "main_interp90.csv")
    ab_path = os.path.join(OUT_DIR, "ablation_event_clock.csv")
    if not os.path.exists(ip_path):
        return
    ip = pd.read_csv(ip_path)
    ip = ip[ip["slice"] == "all"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    ax = axes[0]
    datasets = [d for d in ["CarParts", "M5", "USGSQuakes", "SolarHourly", "RainDaily"] if d in set(ip["dataset"])]
    backbones = [b for b in ["TSB", "GBDT", "DLinear", "PatchTST"] if b in set(ip["backbone"])]
    b_cols = {"TSB": "#7f8c8d", "GBDT": "#1b9e77", "DLinear": "#386cb0", "PatchTST": "#d95f02"}
    x = np.arange(len(datasets))
    bw = 0.19
    for k, bb in enumerate(backbones):
        vals = []
        for ds in datasets:
            s_ours = ip[(ip["dataset"] == ds) & (ip["backbone"] == bb) & (ip["method"] == "NP-Hurdle-Wz-Env")]["w_zero"].mean()
            s_base = ip[(ip["dataset"] == ds) & (ip["backbone"] == bb) & (ip["method"] == "PerSeries-SplitCP-1S")]["w_zero"].mean()
            vals.append(100.0 * (1.0 - s_ours / s_base) if (pd.notna(s_ours) and pd.notna(s_base) and s_base > 0) else np.nan)
        ax.bar(x + (k - (len(backbones) - 1) / 2.0) * bw, vals, width=bw, color=b_cols[bb],
               edgecolor="white", linewidth=0.7, label=bb, alpha=0.92)
    ax.axhline(0.0, color="k", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([ds_label(d) for d in datasets], rotation=16)
    ax.set_ylabel(r"$W_{\mathrm{Zero}}$ red. vs. SplitCP-1S at $\mathrm{Cov}_+ = 0.90$ (%)")
    ax.set_title("Model-Agnostic Efficiency Across 4 Backbones")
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
        ax.set_title("Ablation: Event-Clock vs. Calendar-Clock ACI")
        ax.set_ylim(-0.02, 1.03)
        ax.grid(True)
        ax.legend(frameon=False, fontsize=8.8, loc="lower right")
    else:
        ax.text(0.5, 0.5, "Ablation CSV pending", ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout()
    save_both(fig, "fig4_phase2_model_agnostic_and_ablation")


if __name__ == "__main__":
    plot_fig1_collapse()
    plot_fig2_pareto()
    plot_fig3_tradeoff_map()
    plot_fig4_model_agnostic_and_ablation()
    print("ALL REVISION 1 FIGURES GENERATED.")
