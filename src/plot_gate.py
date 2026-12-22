"""Plot decisive matched-Cov_Pos Pareto frontier curves from gate_test.py."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = r"d:\谷歌\反重力\第五篇\results_gate"
df_o = pd.read_csv(os.path.join(OUT_DIR, "gate_overall.csv"))
df_s = pd.read_csv(os.path.join(OUT_DIR, "gate_stratified.csv"))

datasets = list(df_o["dataset"].unique())
fig, axes = plt.subplots(len(datasets), 3, figsize=(16.5, 4.6 * len(datasets)), squeeze=False)

curves = [
    ("PerSeries-SplitCP-1S", "#95a5a6", "o", "--", "SplitCP-1S (α-sweep)"),
    ("GlobalCQR", "#e74c3c", "s", "--", "GlobalCQR (α-sweep)"),
    ("PerSeriesCQR", "#c0392b", "^", "-", "PerSeriesCQR (α-sweep)"),
    ("MondrianPi0-CQR", "#e67e22", "D", "-", "MondrianPi0-CQR (α-sweep)"),
    ("PosOnly-CQR", "#8e44ad", "v", ":", "PosOnly-CQR (α-sweep)"),
    ("Hurdle-PureDensity-Set", "#3498db", "x", ":", "Hurdle-Pure f+ (no p_hat)"),
    ("NP-Hurdle-Wz-Set", "#27ae60", "P", "-", "NP-Hurdle-Wz-Set (Ours)"),
    ("NP-HurdlePi0-Wz-Set", "#0e6251", "*", "-", "NP-HurdlePi0-Wz-Set (Ours)"),
    ("NP-Hurdle-Wz-Env", "#16a085", "h", "--", "NP-Hurdle-Wz-Env (Ours)"),
]

for row, dname in enumerate(datasets):
    sub_o = df_o[df_o["dataset"] == dname]
    sub_hi = df_s[(df_s["dataset"] == dname) & (df_s["stratum"] == "[0.9,1.0]")]

    # Panel 1: Overall Cov_Pos vs W_Zero (lower-right is BETTER!)
    ax = axes[row, 0]
    for m, c, mk, ls, lbl in curves:
        d = sub_o[sub_o["method"] == m].sort_values("cov_pos")
        if len(d):
            ax.plot(d["cov_pos"], d["w_zero"], color=c, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5, label=lbl)
    ax.axvline(0.90, color="k", linestyle=":", alpha=0.6)
    ax.set_title(f"{dname}: Overall Cov_Pos vs W_Zero (↓ better)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Cov_Pos = P(Y ∈ C | Y > 0)")
    ax.set_ylabel("Mean Width on Zero Days (W_Zero)")
    ax.set_xlim(0.45, 0.99)
    ax.grid(True, alpha=0.25)
    if row == 0:
        ax.legend(fontsize=7.0, loc="upper left")

    # Panel 2: Overall Cov_Pos vs FAR_Zero (lower-right is BETTER!)
    ax = axes[row, 1]
    for m, c, mk, ls, lbl in curves:
        d = sub_o[sub_o["method"] == m].sort_values("cov_pos")
        if len(d):
            ax.plot(d["cov_pos"], d["far_zero"], color=c, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5, label=lbl)
    ax.axvline(0.90, color="k", linestyle=":", alpha=0.6)
    ax.set_title(f"{dname}: Overall Cov_Pos vs FAR_Zero (↓ better)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Cov_Pos = P(Y ∈ C | Y > 0)")
    ax.set_ylabel("Zero-Day False Alarm Rate (FAR_Zero)")
    ax.set_xlim(0.45, 0.99)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.25)

    # Panel 3: High zero-rate [0.9, 1.0] Cov_Pos vs W_Zero
    ax = axes[row, 2]
    for m, c, mk, ls, lbl in curves:
        d = sub_hi[sub_hi["method"] == m].sort_values("cov_pos")
        if len(d):
            ax.plot(d["cov_pos"], d["w_zero"], color=c, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5, label=lbl)
    ax.axvline(0.90, color="k", linestyle=":", alpha=0.6)
    ax.set_title(f"{dname} [π₀ ≥ 0.9]: Cov_Pos vs W_Zero (↓ better)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Cov_Pos = P(Y ∈ C | Y > 0)")
    ax.set_ylabel("Mean Width on Zero Days (W_Zero)")
    ax.set_xlim(0.35, 0.99)
    ax.grid(True, alpha=0.25)

plt.tight_layout()
out = os.path.join(OUT_DIR, "fig_gate_pareto.png")
plt.savefig(out, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out)
