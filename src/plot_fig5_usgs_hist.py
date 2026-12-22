"""Generate Fig. 5 (Appendix): Dual-panel USGSQuakes dense-grid cluster bootstrap
histograms (B=1,000, 3-seed GBDT, step 0.005):
(a) Unstratified NP-Hurdle-W0-Env minus TwoStage-Naive-Half (3.6)
(b) Stratified NP-pi0-Hurdle-W0-Env minus TwoStage-Naive-Half (Round 6 item 4.1)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"d:\谷歌\反重力\第五篇"
NPZ_U = os.path.join(ROOT, "results_rev4", "usgs_naive_half_draws.npz")
NPZ_S = os.path.join(ROOT, "results_rev6", "r41_usgs_strat_nh_draws.npz")
OUT_P = os.path.join(ROOT, "results_phase2")
FIG_P = os.path.join(ROOT, "paper", "figs")

plt.rcParams.update({
    "font.size": 10.2, "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})


def main():
    du = np.load(NPZ_U)
    dw_u = du["dw_dense"]
    pt_u = float(du["pt_dense"])
    lo_u, hi_u = float(du["d_lo"]), float(du["d_hi"])

    ds = np.load(NPZ_S)
    dw_s = ds["dw_all"]
    br_s = ds["b_br"].astype(bool)
    pt_s = float(ds["pt"])
    lo_sa, hi_sa = float(np.quantile(dw_s, 0.025)), float(np.quantile(dw_s, 0.975))
    lo_sb, hi_sb = float(np.quantile(dw_s[br_s], 0.025)), float(np.quantile(dw_s[br_s], 0.975))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.65))
    ax = axes[0]
    ax.hist(dw_u, bins=40, color="#386cb0", edgecolor="white", linewidth=0.4, alpha=0.88)
    ax.axvline(pt_u, color="#005a32", linewidth=2.0, label=f"Point est. = {pt_u:+.3f}")
    ax.axvline(lo_u, color="#d95f02", linewidth=1.6, linestyle="--", label=f"95% CI [{lo_u:+.3f}, {hi_u:+.3f}]")
    ax.axvline(hi_u, color="#d95f02", linewidth=1.6, linestyle="--")
    ax.axvline(0.0, color="#222222", linewidth=1.0, linestyle=":")
    ax.set_xlabel(r"$\Delta W_{\mathrm{Zero}}$ (global NP $-$ Naive-Half)")
    ax.set_ylabel("Bootstrap count (B = 1,000)")
    ax.set_title(r"(a) Unstratified NP vs. Naive-Half (dense grid)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.6)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    ax.hist(dw_s[br_s], bins=40, color="#386cb0", edgecolor="white", linewidth=0.4, alpha=0.88, label=f"Bracketed (n={br_s.sum()})")
    if (~br_s).any():
        ax.hist(dw_s[~br_s], bins=10, color="#d95f02", edgecolor="white", linewidth=0.4, alpha=0.85, label=f"Unbracketed (n={(~br_s).sum()})")
    ax.axvline(pt_s, color="#005a32", linewidth=2.0, label=f"Point est. = {pt_s:+.3f}")
    ax.axvline(lo_sa, color="#d95f02", linewidth=1.5, linestyle="--", label=f"All CI [{lo_sa:+.3f}, {hi_sa:+.3f}]")
    ax.axvline(hi_sa, color="#d95f02", linewidth=1.5, linestyle="--")
    ax.axvline(lo_sb, color="#7570b3", linewidth=1.4, linestyle="-.", label=f"Br.-only [{lo_sb:+.3f}, {hi_sb:+.3f}]")
    ax.axvline(hi_sb, color="#7570b3", linewidth=1.4, linestyle="-.")
    ax.axvline(0.0, color="#222222", linewidth=1.0, linestyle=":")
    ax.set_xlabel(r"$\Delta W_{\mathrm{Zero}}$ (NP-$\pi_0$ $-$ Naive-Half)")
    ax.set_title(r"(b) Stratified NP-$\pi_0$ vs. Naive-Half (dense grid)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    for base in (OUT_P, FIG_P):
        fig.savefig(os.path.join(base, "fig5_usgs_bootstrap_hist.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(base, "fig5_usgs_bootstrap_hist.png"), dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved dual-panel fig5 (unstrat [{lo_u:+.3f},{hi_u:+.3f}], strat all [{lo_sa:+.3f},{hi_sa:+.3f}], br-only [{lo_sb:+.3f},{hi_sb:+.3f}])")


if __name__ == "__main__":
    main()
