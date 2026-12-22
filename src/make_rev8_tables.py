"""Generate Round 8 updated Table E.22 (tab_rev7_env_baselines.tex) directly from results_rev8 CSVs."""
import os
import pandas as pd

ROOT = r"d:\谷歌\反重力\第五篇"
R8 = os.path.join(ROOT, "results_rev8")
TAB = os.path.join(ROOT, "paper", "tables")

M_LABELS = {
    "PosOnly-Pi0-SplitCP-1S": r"PosOnly-$\pi_0$-SplitCP-1S",
    "PosOnly-Pi0-LogCQR-1S": r"PosOnly-$\pi_0$-LogCQR-1S",
    "Li2026-Opt-LogCQR-Env": r"Li2026-Opt-LogCQR-Env",
    "Li2026-Opt-LogCQR-1S": r"Li2026-Opt-LogCQR-1S",
    "TwoStage-Naive-Half-Env": r"TwoStage-Naive-Half-Env",
    "TwoStage-Naive-Half-1S": r"TwoStage-Naive-Half-1S",
    "PureDensity-Pi0-Env": r"PureDensity-$\pi_0$-Env",
    "NP-Pi0-Hurdle-Wz-Env": r"\textbf{NP-$\pi_0$-Hurdle-$W_0$-Env}",
}
ORDER = list(M_LABELS.keys())


def fmt_ci(row):
    return f"{row['delta_wz']:+.3f} [{row['delta_wz_lo']:+.3f}, {row['delta_wz_hi']:+.3f}]"


def main():
    sg = pd.read_csv(os.path.join(R8, "n2a_env_baselines_ext_summary.csv"))
    sn = pd.read_csv(os.path.join(R8, "n2c_rain_neural_env_summary.csv"))
    bb = pd.read_csv(os.path.join(R8, "n2b_rain_env_bootstrap.csv"))

    # Print exact unrounded % reductions for verification
    for tag, df, ds, bk in [
        ("RainDaily GBDT", sg, "RainDaily", "GBDT"),
        ("SolarHourly GBDT", sg, "SolarHourly", "GBDT"),
        ("RainDaily DLinear", sn, "RainDaily", "DLinear"),
        ("RainDaily PatchTST", sn, "RainDaily", "PatchTST"),
    ]:
        sub = df[(df.dataset == ds) & (df.backbone == bk)].set_index("method")
        assert sub["bracketed"].all(), f"Unbracketed row in {tag}!"
        npw = sub.loc["NP-Pi0-Hurdle-Wz-Env", "w_zero"]
        pcts = [(m, 100.0 * (npw - sub.loc[m, "w_zero"]) / sub.loc[m, "w_zero"]) for m in ORDER[:-1]]
        lo_p = min(p for _, p in pcts)
        hi_p = max(p for _, p in pcts)
        print(f"{tag:20s} NP={npw:.4f} | vs baselines: {hi_p:+.1f}% to {lo_p:+.1f}% | strongest={pcts[1][0]} {pcts[1][1]:+.1f}%")

    # Top panel: GBDT RainDaily (with cluster/block CI) + SolarHourly (symmetric alpha<=0.35)
    top_rows = []
    for ds_label, ds in [("RainDaily", "RainDaily"), (r"SolarHourly$^{\dagger}$", "SolarHourly")]:
        sub = sg[(sg.dataset == ds) & (sg.backbone == "GBDT")].set_index("method")
        for idx, m in enumerate(ORDER):
            r = sub.loc[m]
            ds_cell = rf"\multirow{{8}}{{*}}{{{ds_label}}}" if idx == 0 else ""
            wz_str = rf"\textbf{{{r['w_zero']:.3f}}}" if m == "NP-Pi0-Hurdle-Wz-Env" else f"{r['w_zero']:.3f}"
            if ds == "RainDaily" and m != "NP-Pi0-Hurdle-Wz-Env":
                rc = bb[(bb.backbone == "GBDT") & (bb.boot_type == "cluster_3seed") & (bb.baseline == m)].iloc[0]
                rk = bb[(bb.backbone == "GBDT") & (bb.boot_type == "block_3seed") & (bb.baseline == m)].iloc[0]
                cl_str = fmt_ci(rc)
                bk_str = f"[{rk['delta_wz_lo']:+.3f}, {rk['delta_wz_hi']:+.3f}]"
            else:
                cl_str, bk_str = "---", "---"
            top_rows.append(
                f"{ds_cell} & {M_LABELS[m]} & {r['alpha_star']:.3f} & {wz_str} & {r['w_all']:.3f} & {r['far_zero']:.3f} & {r['nv_cost_49']:.3f} & {cl_str} & {bk_str} \\\\"
            )
        if ds == "RainDaily":
            top_rows.append(r"\midrule")

    # Bottom panel: RainDaily neural backbones (DLinear & PatchTST) side by side
    bot_rows = []
    sd = sn[(sn.dataset == "RainDaily") & (sn.backbone == "DLinear")].set_index("method")
    sp = sn[(sn.dataset == "RainDaily") & (sn.backbone == "PatchTST")].set_index("method")
    for m in ORDER:
        rd, rp = sd.loc[m], sp.loc[m]
        wd = rf"\textbf{{{rd['w_zero']:.3f}}}" if m == "NP-Pi0-Hurdle-Wz-Env" else f"{rd['w_zero']:.3f}"
        wp = rf"\textbf{{{rp['w_zero']:.3f}}}" if m == "NP-Pi0-Hurdle-Wz-Env" else f"{rp['w_zero']:.3f}"
        if m != "NP-Pi0-Hurdle-Wz-Env":
            dc = bb[(bb.backbone == "DLinear") & (bb.boot_type == "cluster_3seed") & (bb.baseline == m)].iloc[0]
            dk = bb[(bb.backbone == "DLinear") & (bb.boot_type == "block_3seed") & (bb.baseline == m)].iloc[0]
            pc = bb[(bb.backbone == "PatchTST") & (bb.boot_type == "cluster_3seed") & (bb.baseline == m)].iloc[0]
            pk = bb[(bb.backbone == "PatchTST") & (bb.boot_type == "block_3seed") & (bb.baseline == m)].iloc[0]
            d_ci = fmt_ci(dc) + f" / [{dk['delta_wz_lo']:+.3f}, {dk['delta_wz_hi']:+.3f}]"
            p_ci = fmt_ci(pc) + f" / [{pk['delta_wz_lo']:+.3f}, {pk['delta_wz_hi']:+.3f}]"
        else:
            d_ci, p_ci = "---", "---"
        bot_rows.append(
            f"{M_LABELS[m]} & {rd['alpha_star']:.3f} & {wd} & {d_ci} & {rp['alpha_star']:.3f} & {wp} & {p_ci} \\\\"
        )

    tex = r"""\begin{table}[htbp]
\centering
\caption{Equal-output ($[0, U]$ envelope / one-sided upper bound) comparison at matched $\mathrm{Cov}_+ = 0.900$ on the continuous benchmarks (3-seed mean; symmetric dense $\alpha$ grid up to $\alpha_{\mathrm{nom}} = 0.35$ for \emph{all} methods so every row strictly brackets $0.900$; $^{\dagger}$daytime-only simulated PV). \textsc{-Env} retains baseline upper endpoint $U$ with lower endpoint set to $0$ when active, while \textsc{-1S} calibrates strictly one-sided upper residuals ($Y \le U$). Top: \textsc{GBDT} on \textsc{RainDaily} (with paired 3-seed cluster and moving-block 95\% CIs for \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} minus each baseline, $B=1{,}000$, br.\ frac.\ $1.000$ for every row) and daytime \textsc{SolarHourly} (extending \textsc{TwoStage-Naive-Half-Env}/\textsc{-1S} past $0.15$ yields bracketed $\alpha^*=0.193/0.164$, $W_{\mathrm{Zero}}=0.174/0.203$; bootstrap CIs omitted for simulated \textsc{SolarHourly}, where all gaps are $-73.8\%$ to $-98.5\%$). Bottom: \textsc{RainDaily} neural backbones (\textsc{DLinear} and \textsc{PatchTST}, cluster $\Delta$ [95\% CI] / block [95\% CI], br.\ frac.\ $1.000$ for every row). \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} achieves the lowest $W_{\mathrm{Zero}}$ across all $28/28$ pairwise comparisons (all $32$ rows strictly bracketed;$-5.7\%$ to $-41.0\%$ on \textsc{RainDaily} \textsc{GBDT}, $-7.3\%$ to $-47.5\%$ \textsc{DLinear}, $-6.4\%$ to $-46.9\%$ \textsc{PatchTST}; $-73.8\%$ to $-98.5\%$ on simulated \textsc{SolarHourly}), and all $21/21$ \textsc{RainDaily} paired cluster and block 95\% CIs strictly exclude zero, confirming the advantage arises from odds-weighted scoring rather than \textsc{Env} vs.\ \textsc{Set} asymmetry.}
\label{tab:env_equal}
\scriptsize
\renewcommand{\arraystretch}{0.88}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
\multicolumn{9}{c}{\textit{Top: GBDT equal-output $[0, U]$ comparison (symmetric $\alpha_{\mathrm{nom}} \le 0.35$; all rows bracketed)}} \\
Dataset & Method ($[0, U]$ Output) & $\alpha^*$ & $W_{\mathrm{Zero}}\!\downarrow$ & $W_{\mathrm{All}}$ & $\mathrm{FAR}_{\mathrm{Zero}}$ & $\mathrm{NV}_{49}$ & Cluster $\Delta W_{\mathrm{Zero}}$ [95\% CI] & Block 95\% CI \\
\midrule
""" + "\n".join(top_rows) + r"""
\bottomrule
\end{tabular}}
\vspace{5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
\multicolumn{7}{c}{\textit{Bottom: RainDaily neural backbones under equal-output $[0, U]$ (3-seed mean; paired $B=1{,}000$, br.\ frac.\ $=1.000$)}} \\
Method ($[0, U]$ Output) & DLin.\ $\alpha^*$ & DLin.\ $W_{\mathrm{Zero}}\!\downarrow$ & DLinear Cluster $\Delta$ [CI] / Block [CI] & PTST $\alpha^*$ & PTST $W_{\mathrm{Zero}}\!\downarrow$ & PatchTST Cluster $\Delta$ [CI] / Block [CI] \\
\midrule
""" + "\n".join(bot_rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    out_p = os.path.join(TAB, "tab_rev7_env_baselines.tex")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
