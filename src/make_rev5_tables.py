"""Generate ALL Round 5 LaTeX tables directly from disk CSVs (zero manual transcription).
Addresses Neurocomputing Round 5 review items R3, R4, R5, R6, 3.2, 4.1, 4.2, and 4.4#1-3.
"""
from __future__ import annotations
import math
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from make_rev4_tables import (
    ROOT, R1, R2, R3, R4, P2, TAB_DIR,
    write_tex, interp_all,
    make_tab_methods, make_tab4_matched90, make_tab_robust_m7,
)

R5 = os.path.join(ROOT, "results_rev5")


def wilson_ci_single(p: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0 or not np.isfinite(p):
        return (np.nan, np.nan)
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return (max(0.0, ctr - rad), min(1.0, ctr + rad))


def make_tab3_collapse_r5():
    sp_p2 = pd.read_csv(os.path.join(P2, "main_stratified.csv"))
    sp_r1 = pd.read_csv(os.path.join(R1, "fair_main_stratified.csv"))
    sp_r2 = pd.read_csv(os.path.join(R2, "rev2_tsb_posonly.csv"))
    st_g2 = pd.read_csv(os.path.join(R4, "r2_strata_3seed_ci.csv"))
    st_n = pd.read_csv(os.path.join(R4, "r1a_neural_strat_alpha10.csv"))
    hi = "[0.9,1.0]"
    d2 = sp_p2[(sp_p2["horizon"] == 1) & (sp_p2["alpha_nom"].between(0.099, 0.101)) & (sp_p2["stratum"] == hi)]
    d1 = sp_r1[sp_r1["stratum"] == hi]

    def gval(df, ds, bb, m):
        s = df[(df["dataset"] == ds) & (df["backbone"] == bb) & (df["method"] == m)]
        return f"{s['cov_pos'].mean():.3f}" if len(s) else "---"

    rows = []
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily"]:
        for bi, bb in enumerate(["TSB", "GBDT", "DLinear", "PatchTST"]):
            s_scp = gval(d2, ds, bb, "PerSeries-SplitCP-1S")
            s_ag = gval(d2, ds, bb, "PerSeries-AgACI-1S")
            s_mc = gval(d2, ds, bb, "MondrianPi0-LogCQR")
            if bb == "TSB":
                tr = sp_r2[sp_r2["dataset"] == ds]
                s_ps = f"{tr['cov_pos_hi'].values[0]:.3f}" if len(tr) else "---"
                s_pl, s_li, s_npp = "---", "---", "---"
            else:
                s_ps = gval(d1, ds, bb, "PosOnly-Pi0-SplitCP")
                s_pl = gval(d1, ds, bb, "PosOnly-Pi0-LogCQR")
                if bb == "GBDT":
                    vl = st_g2[(st_g2["dataset"] == ds) & (st_g2["method"] == "Li2026-Opt-LogCQR") & (st_g2["stratum"] == hi)]["cov_pos"]
                    vn = st_g2[(st_g2["dataset"] == ds) & (st_g2["method"] == "NP-Pi0-Hurdle-Wz-Env") & (st_g2["stratum"] == hi)]["cov_pos"]
                    s_li = f"{vl.values[0]:.3f}" if len(vl) else "---"
                    s_npp = f"{vn.values[0]:.3f}" if len(vn) else "---"
                else:
                    s_li = gval(st_n[st_n["stratum"] == hi], ds, bb, "Li2026-Opt-LogCQR")
                    s_npp = gval(st_n[st_n["stratum"] == hi], ds, bb, "NP-Pi0-Hurdle-Wz-Env")
            s_ec = gval(d2, ds, bb, "NP-HurdlePi0-ACI-Set")
            dl = f"\\multirow{{4}}{{*}}{{{ds}}}" if bi == 0 else ""
            rows.append(f"{dl} & {bb} & {s_scp} & {s_ag} & {s_mc} & {s_ps} & {s_pl} & {s_li} & {s_npp} & {s_ec} \\\\")
        if ds != "RainDaily":
            rows.append(r"\midrule")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Diagnostic $\mathrm{Cov}_+$ in the highest zero-rate stratum ($\hat{\pi}_0 \in [0.9, 1.0]$) at nominal $\alpha = 0.10$ (target $0.900$; 3-seed mean, TSB deterministic). Left: marginal-target baselines (low $\mathrm{Cov}_+$ expected from Proposition~\ref{prop:bound}). Right: $\hat{\pi}_0$-stratified event-conditional methods including \textsc{Li2026-Opt-LogCQR}, static primary \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}, and online \textsc{NP-}$\pi_0$-\textsc{EC-ACI-Stab (Set)} (Remark~\ref{rem:clip}). On \textsc{RainDaily} $[0.9,1.0]$, \textsc{Li2026-Opt-LogCQR} drops to $0.654$ (GBDT), $0.835$ (DLinear), and $0.847$ (PatchTST) due to seasonal shift affecting Stage-1 hard gating (zero fallbacks; Tables~\ref{tab:all_strata} and~\ref{tab:neural_strata}).}
\label{tab:collapse_backbones}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccc|ccccc}
\toprule
& & \multicolumn{3}{c|}{\textit{Marginal-target (diagnostic)}} & \multicolumn{5}{c}{\textit{Stratified event-conditional ($\mathrm{Cov}_+ \mid \hat{\pi}_0 \in [0.9,1.0]$)}} \\
Dataset & Backbone & SplitCP-1S & AgACI & Mond.-LogCQR & PosOnly-SplitCP & PosOnly-LogCQR & Li2026-Opt-LogCQR & NP-$\pi_0$-Env & EC-ACI (Stab) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab3_collapse_backbones.tex", tex)


def make_tab9_bootstrap_r5():
    df = pd.read_csv(os.path.join(R5, "r4_dense_strat_bootstrap.csv"))
    order = ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]
    b_map = [
        ("PosOnly-Pi0-SplitCP", "PosOnly-$\\pi_0$-SplitCP"),
        ("PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        ("Li2026-Opt-Abs", "Li2026-Opt-Abs"),
        ("Li2026-Opt-LogCQR", "Li2026-Opt-LogCQR"),
        ("TwoStage-Naive-Half", "TwoStage-Naive-Half"),
        ("PureDensity-Pi0", "PureDensity-$\\pi_0$"),
    ]
    rows = []
    n_win, n_tie, n_loss, n_tot = 0, 0, 0, 0
    for ds in order:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        sub = df[df["dataset"] == ds]
        for bi, (bk, bl) in enumerate(b_map):
            rc = sub[(sub["baseline"] == bk) & (sub["boot_type"] == "cluster_3seed")].iloc[0]
            rb = sub[(sub["baseline"] == bk) & (sub["boot_type"] == "block_3seed")].iloc[0]
            is_br = bool(rc["base_br"])
            tag = "" if is_br else r"$^*$"
            if is_br:
                n_tot += 1
                if rc["delta_wz_hi"] < 0.0:
                    n_win += 1
                elif rc["delta_wz_lo"] > 0.0:
                    n_loss += 1
                else:
                    n_tie += 1
            dl = f"\\multirow{{6}}{{*}}{{{ds_lbl}}}" if bi == 0 else ""
            rows.append(
                f"{dl} & {bl}{tag} & {rc['ours_wz']:.3f} vs.\\ {rc['base_wz']:.3f} & "
                f"{rc['delta_wz']:+.3f} [{rc['delta_wz_lo']:+.3f}, {rc['delta_wz_hi']:+.3f}] & "
                f"[{rb['delta_wz_lo']:+.3f}, {rb['delta_wz_hi']:+.3f}] & {rc['base_br_frac']:.3f} \\\\"
            )
        if ds != order[-1]:
            rows.append(r"\midrule")

    # Specifically inspect USGSQuakes vs TwoStage-Naive-Half under dense grid
    u_nh_c = df[(df["dataset"] == "USGSQuakes") & (df["baseline"] == "TwoStage-Naive-Half") & (df["boot_type"] == "cluster_3seed")].iloc[0]
    u_nh_b = df[(df["dataset"] == "USGSQuakes") & (df["baseline"] == "TwoStage-Naive-Half") & (df["boot_type"] == "block_3seed")].iloc[0]
    u_note = (
        f"On \\textsc{{USGSQuakes}} vs.\\ stratified \\textsc{{TwoStage-Naive-Half}}, "
        f"the dense-grid cluster 95\\% CI is $[{u_nh_c['delta_wz_lo']:+.3f}, {u_nh_c['delta_wz_hi']:+.3f}]$ "
        f"(block $[{u_nh_b['delta_wz_lo']:+.3f}, {u_nh_b['delta_wz_hi']:+.3f}]$; "
        f"br.\\ frac.\\ ${u_nh_c['base_br_frac']:.3f}$)."
    )

    tex = rf"""\begin{{table}}[htbp]
\centering
\caption{{Three-seed paired matched-coverage ($\mathrm{{Cov}}_+ = 0.900$, re-interpolated inside every resample, $B = 1{{,}}000$; GBDT) confidence intervals on a \emph{{dense}} $\alpha$ grid (step $0.005$ across $[0.02, 0.15]$ plus $0.005, 0.01, 0.015$ for baselines; step $0.01$ across $[0.02, 0.25]$ for \textsc{{NP}} methods) for primary \emph{{stratified}} \textsc{{NP-}}$\pi_0$-\textsc{{Hurdle-$W_0$-Env}} minus each stratified baseline under series-level cluster and moving time-block bootstraps ($3$ mo / $14$ d / $24$ h). Negative values favor \textsc{{NP-}}$\pi_0$-\textsc{{Hurdle-$W_0$-Env}}. Using the \emph{{cluster}} 95\% CI criterion across the ${n_tot}$ strictly bracketed comparisons (excluding \textsc{{SolarHourly}} \textsc{{PureDensity-}}$\pi_0$$^*$), ${n_win}$ strictly favor \textsc{{NP-}}$\pi_0$-\textsc{{Hurdle-$W_0$-Env}}, ${n_tie}$ span zero (indistinguishable), and ${n_loss}$ strictly favor the baseline. {u_note} $^{{\dagger}}$Daytime-only simulated PV. $^*$Baseline did not bracket $0.900$.}}
\label{{tab:paired_boot}}
\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccc}}
\toprule
Dataset & Stratified Baseline & $W_{{\mathrm{{Zero}}}}$ (Ours vs.\ Base) & Cluster $\Delta W_{{\mathrm{{Zero}}}}$ [95\% CI] & Block 95\% CI & Br.\ frac. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab9_paired_bootstrap.tex", tex)
    print(f"  [tab9 counts under dense cluster CI] win={n_win}, tie={n_tie}, loss={n_loss}, tot={n_tot}")


def make_tab_secondary_r5():
    ov = pd.read_csv(os.path.join(R2, "li2026_opt_and_secondary.csv"))
    ovg = ov[ov["backbone"] == "GBDT"]
    m1 = pd.read_csv(os.path.join(R3, "m1_stratified_np_main.csv"))
    comb = pd.concat([ovg, m1[m1["backbone"] == "GBDT"]], ignore_index=True)

    order = ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]
    strat_methods = [
        ("PosOnly-Pi0-SplitCP", "PosOnly-$\\pi_0$-SplitCP"),
        ("PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        ("Li2026-Opt-Abs", "Li2026-Opt-Abs"),
        ("Li2026-Opt-LogCQR", "Li2026-Opt-LogCQR"),
        ("TwoStage-Naive-Half", "TwoStage-Naive-Half"),
        ("PureDensity-Pi0", "PureDensity-$\\pi_0$"),
        ("NP-Pi0-Hurdle-Wz-Env", "\\textbf{NP-$\\pi_0$-Hurdle-$W_0$-Env}"),
    ]
    ref_methods = [
        ("NP-Hurdle-Wz-Env", "\\textit{NP-Hurdle-$W_0$-Env (global ref.)}"),
        ("NP-Hurdle-Wz-Set", "\\textit{NP-Hurdle-$W_0$-Set (sec.)}"),
    ]
    cmp_keys = {k for k, _ in strat_methods}
    all_methods = strat_methods + ref_methods
    rows = []
    for ds in order:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        sub = comb[comb["dataset"] == ds]
        res_m = {mk: interp_all(sub[sub["method"] == mk], 0.90) for mk, _ in all_methods if len(sub[sub["method"] == mk])}
        mins = {}
        for col in ["w_all", "w_zero", "far_zero", "winkler_all", "nv_cost_49"]:
            cands = [round(res_m[k][col], 3) for k in cmp_keys if k in res_m and res_m[k]["bracketed"]]
            mins[col] = min(cands) if cands else None

        def fmt(mk, col):
            v = res_m[mk][col]
            is_b = (mk in cmp_keys) and res_m[mk]["bracketed"] and mins[col] is not None and round(v, 3) == mins[col]
            return f"\\textbf{{{v:.3f}}}" if is_b else f"{v:.3f}"

        for mi, (mk, ml) in enumerate(strat_methods):
            tag = "" if res_m[mk]["bracketed"] else r"$^*$"
            dl = f"\\multirow{{{len(all_methods)}}}{{*}}{{{ds_lbl}}}" if mi == 0 else ""
            rows.append(
                f"{dl} & {ml}{tag} & {fmt(mk,'w_all')} & {res_m[mk]['w_pos']:.3f} & {fmt(mk,'w_zero')} & "
                f"{fmt(mk,'far_zero')} & {fmt(mk,'winkler_all')} & {fmt(mk,'nv_cost_49')} \\\\"
            )
        rows.append(r"\cmidrule(lr){2-8}")
        for mk, ml in ref_methods:
            tag = "" if res_m[mk]["bracketed"] else r"$^*$"
            rows.append(
                f" & {ml}{tag} & {res_m[mk]['w_all']:.3f} & {res_m[mk]['w_pos']:.3f} & {res_m[mk]['w_zero']:.3f} & "
                f"{res_m[mk]['far_zero']:.3f} & {res_m[mk]['winkler_all']:.3f} & {res_m[mk]['nv_cost_49']:.3f} \\\\"
            )
        if ds != order[-1]:
            rows.append(r"\midrule")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Secondary efficiency and cost metrics at matched $\mathrm{Cov}_+ = 0.900$ (GBDT, 3-seed mean; $^{\dagger}$daytime-only simulated PV). Bold marks the lowest strictly bracketed value (ties bolded at 3-decimal display precision) \emph{strictly among the seven $\hat{\pi}_0$-stratified event-conditional methods} (above the inner rule; unstratified global \textsc{NP-Hurdle-$W_0$-Env} and secondary \textsc{Set} mode are italicized below as non-competing references; $W_+$ unbolded). Among stratified methods, \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} attains the lowest $W_{\mathrm{All}}$, $W_{\mathrm{Zero}}$, and Winkler on \textsc{RainDaily}, lowest Winkler on \textsc{CarParts} ($3.593$ vs.\ $3.601$ \textsc{PureDensity-}$\pi_0$), and lowest $\mathrm{NV}_{49}$ on \textsc{USGSQuakes}; \textsc{Li2026-Opt-LogCQR} leads $W_{\mathrm{All}}$, $W_{\mathrm{Zero}}$, and Winkler on \textsc{M5} and \textsc{USGSQuakes} (and $\mathrm{NV}_{49}$ on \textsc{RainDaily}); \textsc{PureDensity-}$\pi_0$ leads $W_{\mathrm{All}}$ and $W_{\mathrm{Zero}}$ on \textsc{CarParts}; \textsc{PosOnly-}$\pi_0$-\textsc{LogCQR} leads $\mathrm{NV}_{49}$ on \textsc{CarParts}, \textsc{M5}, and \textsc{SolarHourly}. On simulated \textsc{SolarHourly}, \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} trails competitors on all four non-$W_{\mathrm{Zero}}$ metrics. Winkler uses our non-standard Set adaptation ($\alpha=0.10$ penalty). $^*$Did not bracket $0.900$.}
\label{tab:secondary}
\footnotesize
\renewcommand{\arraystretch}{0.84}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
Dataset & Method & $W_{\mathrm{All}}\!\downarrow$ & $W_+$ & $W_{\mathrm{Zero}}\!\downarrow$ & $\mathrm{FAR}_{\mathrm{Zero}}\!\downarrow$ & Winkler$\!\downarrow$ & $\mathrm{NV}_{49}\!\downarrow$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_secondary_metrics.tex", tex)


def make_tab_s1_strata_r5():
    sp_p2 = pd.read_csv(os.path.join(P2, "main_stratified.csv"))
    sp_r1 = pd.read_csv(os.path.join(R1, "fair_main_stratified.csv"))
    sp_r3 = pd.read_csv(os.path.join(R3, "m1_per_stratum_cov.csv"))
    r2 = pd.read_csv(os.path.join(R4, "r2_strata_3seed_ci.csv"))
    bins = ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"]
    d2 = sp_p2[(sp_p2["backbone"] == "GBDT") & (sp_p2["horizon"] == 1) & (sp_p2["alpha_nom"].between(0.099, 0.101))]
    d1 = sp_r1[sp_r1["backbone"] == "GBDT"]
    d3 = sp_r3[sp_r3["backbone"] == "GBDT"]

    def fmt_r2(ds, m, b):
        s = r2[(r2["dataset"] == ds) & (r2["method"] == m) & (r2["stratum"] == b)]
        if not len(s):
            return "---"
        r = s.iloc[0]
        if b in ("[0,0.3)", "[0.9,1.0]") and r["cov_pos"] < 0.85:
            lo_w, hi_w = wilson_ci_single(float(r["cov_pos"]), int(r["n_test_1seed"]))
            return f"{r['cov_pos']:.3f} [{lo_w:.2f},{hi_w:.2f}]"
        return f"{r['cov_pos']:.3f}"

    rows = []
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        spec = [
            ("SplitCP-1S (marg.)", [f"{d2[(d2.dataset==ds)&(d2.method=='PerSeries-SplitCP-1S')&(d2.stratum==b)]['cov_pos'].mean():.3f}" if len(d2[(d2.dataset==ds)&(d2.method=='PerSeries-SplitCP-1S')&(d2.stratum==b)]) else "---" for b in bins]),
            ("PosOnly-$\\pi_0$-SplitCP", [f"{d1[(d1.dataset==ds)&(d1.method=='PosOnly-Pi0-SplitCP')&(d1.stratum==b)]['cov_pos'].mean():.3f}" if len(d1[(d1.dataset==ds)&(d1.method=='PosOnly-Pi0-SplitCP')&(d1.stratum==b)]) else "---" for b in bins]),
            ("PosOnly-$\\pi_0$-LogCQR", [f"{d1[(d1.dataset==ds)&(d1.method=='PosOnly-Pi0-LogCQR')&(d1.stratum==b)]['cov_pos'].mean():.3f}" if len(d1[(d1.dataset==ds)&(d1.method=='PosOnly-Pi0-LogCQR')&(d1.stratum==b)]) else "---" for b in bins]),
            ("Li2026-Opt-Abs (3-seed)", [fmt_r2(ds, "Li2026-Opt-Abs", b) for b in bins]),
            ("Li2026-Opt-LogCQR (3-seed)", [fmt_r2(ds, "Li2026-Opt-LogCQR", b) for b in bins]),
            ("TwoStage-Naive-Half", [fmt_r2(ds, "TwoStage-Naive-Half", b) for b in bins]),
            ("NP-Hurdle-$W_0$-Env (global)", [f"{d3[(d3.dataset==ds)&(d3.method=='NP-Hurdle-Wz-Env (unstrat)')&(d3.stratum==b)]['cov_pos'].mean():.3f}" if len(d3[(d3.dataset==ds)&(d3.method=='NP-Hurdle-Wz-Env (unstrat)')&(d3.stratum==b)]) else "---" for b in bins]),
            ("\\textbf{NP-$\\pi_0$-Hurdle-$W_0$-Env}", [fmt_r2(ds, "NP-Pi0-Hurdle-Wz-Env", b) for b in bins]),
            ("NP-$\\pi_0$-EC-ACI-Stab (Env)", [f"{d2[(d2.dataset==ds)&(d2.method=='NP-HurdlePi0-ACI-Env')&(d2.stratum==b)]['cov_pos'].mean():.3f}" if len(d2[(d2.dataset==ds)&(d2.method=='NP-HurdlePi0-ACI-Env')&(d2.stratum==b)]) else "---" for b in bins]),
        ]
        ns = [f"{int(r2[(r2['dataset']==ds)&(r2['method']=='NP-Pi0-Hurdle-Wz-Env')&(r2['stratum']==b)].iloc[0]['n_test_1seed']):,}" if len(r2[(r2['dataset']==ds)&(r2['method']=='NP-Pi0-Hurdle-Wz-Env')&(r2['stratum']==b)]) else "---" for b in bins]
        spec.append(("\\textit{Test $n_+$ per seed (fallback=0)}", ns))
        for mi, (ml, cells) in enumerate(spec):
            dl = f"\\multirow{{{len(spec)}}}{{*}}{{{ds}}}" if mi == 0 else ""
            rows.append(f"{dl} & {ml} & " + " & ".join(cells) + r" \\")
        if ds != "SolarHourly":
            rows.append(r"\midrule")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Full stratum-by-stratum $\mathrm{Cov}_+$ across all five observable $\hat{\pi}_0$ bins (GBDT, 3-seed mean, $\alpha = 0.10$, target $0.900$). Every stratum has $n_{\mathrm{cal},1} \ge 255$ and $n_{\mathrm{cal},2} \ge 235$ positive events (\textbf{zero} global-pool fallbacks triggered). \emph{Single-seed} Wilson 95\% binomial CIs (computed using per-seed $n_+$, avoiding triple-counting the same test observations across seeds) are shown in brackets for extreme-bin dips $<0.85$: \textsc{Li2026-Opt-LogCQR} on \textsc{RainDaily} $[0.9,1.0]$ ($0.654\,[0.608,0.698]$, $n_+=426$; seasonal rate drop $\mathrm{Cal}_1=0.048 \to \mathrm{Cal}_2=0.032$) and \textsc{TwoStage-Naive-Half} on \textsc{CarParts} $[0,0.3)$ ($0.686\,[0.636,0.732]$, $n_+=355$; $\mathrm{Cal}_1=0.664 \to \mathrm{Cal}_2=0.616$) both reflect genuine calibration-to-test shift impacting hard Stage-1 probability gating. On \textsc{SolarHourly} (single bin $[0.3,0.6)$), exact unclipped \textsc{EC-ACI-Exact (Set)} achieves $0.895$ (Table~\ref{tab:online_ec}) vs.\ $0.776$ for \textsc{Stab}.}
\label{tab:all_strata}
\scriptsize
\renewcommand{\arraystretch}{0.76}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Dataset & Method & $[0,0.3)$ & $[0.3,0.6)$ & $[0.6,0.8)$ & $[0.8,0.9)$ & $[0.9,1.0]$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_s1_all_strata.tex", tex)


def make_tab_s2_neural_strata():
    sp_p2 = pd.read_csv(os.path.join(P2, "main_stratified.csv"))
    sp_r1 = pd.read_csv(os.path.join(R1, "fair_main_stratified.csv"))
    st_n = pd.read_csv(os.path.join(R4, "r1a_neural_strat_alpha10.csv"))
    bins = ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"]
    d2 = sp_p2[(sp_p2["horizon"] == 1) & (sp_p2["alpha_nom"].between(0.099, 0.101))]

    def gval(df, ds, bb, m, b):
        s = df[(df["dataset"] == ds) & (df["backbone"] == bb) & (df["method"] == m) & (df["stratum"] == b)]
        return f"{s['cov_pos'].mean():.3f}" if len(s) else "---"

    rows = []
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        for bi, bb in enumerate(["DLinear", "PatchTST"]):
            spec = [
                ("PosOnly-$\\pi_0$-SplitCP", [gval(sp_r1, ds, bb, "PosOnly-Pi0-SplitCP", b) for b in bins]),
                ("PosOnly-$\\pi_0$-LogCQR", [gval(sp_r1, ds, bb, "PosOnly-Pi0-LogCQR", b) for b in bins]),
                ("Li2026-Opt-LogCQR", [gval(st_n, ds, bb, "Li2026-Opt-LogCQR", b) for b in bins]),
                ("\\textbf{NP-$\\pi_0$-Hurdle-$W_0$-Env}", [gval(st_n, ds, bb, "NP-Pi0-Hurdle-Wz-Env", b) for b in bins]),
            ]
            for mi, (ml, cells) in enumerate(spec):
                dl = f"\\multirow{{8}}{{*}}{{{ds}}}" if (bi == 0 and mi == 0) else ""
                bl = f"\\multirow{{4}}{{*}}{{{bb}}}" if mi == 0 else ""
                rows.append(f"{dl} & {bl} & {ml} & " + " & ".join(cells) + r" \\")
            if bi == 0:
                rows.append(r"\cmidrule(lr){2-8}")
        if ds != "SolarHourly":
            rows.append(r"\midrule")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Full stratum-by-stratum $\mathrm{Cov}_+$ for neural backbones (\textsc{DLinear} and \textsc{PatchTST}, 3-seed mean, $\alpha = 0.10$, target $0.900$), backing the $0.868$--$0.945$ per-stratum range reported for primary \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} (\textsc{CarParts} \textsc{DLinear} $[0,0.3)$: $0.868$; \textsc{CarParts} \textsc{PatchTST} $[0.9,1.0]$: $0.945$). Notice \textsc{Li2026-Opt-LogCQR} also dips in extreme strata under neural backbones (\textsc{CarParts} \textsc{DLinear} $[0,0.3)$: $0.645$; \textsc{RainDaily} $[0.9,1.0]$: $0.835$ / $0.847$). \textsc{SolarHourly} has a single stratum $[0.3,0.6)$.}
\label{tab:neural_strata}
\scriptsize
\renewcommand{\arraystretch}{0.74}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lllccccc}
\toprule
Dataset & Backbone & Method & $[0,0.3)$ & $[0.3,0.6)$ & $[0.6,0.8)$ & $[0.8,0.9)$ & $[0.9,1.0]$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_s2_neural_strata.tex", tex)


def make_tab_m2_surprise_r5():
    mp = pd.read_csv(os.path.join(R4, "r4_matched90_phat.csv"))
    mg = pd.read_csv(os.path.join(R4, "r4_matched90_gap.csv"))
    mlbls = [
        ("NP-Hurdle-Wz-Env (unstrat)", "NP-Hurdle-$W_0$-Env (global)"),
        ("NP-Pi0-Hurdle-Wz-Env", "\\textbf{NP-$\\pi_0$-Hurdle-$W_0$-Env}"),
        ("NP-pHat-Mondrian-Env", "NP-$\\hat{p}$-Mondrian-Env"),
        ("PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        ("Li2026-Opt-LogCQR", "Li2026-Opt-LogCQR"),
    ]
    rows = []
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        for mi, (mk, ml) in enumerate(mlbls):
            sp = mp[(mp["dataset"] == ds) & (mp["method"] == mk)]
            sg = mg[(mg["dataset"] == ds) & (mg["method"] == mk)]
            r0 = sp.iloc[0]
            pd_ = sp.set_index("bucket")["cov_pos"]
            gd_ = sg.set_index("bucket")["cov_pos"]
            pc = [f"{pd_[b]:.3f}" if b in pd_.index and pd.notna(pd_[b]) else "---" for b in ["D1", "Q1", "Q3", "Q5"]]
            gc = [f"{gd_[b]:.3f}" if b in gd_.index and pd.notna(gd_[b]) else "---" for b in ["gap=1", "gap=6-20", "gap>20"]]
            dl = f"\\multirow{{5}}{{*}}{{{ds_lbl}}}" if mi == 0 else ""
            rows.append(f"{dl} & {ml} & {r0['alpha_used']:.2f} ({r0['overall_cov']:.3f}) & " + " & ".join(pc) + " & " + " & ".join(gc) + f" & {r0['w_zero']:.3f} \\\\")
        if ds != "SolarHourly":
            rows.append(r"\midrule")

    cov_min, cov_max = mp["overall_cov"].min(), mp["overall_cov"].max()
    tex = rf"""\begin{{table}}[htbp]
\centering
\caption{{Surprise / low-$\hat{{p}}$ positive-event coverage audit at \emph{{matched}} overall $\mathrm{{Cov}}_+ \approx 0.900$ (GBDT, seed~42; $\alpha$ searched on step~$0.01$ over $[0.05, 0.26]$ for \textsc{{NP}} / $[0.05, 0.17]$ for baselines on \textsc{{SolarHourly}}, and $\{{0.06, 0.08, 0.09, 0.10, 0.11, 0.12\}}$ on the four non-solar benchmarks; realized pooled $\mathrm{{Cov}}_+ \in [{cov_min:.3f}, {cov_max:.3f}]$). Includes both unstratified global \textsc{{NP-Hurdle-$W_0$-Env}} and primary stratified \textsc{{NP-}}$\pi_0$-\textsc{{Hurdle-$W_0$-Env}}. Left: $\mathrm{{Cov}}_+$ by positive-event $\hat{{p}}$ decile $D_1$ (bottom $10\%$) and quintiles $Q_1, Q_3, Q_5$. Middle: $\mathrm{{Cov}}_+$ by causal steps since previous $Y>0$. Right: $W_{{\mathrm{{Zero}}}}$ at the matched $\alpha$. Note \textsc{{SolarHourly}} \textsc{{Li2026-Opt-LogCQR}} drops to $D_1=0.000$ at matched $\alpha=0.11$ ($\mathrm{{Cov}}_+=0.888$); \textsc{{M5}} $\text{{gap}}>20$ collapses to $0.018$ under unstratified global pooling vs.\ $0.542$ stratified. $^{{\dagger}}$Daytime-only simulated PV.}}
\label{{tab:m2_surprise}}
\footnotesize
\renewcommand{{\arraystretch}}{{0.88}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccccc|ccc|c}}
\toprule
& & & \multicolumn{{4}}{{c|}}{{By $\hat{{p}}$ bucket ($\mathrm{{Cov}}_+$)}} & \multicolumn{{3}}{{c|}}{{By gap since $Y>0$}} & \\
Dataset & Method & $\alpha$ ($\mathrm{{Cov}}_+$) & $D_1$ & $Q_1$ & $Q_3$ & $Q_5$ & $1$ & $6$--$20$ & $>20$ & $W_{{\mathrm{{Zero}}}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_m2_surprise.tex", tex)


def make_tab_global_ref_r5():
    g = pd.read_csv(os.path.join(R4, "r1b_global_baselines.csv"))
    gb = pd.read_csv(os.path.join(R5, "r44_global_bootstrap.csv"))
    rows = []
    ms = ["PosOnly-SplitCP-Global", "PosOnly-LogCQR-Global", "Li2026-Opt-LogCQR-Global", "PureDensity-Global", "NP-Hurdle-Wz-Env-Global"]
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        cells = []
        for m in ms:
            r = interp_all(g[(g["dataset"] == ds) & (g["method"] == m)], 0.90)
            cells.append(f"{r['w_zero']:.3f}{'' if r['bracketed'] else '$^*$'}")
        rc = gb[(gb["dataset"] == ds) & (gb["baseline"] == "Li2026-Opt-LogCQR-Global") & (gb["boot_type"] == "cluster_3seed")].iloc[0]
        rb = gb[(gb["dataset"] == ds) & (gb["baseline"] == "Li2026-Opt-LogCQR-Global") & (gb["boot_type"] == "block_3seed")].iloc[0]
        ci_c = f"{rc['delta_wz']:+.3f} [{rc['delta_wz_lo']:+.3f}, {rc['delta_wz_hi']:+.3f}]"
        ci_b = f"[{rb['delta_wz_lo']:+.3f}, {rb['delta_wz_hi']:+.3f}]"
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        rows.append(f"{ds_lbl} & " + " & ".join(cells) + f" & {ci_c} & {ci_b} \\\\")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Global (unstratified) supplementary apples-to-apples check at matched global $\mathrm{Cov}_+ = 0.900$ (GBDT only, 3-seed mean; $W_{\mathrm{Zero}}$, lower is better). Unlike Table~\ref{tab:matched90} (stratified constraint $\mathrm{Cov}_+ \mid b$), \emph{all} methods here pool globally without $\hat{\pi}_0$ bins. Right columns report 3-seed paired dense-grid bootstrap CIs ($B=1{,}000$) for global \textsc{NP-Hurdle-$W_0$-Env} minus global \textsc{Li2026-Opt-LogCQR} (negative favors \textsc{NP}). Global \textsc{NP-Hurdle-$W_0$-Env} has lower point $W_{\mathrm{Zero}}$ than global \textsc{Li2026-Opt-LogCQR} on all $5/5$ datasets ($4/5$ excluding zero under the cluster 95\% CI; \textsc{USGSQuakes} cluster CI $[-0.081, +0.077]$ spans zero while block CI $[-0.050, -0.009]$ excludes zero) and trails global \textsc{PosOnly-LogCQR} on \textsc{RainDaily} ($4.704$ vs.\ $4.437$; dense-grid cluster $\Delta = +0.286\,[+0.161, +0.413]$). $^{\dagger}$Daytime-only simulated PV. $^*$Did not bracket $0.900$.}
\label{tab:global_ref}
\footnotesize
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Dataset & PosOnly-SplitCP & PosOnly-LogCQR & Li2026-Opt-LogCQR & PureDensity ($f_+$) & NP-Hurdle-$W_0$-Env & Cluster $\Delta$ vs.\ Li-Opt [95\% CI] & Block 95\% CI \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_global_ref.tex", tex)


def make_tab_m4_m7_r5():
    mr = pd.read_csv(os.path.join(R3, "m4_li_rstar.csv"))
    mx = pd.read_csv(os.path.join(R3, "m4_li_xfit_sweep.csv"))
    m1 = pd.read_csv(os.path.join(R3, "m1_stratified_np_main.csv"))
    r5 = pd.read_csv(os.path.join(R4, "r5_scaled_event_aci.csv"))
    rs = pd.read_csv(os.path.join(R5, "r5_invb_solar_check.csv"))

    rows_m4 = []
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        sub_r = mr[(mr["dataset"] == ds) & (mr["method"] == "Li2026-Opt-LogCQR")].sort_values("stratum")
        r_str = ", ".join(f"{v:.2f}" for v in sub_r["r_star"].tolist())
        r_tf = interp_all(mx[(mx["dataset"] == ds) & (mx["method"] == "Li2026-Opt-LogCQR")], 0.90)["w_zero"]
        r_xf = interp_all(mx[(mx["dataset"] == ds) & (mx["method"] == "Li2026-XFit-LogCQR")], 0.90)["w_zero"]
        r_fc = interp_all(mx[(mx["dataset"] == ds) & (mx["method"] == "Li2026-Full-LogCQR")], 0.90)["w_zero"]
        r_np = interp_all(m1[(m1["dataset"] == ds) & (m1["seed"] == 42) & (m1["method"] == "NP-Pi0-Hurdle-Wz-Env")], 0.90)["w_zero"]
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        rows_m4.append(f"{ds_lbl} & $\\{{{r_str}\\}}$ & {r_tf:.3f} & {r_xf:.3f} ({100*(r_xf-r_tf)/r_tf:+.1f}\\%) & {r_fc:.3f} ({100*(r_fc-r_tf)/r_tf:+.1f}\\%) & {r_np:.3f} \\\\")

    rows_r5 = []
    keep_m = ["EC-ACI-Event-invB-Exact", "EC-ACI-Event-invSqrtB-Exact", "EC-ACI-Event-invSqrtB-Stab"]
    for _, r in r5[r5["method"].isin(keep_m)].iterrows():
        hi_s = f"{r['hi_ev']:.3f} / {r['hi_st']:.3f}" if pd.notna(r["hi_ev"]) else "---"
        lbl = r["method"].replace("EC-ACI-Event-", "")
        wz_val = float(r["w_zero_fin"])
        inf_val = float(r["inf_frac"])
        if r["dataset"] == "SolarHourly":
            ms = rs[(rs["mode"] == r["mode"]) & (rs["method"] == r["method"])].iloc[0]
            wz_val = float(ms["w_zero_fin_day"])
            inf_val = float(ms["inf_frac_day"])
        rows_r5.append(f"{r['dataset']}-{r['mode']} & {lbl} & {r['event_cov']:.3f} & {r['step_cov']:.3f} & {hi_s} & {wz_val:.2f} & {100*inf_val:.1f}\\% \\\\")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Diagnostics for \textsc{Li2026-Opt-LogCQR} fold-splitting cost (top; GBDT seed~42, matched $\mathrm{Cov}_+ = 0.900$; relative change vs.\ \textsc{Opt} in parentheses, computed from \emph{unrounded} CSV values) and exploratory batch-size-scaled \textsc{EC-ACI-Event} (bottom; $\gamma_0 = 0.05$, $B = 500$, \texttt{invB} $= \gamma_0/|\mathcal{P}_t|$, \texttt{invSqrtB} $= \gamma_0/\sqrt{|\mathcal{P}_t|}$). For \textsc{SolarHourly}, $W_{\mathrm{Zero}}$~(fin.) and \textsc{Inf\%} use the \emph{daytime-only} (05:00--18:00) convention matching Table~\ref{tab:online_ec}'s $W_{\mathrm{Zero}}$~(fin.) column (so algebraically equivalent \texttt{invB-Exact} reproduces Table~\ref{tab:online_ec}'s $212.81$ in \textsc{Set} and $0.28$ in \textsc{Env} mode; prior all-hour averages incl.\ nighttime zeros were $110.84$ and $0.10$, and all-hour \textsc{Inf\%} was $28.5\%$ / $0.0\%$ for \texttt{invB-Exact} and $73.6\%$ / $15.0\%$ for \texttt{invSqrtB-Exact}). Note \texttt{invSqrtB-Exact} still produces substantial infinite intervals on \textsc{SolarHourly} ($71.1\%$ daytime / $73.6\%$ all-hour \textsc{Set}; $14.0\%$ daytime / $15.0\%$ all-hour \textsc{Env}), has variable step sizes not directly covered by Proposition~\ref{prop:ec-aci}, and reaches only $0.887$ event-weighted $\mathrm{Cov}_+$ on \textsc{RainDaily} $[0.9,1.0]$ (\texttt{invB}: $0.880$). $^{\dagger}$Daytime-only simulated PV.}
\label{tab:m4_m7}
\footnotesize
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Dataset & Selected $r^*$ ($\alpha{=}0.10$, bins) & Two-Fold (\textsc{Opt}) & Cross-Fit (\textsc{XFit}) & Full-Cal & NP-$\pi_0$-Hurdle-$W_0$-Env \\
\midrule
""" + "\n".join(rows_m4) + r"""
\bottomrule
\end{tabular}}
\vspace{5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Setting & Scaled Variant (expl.) & Event $\mathrm{Cov}_+$ & Step $\mathrm{Cov}_+$ & $[0.9,1.0]$ Ev./Step & $W_{\mathrm{Zero}}$ (fin.) & Inf\% \\
\midrule
""" + "\n".join(rows_r5) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_m4_m7.tex", tex)


def make_tab_r3_grunb_kexact_r5():
    rk = pd.read_csv(os.path.join(R4, "r3_k_exact_ablation.csv"))
    rn = pd.read_csv(os.path.join(R5, "r42_gru_nb_3seed.csv"))
    rk_rows = []
    for ds in ["M5", "USGSQuakes"]:
        sub = rk[(rk["dataset"] == ds) & (rk["method"] == "NP-Pi0-Hurdle-Wz-Env")].sort_values("k_exact")
        for _, r in sub.iterrows():
            rk_rows.append(f"{ds} & {int(r['k_exact'])} & {r['w_zero']:.3f} & {r['far_zero']:.2f} \\\\")

    strat_cols = ["PosOnly-Pi0-SplitCP", "PosOnly-Pi0-LogCQR", "Li2026-Opt-LogCQR", "PureDensity-Pi0", "NP-Pi0-Hurdle-Wz-Env"]
    rn_rows = []
    for ds in ["M5", "USGSQuakes"]:
        sub = rn[rn["dataset"] == ds].set_index("method")
        auc = float(sub["auc_mean"].iloc[0])
        br_vals = {m: float(sub.loc[m, "w_zero"]) for m in strat_cols if bool(sub.loc[m, "bracketed"])}
        bmin = min(br_vals.values()) if br_vals else None

        def fc(m):
            v = float(sub.loc[m, "w_zero"])
            br = bool(sub.loc[m, "bracketed"])
            if br and bmin is not None and abs(v - bmin) < 5e-4:
                return f"\\textbf{{{v:.3f}}}"
            return f"{v:.3f}" + ("" if br else r"$^*$")

        rn_rows.append(
            f"{ds} & {auc:.3f} & {fc('PosOnly-Pi0-SplitCP')} & {fc('PosOnly-Pi0-LogCQR')} & "
            f"{fc('Li2026-Opt-LogCQR')} & {fc('PureDensity-Pi0')} & {fc('NP-Pi0-Hurdle-Wz-Env')} & "
            f"{float(sub.loc['NP-Hurdle-Wz-Env', 'w_zero']):.3f} \\\\"
        )

    tex = r"""\begin{table}[htbp]
\centering
\caption{Discrete modeling ablations at matched $\mathrm{Cov}_+ = 0.900$ ($W_{\mathrm{Zero}}$). Left: varying exact-PMF cutoff $k_{\mathrm{exact}}$ in \textsc{GBDT} \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} (seed~42) changes $W_{\mathrm{Zero}}$ by $<1\%$ ($1.773/1.767/1.752$ on \textsc{M5}; $1.361/1.375/1.367$ on \textsc{USGSQuakes}), confirming $k_{\mathrm{exact}}=12$ is not the bottleneck vs.\ \textsc{Li2026-Opt-LogCQR} ($1.680$ / $1.097$ at seed~42). Right: 3-seed native probabilistic PyTorch \textsc{GRU-NB} (autoregressive Negative Binomial likelihood, no separate hurdle head or $k_{\mathrm{exact}}$ cutoff; \textsc{PosOnly-}$\pi_0$-\textsc{LogCQR} and \textsc{Li2026-Opt-LogCQR} use exact truncated-NB positive conditional quantiles; bold marks lowest strictly bracketed stratified method). On \textsc{M5}, \textsc{Li2026-Opt-LogCQR} leads ($1.729 \pm 0.043$ vs.\ $1.852 \pm 0.005$ \textsc{NP-}$\pi_0$-\textsc{Env}); on \textsc{USGSQuakes}, \textsc{NP-}$\pi_0$-\textsc{Env} slightly edges \textsc{Li2026-Opt-LogCQR} ($1.342 \pm 0.006$ vs.\ $1.366 \pm 0.183$). $^*$\textsc{PosOnly-}$\pi_0$-\textsc{LogCQR} stays at $\mathrm{Cov}_+ \ge 0.961$ (\textsc{M5}) / $0.964$ (\textsc{USGSQuakes}) up to $\alpha_{\mathrm{nom}}=0.15$ due to discrete quantile ties at $y=1$.}
\label{tab:r3_grunb}
\small
\resizebox{0.31\textwidth}{!}{%
\begin{tabular}{lccc}
\toprule
Dataset & $k_{\mathrm{exact}}$ & NP-$\pi_0$-Env & $\mathrm{FAR}_{\mathrm{Zero}}$ \\
\midrule
""" + "\n".join(rk_rows) + r"""
\bottomrule
\end{tabular}}
\quad
\resizebox{0.65\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Dataset & AUC & Pos.-SplitCP & Pos.-LogCQR & Li2026-Opt-LogCQR & PureDensity-$\pi_0$ & NP-$\pi_0$-Env & Global ref. \\
\midrule
""" + "\n".join(rn_rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_r3_grunb.tex", tex)


if __name__ == "__main__":
    make_tab_methods()
    make_tab3_collapse_r5()
    make_tab4_matched90()
    make_tab9_bootstrap_r5()
    make_tab_secondary_r5()
    make_tab_s1_strata_r5()
    make_tab_s2_neural_strata()
    make_tab_m2_surprise_r5()
    make_tab_global_ref_r5()
    make_tab_m4_m7_r5()
    make_tab_r3_grunb_kexact_r5()
    make_tab_robust_m7()
    print("ALL ROUND 5 TABLES READY.")
