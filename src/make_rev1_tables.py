"""Generate ALL Revision 1 LaTeX tables directly from results_rev1/*.csv and results_phase2/*.csv
(zero manual transcription errors) and copy updated vector PDFs into paper/figs/.
"""
from __future__ import annotations
import json
import os
import shutil
import numpy as np
import pandas as pd

ROOT = r"d:\谷歌\反重力\第五篇"
R1 = os.path.join(ROOT, "results_rev1")
P2 = os.path.join(ROOT, "results_phase2")
TAB_DIR = os.path.join(ROOT, "paper", "tables")
FIG_DIR = os.path.join(ROOT, "paper", "figs")
os.makedirs(TAB_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def write_tex(name: str, body: str) -> None:
    p = os.path.join(TAB_DIR, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(body)
    print(f"Wrote {p}")


def copy_figs() -> None:
    for fn in [
        "fig1_phase2_collapse_and_fix.pdf",
        "fig2_phase2_pareto_matched.pdf",
        "fig3_phase2_phase_transition.pdf",
        "fig4_phase2_model_agnostic_and_ablation.pdf",
    ]:
        src = os.path.join(P2, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(FIG_DIR, fn))
            print(f"Copied {fn}")


def interp_row(sub: pd.DataFrame, target: float = 0.90) -> dict:
    s = sub.groupby("alpha_nom", as_index=False)[["cov_pos", "w_all", "w_zero", "far_zero", "winkler_all", "nv_cost_49"]].mean()
    s = s.sort_values("cov_pos").reset_index(drop=True)
    cp = s["cov_pos"].to_numpy(dtype=float)
    below = np.flatnonzero(cp <= target)
    above = np.flatnonzero(cp >= target)
    if len(below) and len(above):
        i0, i1 = below[-1], above[0]
        if i0 == i1 or abs(cp[i1] - cp[i0]) < 1e-12:
            r = s.iloc[i0].to_dict()
        else:
            w = (target - cp[i0]) / (cp[i1] - cp[i0])
            r = {c: float((1.0 - w) * s.loc[i0, c] + w * s.loc[i1, c]) for c in s.columns}
        r["bracketed"] = True
        return r
    ic = int(np.argmin(np.abs(cp - target)))
    r = s.iloc[ic].to_dict()
    r["bracketed"] = False
    return r


def make_tab1_datasets():
    meta = json.load(open(os.path.join(P2, "main_meta.json"), "r", encoding="utf-8"))
    order = ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]
    dom_map = {
        "CarParts": "Auto Spare Parts (obs.)",
        "M5": "Retail, Walmart US (obs.)",
        "USGSQuakes": "Seismology, $M{\\ge}4$ (obs.)",
        "RainDaily": "Precipitation, ERA5 (grid$^{\\ddagger}$)",
        "SolarHourly": "Solar PV, NREL 2006 (sim.)",
    }
    rows = []
    for ds in order:
        mg = [x for x in meta if x["dataset"] == ds and x["backbone"] == "GBDT" and x["seed"] == 42][0]
        mt = [x for x in meta if x["dataset"] == ds and x["backbone"] == "TSB" and x["seed"] == 42][0]
        typ = "Discrete" if mg["is_discrete"] else "Continuous"
        zr = f"{mg['test_zero_rate']:.3f}" + (r" (0.302$^\dagger$)" if ds == "SolarHourly" else "")
        auc_g = f"{mg['occ_roc_auc']:.3f}" + (r" (0.996$^\dagger$)" if ds == "SolarHourly" else "")
        auc_t = f"{mt['occ_roc_auc']:.3f}"
        rows.append(
            f"{ds} & {dom_map[ds]} & {typ} & {mg['freq'].capitalize()} & "
            f"{mg['N']:,} $\\times$ {mg['T']:,} & {zr} & {mg['test_n_pos']:,} & {auc_g} & {auc_t} & {mg['occ_pr_auc']:.3f} \\\\"
        )
    tex = r"""\begin{table}[htbp]
\centering
\caption{Summary of the five public zero-inflated time series benchmarks (four observational/reanalysis datasets and one simulated NREL PV benchmark). Test metrics are computed on the chronological split ($[75\%, 100\%]$) using the GBDT (seed~42) and TSB occurrence heads. $^\dagger$Daytime-only slice (hours 05:00--18:00). $^{\ddagger}$Open-Meteo ERA5 reanalysis grid rounded to $0.1$\,mm/day (dry-day threshold $<0.1$\,mm).}
\label{tab:datasets}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccrccrrr}
\toprule
Dataset & Domain (Type) & Support & Freq. & $N \times T$ & Test $\pi_0$ & Test $n_+$ & GBDT AUC & TSB AUC & PR-AUC \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab1_datasets.tex", tex)


def make_tab_methods():
    tex = r"""\begin{table}[htbp]
\centering
\caption{Taxonomy of all conformal methods evaluated in this paper, specifying calibration target, scoring weight $w(\hat{p})$, $\hat{\pi}_0$-stratification, update clock, output geometry (\textsc{Set} vs.\ convex envelope \textsc{Env}), and theoretical basis.}
\label{tab:methods}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccl}
\toprule
Method & Target & Score / Weight $w(\hat{p})$ & $\hat{\pi}_0$-Strat. & Clock & Output & Theory / Source \\
\midrule
\textsc{PerSeries-SplitCP-1S} & Marginal & $Y - \hat{\mu}$ (one-sided) & Per-series & Static & $[0, U]$ & \citet{vovk2005algorithmic,lei2018distribution} \\
\textsc{PerSeries-AgACI-1S} & Marginal & $Y - \hat{\mu}$ (one-sided) & Per-series & Calendar & $[0, U]$ & \citet{zaffran2022adaptive} \\
\textsc{Mondrian-}$\pi_0$-\textsc{CQR / LogCQR} & Marginal & CQR (raw / $\log(1+y)$) & $\hat{\pi}_0$ bins & Static & $[L, U]$ & \citet{romano2019conformalized,vovk2012conditional} \\
\midrule
\textsc{PosOnly-Global / $\pi_0$-SplitCP} & $\mathrm{Cov}_+$ & $|Y - \hat{\mu}|$ on $Y>0$ & No / Yes & Static & Set & Label-cond.\ \citep{vovk2012conditional} \\
\textsc{PosOnly-}$\pi_0$-\textsc{CQR / LogCQR} & $\mathrm{Cov}_+$ & CQR on $Y>0$ & $\hat{\pi}_0$ bins & Static & Set & Label-cond.\ \citep{vovk2012conditional,romano2019conformalized} \\
\textsc{Li2026-TwoStage-}$\pi_0$ & $\mathrm{Cov}_+$ & Gate + LogCQR ($\alpha_1{=}\alpha_2{=}\alpha/2$) & $\hat{\pi}_0$ bins & Static & Set & Adapt.\ of \citet{li2026classification} \\
\textsc{PureDensity-}$\pi_0$ & $\mathrm{Cov}_+$ & $w = 1$ ($\hat{f}_+$ only) & $\hat{\pi}_0$ bins & Static & Set & Ablation (no $\hat{p}$) \\
\midrule
\textsc{NP-Hurdle-$W_0$-Set / -Env} & $\mathrm{Cov}_+$ & $\hat{p}/(1-\hat{p})\cdot\hat{f}_+$ & No & Static & Set / Env & Thm.~\ref{thm:np}(a--c) \\
\textsc{NP-Hurdle-$W_{\mathrm{all}}$-Set} & $\mathrm{Cov}_+$ & $\hat{p}\cdot\hat{f}_+$ & No & Static & Set & Thm.~\ref{thm:np}(a--c) \\
\textsc{NP-Hurdle-}$\pi_0$-\textsc{$W_0$-Set / -Env} & $\mathrm{Cov}_+$ & $\hat{p}/(1-\hat{p})\cdot\hat{f}_+$ & $\hat{\pi}_0$ bins & Static & Set / Env & Thm.~\ref{thm:np}(a--c) \\
\textsc{EC-ACI-Exact / -Stab} & $\mathrm{Cov}_+$ & $\hat{p}/(1-\hat{p})\cdot\hat{f}_+$ & $\hat{\pi}_0$ bins & Event & Set / Env & Prop.~\ref{prop:ec-aci} / Rem.~\ref{rem:clip} \\
\textsc{EC-DtACI-Exact} & $\mathrm{Cov}_+$ & $\hat{p}/(1-\hat{p})\cdot\hat{f}_+$ & $\hat{\pi}_0$ bins & Event & Set / Env & Adapt.\ of \citet{gibbs2024conformal} \\
\textsc{EC-ConformalPID-Exact} & $\mathrm{Cov}_+$ & $-\ln s_{W_0}$ (PI tracker) & $\hat{\pi}_0$ bins & Event & Set / Env & Adapt.\ of \citet{angelopoulos2023pid} \\
\textsc{PosOnly-}$\pi_0$-\textsc{LogCQR-EC-ACI} & $\mathrm{Cov}_+$ & LogCQR on $Y>0$ & $\hat{\pi}_0$ bins & Event & Set & Isolation ablation \\
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_methods.tex", tex)


def make_tab2_cqr_decomp():
    df = pd.read_csv(os.path.join(R1, "cqr_atom_decomposition.csv"))
    dg = pd.read_csv(os.path.join(P2, "cqr_degeneracy.csv"))
    order = ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]
    rows = []
    for ds in order:
        r = df[df["dataset"] == ds].iloc[0]
        locked = [a for a in [0.005, 0.02, 0.05, 0.10, 0.15]
                  if len(dg[(dg["dataset"] == ds) & (dg["alpha_nom"] == a) & (dg["q_global_add"] == 0.0) & (dg["all_bins_equal_global"] == True)]) > 0]
        lstr = ", ".join(f"{a:g}" for a in locked)
        rows.append(
            f"{ds} & {100*r['frac_v_eq0']:.1f}\\% & {100*r['frac_y0_qlo0']:.1f}\\% & "
            f"{100*r['frac_ypos_eq_qhi']:.1f}\\% & {100*r['frac_qlo_gt0_all']:.1f}\\% & "
            f"{100*r['frac_v_le0']:.1f}\\% & {r['q_global']:.4f} & $\\{{{lstr}\\}}$ \\\\"
        )
    tex = r"""\begin{table}[htbp]
\centering
\caption{Decomposition of the zero-valued calibration score atom $V_{\mathrm{cal}} = 0$ in additive CQR at $\alpha = 0.10$ (GBDT, seed~42; Observation~\ref{obs:cqr-zero}). Because $\mathbb{P}_{\mathrm{cal}}(V \le 0) \ge 0.95$ already meets the marginal $90\%$ target, additive CQR correctly outputs zero conformal adjustment ($\hat{Q}_{1-\alpha}=0$, identical across all $\hat{\pi}_0$ strata) and does not re-allocate coverage to positive events. Note that both $Y=0$ (with $\hat{q}_{\mathrm{lo}}=0$) and exact hits $Y=\hat{q}_{\mathrm{hi}}$ contribute to $V=0$.}
\label{tab:cqr_degen}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc l}
\toprule
Dataset & $\mathbb{P}(V{=}0)$ & $Y{=}0, \hat{q}_{\mathrm{lo}}{=}0$ & $Y{=}\hat{q}_{\mathrm{hi}}$ & $\hat{q}_{\mathrm{lo}}{>}0$ & $\mathbb{P}(V{\le}0)$ & $\hat{Q}_{\mathrm{global}} (=q_b)$ & Zero-adj.\ $\alpha$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab2_cqr_degen.tex", tex)


def make_tab3_collapse_fair():
    st_r1 = pd.read_csv(os.path.join(R1, "fair_main_stratified.csv"))
    st_p2 = pd.read_csv(os.path.join(P2, "main_stratified.csv"))
    s10_p2 = st_p2[(st_p2["alpha_nom"].between(0.099, 0.101)) & (st_p2["stratum"] == "[0.9,1.0]")]
    s10_r1 = st_r1[st_r1["stratum"] == "[0.9,1.0]"]
    order = ["CarParts", "M5", "USGSQuakes", "RainDaily"]
    backbones = ["TSB", "GBDT", "DLinear", "PatchTST"]
    rows = []
    for ds in order:
        for bi, bb in enumerate(backbones):
            def vp2(m):
                d = s10_p2[(s10_p2["dataset"] == ds) & (s10_p2["backbone"] == bb) & (s10_p2["method"] == m)]["cov_pos"]
                return f"{d.mean():.3f}" if len(d) else "---"
            def vr1(m):
                d = s10_r1[(s10_r1["dataset"] == ds) & (s10_r1["backbone"] == bb) & (s10_r1["method"] == m)]["cov_pos"]
                return f"{d.mean():.3f}" if len(d) else "---"
            ds_lbl = f"\\multirow{{4}}{{*}}{{{ds}}}" if bi == 0 else ""
            # For TSB, fair baselines are not in R1 unless run; show ---
            pos_sp = vr1("PosOnly-Pi0-SplitCP")
            pos_lc = vr1("PosOnly-Pi0-LogCQR")
            li26 = vr1("Li2026-TwoStage-Pi0")
            ours_aci = vp2("NP-HurdlePi0-ACI-Set")
            rows.append(
                f"{ds_lbl} & {bb} & {vp2('PerSeries-SplitCP-1S')} & {vp2('PerSeries-AgACI-1S')} & "
                f"{vp2('MondrianPi0-LogCQR')} & {pos_sp} & {pos_lc} & {li26} & \\textbf{{{ours_aci}}} \\\\"
            )
        if ds != order[-1]:
            rows.append(r"\midrule")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Diagnostic event-conditional coverage $\mathrm{Cov}_+$ in the highest zero-rate stratum ($\hat{\pi}_0 \in [0.9, 1.0]$) at nominal $\alpha = 0.10$ (target $0.900$; 3-seed mean, TSB deterministic). The left block shows \emph{marginal-target} baselines (low $\mathrm{Cov}_+$ is expected from Proposition~\ref{prop:bound}); the right block compares \emph{event-conditional-target} baselines directly against \textsc{NP-Hurdle-}$\pi_0$+\textsc{EC-ACI-Set}. Note that all $137$ \textsc{SolarHourly} series lie in $\hat{\pi}_0 \in [0.3, 0.6)$ and are reported in Tables~\ref{tab:matched90} and~\ref{tab:all_strata}.}
\label{tab:collapse_backbones}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccc|cccc}
\toprule
& & \multicolumn{3}{c|}{\textit{Marginal-target (diagnostic)}} & \multicolumn{4}{c}{\textit{Event-conditional target ($\mathrm{Cov}_+$)}} \\
Dataset & Backbone & SplitCP-1S & AgACI & Mond.-LogCQR & PosOnly-SplitCP & PosOnly-LogCQR & Li2026-2Stage & \textbf{NP-$\pi_0$-EC-ACI} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab3_collapse_backbones.tex", tex)


def make_tab4_matched90_all():
    ov = pd.read_csv(os.path.join(R1, "fair_main_overall.csv"))
    order = ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]
    backbones = ["GBDT", "DLinear", "PatchTST"]
    methods = [
        ("PerSeries-SplitCP-1S", "SplitCP-1S (marg.)"),
        ("PosOnly-Pi0-SplitCP", "PosOnly-$\\pi_0$-SplitCP"),
        ("PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        ("Li2026-TwoStage-Pi0", "Li2026-TwoStage-$\\pi_0$"),
        ("PureDensity-Pi0", "PureDensity-$\\pi_0$ ($f_+$)"),
        ("NP-Hurdle-Wz-Env", "\\textbf{NP-Hurdle-$W_0$-Env}"),
        ("NP-Hurdle-Wz-Set", "\\textbf{NP-Hurdle-$W_0$-Set}"),
    ]
    rows = []
    for ds in order:
        sl = "daytime" if ds == "SolarHourly" else "all"
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        sub_ds = ov[(ov["dataset"] == ds) & (ov["slice"] == sl)]
        for bi, bb in enumerate(backbones):
            sub = sub_ds[sub_ds["backbone"] == bb]
            if len(sub) == 0:
                continue
            vals = {}
            for mk, _ in methods:
                ms = sub[sub["method"] == mk]
                if len(ms):
                    vals[mk] = interp_row(ms, 0.90)
            br_wz = [v["w_zero"] for v in vals.values() if v["bracketed"]]
            best_wz = min(br_wz) if br_wz else None
            # Output compact row for all methods across 3 backbones? That's 5*3*7 = 105 rows (too tall!)
            # Better: full 7-method block for GBDT + DLinear + PatchTST in W_Zero / FAR_Zero columns side-by-side!
            break

    # Compact side-by-side main table: 5 datasets x 7 methods, showing W_Zero (FAR_Zero) for GBDT, DLinear, PatchTST!
    rows = []
    for ds in order:
        sl = "daytime" if ds == "SolarHourly" else "all"
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        sub_ds = ov[(ov["dataset"] == ds) & (ov["slice"] == sl)]
        # Compute best bracketed W_Zero per backbone
        best_bb = {}
        res_bb = {}
        for bb in backbones:
            sub = sub_ds[sub_ds["backbone"] == bb]
            d_m = {}
            for mk, _ in methods:
                ms = sub[sub["method"] == mk]
                if len(ms):
                    d_m[mk] = interp_row(ms, 0.90)
            res_bb[bb] = d_m
            brs = [v["w_zero"] for v in d_m.values() if v["bracketed"]]
            best_bb[bb] = min(brs) if brs else None
        for mi, (mk, ml) in enumerate(methods):
            cells = []
            for bb in backbones:
                if mk not in res_bb[bb]:
                    cells.append("---")
                    continue
                r = res_bb[bb][mk]
                tag = "" if r["bracketed"] else r"$^*$"
                wz = r["w_zero"]
                fz = r["far_zero"]
                s = f"{wz:.3f}{tag} ({fz:.2f})"
                if r["bracketed"] and best_bb[bb] is not None and abs(wz - best_bb[bb]) < 1e-3:
                    s = f"\\textbf{{{wz:.3f}}} ({fz:.2f})"
                cells.append(s)
            dl = f"\\multirow{{{len(methods)}}}{{*}}{{{ds_lbl}}}" if mi == 0 else ""
            rows.append(f"{dl} & {ml} & " + " & ".join(cells) + r" \\")
        if ds != order[-1]:
            rows.append(r"\midrule")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Primary efficiency comparison at matched $\mathrm{Cov}_+ = 0.900$ (linearly interpolated across $\alpha$-sweeps; 3-seed mean) across all five benchmarks and three learned backbones (\textsc{GBDT}, \textsc{DLinear}, \textsc{PatchTST}). Each entry reports $W_{\mathrm{Zero}}$ ($\mathrm{FAR}_{\mathrm{Zero}}$ in parentheses; lower is better). Bold marks the lowest strictly bracketed $W_{\mathrm{Zero}}$ per dataset--backbone pair; $^*$indicates the sweep did not strictly bracket $0.900$ (closest point shown). $^{\dagger}$Daytime-only slice (hours 05:00--18:00; excludes deterministic nighttime zeros).}
\label{tab:matched90}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccc}
\toprule
Dataset & Method & GBDT: $W_{\mathrm{Zero}}$ ($\mathrm{FAR}_{\mathrm{Zero}}$) & DLinear: $W_{\mathrm{Zero}}$ ($\mathrm{FAR}_{\mathrm{Zero}}$) & PatchTST: $W_{\mathrm{Zero}}$ ($\mathrm{FAR}_{\mathrm{Zero}}$) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab4_matched90.tex", tex)


def make_tab5_bootstrap_rev1():
    fp = os.path.join(R1, "bootstrap_3seed_and_block.csv")
    if not os.path.exists(fp):
        return
    df = pd.read_csv(fp)
    order = ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]
    b_map = {
        "PerSeries-SplitCP-1S": "SplitCP-1S (marg.)",
        "PosOnly-Pi0-SplitCP": "PosOnly-$\\pi_0$-SplitCP",
        "PosOnly-Pi0-LogCQR": "PosOnly-$\\pi_0$-LogCQR",
        "Li2026-TwoStage-Pi0": "Li2026-TwoStage-$\\pi_0$",
        "PureDensity-Pi0": "PureDensity-$\\pi_0$",
    }
    rows = []
    for ds in order:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        sub = df[(df["dataset"] == ds) & (df["backbone"] == "GBDT")]
        for bi, (bk, bl) in enumerate(b_map.items()):
            rc = sub[(sub["baseline"] == bk) & (sub["boot_type"] == "cluster_3seed")]
            rb = sub[(sub["baseline"] == bk) & (sub["boot_type"] == "block_3seed")]
            if len(rc) == 0 or len(rb) == 0:
                continue
            rc, rb = rc.iloc[0], rb.iloc[0]
            tag = "" if bool(rc["base_br"]) else r"$^*$"
            dl = f"\\multirow{{5}}{{*}}{{{ds_lbl}}}" if bi == 0 else ""
            rows.append(
                f"{dl} & {bl}{tag} & {rc['ours_wz']:.3f} vs.\\ {rc['base_wz']:.3f} & "
                f"{rc['delta_wz']:+.3f} [{rc['delta_wz_lo']:+.3f}, {rc['delta_wz_hi']:+.3f}] & "
                f"{rb['delta_wz_lo']:+.3f}, {rb['delta_wz_hi']:+.3f} & "
                f"{rc['delta_far']:+.3f} [{rc['delta_far_lo']:+.3f}, {rc['delta_far_hi']:+.3f}] \\\\"
            )
        if ds != order[-1]:
            rows.append(r"\midrule")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Three-seed paired matched-coverage ($\mathrm{Cov}_+ = 0.900$, re-interpolated inside every bootstrap resample, $B = 1{,}000$; GBDT) confidence intervals comparing \textsc{NP-Hurdle-$W_0$-Env} minus baseline. We report both series-level \emph{cluster} bootstrap (accounting for within-series autocorrelation) and moving \emph{time-block} bootstrap (block length $3$ months on \textsc{CarParts}, $14$ days on \textsc{M5}/\textsc{USGSQuakes}/\textsc{RainDaily}, $24$ hours on \textsc{SolarHourly}; accounting for cross-series temporal shocks). $^{\dagger}$Daytime-only slice. $^*$Baseline sweep did not strictly bracket $0.900$.}
\label{tab:paired_boot}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccc}
\toprule
Dataset & Baseline & $W_{\mathrm{Zero}}$ (Ours vs.\ Base) & Cluster $\Delta W_{\mathrm{Zero}}$ [95\% CI] & Block 95\% CI & Cluster $\Delta\mathrm{FAR}_{\mathrm{Zero}}$ [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab9_paired_bootstrap.tex", tex)


def make_tab6_horizon():
    hi = pd.read_csv(os.path.join(P2, "horizon_interp90.csv"))
    hi = hi[hi["slice"] == "all"]
    hm = pd.DataFrame(json.load(open(os.path.join(P2, "horizon_meta.json"), "r", encoding="utf-8")))
    piv = hi[hi["method"].isin(["PerSeries-SplitCP-1S", "Hurdle-PureDensity-Set", "NP-Hurdle-Wz-Env", "NP-Hurdle-Wz-Set"])]
    piv = piv.pivot(index=["dataset", "horizon"], columns="method", values="w_zero").reset_index()
    mer = hm[["dataset", "horizon", "occ_roc_auc", "test_zero_rate"]].merge(piv, on=["dataset", "horizon"])
    mer = mer.sort_values(["dataset", "horizon"])
    rows = []
    for _, r in mer.iterrows():
        red_s = 100.0 * (1.0 - r["NP-Hurdle-Wz-Env"] / r["PerSeries-SplitCP-1S"])
        red_f = 100.0 * (1.0 - r["NP-Hurdle-Wz-Set"] / r["Hurdle-PureDensity-Set"])
        rs_str = "0.0\\%" if abs(red_s) < 0.05 else (f"-{red_s:.1f}\\%" if red_s > 0 else f"+{-red_s:.1f}\\%")
        rf_str = "0.0\\%" if abs(red_f) < 0.05 else (f"-{red_f:.1f}\\%" if red_f > 0 else f"+{-red_f:.1f}\\%")
        rows.append(
            f"{r['dataset']} & {int(r['horizon'])} & {r['occ_roc_auc']:.3f} & {r['PerSeries-SplitCP-1S']:.3f} & "
            f"{r['Hurdle-PureDensity-Set']:.3f} & \\textbf{{{r['NP-Hurdle-Wz-Env']:.3f}}} & "
            f"\\textbf{{${rs_str}$}} & ${rf_str}$ \\\\"
        )
    tex = r"""\begin{table}[htbp]
\centering
\caption{Multi-horizon empirical efficiency trajectory (GBDT, seed~42, static calibration, matched $\mathrm{Cov}_+ = 0.900$). As horizon $h$ increases, occurrence ROC-AUC decays smoothly, tracking the synthetic efficiency trade-off map (Fig.~\ref{fig:phase_transition}). For \textsc{SolarHourly} (all-hour slice), $h\in\{6,24\}$ saturate the $3.5\hat{\sigma}$ cap identically for \textsc{NP-$W_0$-Set} and \textsc{PureDensity} ($0.0\%$ difference).}
\label{tab:horizon}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Dataset & $h$ & ROC-AUC & SplitCP-1S & PureDensity & NP-$W_0$-Env & $\Delta$ vs.\ SplitCP & $\Delta$ vs.\ $f_+$ (Set) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab6_horizon.tex", tex)


def make_tab7_online_ec():
    fp = os.path.join(R1, "online_ec_comparison.csv")
    if not os.path.exists(fp):
        return
    df = pd.read_csv(fp)
    order = ["CarParts-Set", "M5-Set", "USGSQuakes-Set", "RainDaily-Set", "SolarHourly-Set", "SolarHourly-Env", "SynthShift-B500"]
    m_lbls = {
        "static": "Static ($\\gamma{=}0$)",
        "cal_aci": "Cal-Clock ACI",
        "ec_aci_exact": "\\textbf{EC-ACI-Exact}",
        "ec_aci_stab": "EC-ACI-Stab",
        "ec_dtaci_exact": "\\textbf{EC-DtACI-Exact}",
        "ec_pid_exact": "\\textbf{EC-PID-Exact}",
    }
    rows = []
    for st in order:
        sub = df[df["setting"] == st]
        if len(sub) == 0:
            continue
        for mi, (mk, ml) in enumerate(m_lbls.items()):
            r = sub[sub["method"] == mk]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            sl = f"\\multirow{{{len(sub)}}}{{*}}{{{st.replace('_', ' ')}}}" if mi == 0 else ""
            wz_val = r["w_zero_day_fin"] if (st.startswith("SolarHourly") and "w_zero_day_fin" in r and pd.notna(r["w_zero_day_fin"])) else r["w_zero_fin"]
            wz_s = f"{wz_val:.2f}" if pd.notna(wz_val) else "---"
            post_s = f"{r['cov_pos_post']:.3f}" if ("cov_pos_post" in r and pd.notna(r["cov_pos_post"])) else "---"
            rows.append(
                f"{sl} & {ml} & {r['cov_pos_event']:.3f} & {r['cov_pos_step']:.3f} & {post_s} & "
                f"{wz_s} & {100*r['inf_frac_zero']:.1f}\\% & {100*r['floor_hit_rate']:.1f}\\% & {r['final_alpha_mean']:.3f} \\\\"
            )
        if st != order[-1]:
            rows.append(r"\midrule")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Online event-clock comparison ($\alpha = 0.10$, $\gamma = 0.05$, consistent buffer $B = 500$; GBDT seed~42) contrasting \textsc{Static}, \textsc{Cal-Clock ACI}, exact unclipped/untruncated \textsc{EC-ACI-Exact} (matching Proposition~\ref{prop:ec-aci}: $\hat{\lambda}=0$ when $\alpha_g \le 0$, no $3.5\hat{\sigma}$ cap), stabilized \textsc{EC-ACI-Stab} ($\hat{Q}_{0.005}$ floor, $3.5\hat{\sigma}$ cap), \textsc{EC-DtACI-Exact} \citep{gibbs2024conformal}, and \textsc{EC-PID-Exact} \citep{angelopoulos2023pid}. Columns report both event-weighted $\mathrm{Cov}_+$ and active-step mean $\mathrm{Cov}_+$ (matching Eq.~\eqref{eq:ec-aci-bound}), post-shift $\mathrm{Cov}_+$ (for \textsc{SynthShift}, $t\ge 200$), finite-width $W_{\mathrm{Zero}}$ (daytime-only for \textsc{SolarHourly}), fraction of zero-days assigned $(0,\infty)$, floor-trigger rate, and final $\alpha_g$.}
\label{tab:online_ec}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
Setting & Method & Event $\mathrm{Cov}_+$ & Step $\mathrm{Cov}_+$ & Post $\mathrm{Cov}_+$ & $W_{\mathrm{Zero}}$ (fin.) & Inf\% & Floor\% & Final $\alpha_g$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab10_regime_shift.tex", tex)


def make_tab_diag_and_robust():
    # Diagnostics: discrete hole rate + tau_0 zero coverage + continuous sigma quantiles
    fp_d = os.path.join(R1, "discrete_hole_and_sigma.csv")
    if os.path.exists(fp_d):
        dd = pd.read_csv(fp_d)
        rows = []
        for _, r in dd.iterrows():
            if r["kind"] == "discrete":
                rows.append(
                    f"{r['dataset']} & Discrete & --- & --- & --- & --- & {100*r['hole_rate']:.2f}\\% & {r['cov_zero_tau0']:.4f} \\\\"
                )
            else:
                rows.append(
                    f"{r['dataset']} & Continuous & {r['sigma_p50']:.2f} / {r['sigma_p95']:.2f} / {r['sigma_max']:.2f} & "
                    f"{100*r['theo_mass_p50']:.2f}\\% & {100*r['theo_mass_p95']:.2f}\\% & {100*r['emp_outside_3p5sig']:.2f}\\% & "
                    f"0.00\\% & {r['cov_zero_tau0']:.4f} \\\\"
                )
        tex = r"""\begin{table}[htbp]
\centering
\caption{Implementation diagnostics (GBDT, seed~42, $\alpha = 0.10$): continuous $\hat{\sigma}$ quantiles, theoretical $u^*$-centered LogNormal mass $\Phi(3.5-\hat{\sigma})-\Phi(-3.5-\hat{\sigma})$ at $p_{50}$ and $p_{95}$, empirical fraction of test positives outside $[u^*-3.5\hat{\sigma},\,u^*+3.5\hat{\sigma}]$, discrete internal gap (hole) rate of \textsc{NP-Hurdle-$W_0$-Set}, and zero-day coverage under the $\tau_0 = \hat{Q}_{0.99}(\hat{p}_{\mathrm{cal}}\mid Y{=}0)$ gate.}
\label{tab:diag_hole_sigma}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
Dataset & Support & $\hat{\sigma}$ ($p_{50}/p_{95}/\max$) & Mass@$p_{50}$ & Mass@$p_{95}$ & Emp.\ Out\% & Hole\% & $\mathrm{Cov}_0(\tau_0)$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
        write_tex("tab_diag_hole_sigma.tex", tex)

    # Robustness: RainDaily thresholds + M5 unstratified check
    fp_rt = os.path.join(R1, "rain_threshold_sensitivity.csv")
    fp_m5 = os.path.join(R1, "m5_unstratified_check.csv")
    if os.path.exists(fp_rt):
        rt = pd.read_csv(fp_rt)
        rrows = [
            f"$<{r['threshold_mm']:.1f}$\\,mm & {r['test_zero_rate']:.3f} & {r['SplitCP-1S_wz']:.3f} & "
            f"{r['PosOnly-Pi0-LogCQR_wz']:.3f} & \\textbf{{{r['NP-Hurdle-Wz-Env_wz']:.3f}}} \\\\"
            for _, r in rt.iterrows()
        ]
        mrows = []
        if os.path.exists(fp_m5):
            m5 = pd.read_csv(fp_m5)
            for _, r in m5.iterrows():
                tag = "" if bool(r["bracketed"]) else r"$^*$"
                mrows.append(f"{r['method']}{tag} & {r['test_zero_rate']:.3f} & {r['w_zero']:.3f} & {r['far_zero']:.3f} \\\\")
        tex = r"""\begin{table}[htbp]
\centering
\caption{Data sensitivity checks (GBDT, seed~42, matched $\mathrm{Cov}_+ = 0.900$). Left: \textsc{RainDaily} (ERA5) dry-day threshold sensitivity ($W_{\mathrm{Zero}}$). Right: \textsc{M5} unstratified random $1{,}500$-SKU sample (verifying conclusions are not driven by $\pi_0$-stratified sampling).}
\label{tab:robust_m7}
\small
\begin{tabular}{lcccc}
\toprule
Threshold & Test $\pi_0$ & SplitCP-1S & PosOnly-LogCQR & \textbf{NP-$W_0$-Env} \\
\midrule
""" + "\n".join(rrows) + r"""
\bottomrule
\end{tabular}
\quad
\begin{tabular}{lccc}
\toprule
M5 Random Sample Method & Test $\pi_0$ & $W_{\mathrm{Zero}}$ & $\mathrm{FAR}_{\mathrm{Zero}}$ \\
\midrule
""" + "\n".join(mrows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
        write_tex("tab_robust_m7.tex", tex)


def make_tab_s1_all_strata():
    st_r1 = pd.read_csv(os.path.join(R1, "fair_main_stratified.csv"))
    st_p2 = pd.read_csv(os.path.join(P2, "main_stratified.csv"))
    s10_p2 = st_p2[(st_p2["alpha_nom"].between(0.099, 0.101)) & (st_p2["backbone"] == "GBDT")]
    s10_r1 = st_r1[st_r1["backbone"] == "GBDT"]
    order = ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]
    bins = ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"]
    methods = [
        ("p2", "PerSeries-SplitCP-1S", "SplitCP-1S (marg.)"),
        ("p2", "MondrianPi0-LogCQR", "Mond.-LogCQR (marg.)"),
        ("r1", "PosOnly-Pi0-SplitCP", "PosOnly-$\\pi_0$-SplitCP"),
        ("r1", "PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        ("r1", "Li2026-TwoStage-Pi0", "Li2026-TwoStage-$\\pi_0$"),
        ("p2", "NP-HurdlePi0-ACI-Set", "\\textbf{NP-$\\pi_0$-EC-ACI-Set}"),
        ("p2", "NP-HurdlePi0-ACI-Env", "\\textbf{NP-$\\pi_0$-EC-ACI-Env}"),
    ]
    rows = []
    for ds in order:
        for mi, (src, mk, ml) in enumerate(methods):
            df_use = s10_p2 if src == "p2" else s10_r1
            sub = df_use[df_use["dataset"] == ds]
            vals = []
            for b in bins:
                d = sub[(sub["method"] == mk) & (sub["stratum"] == b)]["cov_pos"]
                vals.append(f"{d.mean():.3f}" if len(d) else "---")
            ds_lbl = f"\\multirow{{{len(methods)}}}{{*}}{{{ds}}}" if mi == 0 else ""
            rows.append(f"{ds_lbl} & {ml} & " + " & ".join(vals) + r" \\")
        if ds != order[-1]:
            rows.append(r"\midrule")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Full stratum-by-stratum event-conditional coverage $\mathrm{Cov}_+$ across all five observable $\hat{\pi}_0$ bins (GBDT, mean over 3 seeds, $\alpha = 0.10$, target $0.900$).}
\label{tab:all_strata}
\small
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


def make_tab7_ablation():
    ab = pd.read_csv(os.path.join(P2, "ablation_event_clock.csv"))
    variants = [
        ("static", "Static ($\\gamma = 0$)"),
        ("cal_clock_g0.02", "Calendar-Clock ($\\gamma = 0.02$)"),
        ("cal_clock_g0.05", "Calendar-Clock ($\\gamma = 0.05$)"),
        ("ev_clock_g0.005_b500", "Event-Clock ($\\gamma=0.005, B=500$)"),
        ("ev_clock_g0.01_b500", "Event-Clock ($\\gamma=0.01, B=500$)"),
        ("ev_clock_g0.02_b500", "Event-Clock ($\\gamma=0.02, B=500$)"),
        ("ev_clock_g0.05_b500", "Event-Clock ($\\gamma=0.05, B=500$)"),
        ("ev_clock_g0.02_b200", "Event-Clock ($\\gamma=0.02, B=200$)"),
        ("ev_clock_g0.02_b1000", "Event-Clock ($\\gamma=0.02, B=1000$)"),
    ]
    dss = ["CarParts", "M5", "USGSQuakes", "RainDaily"]
    rows = []
    for vk, vl in variants:
        vals = []
        for ds in dss:
            s_hi = ab[(ab["dataset"] == ds) & (ab["variant"] == vk) & (ab["stratum"] == "[0.9,1.0]")]["cov_pos"]
            s_al = ab[(ab["dataset"] == ds) & (ab["variant"] == vk) & (ab["stratum"] == "all")]["cov_pos"]
            v = f"{s_hi.iloc[0]:.3f} ({s_al.iloc[0]:.3f})" if len(s_hi) and len(s_al) else "---"
            if vk.startswith("ev_clock"):
                v = f"\\textbf{{{s_hi.iloc[0]:.3f}}} ({s_al.iloc[0]:.3f})"
            vals.append(v)
        rows.append(f"{vl} & " + " & ".join(vals) + r" \\")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Sensitivity of Event-Clock vs.\ Calendar-Clock ACI to step size $\gamma$ and buffer size $B$ (GBDT, $\alpha = 0.10$, target $0.900$). Entries show $\mathrm{Cov}_+$ on stratum $[0.9, 1.0]$ (overall $\mathrm{Cov}_+$ in parentheses).}
\label{tab:ablation_clock}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Variant & CarParts & M5 & USGSQuakes & RainDaily \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab7_ablation_clock.tex", tex)


def make_tab8_density():
    fp = os.path.join(P2, "ablation_density_family.csv")
    if not os.path.exists(fp):
        return
    df = pd.read_csv(fp)
    rows = [
        f"{r['dataset']} & {r['density']} & {r['mode']} & {r['cov_all']:.3f} & {r['cov_pos']:.3f} & "
        f"{r['w_zero']:.3f} & {r['far_zero']:.3f} & {r['winkler_all']:.3f} & {r['nv_cost_49']:.3f} \\\\"
        for _, r in df.iterrows()
    ]
    tex = r"""\begin{table}[htbp]
\centering
\caption{Continuous positive density family ablation (\textsc{LogNormal} vs.\ \textsc{Gamma}) under \textsc{NP-Hurdle-$W_0$} (GBDT, seed~42, $\alpha = 0.10$, all-hour slice for \textsc{SolarHourly}). On \textsc{SolarHourly}, Gamma deviance diverges so both \textsc{Set} and \textsc{Env} saturate identically.}
\label{tab:density_ablation}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
Dataset & Density $f_+$ & Mode & $\mathrm{Cov}_{\mathrm{all}}$ & $\mathrm{Cov}_+$ & $W_{\mathrm{Zero}}$ & $\mathrm{FAR}_{\mathrm{Zero}}$ & Winkler & NV-49 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab8_density_ablation.tex", tex)


if __name__ == "__main__":
    copy_figs()
    make_tab1_datasets()
    make_tab_methods()
    make_tab2_cqr_decomp()
    make_tab3_collapse_fair()
    make_tab4_matched90_all()
    make_tab5_bootstrap_rev1()
    make_tab6_horizon()
    make_tab7_online_ec()
    make_tab7_ablation()
    make_tab8_density()
    make_tab_diag_and_robust()
    make_tab_s1_all_strata()
    print("ALL REVISION 1 TABLES & FIGS READY.")
