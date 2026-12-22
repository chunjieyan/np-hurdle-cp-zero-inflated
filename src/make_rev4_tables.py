"""Generate ALL Round 4 LaTeX tables directly from results_rev4/*.csv, results_rev3/*.csv,
results_rev2/*.csv, and results_phase2/*.csv (zero manual transcription).
Promotes stratified static NP-Pi0-Hurdle-W0-Env to PRIMARY (R1 Scheme A).
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

ROOT = r"d:\谷歌\反重力\第五篇"
R4 = os.path.join(ROOT, "results_rev4")
R3 = os.path.join(ROOT, "results_rev3")
R2 = os.path.join(ROOT, "results_rev2")
R1 = os.path.join(ROOT, "results_rev1")
P2 = os.path.join(ROOT, "results_phase2")
TAB_DIR = os.path.join(ROOT, "paper", "tables")
os.makedirs(TAB_DIR, exist_ok=True)


def write_tex(name: str, body: str) -> None:
    p = os.path.join(TAB_DIR, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(body)
    print(f"Wrote {p}")


def interp_all(sub: pd.DataFrame, target: float = 0.90) -> dict:
    cols = [c for c in ["cov_pos", "w_all", "w_zero", "w_pos", "far_zero", "winkler_all", "nv_cost_49"] if c in sub.columns]
    s = sub.groupby("alpha_nom", as_index=False)[cols].mean().sort_values("alpha_nom").reset_index(drop=True)
    cp = s["cov_pos"].to_numpy(dtype=float)
    best = None
    for i in range(len(s) - 1):
        c0, c1 = cp[i], cp[i + 1]
        if (c0 <= target <= c1) or (c1 <= target <= c0):
            if abs(c1 - c0) < 1e-12:
                r = s.iloc[i].to_dict()
            else:
                t = (target - c0) / (c1 - c0)
                r = {c: float((1.0 - t) * s.loc[i, c] + t * s.loc[i + 1, c]) for c in s.columns}
            if best is None or r["w_zero"] < best["w_zero"]:
                r["bracketed"] = True
                best = r
    if best is not None:
        return best
    ic = int(np.argmin(np.abs(cp - target)))
    r = s.iloc[ic].to_dict()
    r["bracketed"] = False
    return r


def make_tab_methods():
    tex = r"""\begin{table}[htbp]
\centering
\caption{Taxonomy of all evaluated conformal methods. \textit{Suffix legend:} ``1S'' = one-sided marginal upper bound $[0, \max(0,\hat{\mu}+q)]$; ``$\pi_0$'' = stratified by observable $\mathrm{Train}+\mathrm{Cal}$ zero-rate bin; ``Env'' = convex operational envelope $[0, \sup C_+]$ (designated primary output; all online \textsc{Env} methods use direct envelope feedback $Y \le U_t$); ``Set'' = raw acceptance set (with $\tau_0$ zero-atom gate); ``Opt'' = single-budget two-fold threshold selection; ``Naive-Half'' = Bonferroni $\alpha/2$ split; ``Exact'' = unclipped/untruncated online update (Prop.~\ref{prop:ec-aci}); ``Stab'' = stabilized online update ($\hat{Q}_{0.005}$ floor and $3.5\hat{\sigma}$ cap); ``Event'' = per-event online update (with batch-size scaling $\gamma_0/|\mathcal{P}_t|$ or $\gamma_0/\sqrt{|\mathcal{P}_t|}$). \textsc{NP-$\hat{p}$-Mondrian-Env} computes quintile edges globally on positive calibration events $\{Y_{\mathrm{cal}} > 0\}$ (not stacked with $\hat{\pi}_0$).}
\label{tab:methods}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccl}
\toprule
Method & Target & Nonconformity / Score & Weight $w(\hat{p})$ & Stratification & Clock & Output & Source / Basis \\
\midrule
\textsc{SplitCP-1S} & Marginal & $Y - \hat{\mu}$ (1S) & --- & Per-series & Static & $[0,U]$ & \citet{vovk2005algorithmic,lei2018distribution} \\
\textsc{AgACI-1S} & Marginal & $Y - \hat{\mu}$ (1S) & --- & Per-series & Calendar & $[0,U]$ & \citet{zaffran2022adaptive} \\
\textsc{Mondrian-}$\pi_0$-\textsc{CQR / LogCQR} & Marginal & CQR (raw / $\log(1{+}y)$) & --- & $\hat{\pi}_0$ bins & Static & $[L,U]$ & \citet{romano2019conformalized,vovk2012conditional} \\
\midrule
\textsc{PosOnly-}$\pi_0$-\textsc{SplitCP} & $\mathrm{Cov}_+ | b$ & $|Y - \hat{\mu}|$ on $Y>0$ & --- & $\hat{\pi}_0$ bins & Static & Set & Label-cond.\ \citep{vovk2012conditional} \\
\textsc{PosOnly-}$\pi_0$-\textsc{LogCQR} & $\mathrm{Cov}_+ | b$ & LogCQR on $Y>0$ & --- & $\hat{\pi}_0$ bins & Static & Set & Label-cond.\ \citep{vovk2012conditional,romano2019conformalized} \\
\textsc{Li2026-Opt-Abs / -LogCQR} & $\mathrm{Cov}_+ | b$ & $|Y{-}\hat{\mu}_+|$ / LogCQR (2-fold) & Gate $\hat{p}{\ge}\tau_r$ & $\hat{\pi}_0$ bins & Static & Set & Single-budget \citet{li2026classification} \\
\textsc{TwoStage-Naive-Half} & $\mathrm{Cov}_+ | b$ & LogCQR ($\alpha_1{=}\alpha_2{=}\alpha/2$) & Gate $\hat{p}{\ge}\tau$ & $\hat{\pi}_0$ bins & Static & Set & Naive Bonferroni split \\
\textsc{PureDensity-}$\pi_0$ & $\mathrm{Cov}_+ | b$ & $w \cdot \hat{f}_+(y \mid x)$ & $1$ & $\hat{\pi}_0$ bins & Static & Set & Ablation (no $\hat{p}$) \\
\midrule
\textbf{\textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}} & $\mathrm{Cov}_+ | b$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{\pi}_0$ bins & Static & Env & Primary; Thm.~\ref{thm:np}(a--c) \\
\textsc{NP-Hurdle-$W_0$-Env / -Set} & Global $\mathrm{Cov}_+$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & None & Static & Env / Set & Global ref.; Thm.~\ref{thm:np}(a--c) \\
\textsc{NP-$\hat{p}$-Mondrian-Env} & $\mathrm{Cov}_+ | \hat{p}\text{-bin}$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & Global $\hat{p}$ quint. & Static & Env & Surprise-event audit \\
\textsc{EC-ACI-Exact / -Stab} & Step $\mathrm{Cov}_+ | b$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{\pi}_0$ bins & Event step & Set / Env & Prop.~\ref{prop:ec-aci} / Rem.~\ref{rem:clip} \\
\textsc{EC-ACI-Event (scaled)} & Event $\mathrm{Cov}_+ | b$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{\pi}_0$ bins & Per-event & Set / Env & $\gamma_0/|\mathcal{P}_t|$ or $\gamma_0/\sqrt{|\mathcal{P}_t|}$ \\
\textsc{EC-DtACI-Exact} & Step $\mathrm{Cov}_+ | b$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{\pi}_0$ bins & Event step & Set / Env & Adapt.\ of \citet{gibbs2024conformal} \\
\textsc{EC-PID-Exact} & Step $\mathrm{Cov}_+ | b$ & $-\ln(w\cdot\hat{f}_+)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{\pi}_0$ bins & Event step & Set / Env & Adapt.\ of \citet{angelopoulos2023pid} \\
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_methods.tex", tex)


def make_tab3_collapse():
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
\caption{Diagnostic $\mathrm{Cov}_+$ in the highest zero-rate stratum ($\hat{\pi}_0 \in [0.9, 1.0]$) at nominal $\alpha = 0.10$ (target $0.900$; 3-seed mean, TSB deterministic). Left: marginal-target baselines (low $\mathrm{Cov}_+$ expected from Proposition~\ref{prop:bound}). Right: $\hat{\pi}_0$-stratified event-conditional methods including \textsc{Li2026-Opt-LogCQR}, static primary \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}, and online \textsc{NP-}$\pi_0$-\textsc{EC-ACI-Stab (Set)} (Remark~\ref{rem:clip}). On \textsc{RainDaily} $[0.9,1.0]$, \textsc{Li2026-Opt-LogCQR} drops to $0.654$ (GBDT), $0.835$ (DLinear), and $0.847$ (PatchTST) due to seasonal shift affecting Stage-1 hard gating (zero fallbacks; Table~\ref{tab:all_strata}).}
\label{tab:collapse_backbones}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccc|ccccc}
\toprule
& & \multicolumn{3}{c|}{\textit{Marginal-target (diagnostic)}} & \multicolumn{5}{c}{\textit{Stratified event-conditional ($\mathrm{Cov}_+ \mid \hat{\pi}_0 \in [0.9,1.0]$)}} \\
Dataset & Backbone & SplitCP-1S & AgACI & Mond.-LogCQR & PosOnly-SplitCP & PosOnly-LogCQR & Li2026-Opt & NP-$\pi_0$-Env & EC-ACI (Stab) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab3_collapse_backbones.tex", tex)


def make_tab4_matched90():
    d2 = pd.read_csv(os.path.join(R2, "li2026_opt_and_secondary.csv"))
    m1g = pd.read_csv(os.path.join(R3, "m1_stratified_np_main.csv"))
    m1n = pd.read_csv(os.path.join(R4, "r1a_neural_strat_sweep.csv"))
    comb = pd.concat([d2, m1g[m1g["method"] == "NP-Pi0-Hurdle-Wz-Env"], m1n], ignore_index=True)

    order = ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]
    backbones = ["GBDT", "DLinear", "PatchTST"]
    strat_methods = [
        ("PosOnly-Pi0-SplitCP", "PosOnly-$\\pi_0$-SplitCP"),
        ("PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        ("Li2026-Opt-Abs", "Li2026-Opt-Abs"),
        ("Li2026-Opt-LogCQR", "Li2026-Opt-LogCQR"),
        ("TwoStage-Naive-Half", "TwoStage-Naive-Half"),
        ("PureDensity-Pi0", "PureDensity-$\\pi_0$ ($f_+$)"),
        ("NP-Pi0-Hurdle-Wz-Env", "\\textbf{NP-$\\pi_0$-Hurdle-$W_0$-Env (Primary)}"),
    ]
    rows = []
    for ds in order:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        res_bb, best_bb = {}, {}
        for bb in backbones:
            sub = comb[(comb["dataset"] == ds) & (comb["backbone"] == bb)]
            dm = {mk: interp_all(sub[sub["method"] == mk], 0.90) for mk, _ in strat_methods if len(sub[sub["method"] == mk])}
            for mk in ["PerSeries-SplitCP-1S", "NP-Hurdle-Wz-Env", "NP-Hurdle-Wz-Set"]:
                if len(sub[sub["method"] == mk]):
                    dm[mk] = interp_all(sub[sub["method"] == mk], 0.90)
            res_bb[bb] = dm
            br_vals = [dm[mk]["w_zero"] for mk, _ in strat_methods if mk in dm and dm[mk]["bracketed"]]
            best_bb[bb] = min(br_vals) if br_vals else None

        mcells = [f"{res_bb[bb]['PerSeries-SplitCP-1S']['w_zero']:.3f}{'' if res_bb[bb]['PerSeries-SplitCP-1S']['bracketed'] else '$^*$'} ({res_bb[bb]['PerSeries-SplitCP-1S']['far_zero']:.2f})" for bb in backbones]
        rows.append(f"\\multirow{{9}}{{*}}{{{ds_lbl}}} & \\textit{{SplitCP-1S (marg.)}} & " + " & ".join(mcells) + r" \\")
        for mk, ml in strat_methods:
            cells = []
            for bb in backbones:
                r = res_bb[bb][mk]
                tag = "" if r["bracketed"] else r"$^*$"
                wz, fz = r["w_zero"], r["far_zero"]
                is_b = r["bracketed"] and best_bb[bb] is not None and abs(wz - best_bb[bb]) < 5e-4
                cells.append(f"\\textbf{{{wz:.3f}}} ({fz:.2f})" if is_b else f"{wz:.3f}{tag} ({fz:.2f})")
            rows.append(f" & {ml} & " + " & ".join(cells) + r" \\")
        ucells = [f"{res_bb[bb]['NP-Hurdle-Wz-Env']['w_zero']:.3f} ({res_bb[bb]['NP-Hurdle-Wz-Env']['far_zero']:.2f})" for bb in backbones]
        rows.append(r" & \textit{NP-Hurdle-$W_0$-Env (global ref.)} & " + " & ".join(ucells) + r" \\")
        if ds != order[-1]:
            rows.append(r"\midrule")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Primary apples-to-apples efficiency comparison at matched $\mathrm{Cov}_+ = 0.900$ (linearly interpolated across adjacent $\alpha$-pairs; 3-seed mean) under the shared per-$\hat{\pi}_0$-bin constraint ($\mathrm{Cov}_+ \mid b$). Each cell reports $W_{\mathrm{Zero}}$ ($\mathrm{FAR}_{\mathrm{Zero}}$ in parentheses; lower is better). Bold marks the lowest strictly bracketed $W_{\mathrm{Zero}}$ among the \emph{stratified event-conditional methods} (including our primary \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}; marginal \textsc{SplitCP-1S} and unstratified global \textsc{NP-Hurdle-$W_0$-Env} are italicized as references). \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} wins on \textsc{CarParts}, \textsc{RainDaily}, and simulated daytime \textsc{SolarHourly} (9/15 vs.\ \textsc{Li2026-Opt-LogCQR}), while \textsc{Li2026-Opt-LogCQR} is narrower on \textsc{M5} and \textsc{USGSQuakes}. $^*$Sweep did not strictly bracket $0.900$. $^{\dagger}$Daytime-only slice (05:00--18:00), \emph{simulated} NREL 2006 PV.}
\label{tab:matched90}
\footnotesize
\renewcommand{\arraystretch}{0.88}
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


def make_tab9_bootstrap():
    df = pd.read_csv(os.path.join(R4, "r1a_gbdt_strat_bootstrap.csv"))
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
    for ds in order:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        sub = df[df["dataset"] == ds]
        for bi, (bk, bl) in enumerate(b_map):
            rc = sub[(sub["baseline"] == bk) & (sub["boot_type"] == "cluster_3seed")].iloc[0]
            rb = sub[(sub["baseline"] == bk) & (sub["boot_type"] == "block_3seed")].iloc[0]
            tag = "" if bool(rc["base_br"]) else r"$^*$"
            dl = f"\\multirow{{6}}{{*}}{{{ds_lbl}}}" if bi == 0 else ""
            rows.append(
                f"{dl} & {bl}{tag} & {rc['ours_wz']:.3f} vs.\\ {rc['base_wz']:.3f} & "
                f"{rc['delta_wz']:+.3f} [{rc['delta_wz_lo']:+.3f}, {rc['delta_wz_hi']:+.3f}] & "
                f"[{rb['delta_wz_lo']:+.3f}, {rb['delta_wz_hi']:+.3f}] & {rc['base_br_frac']:.3f} \\\\"
            )
        if ds != order[-1]:
            rows.append(r"\midrule")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Three-seed paired matched-coverage ($\mathrm{Cov}_+ = 0.900$, re-interpolated inside every resample, $B = 1{,}000$; GBDT) confidence intervals for primary \emph{stratified} \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} minus each stratified baseline under series-level cluster and moving time-block bootstraps ($3$ mo / $14$ d / $24$ h). Negative values favor \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}. Among $29$ strictly bracketed comparisons (excluding \textsc{SolarHourly} \textsc{PureDensity-}$\pi_0$$^*$), $24$ favor \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}, $2$ are statistically indistinguishable (\textsc{CarParts} vs.\ \textsc{PureDensity-}$\pi_0$; \textsc{M5} vs.\ \textsc{TwoStage-Naive-Half}), and $3$ favor the two-stage baseline (\textsc{M5} vs.\ \textsc{Li2026-Opt-LogCQR}; \textsc{USGSQuakes} vs.\ \textsc{Li2026-Opt-LogCQR} and \textsc{TwoStage-Naive-Half}). On \textsc{USGSQuakes}, unstratified \textsc{TwoStage-Naive-Half}'s coarse-grid cluster CI ($[-0.757, -0.097]$) narrows to $[-0.447, -0.109]$ on a dense $\alpha$ grid (step $0.005$; Fig.~\ref{fig:usgs_hist}). $^{\dagger}$Daytime-only simulated PV. $^*$Baseline did not bracket $0.900$.}
\label{tab:paired_boot}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccc}
\toprule
Dataset & Stratified Baseline & $W_{\mathrm{Zero}}$ (Ours vs.\ Base) & Cluster $\Delta W_{\mathrm{Zero}}$ [95\% CI] & Block 95\% CI & Br.\ frac. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab9_paired_bootstrap.tex", tex)


def make_tab_secondary():
    ov = pd.read_csv(os.path.join(R2, "li2026_opt_and_secondary.csv"))
    ovg = ov[ov["backbone"] == "GBDT"]
    m1 = pd.read_csv(os.path.join(R3, "m1_stratified_np_main.csv"))
    comb = pd.concat([ovg, m1[m1["backbone"] == "GBDT"]], ignore_index=True)

    order = ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]
    methods = [
        ("PosOnly-Pi0-SplitCP", "PosOnly-$\\pi_0$-SplitCP"),
        ("PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        ("Li2026-Opt-Abs", "Li2026-Opt-Abs"),
        ("Li2026-Opt-LogCQR", "Li2026-Opt-LogCQR"),
        ("TwoStage-Naive-Half", "TwoStage-Naive-Half"),
        ("PureDensity-Pi0", "PureDensity-$\\pi_0$"),
        ("NP-Pi0-Hurdle-Wz-Env", "\\textbf{NP-$\\pi_0$-Hurdle-$W_0$-Env}"),
        ("NP-Hurdle-Wz-Env", "\\textit{NP-Hurdle-$W_0$-Env (global)}"),
        ("NP-Hurdle-Wz-Set", "\\textit{NP-Hurdle-$W_0$-Set (sec.)}"),
    ]
    cmp_keys = {k for k, _ in methods if k != "NP-Hurdle-Wz-Set"}
    rows = []
    for ds in order:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        sub = comb[comb["dataset"] == ds]
        res_m = {mk: interp_all(sub[sub["method"] == mk], 0.90) for mk, _ in methods if len(sub[sub["method"] == mk])}
        mins = {}
        for col in ["w_all", "w_zero", "far_zero", "winkler_all", "nv_cost_49"]:
            cands = [round(res_m[k][col], 3) for k in cmp_keys if k in res_m and res_m[k]["bracketed"]]
            mins[col] = min(cands) if cands else None

        def fmt(mk, col):
            v = res_m[mk][col]
            is_b = (mk in cmp_keys) and res_m[mk]["bracketed"] and mins[col] is not None and round(v, 3) == mins[col]
            return f"\\textbf{{{v:.3f}}}" if is_b else f"{v:.3f}"

        for mi, (mk, ml) in enumerate(methods):
            tag = "" if res_m[mk]["bracketed"] else r"$^*$"
            dl = f"\\multirow{{{len(methods)}}}{{*}}{{{ds_lbl}}}" if mi == 0 else ""
            rows.append(
                f"{dl} & {ml}{tag} & {fmt(mk,'w_all')} & {res_m[mk]['w_pos']:.3f} & {fmt(mk,'w_zero')} & "
                f"{fmt(mk,'far_zero')} & {fmt(mk,'winkler_all')} & {fmt(mk,'nv_cost_49')} \\\\"
            )
        if ds != order[-1]:
            rows.append(r"\midrule")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Secondary efficiency and cost metrics at matched $\mathrm{Cov}_+ = 0.900$ (GBDT, 3-seed mean; $^{\dagger}$daytime-only simulated PV). Bold marks the lowest strictly bracketed value (ties bolded at 3-decimal display precision) among fair stratified baselines, primary \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}, and global reference \textsc{NP-Hurdle-$W_0$-Env} (excluding secondary \textsc{Set} mode and marginal \textsc{SplitCP-1S}; $W_+$ unbolded). On \textsc{USGSQuakes}, secondary \textsc{Set} attains $W_{\mathrm{All}}=1.280$ and $\mathrm{NV}_{49}=2.863$. On \textsc{SolarHourly}, both \textsc{NP} \textsc{Env} rows trail competitors on all four non-$W_{\mathrm{Zero}}$ metrics. Winkler uses our non-standard Set adaptation ($\alpha=0.10$ penalty). $^*$Did not bracket $0.900$.}
\label{tab:secondary}
\footnotesize
\renewcommand{\arraystretch}{0.86}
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


def make_tab_s1_strata():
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
        if not len(s): return "---"
        r = s.iloc[0]
        if b in ("[0,0.3)", "[0.9,1.0]") and r["cov_pos"] < 0.85:
            return f"{r['cov_pos']:.3f} [{r['ci_lo']:.2f},{r['ci_hi']:.2f}]"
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
\caption{Full stratum-by-stratum $\mathrm{Cov}_+$ across all five observable $\hat{\pi}_0$ bins (GBDT, 3-seed mean, $\alpha = 0.10$, target $0.900$). Every stratum has $n_{\mathrm{cal},1} \ge 255$ and $n_{\mathrm{cal},2} \ge 235$ positive events (\textbf{zero} global-pool fallbacks triggered). Wilson 95\% binomial CIs (3-seed pooled) are shown in brackets for extreme-bin dips $<0.85$: \textsc{Li2026-Opt-LogCQR} on \textsc{RainDaily} $[0.9,1.0]$ ($0.654\,[0.628,0.680]$; seasonal rate drop $\mathrm{Cal}_1=0.048 \to \mathrm{Cal}_2=0.032$) and \textsc{TwoStage-Naive-Half} on \textsc{CarParts} $[0,0.3)$ ($0.686\,[0.658,0.714]$; $\mathrm{Cal}_1=0.664 \to \mathrm{Cal}_2=0.616$) both reflect genuine calibration-to-test shift impacting hard Stage-1 probability gating. On \textsc{SolarHourly} (single bin $[0.3,0.6)$), exact unclipped \textsc{EC-ACI-Exact (Set)} achieves $0.895$ (Table~\ref{tab:online_ec}) vs.\ $0.776$ for \textsc{Stab}.}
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


def make_tab_m2_surprise():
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

    tex = r"""\begin{table}[htbp]
\centering
\caption{Surprise / low-$\hat{p}$ positive-event coverage audit at \emph{matched} overall $\mathrm{Cov}_+ \approx 0.900$ (GBDT, seed~42; each method tuned on a fine $\alpha$ grid so pooled $\mathrm{Cov}_+$ sits closest to $0.900$). Includes both unstratified global \textsc{NP-Hurdle-$W_0$-Env} and primary stratified \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}. Left: $\mathrm{Cov}_+$ by positive-event $\hat{p}$ decile $D_1$ (bottom $10\%$) and quintiles $Q_1, Q_3, Q_5$. Middle: $\mathrm{Cov}_+$ by causal steps since previous $Y>0$. Right: $W_{\mathrm{Zero}}$ at the matched $\alpha$. Note \textsc{SolarHourly} \textsc{Li2026-Opt-LogCQR} drops to $D_1=0.000$ at matched $\alpha=0.11$ ($\mathrm{Cov}_+=0.888$); \textsc{M5} $\text{gap}>20$ collapses to $0.018$ under unstratified global pooling vs.\ $0.542$ stratified. $^{\dagger}$Daytime-only simulated PV.}
\label{tab:m2_surprise}
\footnotesize
\renewcommand{\arraystretch}{0.88}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc|ccc|c}
\toprule
& & & \multicolumn{4}{c|}{By $\hat{p}$ bucket ($\mathrm{Cov}_+$)} & \multicolumn{3}{c|}{By gap since $Y>0$} & \\
Dataset & Method & $\alpha$ ($\mathrm{Cov}_+$) & $D_1$ & $Q_1$ & $Q_3$ & $Q_5$ & $1$ & $6$--$20$ & $>20$ & $W_{\mathrm{Zero}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_m2_surprise.tex", tex)


def make_tab_global_ref():
    g = pd.read_csv(os.path.join(R4, "r1b_global_baselines.csv"))
    rows = []
    ms = ["PosOnly-SplitCP-Global", "PosOnly-LogCQR-Global", "Li2026-Opt-LogCQR-Global", "PureDensity-Global", "NP-Hurdle-Wz-Env-Global"]
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        cells = [f"{interp_all(g[(g['dataset']==ds)&(g['method']==m)], 0.90)['w_zero']:.3f}{'' if interp_all(g[(g['dataset']==ds)&(g['method']==m)], 0.90)['bracketed'] else '$^*$'}" for m in ms]
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        rows.append(f"{ds_lbl} & " + " & ".join(cells) + r" \\")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Global (unstratified) apples-to-apples comparison at matched global $\mathrm{Cov}_+ = 0.900$ (GBDT, 3-seed mean; $W_{\mathrm{Zero}}$, lower is better). Unlike Table~\ref{tab:matched90} (stratified constraint $\mathrm{Cov}_+ \mid b$), \emph{all} methods here pool globally without $\hat{\pi}_0$ bins. \textsc{NP-Hurdle-$W_0$-Env} beats global \textsc{Li2026-Opt-LogCQR} on all $5/5$ datasets (trailing only global \textsc{PosOnly-LogCQR} on \textsc{RainDaily}: $4.704$ vs.\ $4.437$). $^{\dagger}$Daytime-only simulated PV. $^*$Did not bracket $0.900$.}
\label{tab:global_ref}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Dataset & PosOnly-SplitCP & PosOnly-LogCQR & Li2026-Opt-LogCQR & PureDensity ($f_+$) & NP-Hurdle-$W_0$-Env \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_global_ref.tex", tex)


def make_tab_m4_m7():
    mr = pd.read_csv(os.path.join(R3, "m4_li_rstar.csv"))
    mx = pd.read_csv(os.path.join(R3, "m4_li_xfit_sweep.csv"))
    m1 = pd.read_csv(os.path.join(R3, "m1_stratified_np_main.csv"))
    r5 = pd.read_csv(os.path.join(R4, "r5_scaled_event_aci.csv"))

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
    for _, r in r5[r5["method"].isin(["EC-ACI-Event-invB-Exact", "EC-ACI-Event-invSqrtB-Exact", "EC-ACI-Event-invSqrtB-Stab"])].iterrows():
        hi_s = f"{r['hi_ev']:.3f} / {r['hi_st']:.3f}" if pd.notna(r["hi_ev"]) else "---"
        lbl = r["method"].replace("EC-ACI-Event-", "")
        rows_r5.append(f"{r['dataset']}-{r['mode']} & {lbl} & {r['event_cov']:.3f} & {r['step_cov']:.3f} & {hi_s} & {r['w_zero_fin']:.2f} & {100*r['inf_frac']:.1f}\\% \\\\")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Diagnostics for \textsc{Li2026-Opt-LogCQR} fold-splitting cost (top; GBDT seed~42, matched $\mathrm{Cov}_+ = 0.900$; relative change vs.\ \textsc{Opt} in parentheses) and batch-size-scaled \textsc{EC-ACI-Event} (bottom; $\gamma_0 = 0.05$, $B = 500$, \texttt{invB} $= \gamma_0/|\mathcal{P}_t|$, \texttt{invSqrtB} $= \gamma_0/\sqrt{|\mathcal{P}_t|}$). Scaling eliminates the unscaled oscillation ($W_{\mathrm{Zero}}=31.8$--$81.3$, $88\%$--$91\%$ infinite on \textsc{SolarHourly}): \texttt{invB} yields $0.0\%$ infinite intervals across all \textsc{Env} settings (algebraically recovering batch step updates), while \texttt{invSqrtB-Exact} lifts \textsc{RainDaily} $[0.9,1.0]$ event coverage to $0.887$. $^{\dagger}$Daytime-only simulated PV.}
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
Setting & Scaled Variant & Event $\mathrm{Cov}_+$ & Step $\mathrm{Cov}_+$ & $[0.9,1.0]$ Ev./Step & $W_{\mathrm{Zero}}$ (fin.) & Inf\% \\
\midrule
""" + "\n".join(rows_r5) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_m4_m7.tex", tex)


def make_tab_r3_grunb_kexact():
    rk = pd.read_csv(os.path.join(R4, "r3_k_exact_ablation.csv"))
    rn = pd.read_csv(os.path.join(R4, "r3_gru_nb_results.csv"))
    rk_rows = []
    for ds in ["M5", "USGSQuakes"]:
        sub = rk[(rk["dataset"] == ds) & (rk["method"] == "NP-Pi0-Hurdle-Wz-Env")].sort_values("k_exact")
        for _, r in sub.iterrows():
            rk_rows.append(f"{ds} & {int(r['k_exact'])} & {r['w_zero']:.3f} & {r['far_zero']:.2f} \\\\")
    rn_rows = []
    for ds in ["M5", "USGSQuakes"]:
        sub = rn[rn["dataset"] == ds]
        auc = sub["auc"].iloc[0]
        def g(m): return sub[sub["method"] == m]["w_zero"].values[0]
        rn_rows.append(f"{ds} & {auc:.3f} & {g('PosOnly-Pi0-SplitCP'):.3f} & {g('PureDensity-Pi0'):.3f} & \\textbf{{{g('NP-Pi0-Hurdle-Wz-Env'):.3f}}} & {g('NP-Hurdle-Wz-Env'):.3f} \\\\")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Discrete modeling ablations at matched $\mathrm{Cov}_+ = 0.900$ (seed~42, $W_{\mathrm{Zero}}$). Left: varying exact-PMF cutoff $k_{\mathrm{exact}}$ in \textsc{GBDT} \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} changes $W_{\mathrm{Zero}}$ by $<1\%$ ($1.773/1.767/1.752$ on \textsc{M5}; $1.361/1.375/1.367$ on \textsc{USGSQuakes}), confirming $k_{\mathrm{exact}}=12$ is not the bottleneck vs.\ \textsc{Li2026-Opt-LogCQR} ($1.680$ / $1.097$ at seed~42). Right: native probabilistic PyTorch \textsc{GRU-NB} (autoregressive Negative Binomial likelihood, no separate hurdle head or $k_{\mathrm{exact}}$ cutoff) reproduces the same efficiency gains directly out of the box.}
\label{tab:r3_grunb}
\small
\resizebox{0.40\textwidth}{!}{%
\begin{tabular}{lccc}
\toprule
Dataset & $k_{\mathrm{exact}}$ & NP-$\pi_0$-Env & $\mathrm{FAR}_{\mathrm{Zero}}$ \\
\midrule
""" + "\n".join(rk_rows) + r"""
\bottomrule
\end{tabular}}
\quad
\resizebox{0.56\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Dataset & AUC & PosOnly-SplitCP & PureDensity-$\pi_0$ & NP-$\pi_0$-Env & Global ref. \\
\midrule
""" + "\n".join(rn_rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_r3_grunb.tex", tex)


def make_tab_robust_m7():
    rt = pd.read_csv(os.path.join(R2, "rev2_rain_thresholds.csv"))
    rm = pd.read_csv(os.path.join(R4, "r38_m5_random.csv"))
    lrows = [f"{r['threshold_mm']}\\,mm & {r['test_zero_rate']:.3f} & {r['SplitCP-1S_wz']:.3f} & {r['PosOnly-Pi0-LogCQR_wz']:.3f} & {r['Li2026-Opt-LogCQR_wz']:.3f} & \\textbf{{{r['NP-Hurdle-Wz-Env_wz']:.3f}}} \\\\" for _, r in rt.iterrows()]
    lbl_map = {
        "SplitCP-1S": "SplitCP-1S (marg.)",
        "PosOnly-Pi0-SplitCP": "PosOnly-$\\pi_0$-SplitCP",
        "PosOnly-Pi0-LogCQR": "PosOnly-$\\pi_0$-LogCQR",
        "Li2026-Opt-LogCQR": "Li2026-Opt-LogCQR",
        "NP-Pi0-Hurdle-Wz-Env": "\\textbf{NP-$\\pi_0$-Hurdle-$W_0$-Env}",
        "NP-Hurdle-Wz-Env": "\\textit{NP-Hurdle-$W_0$-Env (global)}",
    }
    rrows = [f"{lbl_map[r['method']]} & {r['test_pi0']:.3f} & {r['w_zero']:.3f} & {r['far_zero']:.3f} \\\\" for _, r in rm.iterrows()]

    tex = r"""\begin{table}[htbp]
\centering
\caption{Data sensitivity checks (GBDT, seed~42, matched $\mathrm{Cov}_+ = 0.900$). Left: \textsc{RainDaily} (ERA5) dry-day threshold sensitivity ($W_{\mathrm{Zero}}$); $<0.1$\,mm uses the unmodified dataset ($\pi_0=0.618$, $W_{\mathrm{Zero}}=4.729$). Right: \textsc{M5} unstratified random $1{,}500$-SKU sample (seed~123) using standardized naming and including \textsc{Li2026-Opt-LogCQR} ($1.705$ vs.\ $1.759$ stratified \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}, matching the main stratified \textsc{M5} pattern).}
\label{tab:robust_m7}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Threshold & Test $\pi_0$ & SplitCP-1S & PosOnly-$\pi_0$-LogCQR & Li2026-Opt-LogCQR & NP-$W_0$-Env (global) \\
\midrule
""" + "\n".join(lrows) + r"""
\bottomrule
\end{tabular}
\quad
\begin{tabular}{lccc}
\toprule
Method (M5 Random) & Test $\pi_0$ & $W_{\mathrm{Zero}}$ & $\mathrm{FAR}_{\mathrm{Zero}}$ \\
\midrule
""" + "\n".join(rrows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_robust_m7.tex", tex)


if __name__ == "__main__":
    make_tab_methods()
    make_tab3_collapse()
    make_tab4_matched90()
    make_tab9_bootstrap()
    make_tab_secondary()
    make_tab_s1_strata()
    make_tab_m2_surprise()
    make_tab_global_ref()
    make_tab_m4_m7()
    make_tab_r3_grunb_kexact()
    make_tab_robust_m7()
    print("ALL ROUND 4 TABLES READY.")
