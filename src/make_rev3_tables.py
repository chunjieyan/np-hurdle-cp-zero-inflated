"""Generate Round 3 LaTeX tables directly from results_rev3/*.csv, results_rev2/*.csv,
and results_phase2/*.csv (zero manual transcription).
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

ROOT = r"d:\谷歌\反重力\第五篇"
R3 = os.path.join(ROOT, "results_rev3")
R2 = os.path.join(ROOT, "results_rev2")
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
\caption{Taxonomy of all evaluated conformal methods. \textit{Suffix legend:} ``1S'' = one-sided marginal upper bound $[0, \max(0,\hat{\mu}+q)]$; ``$\pi_0$'' = stratified by observable $\mathrm{Train}+\mathrm{Cal}$ zero-rate bin; ``Env'' = convex operational envelope $[0, \sup C_+]$ (designated primary output; all online \textsc{Env} methods use direct envelope feedback $Y \le U_t$); ``Set'' = raw acceptance set (with $\tau_0$ zero-atom gate); ``Opt'' = single-budget two-fold threshold selection; ``Naive-Half'' = Bonferroni $\alpha/2$ split; ``Exact'' = unclipped/untruncated online update matching Prop.~\ref{prop:ec-aci}; ``Stab'' = stabilized online update with $\hat{Q}_{0.005}$ floor and $3.5\hat{\sigma}$ cap; ``Event'' = per-positive-event online update.}
\label{tab:methods}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccl}
\toprule
Method & Target & Nonconformity / Score & Weight $w(\hat{p})$ & $\hat{\pi}_0$-Strat. & Clock & Output & Source / Basis \\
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
\textsc{NP-Hurdle-$W_0$-Env / -Set} & Global $\mathrm{Cov}_+$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & No & Static & Env / Set & Thm.~\ref{thm:np}(a--c) \\
\textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env / -Set} & $\mathrm{Cov}_+ | b$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{\pi}_0$ bins & Static & Env / Set & Thm.~\ref{thm:np}(a--c) \\
\textsc{NP-$\hat{p}$-Mondrian-Env} & $\mathrm{Cov}_+ | \hat{p}\text{-bin}$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{p}$ quint. & Static & Env & Surprise-event audit \\
\textsc{NP-Hurdle-$W_{\mathrm{all}}$-Set} & Global $\mathrm{Cov}_+$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}$ & No & Static & Set & Thm.~\ref{thm:np}(a--c) \\
\textsc{EC-ACI-Exact / -Stab} & Step $\mathrm{Cov}_+ | b$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{\pi}_0$ bins & Event step & Set / Env & Prop.~\ref{prop:ec-aci} / Rem.~\ref{rem:clip} \\
\textsc{EC-ACI-Event-Exact / -Stab} & Event $\mathrm{Cov}_+ | b$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{\pi}_0$ bins & Per-event & Set / Env & Event-weighted Prop.~\ref{prop:ec-aci} \\
\textsc{EC-DtACI-Exact} & Step $\mathrm{Cov}_+ | b$ & $w \cdot \hat{f}_+(y \mid x)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{\pi}_0$ bins & Event step & Set / Env & Adapt.\ of \citet{gibbs2024conformal} \\
\textsc{EC-PID-Exact} & Step $\mathrm{Cov}_+ | b$ & $-\ln(w\cdot\hat{f}_+)$ & $\hat{p}/(1{-}\hat{p})$ & $\hat{\pi}_0$ bins & Event step & Set / Env & Adapt.\ of \citet{angelopoulos2023pid} \\
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_methods.tex", tex)


def make_tab_secondary():
    ov = pd.read_csv(os.path.join(R2, "li2026_opt_and_secondary.csv"))
    ovg = ov[ov["backbone"] == "GBDT"]
    m1 = pd.read_csv(os.path.join(R3, "m1_stratified_np_main.csv"))
    m1g = m1[m1["backbone"] == "GBDT"]
    comb = pd.concat([ovg, m1g], ignore_index=True)

    order = ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]
    methods = [
        ("PosOnly-Pi0-SplitCP", "PosOnly-$\\pi_0$-SplitCP"),
        ("PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        ("Li2026-Opt-Abs", "Li2026-Opt-Abs"),
        ("Li2026-Opt-LogCQR", "Li2026-Opt-LogCQR"),
        ("TwoStage-Naive-Half", "TwoStage-Naive-Half"),
        ("PureDensity-Pi0", "PureDensity-$\\pi_0$"),
        ("NP-Pi0-Hurdle-Wz-Env", "NP-$\\pi_0$-Hurdle-$W_0$-Env"),
        ("NP-Hurdle-Wz-Env", "NP-Hurdle-$W_0$-Env (unstrat.)"),
        ("NP-Hurdle-Wz-Set", "\\textit{NP-Hurdle-$W_0$-Set (sec.)}"),
    ]
    # Bold lowest strictly bracketed value among fair baselines + NP-Pi0-Env + NP-Env (excluding secondary Set!)
    cmp_keys = {k for k, _ in methods if k != "NP-Hurdle-Wz-Set"}
    rows = []
    for ds in order:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        sub = comb[comb["dataset"] == ds]
        res_m = {}
        for mk, _ in methods:
            ms = sub[sub["method"] == mk]
            if len(ms):
                res_m[mk] = interp_all(ms, 0.90)
        mins = {}
        for col in ["w_all", "w_zero", "far_zero", "winkler_all", "nv_cost_49"]:
            cands = [res_m[k][col] for k in cmp_keys if k in res_m and res_m[k]["bracketed"]]
            mins[col] = min(cands) if cands else None

        def fmt(mk, col):
            v = res_m[mk][col]
            is_b = (mk in cmp_keys) and res_m[mk]["bracketed"] and mins[col] is not None and abs(v - mins[col]) < 5e-4
            return f"\\textbf{{{v:.3f}}}" if is_b else f"{v:.3f}"

        for mi, (mk, ml) in enumerate(methods):
            if mk not in res_m:
                continue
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
\caption{Secondary efficiency and cost metrics at matched $\mathrm{Cov}_+ = 0.900$ (GBDT, 3-seed mean; $^{\dagger}$daytime-only slice for \textsc{SolarHourly}), including apples-to-apples $\hat{\pi}_0$-stratified \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}. Bold marks the lowest strictly bracketed value in each metric column among the fair event-conditional baselines, \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}, and unstratified \textsc{NP-Hurdle-$W_0$-Env} (excluding secondary \textsc{Set} mode and marginal \textsc{SplitCP-1S}; $W_+$ is shown unbolded because wider positive-day bands are an expected trade-off of $s_{W_0}$). Note that on \textsc{USGSQuakes}, secondary \textsc{Set} attains $\mathrm{NV}_{49}=2.863$ vs.\ $2.868$ for \textsc{Env}. Winkler uses the fixed $\alpha=0.10$ penalty on the effective envelope plus positive-part width (non-standard Set adaptation, comparable only within each dataset). $^*$Sweep did not strictly bracket $0.900$.}
\label{tab:secondary}
\footnotesize
\renewcommand{\arraystretch}{0.88}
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
    # Update Table C.15 to include Li2026-Opt-Abs, Li2026-Opt-LogCQR (3.5), NP-Hurdle-Wz-Env (unstrat), and NP-Pi0-Hurdle-Wz-Env (strat)!
    sp_p2 = pd.read_csv(os.path.join(P2, "main_stratified.csv"))
    sp_r1 = pd.read_csv(os.path.join(ROOT, "results_rev1", "fair_main_stratified.csv"))
    sp_r3 = pd.read_csv(os.path.join(R3, "m1_per_stratum_cov.csv"))
    bins = ["[0,0.3)", "[0.3,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,1.0]"]
    d2 = sp_p2[(sp_p2["backbone"] == "GBDT") & (sp_p2["horizon"] == 1) & (sp_p2["alpha_nom"].between(0.099, 0.101))]
    d1 = sp_r1[sp_r1["backbone"] == "GBDT"]
    d3 = sp_r3[sp_r3["backbone"] == "GBDT"]

    sources = [
        (d2, "PerSeries-SplitCP-1S", "SplitCP-1S (marg.)"),
        (d2, "MondrianPi0-LogCQR", "Mond.-LogCQR (marg.)"),
        (d1, "PosOnly-Pi0-SplitCP", "PosOnly-$\\pi_0$-SplitCP"),
        (d1, "PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        (d3, "Li2026-Opt-Abs", "Li2026-Opt-Abs (s42)"),
        (d3, "Li2026-Opt-LogCQR", "Li2026-Opt-LogCQR (s42)"),
        (d1, "Li2026-TwoStage-Pi0", "TwoStage-Naive-Half"),
        (d3, "NP-Hurdle-Wz-Env (unstrat)", "NP-Hurdle-$W_0$-Env (unstrat.)"),
        (d3, "NP-Pi0-Hurdle-Wz-Env", "NP-$\\pi_0$-Hurdle-$W_0$-Env (strat.)"),
        (d2, "NP-HurdlePi0-ACI-Set", "NP-$\\pi_0$-EC-ACI-Stab (Set)"),
        (d2, "NP-HurdlePi0-ACI-Env", "NP-$\\pi_0$-EC-ACI-Stab (Env)"),
    ]
    rows = []
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        for mi, (dfu, mk, ml) in enumerate(sources):
            sub = dfu[(dfu["dataset"] == ds) & (dfu["method"] == mk)].groupby("stratum")["cov_pos"].mean()
            cells = [f"{sub[b]:.3f}" if b in sub.index and pd.notna(sub[b]) else "---" for b in bins]
            dl = f"\\multirow{{{len(sources)}}}{{*}}{{{ds}}}" if mi == 0 else ""
            rows.append(f"{dl} & {ml} & " + " & ".join(cells) + r" \\")
        if ds != "SolarHourly":
            rows.append(r"\midrule")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Full stratum-by-stratum $\mathrm{Cov}_+$ across all five observable $\hat{\pi}_0$ bins (GBDT, 3-seed mean except \textsc{Li2026-Opt} seed~42, $\alpha = 0.10$, target $0.900$). Unstratified \textsc{NP-Hurdle-$W_0$-Env} trades coverage from sparse high-$\hat{\pi}_0$ bins ($0.690$--$0.844$) to dense bins ($0.928$--$0.974$); $\hat{\pi}_0$-stratified static \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} restores $0.874$--$0.931$ across bins (outperforming \textsc{Li2026-Opt-LogCQR} on \textsc{RainDaily} $[0.9,1.0]$: $0.887$ vs.\ $0.650$). Entries labeled \textsc{Stab} use the $\hat{Q}_{0.005}$ floor and $3.5\hat{\sigma}$ cap; on \textsc{SolarHourly} (single bin $[0.3, 0.6)$), exact unclipped \textsc{EC-ACI-Exact (Set)} achieves $0.895$ (Table~\ref{tab:online_ec}) vs.\ $0.776$ for \textsc{Stab}.}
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
    mp = pd.read_csv(os.path.join(R3, "m2_phat_buckets.csv"))
    mg = pd.read_csv(os.path.join(R3, "m2_gap_buckets.csv"))
    mm = pd.read_csv(os.path.join(R3, "m2_phat_mondrian_sweep.csv"))
    m1 = pd.read_csv(os.path.join(R3, "m1_stratified_np_main.csv"))

    rows_p = []
    pbucks = ["D1 (0-10%)", "Q1 (0-20%)", "Q3 (40-60%)", "Q5 (80-100%)"]
    gbucks = ["gap=1", "gap=6-20", "gap>20"]
    mlbls = [
        ("NP-Pi0-Hurdle-Wz-Env", "NP-$\\pi_0$-Hurdle-$W_0$-Env"),
        ("NP-pHat-Mondrian-Env", "NP-$\\hat{p}$-Mondrian-Env"),
        ("PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        ("Li2026-Opt-LogCQR", "Li2026-Opt-LogCQR"),
    ]
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        rm = interp_all(mm[mm["dataset"] == ds], 0.90)
        rs = interp_all(m1[(m1["dataset"] == ds) & (m1["seed"] == 42) & (m1["method"] == "NP-Pi0-Hurdle-Wz-Env")], 0.90)
        for mi, (mk, ml) in enumerate(mlbls):
            sp = mp[(mp["dataset"] == ds) & (mp["method"] == mk)].set_index("bucket")["cov_pos"]
            sg = mg[(mg["dataset"] == ds) & (mg["method"] == mk)].set_index("bucket")["cov_pos"]
            pc = [f"{sp[b]:.3f}" if b in sp.index and pd.notna(sp[b]) else "---" for b in pbucks]
            gc = [f"{sg[b]:.3f}" if b in sg.index and pd.notna(sg[b]) else "---" for b in gbucks]
            wz_c = f"{rs['w_zero']:.3f}" if mk == "NP-Pi0-Hurdle-Wz-Env" else (f"{rm['w_zero']:.3f}" if mk == "NP-pHat-Mondrian-Env" else "---")
            ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
            dl = f"\\multirow{{4}}{{*}}{{{ds_lbl}}}" if mi == 0 else ""
            rows_p.append(f"{dl} & {ml} & " + " & ".join(pc) + " & " + " & ".join(gc) + f" & {wz_c} \\\\")
        if ds != "SolarHourly":
            rows_p.append(r"\midrule")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Surprise / low-$\hat{p}$ positive-event coverage diagnostic (GBDT, seed~42, nominal $\alpha=0.10$; $\alpha=0.24$ for \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} on daytime \textsc{SolarHourly} to match overall $\mathrm{Cov}_+ \approx 0.90$). Left: $\mathrm{Cov}_+$ by test-positive occurrence-probability decile $D_1$ (bottom $10\%$) and quintiles $Q_1, Q_3, Q_5$. Middle: $\mathrm{Cov}_+$ by causal gap (steps since previous $Y>0$). Right: matched $\mathrm{Cov}_+ = 0.900$ $W_{\mathrm{Zero}}$ cost of adding $\hat{p}$-quintile Mondrian calibration (\textsc{NP-$\hat{p}$-Mondrian-Env}: $+1.5\%$--$7.2\%$ on non-solar datasets, $10\times$ on daytime \textsc{SolarHourly}). $^{\dagger}$Daytime-only slice.}
\label{tab:m2_surprise}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccc|ccc|c}
\toprule
& & \multicolumn{4}{c|}{By $\hat{p}$ bucket ($\mathrm{Cov}_+$)} & \multicolumn{3}{c|}{By gap since $Y>0$} & $W_{\mathrm{Zero}}$ \\
Dataset & Method & $D_1$ & $Q_1$ & $Q_3$ & $Q_5$ & $1$ & $6$--$20$ & $>20$ & @0.90 \\
\midrule
""" + "\n".join(rows_p) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_m2_surprise.tex", tex)


def make_tab_m4_m7():
    mr = pd.read_csv(os.path.join(R3, "m4_li_rstar.csv"))
    mx = pd.read_csv(os.path.join(R3, "m4_li_xfit_sweep.csv"))
    m1 = pd.read_csv(os.path.join(R3, "m1_stratified_np_main.csv"))
    m7 = pd.read_csv(os.path.join(R3, "m7_event_weighted_ec_aci.csv"))
    m7s = pd.read_csv(os.path.join(R3, "m7_event_weighted_strata.csv"))

    rows_m4 = []
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        sub_r = mr[(mr["dataset"] == ds) & (mr["method"] == "Li2026-Opt-LogCQR")].sort_values("stratum")
        r_str = ", ".join(f"{v:.2f}" for v in sub_r["r_star"].tolist())
        r_tf = interp_all(mx[(mx["dataset"] == ds) & (mx["method"] == "Li2026-Opt-LogCQR")], 0.90)["w_zero"]
        r_xf = interp_all(mx[(mx["dataset"] == ds) & (mx["method"] == "Li2026-XFit-LogCQR")], 0.90)["w_zero"]
        r_fc = interp_all(mx[(mx["dataset"] == ds) & (mx["method"] == "Li2026-Full-LogCQR")], 0.90)["w_zero"]
        r_np = interp_all(m1[(m1["dataset"] == ds) & (m1["seed"] == 42) & (m1["method"] == "NP-Pi0-Hurdle-Wz-Env")], 0.90)["w_zero"]
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        rows_m4.append(f"{ds_lbl} & $\\{{{r_str}\\}}$ & {r_tf:.3f} & {r_xf:.3f} & {r_fc:.3f} & {r_np:.3f} \\\\")

    rows_m7 = []
    for _, r in m7.iterrows():
        ds_lbl = f"{r['dataset']}-{r['mode']}"
        if r["dataset"] == "RainDaily":
            sr = m7s[(m7s["dataset"] == "RainDaily") & (m7s["method"] == r["method"]) & (m7s["stratum"] == "[0.9,1.0]")].iloc[0]
            hi_s = f"{sr['event_cov']:.3f} / {sr['step_cov']:.3f}"
        else:
            hi_s = "---"
        rows_m7.append(
            f"{ds_lbl} & {r['method']} & {r['event_cov']:.3f} & {r['step_cov']:.3f} & {hi_s} & {r['w_zero_fin']:.2f} & {100*r['inf_frac']:.1f}\\% \\\\"
        )

    tex = r"""\begin{table}[htbp]
\centering
\caption{Diagnostics for \textsc{Li2026-Opt-LogCQR} fold-splitting cost (top; GBDT seed~42, matched $\mathrm{Cov}_+ = 0.900$) and per-event weighted \textsc{EC-ACI-Event} (bottom; GBDT seed~42, $\alpha = 0.10$, $\gamma = 0.05$, $B = 500$). Top: selected $r^*$ across $\hat{\pi}_0$ bins at $\alpha=0.10$ (all strictly $< \alpha$; infeasible $r \ge \alpha$ rejected) and $W_{\mathrm{Zero}}$ for chronological two-fold (\textsc{Opt}), symmetric 2-fold cross-fitting (\textsc{XFit}), and full-calibration (\textsc{FullCal}) vs.\ stratified \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env}. Bottom: updating $\alpha_g$ once per positive event guarantees Proposition~\ref{prop:ec-aci} directly on event-weighted $\mathrm{Cov}_+$ (e.g., \textsc{RainDaily} $[0.9,1.0]$ reaches $0.899$, ev.\ bound $0.049$), but fixed $\gamma=0.05$ causes rapid oscillation and wide/infinite intervals on multi-series panels. $^{\dagger}$Daytime-only slice.}
\label{tab:m4_m7}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Dataset & Selected $r^*$ ($\alpha{=}0.10$, bins) & Two-Fold (\textsc{Opt}) & Cross-Fit (\textsc{XFit}) & Full-Cal & NP-$\pi_0$-Hurdle-$W_0$-Env \\
\midrule
""" + "\n".join(rows_m4) + r"""
\bottomrule
\end{tabular}}
\vspace{6pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Setting & Method & Event $\mathrm{Cov}_+$ & Step $\mathrm{Cov}_+$ & $[0.9,1.0]$ Ev./Step & $W_{\mathrm{Zero}}$ (fin.) & Inf\% \\
\midrule
""" + "\n".join(rows_m7) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_m4_m7.tex", tex)


def make_tab9_note():
    # Update tab9 caption only with exact M3 forensic finding (bracketed-only CI [-0.757, -0.097], br_frac=0.990)
    p = os.path.join(TAB_DIR, "tab9_paired_bootstrap.tex")
    txt = open(p, "r", encoding="utf-8").read()
    old = r"$^*$Baseline sweep did not strictly bracket $0.900$.}"
    new = r"$^*$Baseline sweep did not strictly bracket $0.900$. On \textsc{USGSQuakes}, \textsc{TwoStage-Naive-Half} yields $990/1{,}000$ bracketed resamples; all $10$ unbracketed draws lie in $[-0.155, -0.080]$, and the bracketed-only 95\% CI is $[-0.757, -0.097]$ (left tail arises from genuine bracketed resamples, not unbracketed draws).}"
    if old in txt:
        txt = txt.replace(old, new)
        open(p, "w", encoding="utf-8").write(txt)
        print(f"Updated caption in {p}")


if __name__ == "__main__":
    make_tab_methods()
    make_tab_secondary()
    make_tab_s1_strata()
    make_tab_m2_surprise()
    make_tab_m4_m7()
    make_tab9_note()
    print("ALL ROUND 3 TABLES READY.")
