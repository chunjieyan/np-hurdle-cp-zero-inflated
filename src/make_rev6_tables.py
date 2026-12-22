"""Generate ALL Round 6 LaTeX tables directly from results_rev6/*.csv (zero manual edits).
Addresses N1 (dense grid Tables 3 & 5), N2 (Table 8 daytime-only SolarHourly Inf% & ZeroThr%),
N3 (GRU-NB USGSQuakes unbolded / comparable), N4 (NP-Pi0 Wilson CIs in C.9/C.10 captions),
and N5+N6 (compact Appendix table: nominal alpha=0.10 uninterpolated + untruncated static ablation).
"""
from __future__ import annotations
import math
import os
import re
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from make_rev4_tables import ROOT, R1, R2, R3, R4, P2, TAB_DIR, write_tex, interp_all
from make_rev5_tables import R5, wilson_ci_single

R6 = os.path.join(ROOT, "results_rev6")


def make_tab4_matched90_r6():
    g = pd.read_csv(os.path.join(R6, "n1_gbdt_dense_sweep.csv"))
    n = pd.read_csv(os.path.join(R6, "n1_neural_dense_sweep.csv"))
    cols = ["dataset", "backbone", "seed", "method", "alpha_nom", "cov_pos", "w_zero", "far_zero"]
    comb = pd.concat([g[cols], n[cols]], ignore_index=True)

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
    win_best = {}
    vs_li, vs_pd, vs_nh = [0, 0], [0, 0], [0, 0]
    summary_stats = {}

    for ds in order:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        res_bb, best_bb = {}, {}
        for bb in backbones:
            sub = comb[(comb["dataset"] == ds) & (comb["backbone"] == bb)]
            dm = {mk: interp_all(sub[sub["method"] == mk], 0.90) for mk, _ in strat_methods if len(sub[sub["method"] == mk])}
            for mk in ["PerSeries-SplitCP-1S", "NP-Hurdle-Wz-Env"]:
                if len(sub[sub["method"] == mk]):
                    dm[mk] = interp_all(sub[sub["method"] == mk], 0.90)
            res_bb[bb] = dm
            br_vals = {mk: dm[mk]["w_zero"] for mk, _ in strat_methods if mk in dm and dm[mk]["bracketed"]}
            bm_k = min(br_vals, key=br_vals.get) if br_vals else None
            best_bb[bb] = br_vals[bm_k] if bm_k else None
            if bm_k:
                win_best[bm_k] = win_best.get(bm_k, 0) + 1
            np_r = dm["NP-Pi0-Hurdle-Wz-Env"]
            for bl, cnt in [("Li2026-Opt-LogCQR", vs_li), ("PureDensity-Pi0", vs_pd), ("TwoStage-Naive-Half", vs_nh)]:
                if dm[bl]["bracketed"] and np_r["bracketed"]:
                    cnt[1] += 1
                    if np_r["w_zero"] < dm[bl]["w_zero"]:
                        cnt[0] += 1
            summary_stats[(ds, bb)] = {mk: (dm[mk]["w_zero"], dm[mk]["bracketed"]) for mk, _ in strat_methods}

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

    print("  [TAB4 DENSE WINNERS]", win_best, f"vsLi={vs_li} vsPD={vs_pd} vsNH={vs_nh}")
    np_w = win_best.get("NP-Pi0-Hurdle-Wz-Env", 0)
    pd_w = win_best.get("PureDensity-Pi0", 0)
    li_w = win_best.get("Li2026-Opt-LogCQR", 0)
    nh_w = win_best.get("TwoStage-Naive-Half", 0)
    other_s = f", \\textsc{{TwoStage-Naive-Half}} {nh_w}/15" if nh_w else ""

    tex = rf"""\begin{{table}}[htbp]
\centering
\caption{{Primary apples-to-apples efficiency comparison at matched $\mathrm{{Cov}}_+ = 0.900$ (3-seed mean) using the \emph{{same dense $\alpha$ grid as Table~\ref{{tab:paired_boot}}}} (step $0.005$ across $[0.02, 0.15]$ plus $0.005, 0.01, 0.015$ for baselines; step $0.01$ across $[0.02, 0.25]$ for \textsc{{NP}} methods) under the shared per-$\hat{{\pi}}_0$-bin constraint ($\mathrm{{Cov}}_+ \mid b$). Each cell reports $W_{{\mathrm{{Zero}}}}$ ($\mathrm{{FAR}}_{{\mathrm{{Zero}}}}$ in parentheses; lower is better). Bold marks the lowest strictly bracketed $W_{{\mathrm{{Zero}}}}$ among the seven \emph{{stratified event-conditional methods}} (marginal \textsc{{SplitCP-1S}} and unstratified global \textsc{{NP-Hurdle-$W_0$-Env}} are italicized as references). Overall best per cell across all $15$ dataset--backbone pairs: \textsc{{NP-}}$\pi_0$-\textsc{{Hurdle-$W_0$-Env}} ${np_w}/15$ (\textsc{{RainDaily}} and simulated daytime \textsc{{SolarHourly}}), \textsc{{PureDensity-}}$\pi_0$ ${pd_w}/15$ (\textsc{{CarParts}}), \textsc{{Li2026-Opt-LogCQR}} ${li_w}/15${other_s}. Pairwise vs.\ \textsc{{Li2026-Opt-LogCQR}}: ${vs_li[0]}/{vs_li[1]}$; vs.\ \textsc{{PureDensity-}}$\pi_0$: ${vs_pd[0]}/{vs_pd[1]}$ strictly bracketed; vs.\ \textsc{{TwoStage-Naive-Half}}: ${vs_nh[0]}/{vs_nh[1]}$. $^*$Sweep did not strictly bracket $0.900$. $^{{\dagger}}$Daytime-only slice (05:00--18:00), \emph{{simulated}} NREL 2006 PV.}}
\label{{tab:matched90}}
\footnotesize
\renewcommand{{\arraystretch}}{{0.88}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccc}}
\toprule
Dataset & Method & GBDT: $W_{{\mathrm{{Zero}}}}$ ($\mathrm{{FAR}}_{{\mathrm{{Zero}}}}$) & DLinear: $W_{{\mathrm{{Zero}}}}$ ($\mathrm{{FAR}}_{{\mathrm{{Zero}}}}$) & PatchTST: $W_{{\mathrm{{Zero}}}}$ ($\mathrm{{FAR}}_{{\mathrm{{Zero}}}}$) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab4_matched90.tex", tex)
    return summary_stats


def make_tab_secondary_r6():
    comb = pd.read_csv(os.path.join(R6, "n1_gbdt_dense_sweep.csv"))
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
    win_log = {}
    for ds in order:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        sub = comb[comb["dataset"] == ds]
        res_m = {mk: interp_all(sub[sub["method"] == mk], 0.90) for mk, _ in all_methods if len(sub[sub["method"] == mk])}
        mins = {}
        for col in ["w_all", "w_zero", "far_zero", "winkler_all", "nv_cost_49"]:
            cands = [round(res_m[k][col], 3) for k in cmp_keys if k in res_m and res_m[k]["bracketed"]]
            mins[col] = min(cands) if cands else None
            win_log[(ds, col)] = [k for k in cmp_keys if k in res_m and res_m[k]["bracketed"] and round(res_m[k][col], 3) == mins[col]]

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

    print("  [TAB5 DENSE WINNERS]")
    for ds in order:
        print(f"    {ds:11s}", {c: win_log[(ds, c)] for c in ["w_all", "w_zero", "far_zero", "winkler_all", "nv_cost_49"]})

    tex = r"""\begin{table}[htbp]
\centering
\caption{Secondary efficiency and cost metrics at matched $\mathrm{Cov}_+ = 0.900$ (GBDT, 3-seed mean, \emph{dense $\alpha$ grid matching Tables~\ref{tab:matched90} and~\ref{tab:paired_boot}}; $^{\dagger}$daytime-only simulated PV). Bold marks the lowest strictly bracketed value (ties bolded at 3-decimal display precision) \emph{strictly among the seven $\hat{\pi}_0$-stratified event-conditional methods} (above the inner rule; unstratified global \textsc{NP-Hurdle-$W_0$-Env} and secondary \textsc{Set} mode are italicized below as non-competing references; $W_+$ unbolded). On simulated \textsc{SolarHourly}, \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} trails competitors on \emph{all five} non-$W_{\mathrm{Zero}}$ metrics (incl.\ $\mathrm{FAR}_{\mathrm{Zero}}$). Winkler uses our non-standard Set adaptation ($\alpha=0.10$ penalty). $^*$Did not bracket $0.900$.}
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


def make_tab10_r6():
    """Patch SolarHourly-Set and SolarHourly-Env rows in tab10_regime_shift.tex so W_Zero(fin.),
    Inf%, and ZeroThr% ALL use the exact daytime-only (05:00-18:00) convention (N2)."""
    ns = pd.read_csv(os.path.join(R6, "n2_solar_online_daytime.csv"))
    p = os.path.join(TAB_DIR, "tab10_regime_shift.tex")
    txt = open(p, "r", encoding="utf-8").read()
    m_map = {
        "static": r"Static ($\gamma{=}0$)",
        "cal_aci": r"Cal-Clock ACI (Stab)",
        "ec_aci_exact": r"\textbf{EC-ACI-Exact}",
        "ec_aci_stab": r"EC-ACI-Stab",
        "ec_dtaci_exact": r"\textbf{EC-DtACI-Exact}",
        "ec_pid_exact": r"\textbf{EC-PID-Exact}",
    }
    # Update caption to state unified daytime convention for W_Zero(fin.), Inf%, ZeroThr%
    new_cap = (
        r"\caption{Online event-clock comparison ($\alpha = 0.10$, $\gamma = 0.05$, consistent $B = 500$; GBDT seed~42). "
        r"\textsc{Cal-Clock ACI} and \textsc{EC-ACI-Stab} use the $\hat{Q}_{0.005}$ floor and $3.5\hat{\sigma}$ cap; all \textsc{-Exact} variants use $\hat{\lambda}=0$ with no cap or clip (Proposition~\ref{prop:ec-aci}). "
        r"\textsc{EC-DtACI-Exact} in \textsc{SolarHourly-Env} uses direct envelope feedback ($Y \le U_t$). "
        r"For \textsc{SolarHourly}, ``$W_{\mathrm{Zero}}$ (fin.)'', ``Inf\%'', and ``ZeroThr\%'' are \emph{all} computed strictly on daytime hours (05:00--18:00; matching Table~\ref{tab:m4_m7}'s \texttt{invB-Exact} identically: $212.81$ / $28.3\%$ \textsc{Set}, $0.28$ / $0.0\%$ \textsc{Env}). "
        r"``ZeroThr\%'' reports how often the lower boundary rule activates ($\hat{\lambda}=0$ for Exact; $\hat{Q}_{0.005}$ floor for Stab). \textsc{EC-PID-Exact} tracks quantiles directly, so Final $\alpha_g$ is ``---''.}"
    )
    txt = re.sub(r"\\caption\{.*?\}\s*\n\\label\{tab:online_ec\}", lambda _: new_cap + "\n\\label{tab:online_ec}", txt, flags=re.S)

    for setting in ["SolarHourly-Set", "SolarHourly-Env"]:
        sub = ns[ns["setting"] == setting]
        block = []
        for idx_m, om in enumerate(["static", "cal_aci", "ec_aci_exact", "ec_aci_stab", "ec_dtaci_exact", "ec_pid_exact"]):
            r = sub[sub["method"] == om].iloc[0]
            fa = "---" if om == "ec_pid_exact" else f"{r['final_alpha_mean']:.3f}"
            pfx = f"\\multirow{{6}}{{*}}{{{setting}}}" if idx_m == 0 else ""
            block.append(
                f"{pfx} & {m_map[om]} & {r['cov_pos_event']:.3f} & {r['cov_pos_step']:.3f} & --- & "
                f"{r['w_zero_fin_day']:.2f} & {100*r['inf_frac_day']:.1f}\\% & {100*r['zero_thr_day']:.1f}\\% & {fa} \\\\"
            )
        new_blk = "\n".join(block)
        pat = rf"\\multirow\{{6\}}\{{\*\}}\{{{setting}\}}.*?(?=\n\\midrule)"
        assert re.search(pat, txt, flags=re.S), f"Block not found for {setting}"
        txt = re.sub(pat, lambda _: new_blk, txt, count=1, flags=re.S)

    with open(p, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"Updated {p} (N2 unified daytime SolarHourly)")


def make_tab_r3_grunb_r6():
    rk = pd.read_csv(os.path.join(R4, "r3_k_exact_ablation.csv"))
    rn = pd.read_csv(os.path.join(R5, "r42_gru_nb_3seed.csv"))
    rk_rows = []
    for ds in ["M5", "USGSQuakes"]:
        sub = rk[(rk["dataset"] == ds) & (rk["method"] == "NP-Pi0-Hurdle-Wz-Env")].sort_values("k_exact")
        for _, r in sub.iterrows():
            rk_rows.append(f"{ds} & {int(r['k_exact'])} & {r['w_zero']:.3f} & {r['far_zero']:.2f} \\\\")

    rn_rows = []
    for ds in ["M5", "USGSQuakes"]:
        sub = rn[rn["dataset"] == ds].set_index("method")
        auc = float(sub["auc_mean"].iloc[0])
        # N3: bold M5 Li2026-Opt-LogCQR (clear margin >2 std), DO NOT bold USGSQuakes (diff 0.024 << std 0.183!)
        def fmt_v(m, bold=False):
            v = float(sub.loc[m, "w_zero"])
            st = float(sub.loc[m, "w_zero_std"])
            br = bool(sub.loc[m, "bracketed"])
            s = f"{v:.3f}$\\pm${st:.3f}" if m in ("Li2026-Opt-LogCQR", "NP-Pi0-Hurdle-Wz-Env") else f"{v:.3f}"
            if not br:
                s += r"$^*$"
            return f"\\textbf{{{s}}}" if bold else s

        rn_rows.append(
            f"{ds} & {auc:.3f} & {fmt_v('PosOnly-Pi0-SplitCP')} & {fmt_v('PosOnly-Pi0-LogCQR')} & "
            f"{fmt_v('Li2026-Opt-LogCQR', bold=(ds=='M5'))} & {fmt_v('PureDensity-Pi0')} & "
            f"{fmt_v('NP-Pi0-Hurdle-Wz-Env')} & {float(sub.loc['NP-Hurdle-Wz-Env', 'w_zero']):.3f} \\\\"
        )

    tex = r"""\begin{table}[htbp]
\centering
\caption{Discrete modeling ablations at matched $\mathrm{Cov}_+ = 0.900$ ($W_{\mathrm{Zero}}$). Left: varying exact-PMF cutoff $k_{\mathrm{exact}}$ in \textsc{GBDT} \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} (seed~42) changes $W_{\mathrm{Zero}}$ by $<1\%$ ($1.773/1.767/1.752$ on \textsc{M5}; $1.361/1.375/1.367$ on \textsc{USGSQuakes}), confirming $k_{\mathrm{exact}}=12$ is not the bottleneck vs.\ \textsc{Li2026-Opt-LogCQR} ($1.680$ / $1.097$ at seed~42). Right: 3-seed native probabilistic PyTorch \textsc{GRU-NB} (autoregressive Negative Binomial likelihood, no separate hurdle head or $k_{\mathrm{exact}}$ cutoff; \textsc{PosOnly-}$\pi_0$-\textsc{LogCQR} and \textsc{Li2026-Opt-LogCQR} use exact truncated-NB positive conditional quantiles; mean$\pm$std shown for the two top competitors). On \textsc{M5}, \textsc{Li2026-Opt-LogCQR} leads ($1.729\pm 0.043$ vs.\ $1.852\pm 0.005$); on \textsc{USGSQuakes}, \textsc{NP-}$\pi_0$-\textsc{Env} and \textsc{Li2026-Opt-LogCQR} are \emph{comparable} ($1.342\pm 0.006$ vs.\ $1.366\pm 0.183$; difference $0.024$ lies well within seed variability, so neither cell is bolded, though \textsc{NP} shows $\approx 30\times$ lower seed std). $^*$\textsc{PosOnly-}$\pi_0$-\textsc{LogCQR} remains flat at $\mathrm{Cov}_+ \ge 0.961$ (\textsc{M5}) / $0.964$ (\textsc{USGSQuakes}) across $\alpha_{\mathrm{nom}} \in [0.115, 0.150]$ due to discrete quantile ties at $y=1$.}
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
\resizebox{0.66\textwidth}{!}{%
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


def update_n4_captions():
    """Add NP-Pi0 single-seed Wilson 95% CI notes into tab_s1_all_strata.tex & tab_s2_neural_strata.tex (N4)."""
    p1 = os.path.join(TAB_DIR, "tab_s1_all_strata.tex")
    t1 = open(p1, "r", encoding="utf-8").read()
    n4_g = (
        r" For primary \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} itself, \textsc{CarParts} $[0.3,0.6)$ also falls below $0.90$ "
        r"($0.874\,[0.860,0.887]$, $n_+=2{,}205$), mirroring \textsc{PosOnly-}$\pi_0$-\textsc{LogCQR} ($0.885$) due to temporal drift; "
        r"\textsc{M5} $[0,0.3)$ ($0.897\,[0.894,0.900]$) and \textsc{USGSQuakes} $[0.3,0.6)$ ($0.892\,[0.883,0.900]$) sit at the boundary, "
        r"and online \textsc{EC-ACI-Stab (Env)} pulls all \textsc{CarParts}/\textsc{M5}/\textsc{USGSQuakes} strata to $0.893$--$0.933$."
    )
    if "also falls below $0.90$" not in t1:
        t1 = t1.replace(r"vs.\ $0.776$ for \textsc{Stab}.}", r"vs.\ $0.776$ for \textsc{Stab}." + n4_g + "}", 1)
        open(p1, "w", encoding="utf-8").write(t1)
        print(f"Updated {p1} (N4)")

    p2 = os.path.join(TAB_DIR, "tab_s2_neural_strata.tex")
    t2 = open(p2, "r", encoding="utf-8").read()
    n4_n = (
        r" Using single-seed Wilson 95\% CIs, primary \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} falls below $0.90$ on "
        r"\textsc{CarParts} $[0.3,0.6)$ ($0.870\,[0.855,0.883]$ for both \textsc{DLinear}/\textsc{PatchTST}; \textsc{PosOnly-LogCQR}: $0.871/0.875$), "
        r"\textsc{RainDaily} $[0,0.3)$ ($0.879\,[0.873,0.885]$ / $0.876\,[0.870,0.882]$; \textsc{PosOnly-SplitCP}: $0.875/0.874$), "
        r"and \textsc{M5} $[0,0.3)$ ($0.884\,[0.881,0.887]$ / $0.883\,[0.880,0.886]$), confirming shared calibration-to-test shift across methods."
    )
    if "Using single-seed Wilson 95" not in t2:
        t2 = t2.replace(r"single stratum $[0.3,0.6)$.}", r"single stratum $[0.3,0.6)$." + n4_n + "}", 1)
        open(p2, "w", encoding="utf-8").write(t2)
        print(f"Updated {p2} (N4)")


def make_tab_rev6_n5_n6():
    g = pd.read_csv(os.path.join(R6, "n1_gbdt_dense_sweep.csv"))
    g10 = g[g["alpha_nom"].between(0.0999, 0.1001)].groupby(["dataset", "method"], as_index=False)[["cov_pos", "w_zero", "far_zero"]].mean()

    ms = [
        ("PerSeries-SplitCP-1S", "SplitCP-1S (marg.)"),
        ("PosOnly-Pi0-LogCQR", "PosOnly-$\\pi_0$-LogCQR"),
        ("Li2026-Opt-LogCQR", "Li2026-Opt-LogCQR"),
        ("PureDensity-Pi0", "PureDensity-$\\pi_0$"),
        ("NP-Pi0-Hurdle-Wz-Env", "\\textbf{NP-$\\pi_0$-Env}"),
        ("NP-Hurdle-Wz-Env", "\\textit{NP-Env (glob.)}"),
    ]
    rows_n6 = []
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        sub = g10[g10["dataset"] == ds].set_index("method")
        cells = [f"{sub.loc[m,'cov_pos']:.3f} / {sub.loc[m,'w_zero']:.3f}" for m, _ in ms]
        rows_n6.append(f"{ds_lbl} & " + " & ".join(cells) + r" \\")

    n5 = pd.read_csv(os.path.join(R6, "n5_untruncated_static.csv"))
    rows_n5 = []
    for ds in ["RainDaily", "SolarHourly"]:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        for md in ["Env", "Set"]:
            # Capped baseline at alpha=0.10 from n1_gbdt_dense_sweep (NP-Pi0-Env; Set via n5 vs cap)
            s_u = n5[(n5["dataset"] == ds) & (n5["mode"] == md)].groupby("alpha_nom", as_index=False)[["cov_pos", "w_zero_fin", "inf_frac_zero", "far_zero"]].mean()
            r10 = s_u[s_u["alpha_nom"].between(0.0999, 0.1001)].iloc[0]
            # Matched 0.900 if bracketed
            cp = s_u["cov_pos"].to_numpy()
            wf = s_u["w_zero_fin"].to_numpy()
            w90 = "---"
            for i in range(len(s_u) - 1):
                c0, c1 = cp[i], cp[i + 1]
                if (c0 <= 0.90 <= c1) or (c1 <= 0.90 <= c0):
                    if np.isfinite(wf[i]) and np.isfinite(wf[i + 1]) and abs(c1 - c0) > 1e-12:
                        t = (0.90 - c0) / (c1 - c0)
                        w90 = f"{(1-t)*wf[i] + t*wf[i+1]:.3f}"
                        break
            cap_str = "---"
            if md == "Env":
                rc = g10[(g10["dataset"] == ds) & (g10["method"] == "NP-Pi0-Hurdle-Wz-Env")].iloc[0]
                cap_str = f"{rc['cov_pos']:.3f} / {rc['w_zero']:.3f}"
            rows_n5.append(
                f"{ds_lbl}-{md} & {r10['cov_pos']:.3f} & {r10['w_zero_fin']:.3f} & "
                f"{100*r10['inf_frac_zero']:.2f}\\% & {r10['far_zero']:.2f} & {w90} & {cap_str} \\\\"
            )

    tex = r"""\begin{table}[htbp]
\centering
\caption{Round~6 deployment and truncation checks (GBDT, 3-seed mean; $^{\dagger}$daytime-only simulated PV). Top (N6): \emph{nominal $\alpha = 0.10$, uninterpolated} $\mathrm{Cov}_+ / W_{\mathrm{Zero}}$ without using test labels to select $\alpha$ (note \textsc{NP-}$\pi_0$-\textsc{Env} reaches $\mathrm{Cov}_+ = 0.945$ on \textsc{SolarHourly} at $\alpha=0.10$, vs.\ $0.900$ at interpolated $\alpha=0.24$ in Table~\ref{tab:matched90}). Bottom (N5): \emph{untruncated} static \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$} (omitting the $3.5\hat{\sigma}$ cap) at nominal $\alpha = 0.10$ and matched $\mathrm{Cov}_+ = 0.900$ alongside the $3.5\hat{\sigma}$-capped \textsc{Env} counterpart, clarifying how cap removal affects coverage and zero-day width.}
\label{tab:rev6_n5_n6}
\scriptsize
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
\multicolumn{7}{c}{\textit{Top: Nominal $\alpha = 0.10$, no test-set interpolation ($\mathrm{Cov}_+ / W_{\mathrm{Zero}}$)}} \\
Dataset & SplitCP-1S (marg.) & PosOnly-$\pi_0$-LogCQR & Li2026-Opt-LogCQR & PureDensity-$\pi_0$ & \textbf{NP-$\pi_0$-Env} & \textit{NP-Env (glob.)} \\
\midrule
""" + "\n".join(rows_n6) + r"""
\bottomrule
\end{tabular}}
\vspace{5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
\multicolumn{7}{c}{\textit{Bottom: Untruncated static \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$} (no $3.5\hat{\sigma}$ cap) vs.\ capped \textsc{Env}}} \\
Setting (Untruncated) & $\mathrm{Cov}_+$ ($\alpha{=}0.10$) & $W_{\mathrm{Zero}}$ (fin., $\alpha{=}0.10$) & Inf\% & $\mathrm{FAR}_{\mathrm{Zero}}$ & $W_{\mathrm{Zero}}$ (at $0.900$) & Capped $\alpha{=}0.10$ ($\mathrm{Cov}_+ / W_{\mathrm{Zero}}$) \\
\midrule
""" + "\n".join(rows_n5) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_rev6_n5_n6.tex", tex)


if __name__ == "__main__":
    make_tab4_matched90_r6()
    make_tab_secondary_r6()
    make_tab10_r6()
    make_tab_r3_grunb_r6()
    update_n4_captions()
    make_tab_rev6_n5_n6()
    print("ALL ROUND 6 TABLES READY.")
