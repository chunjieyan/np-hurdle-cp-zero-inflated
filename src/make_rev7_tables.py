"""Round 7 table updates & new equal-output [0, U] comparison table:
- N1: Strip ALL revision traces ("Round 6", "(N6)", "(N5)", "prior all-hour...")
      from tab_rev6_n5_n6.tex and tab_m4_m7.tex.
- N2: Sync tab_global_ref.tex (ALL 5 columns + caption from dense r44_global_bootstrap.csv)
      and fix tab_s1_all_strata.tex caption 0.776 -> 0.778.
- N3: Create tab_rev7_env_baselines.tex (equal-output [0, U] Env / 1S comparison
      on RainDaily & SolarHourly, GBDT 3-seed, dense alpha grid).
- 4.2: Update tab_rev6_n5_n6.tex bottom panel so FAR_Zero and cap rate are shown cleanly
       at matched alpha (0.10 RainDaily, 0.24 SolarHourly) alongside nominal alpha=0.10!
"""
from __future__ import annotations
import os
import re
import numpy as np
import pandas as pd

ROOT = r"d:\谷歌\反重力\第五篇"
R5 = os.path.join(ROOT, "results_rev5")
R6 = os.path.join(ROOT, "results_rev6")
R7 = os.path.join(ROOT, "results_rev7")
TAB = os.path.join(ROOT, "paper", "tables")


def write_tex(name: str, body: str) -> None:
    p = os.path.join(TAB, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(body)
    print(f"Wrote {p}")


def fix_tab_global_ref_n2():
    gb = pd.read_csv(os.path.join(R5, "r44_global_bootstrap.csv"))
    rows = []
    for ds in ["CarParts", "M5", "USGSQuakes", "RainDaily", "SolarHourly"]:
        sc = gb[(gb["dataset"] == ds) & (gb["boot_type"] == "cluster_3seed")]
        sb = gb[(gb["dataset"] == ds) & (gb["boot_type"] == "block_3seed")]
        def g(b): return sc[sc["baseline"] == b].iloc[0]
        r_sp = g("PosOnly-SplitCP-Global")
        r_lc = g("PosOnly-LogCQR-Global")
        r_li = g("Li2026-Opt-LogCQR-Global")
        r_pd = g("PureDensity-Global")
        rb_li = sb[sb["baseline"] == "Li2026-Opt-LogCQR-Global"].iloc[0]
        pd_s = f"{r_pd['base_wz']:.3f}" + ("" if bool(r_pd["base_br"]) else r"$^*$")
        ci_c = f"{r_li['delta_wz']:+.3f} [{r_li['delta_wz_lo']:+.3f}, {r_li['delta_wz_hi']:+.3f}]"
        ci_b = f"[{rb_li['delta_wz_lo']:+.3f}, {rb_li['delta_wz_hi']:+.3f}]"
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        rows.append(
            f"{ds_lbl} & {r_sp['base_wz']:.3f} & {r_lc['base_wz']:.3f} & {r_li['base_wz']:.3f} & "
            f"{pd_s} & {r_li['ours_wz']:.3f} & {ci_c} & {ci_b} \\\\"
        )

    tex = r"""\begin{table}[htbp]
\centering
\caption{Global (unstratified) supplementary apples-to-apples check at matched global $\mathrm{Cov}_+ = 0.900$ on the unified dense $\alpha$ grid (GBDT only, 3-seed mean; $W_{\mathrm{Zero}}$, lower is better). Unlike Table~\ref{tab:matched90} (stratified constraint $\mathrm{Cov}_+ \mid b$), \emph{all} methods here pool globally without $\hat{\pi}_0$ bins. Right columns report 3-seed paired dense-grid bootstrap CIs ($B=1{,}000$) for global \textsc{NP-Hurdle-$W_0$-Env} minus global \textsc{Li2026-Opt-LogCQR} (negative favors \textsc{NP}). Global \textsc{NP-Hurdle-$W_0$-Env} has lower point $W_{\mathrm{Zero}}$ than global \textsc{Li2026-Opt-LogCQR} on all $5/5$ datasets ($4/5$ excluding zero under the cluster 95\% CI; \textsc{USGSQuakes} cluster CI $[-0.081, +0.077]$ spans zero while block CI $[-0.050, -0.009]$ excludes zero) and trails global \textsc{PosOnly-LogCQR} on \textsc{RainDaily} ($4.692$ vs.\ $4.407$; dense-grid cluster $\Delta = +0.286\,[+0.161, +0.413]$). $^{\dagger}$Daytime-only simulated PV. $^*$Did not bracket $0.900$.}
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


def fix_n1_n2_captions():
    # tab_s1_all_strata.tex: 0.776 -> 0.778 (N2)
    p1 = os.path.join(TAB, "tab_s1_all_strata.tex")
    t1 = open(p1, "r", encoding="utf-8").read()
    assert r"0.776" in t1
    t1 = t1.replace(r"0.776", r"0.778", 1)
    open(p1, "w", encoding="utf-8").write(t1)
    print(f"Updated {p1} (0.776 -> 0.778)")

    # tab_m4_m7.tex: remove "prior all-hour averages..." revision trace (N1)
    p2 = os.path.join(TAB, "tab_m4_m7.tex")
    t2 = open(p2, "r", encoding="utf-8").read()
    old_frag = r" (so algebraically equivalent \texttt{invB-Exact} reproduces Table~\ref{tab:online_ec}'s $212.81$ in \textsc{Set} and $0.28$ in \textsc{Env} mode; prior all-hour averages incl.\ nighttime zeros were $110.84$ and $0.10$, and all-hour \textsc{Inf\%} was $28.5\%$ / $0.0\%$ for \texttt{invB-Exact} and $73.6\%$ / $15.0\%$ for \texttt{invSqrtB-Exact}). Note \texttt{invSqrtB-Exact} still produces substantial infinite intervals on \textsc{SolarHourly} ($71.1\%$ daytime / $73.6\%$ all-hour \textsc{Set}; $14.0\%$ daytime / $15.0\%$ all-hour \textsc{Env})"
    new_frag = r" (so algebraically equivalent \texttt{invB-Exact} reproduces Table~\ref{tab:online_ec}'s $212.81$ / $28.3\%$ in \textsc{Set} and $0.28$ / $0.0\%$ in \textsc{Env} mode identically). Note \texttt{invSqrtB-Exact} still produces substantial infinite intervals on daytime \textsc{SolarHourly} ($71.1\%$ \textsc{Set}; $14.0\%$ \textsc{Env})"
    assert old_frag in t2, "old_frag not found in tab_m4_m7.tex"
    t2 = t2.replace(old_frag, new_frag, 1)
    open(p2, "w", encoding="utf-8").write(t2)
    print(f"Updated {p2} (removed revision trace)")


def rebuild_tab_rev6_n5_n6_clean():
    """Clean content-only caption (N1) + clarify FAR_Zero alpha and matched alpha cap rate (4.2)."""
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
    cr = pd.read_csv(os.path.join(R7, "r42_cap_rates_matched.csv")).groupby(["dataset", "alpha"]).mean(numeric_only=True)
    rows_n5 = []
    for ds in ["RainDaily", "SolarHourly"]:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        a_m = 0.10 if ds == "RainDaily" else 0.24
        cap_m = f"{100*cr.loc[(ds, a_m), 'cap_frac_pos']:.1f}\\%"
        cap_10 = f"{100*cr.loc[(ds, 0.10), 'cap_frac_pos']:.1f}\\%"
        for md in ["Env", "Set"]:
            s_u = n5[(n5["dataset"] == ds) & (n5["mode"] == md)].groupby("alpha_nom", as_index=False)[["cov_pos", "w_zero_fin", "inf_frac_zero", "far_zero"]].mean().sort_values("alpha_nom").reset_index(drop=True)
            r10 = s_u[s_u["alpha_nom"].between(0.0999, 0.1001)].iloc[0]
            cp = s_u["cov_pos"].to_numpy()
            wf = s_u["w_zero_fin"].to_numpy()
            fz = s_u["far_zero"].to_numpy()
            w90, f90 = "---", "---"
            for i in range(len(s_u) - 1):
                c0, c1 = cp[i], cp[i + 1]
                if (c0 <= 0.90 <= c1) or (c1 <= 0.90 <= c0):
                    if np.isfinite(wf[i]) and np.isfinite(wf[i + 1]) and abs(c1 - c0) > 1e-12:
                        t = (0.90 - c0) / (c1 - c0)
                        w90 = f"{(1-t)*wf[i] + t*wf[i+1]:.3f}"
                        f90 = f"{(1-t)*fz[i] + t*fz[i+1]:.3f}"
                        break
            cap_str = "---"
            cap_info = f"{cap_10} / {cap_m}" if md == "Env" else "---"
            if md == "Env":
                rc = g10[(g10["dataset"] == ds) & (g10["method"] == "NP-Pi0-Hurdle-Wz-Env")].iloc[0]
                cap_str = f"{rc['cov_pos']:.3f} / {rc['w_zero']:.3f}"
            rows_n5.append(
                f"{ds_lbl}-{md} & {r10['cov_pos']:.3f} & {r10['w_zero_fin']:.3f} ({100*r10['inf_frac_zero']:.1f}\\%) & "
                f"{w90} & {r10['far_zero']:.2f} / {f90} & {cap_info} & {cap_str} \\\\"
            )

    tex = r"""\begin{table}[htbp]
\centering
\caption{Deployment evaluation and untruncated static ablation (GBDT, 3-seed mean; $^{\dagger}$daytime-only simulated PV). Top: \emph{nominal $\alpha = 0.10$, no test-set interpolation} ($\mathrm{Cov}_+ / W_{\mathrm{Zero}}$; \textsc{NP-}$\pi_0$-\textsc{Env} reaches $\mathrm{Cov}_+ = 0.945$ on \textsc{SolarHourly} at $\alpha=0.10$, vs.\ $0.900$ at interpolated $\alpha=0.24$ in Table~\ref{tab:matched90}). Bottom: \emph{untruncated} static \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$} (omitting the $3.5\hat{\sigma}$ cap) alongside the $3.5\hat{\sigma}$-capped \textsc{Env} counterpart, separating nominal $\alpha=0.10$ and matched $\mathrm{Cov}_+=0.900$ ($\alpha^* \approx 0.10$ \textsc{RainDaily}, $0.24$ \textsc{SolarHourly}) $\mathrm{FAR}_{\mathrm{Zero}}$ and positive-event cap activation rates. Note that at the matched \textsc{SolarHourly} operating point ($\alpha=0.24$), only $5.1\%$ of positive events ($0.11\%$ of zero-days) hit the cap vs.\ $99.5\%$ at over-covering $\alpha=0.10$; \textsc{Set} mode attains $W_{\mathrm{Zero}} = 0.721$ on \textsc{SolarHourly} and $5.894$ on \textsc{RainDaily}.}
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
Setting (Untruncated) & $\mathrm{Cov}_+$ ($\alpha{=}0.10$) & $W_{\mathrm{Zero}}$ (Inf\%) & $W_{\mathrm{Zero}}$ (at $0.900$) & $\mathrm{FAR}_{\mathrm{Zero}}$ ($\alpha{=}0.10$ / $0.900$) & Cap\% ($\alpha{=}0.10$ / $\alpha^*$) & Capped $\alpha{=}0.10$ ($\mathrm{Cov}_+ / W_{\mathrm{Zero}}$) \\
\midrule
""" + "\n".join(rows_n5) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_rev6_n5_n6.tex", tex)


def make_tab_rev7_env_baselines():
    df = pd.read_csv(os.path.join(R7, "n3_env_baselines_sweep.csv"))
    order_m = [
        ("PosOnly-Pi0-SplitCP-1S", "PosOnly-$\\pi_0$-SplitCP-1S"),
        ("PosOnly-Pi0-LogCQR-1S", "PosOnly-$\\pi_0$-LogCQR-1S"),
        ("Li2026-Opt-LogCQR-Env", "Li2026-Opt-LogCQR-Env"),
        ("Li2026-Opt-LogCQR-1S", "Li2026-Opt-LogCQR-1S"),
        ("TwoStage-Naive-Half-Env", "TwoStage-Naive-Half-Env"),
        ("TwoStage-Naive-Half-1S", "TwoStage-Naive-Half-1S"),
        ("PureDensity-Pi0-Env", "PureDensity-$\\pi_0$-Env"),
        ("NP-Pi0-Hurdle-Wz-Env", "\\textbf{NP-$\\pi_0$-Hurdle-$W_0$-Env}"),
    ]
    rows = []
    for ds in ["RainDaily", "SolarHourly"]:
        ds_lbl = "SolarHourly$^{\\dagger}$" if ds == "SolarHourly" else ds
        res = {}
        for mk, _ in order_m:
            s = df[(df["dataset"] == ds) & (df["method"] == mk)].groupby("alpha_nom", as_index=False)[["cov_pos", "w_zero", "w_all", "far_zero", "nv_cost_49"]].mean().sort_values("alpha_nom").reset_index(drop=True)
            cp = s["cov_pos"].to_numpy()
            best = None
            for i in range(len(s) - 1):
                c0, c1 = cp[i], cp[i + 1]
                if (c0 <= 0.90 <= c1) or (c1 <= 0.90 <= c0):
                    t = 0.0 if abs(c1 - c0) < 1e-12 else (0.90 - c0) / (c1 - c0)
                    r = {c: float((1 - t) * s.loc[i, c] + t * s.loc[i + 1, c]) for c in ["w_zero", "w_all", "far_zero", "nv_cost_49"]}
                    r["a"] = float((1 - t) * s.loc[i, "alpha_nom"] + t * s.loc[i + 1, "alpha_nom"])
                    r["br"] = True
                    if best is None or r["w_zero"] < best["w_zero"]:
                        best = r
            if best is None:
                ic = int(np.argmin(np.abs(cp - 0.90)))
                best = {c: float(s.loc[ic, c]) for c in ["w_zero", "w_all", "far_zero", "nv_cost_49"]}
                best["a"] = float(s.loc[ic, "alpha_nom"])
                best["br"] = False
            res[mk] = best
        min_w0 = min(r["w_zero"] for r in res.values() if r["br"])
        for mi, (mk, ml) in enumerate(order_m):
            r = res[mk]
            tag = "" if r["br"] else r"$^*$"
            w0_s = f"\\textbf{{{r['w_zero']:.3f}}}" if (r["br"] and abs(r["w_zero"] - min_w0) < 5e-4) else f"{r['w_zero']:.3f}{tag}"
            dl = f"\\multirow{{{len(order_m)}}}{{*}}{{{ds_lbl}}}" if mi == 0 else ""
            rows.append(
                f"{dl} & {ml} & {r['a']:.3f} & {w0_s} & {r['w_all']:.3f} & {r['far_zero']:.3f} & {r['nv_cost_49']:.3f} \\\\"
            )
        if ds == "RainDaily":
            rows.append(r"\midrule")

    tex = r"""\begin{table}[htbp]
\centering
\caption{Equal-output ($[0, U]$ envelope / one-sided upper bound) comparison at matched $\mathrm{Cov}_+ = 0.900$ on the continuous benchmarks (GBDT, 3-seed mean, dense $\alpha$ grid; $^{\dagger}$daytime-only simulated PV). Every baseline is evaluated with identical $[0, U]$ output structure: \textsc{-Env} retains the baseline upper endpoint $U$ with lower endpoint set to $0$ when active, while \textsc{-1S} calibrates strictly one-sided upper residuals ($Y \le U$). Even under matched $[0, U]$ output, \textsc{NP-}$\pi_0$-\textsc{Hurdle-$W_0$-Env} attains the lowest $W_{\mathrm{Zero}}$ against all competitors ($-5.7\%$ to $-41.0\%$ on \textsc{RainDaily}; $-77.8\%$ to $-98.5\%$ on simulated \textsc{SolarHourly}), confirming that the efficiency advantage arises from odds-weighted scoring rather than asymmetric \textsc{Env} vs.\ \textsc{Set} outputs. $^*$Did not bracket $0.900$ within $\alpha_{\mathrm{nom}} \le 0.15$ (\textsc{TwoStage-Naive-Half-Env}: $\mathrm{Cov}_+=0.969$; \textsc{-1S}: $0.920$ at $\alpha=0.15$).}
\label{tab:env_equal}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Dataset & Method ($[0, U]$ Output) & $\alpha^*$ & $W_{\mathrm{Zero}}\!\downarrow$ & $W_{\mathrm{All}}$ & $\mathrm{FAR}_{\mathrm{Zero}}$ & $\mathrm{NV}_{49}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write_tex("tab_rev7_env_baselines.tex", tex)


if __name__ == "__main__":
    fix_tab_global_ref_n2()
    fix_n1_n2_captions()
    rebuild_tab_rev6_n5_n6_clean()
    make_tab_rev7_env_baselines()
    print("ALL ROUND 7 TABLES READY.")
