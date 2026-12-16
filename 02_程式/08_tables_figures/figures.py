#!/usr/bin/env python3
"""主文圖 1–6 與補充圖 S1–S10(分析計畫第 11 節;S8–S10 為主文圖 2–4 的完整版)。

規則:英文標籤;同一性狀的三類分數用固定三色(Okabe–Ito,色盲友善);森林圖含 95% CI;
覆蓋率熱圖以 0.90 為中心的發散色階並標出 0.88–0.92;「人數不足,未分析」= 灰色斜線;結果尚未產生 = 白底交叉線。
每張圖的資料另存 figures/data/<檔名>.csv。只用彙總值;不畫任何個人。
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.colors import TwoSlopeNorm, LogNorm  # noqa: E402

import tf_common as T  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5,
                     "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 6, "axes.linewidth": 0.5,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "lines.linewidth": 0.8})
GRAY_HATCH = dict(facecolor="#D9D9D9", edgecolor="#7F7F7F", hatch="////", linewidth=0)
NYP_HATCH = dict(facecolor="white", edgecolor="#BDBDBD", hatch="xx", linewidth=0)
SUBG_COLORS = ["#56B4E9", "#D55E00", "#CC79A7", "#000000", "#F0E442", "#999999"]
METHOD_COLORS = {"B0": "#000000", "B1": "#56B4E9", "B2": "#CC79A7", "R1": "#D55E00", "R2": "#009E73"}
CAT_SHORT = {"a": "TPMI", "b": "EAS", "c": "EUR/multi"}
LEG_INSUFF = Patch(**GRAY_HATCH, label="Insufficient sample size; not analyzed")
LEG_NYP = Patch(**{**NYP_HATCH, "linewidth": 0.5}, label="Result not yet produced")


def ci_point(ax, est, y, lo, hi, color, ms=1.8, horizontal=True, marker="o"):
    """點估計與 95% CI(以線段畫 lo–hi,不假設點估計落在區間內;百分位 bootstrap 區間可能不含點估計)。"""
    if horizontal:
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [y, y], color=color, lw=0.6, solid_capstyle="butt")
        ax.plot([est], [y], marker=marker, ms=ms, color=color, lw=0)
    else:
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([y, y], [lo, hi], color=color, lw=0.5, solid_capstyle="butt")
        ax.plot([y], [est], marker=marker, ms=ms, color=color, lw=0)


def cat_handles(cats=("a", "b", "c")):
    return [Line2D([], [], marker="o", color=T.CAT_COLOR[c], lw=0.8, ms=3, label=T.CAT_EN[c]) for c in cats]


# ---------------------------------------------------------------- 資料
_EST = {}


def est(metrics):
    """主分析 estimates(只取需要的指標;快取)。"""
    key = tuple(sorted(metrics))
    if key not in _EST:
        ms = set(metrics)
        _EST[key] = T.load_analysis("estimates", keep=lambda x: x[x.metric.isin(ms)])
    return _EST[key]


def rep_map():
    """代表分數(第 1 節的選法)由 inference_judgments_representative.csv 提供;不自行選。"""
    d = T.read_csv(T.agg_path("inference_judgments_representative.csv"))
    if d is None:
        return {}
    return dict(d[["trait", "score"]].drop_duplicates().values)


def scores_of(trait):
    M = T.master()
    return list(M[M.trait_key == trait].pgs_id)


def cat_of(pgs):
    M = T.master()
    return dict(zip(M.pgs_id, M.category)).get(pgs, "c")


def produced(trait, pgs):
    return T.analysis_index().get((trait, pgs), {}).get("status") == "complete"


def rows_for(facets):
    out = []
    for f in facets:
        for s in T.FACET_LEVELS[f]:
            out.append((f, s))
    return out


def row_label(f, s):
    return "Overall" if f == "全體" else f"{T.sub_en(s)}"


def facet_separators(ax, rows, horizontal=True):
    prev = None
    for i, (f, _) in enumerate(rows):
        if prev is not None and f != prev:
            (ax.axhline if horizontal else ax.axvline)(i - 0.5, color="#BBBBBB", lw=0.4, ls=":")
        prev = f


def nyp_panel(ax, text="Result not yet produced"):
    ax.set_xticks([])
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, **NYP_HATCH, zorder=0))
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=6, color="#555555",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))


# ---------------------------------------------------------------- 森林圖格(每性狀一格)
def forest_grid(traits, score_sel, metric_by_tt, facets, title, ncols=6, ref="overall", band=None, xlabel=None,
                panel_w=1.55, row_h=0.11, legend_cats=("a", "b", "c")):
    """traits:性狀代碼;score_sel(trait)→分數清單;metric_by_tt:{'quant': 'inc_r2', 'binary': 'auc'}。
    回傳 (fig, data)。"""
    rows = rows_for(facets)
    E = est(set(metric_by_tt.values()))
    nr = int(np.ceil(len(traits) / ncols))
    fig, axes = plt.subplots(nr, ncols, figsize=(panel_w * ncols + 0.9, row_h * len(rows) * nr + 0.6 * nr + 0.6),
                             squeeze=False, sharey=True)
    data = []
    for i, t in enumerate(traits):
        ax = axes[i // ncols][i % ncols]
        m = metric_by_tt[T.ttype_of(t)]
        scs = score_sel(t)
        ax.set_title(T.TRAIT_SHORT[t], fontsize=6.5, pad=2)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        facet_separators(ax, rows)
        if not scs:
            ax.set_xticks([])
            ax.set_facecolor("#F2F2F2")
            ax.text(0.5, 0.5, "No independent score\n(TPMI only; see full-version\nsupplementary figure)", transform=ax.transAxes,
                    ha="center", va="center", fontsize=5.5, color="#555555")
            continue
        any_done = False
        for j, p in enumerate(scs):
            off = (j - (len(scs) - 1) / 2) * 0.26
            if not produced(t, p):
                data.append(dict(trait=t, score=p, metric=m, status=T.NYP))
                continue
            any_done = True
            e = E[(E.trait == t) & (E.score == p) & (E.metric == m)].set_index(["facet", "subgroup"])
            col = T.CAT_COLOR[cat_of(p)]
            if ref == "overall" and ("全體", "全體") in e.index and len(scs) == 1:
                ax.axvline(e.loc[("全體", "全體"), "estimate"], color=col, lw=0.4, ls="--", alpha=0.7)
            for y, (f, s) in enumerate(rows):
                if (f, s) not in e.index:
                    continue
                r = e.loc[(f, s)]
                data.append(dict(trait=t, score=p, category=cat_of(p), metric=m, facet=f, subgroup=s, n=r.n,
                                 estimate=r.estimate, ci_lo=r.ci_lo, ci_hi=r.ci_hi, status=r.status))
                if r.status != "可分析" or not np.isfinite(r.estimate):
                    ax.axhspan(y + off - 0.13, y + off + 0.13, **GRAY_HATCH, zorder=0)
                    continue
                ci_point(ax, r.estimate, y + off, r.ci_lo, r.ci_hi, col)
        if not any_done:
            nyp_panel(ax)
        if band is not None:
            ax.axvspan(band[0], band[1], color="#EEEEEE", zorder=-1)
        ax.tick_params(axis="x", labelsize=5, pad=1)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    for k in range(len(traits), nr * ncols):
        axes[k // ncols][k % ncols].axis("off")
    for rr in range(nr):
        axes[rr][0].set_yticks(range(len(rows)))
        axes[rr][0].set_yticklabels([row_label(f, s) for f, s in rows], fontsize=5)
    fig.suptitle(title, fontsize=7.5, y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.985))
    if xlabel:
        fig.text(0.5, 0.012, xlabel, ha="center", va="bottom", fontsize=6.5)
    fig.legend(handles=cat_handles(legend_cats) + [LEG_INSUFF, LEG_NYP], loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    return fig, pd.DataFrame(data)


def quant_traits():
    return [t for t in T.TRAITS if T.ttype_of(t) == "quant"]


def binary_traits():
    return [t for t in T.TRAITS if T.ttype_of(t) == "binary"]


# ---------------------------------------------------------------- 圖 1
FLOW_EN = {"1": "Imputed-genotype IDs linkable to baseline records", "2": "One record per person (dual-array: keep TWB1)",
           "3": "Remove relatives (official KING list, up to 3rd degree)", "4": "Age and sex non-missing",
           "5": "Exclude participants with sequencing sample names\n(imputation-panel candidates)",
           "6": "In official PCA file = analysis population"}


def fig1():
    src = [os.path.join(T.SRC["step0"], "sample_flow.csv"), T.C.SELECTED, os.path.join(T.SRC["prs_survey"], "prs_candidates.csv")]
    sf = T.read_csv(src[0])
    cand = T.read_csv(src[2])
    M = T.master()
    steps = sf[sf["步驟"].str.match(r"^\d ")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, txt, fc="#F2F2F2", fs=5.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="#555555", lw=0.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, wrap=True)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#444444"))

    # 左:研究流程
    nc = M.groupby("category").size()
    ns = M[M.sparse_flag].groupby("category").size()
    left = [f"Public PRS survey (PGS Catalog, incl. TPMI)\n{len(cand)} candidate scores",
            f"Selection rules + stage-wise sample-overlap check\n{len(M)} scores for {M.trait_key.nunique()} traits\n"
            f"TPMI {nc.get('a', 0)} | East Asian {nc.get('b', 0)} (sparse {ns.get('b', 0)}) | "
            f"European/multi {nc.get('c', 0)} (sparse {ns.get('c', 0)})\nIndependent scores (b, c): {int(M.independent.sum())}",
            "Scoring in TWB imputed data (TWB1, TWB2)\nmain variant set S; PRS standardized in analysis population",
            "Accuracy (E1 incremental R2, E3 AUC) and calibration\n(E2 90% PI coverage, E4 O/E and slope; common model M0,\n"
            "5-fold out-of-fold) in every subgroup; 1,000 bootstrap replicates",
            "Heterogeneity tests (Holm within family; independent scores only\nconfirmatory) and pre-specified interpretation rule",
            "Secondary: recalibration (B0, B1, B2, R1, R2), internal\ngeneralization, sensitivity, dual-array, batch"]
    y = 8.6
    hs = [0.9, 1.25, 0.85, 1.1, 0.85, 0.85]
    tops = []
    for txt, h in zip(left, hs):
        box(0.1, y - h, 4.7, h, txt, fc="#EAF2F8")
        tops.append((y - h, y))
        y = y - h - 0.35
    for (b0, _), (_, t1) in zip(tops[:-1], tops[1:]):
        arrow(2.45, b0, 2.45, t1)
    ax.text(2.45, 9.25, "Study workflow", ha="center", fontsize=7.5, weight="bold")
    # 右:樣本流程
    ax.text(7.55, 9.25, "Sample flow", ha="center", fontsize=7.5, weight="bold")
    y = 8.6
    data = []
    prev_n = None
    pos = []
    for _, r in steps.iterrows():
        k = r["步驟"].split(" ")[0]
        n = int(r["人數"])
        lab = FLOW_EN.get(k, r["步驟"])
        h = 0.85
        box(5.3, y - h, 4.5, h, f"{lab}\nN = {n:,}", fc="#FDF2E9" if k != "6" else "#FAD7A0")
        pos.append((y - h, y))
        if prev_n is not None and prev_n - n > 0:
            ax.text(9.85, y + 0.17, f"excluded {prev_n - n:,}", fontsize=5.2, ha="right", color="#7F7F7F")
        data.append(dict(step=k, label=lab, n=n, excluded_from_previous=(prev_n - n) if prev_n is not None else ""))
        prev_n = n
        y = y - h - 0.35
    for (b0, _), (_, t1) in zip(pos[:-1], pos[1:]):
        arrow(7.55, b0, 7.55, t1)
    T.save_figure("Figure 1", "fig1_study_and_sample_flow", fig, pd.DataFrame(data),
                  "Study workflow and sample flow", [T.rel(p) for p in src], "figures.fig1",
                  "Figure 1. Study workflow (left) and sample flow from linkable participants to the analysis population (right). "
                  "Numbers from sample_flow.csv and prs_selected.csv; subgroup sizes in Table 2a, retention in Table S20.",
                  count_cols=["n", "excluded_from_previous"])


# ---------------------------------------------------------------- 圖 2、S8、S4
def fig2():
    rep = rep_map()
    primary = ["全體"] + T.PRIMARY_FACETS
    q = [t for t in quant_traits()]
    fig, d = forest_grid(q, lambda t: [rep[t]] if t in rep else [], {"quant": "inc_r2"}, primary,
                         "Incremental R2 (E1) by primary subgroup, representative independent score per trait",
                         xlabel="Incremental R2 (95% CI); dashed line = overall", legend_cats=("b", "c"))
    T.save_figure("Figure 2a", "fig2a_E1_incremental_r2_representative", fig, d,
                  "Accuracy by primary subgroup (E1, quantitative traits)",
                  ["03_中間結果/analysis/*__estimates.csv", T.rel(T.agg_path("inference_judgments_representative.csv"))],
                  "figures.fig2",
                  "Figure 2a. Incremental R2 (95% bootstrap CI) by sex, age group, education and PC1 quartile for the representative "
                  "independent score of each quantitative trait (selection per plan section 1). All scores: Figure S8a; full results: Table S7.",
                  count_cols=["n"])
    b = binary_traits()
    fig, d = forest_grid(b, lambda t: [rep[t]] if t in rep else [], {"binary": "auc"}, primary,
                         "AUC of PRS_z alone (E3) by primary subgroup, representative independent score per trait", ncols=6,
                         xlabel="AUC (95% CI); dashed line = overall", legend_cats=("b", "c"))
    T.save_figure("Figure 2b", "fig2b_E3_auc_representative", fig, d, "Accuracy by primary subgroup (E3, binary traits)",
                  ["03_中間結果/analysis/*__estimates.csv", T.rel(T.agg_path("inference_judgments_representative.csv"))],
                  "figures.fig2",
                  "Figure 2b. AUC of PRS_z alone (95% CI) by primary subgroup for the representative independent score. Hypertension, gout "
                  "and obesity have only TPMI scores (Table S17). All scores: Figure S8b; full results: Table S7.", count_cols=["n"])


def figS8():
    primary = ["全體"] + T.PRIMARY_FACETS
    fig, d = forest_grid(quant_traits(), scores_of, {"quant": "inc_r2"}, primary,
                         "Incremental R2 (E1) by primary subgroup, all scores", xlabel="Incremental R2 (95% CI)")
    T.save_figure("Figure S8a", "figS8a_E1_all_scores", fig, d, "Accuracy by primary subgroup, all quantitative-trait scores",
                  ["03_中間結果/analysis/*__estimates.csv"], "figures.figS8",
                  "Figure S8a. Full version of main Figure 2a (Figure 2 in plan section 11), all scores: incremental R2 (95% CI) for every score, coloured by source category "
                  "(TPMI scores non-confirmatory). Values: Table S7.", count_cols=["n"])
    fig, d = forest_grid(binary_traits(), scores_of, {"binary": "auc"}, ["全體"] + T.PRIMARY_FACETS,
                         "AUC of PRS_z alone (E3) by primary subgroup, all scores", xlabel="AUC (95% CI)")
    T.save_figure("Figure S8b", "figS8b_E3_all_scores", fig, d, "Accuracy by primary subgroup, all binary-trait scores",
                  ["03_中間結果/analysis/*__estimates.csv"], "figures.figS8",
                  "Figure S8b. Full version of main Figure 2b (Figure 2 in plan section 11) (all binary-trait scores, including TPMI). Values: Table S7.", count_cols=["n"])


# ---------------------------------------------------------------- 熱圖(覆蓋率)
def coverage_heatmap(row_keys, facets, title, metric="cov90"):
    """row_keys:[(trait, pgs)];欄 = 子群。回傳 (fig, data)。"""
    cols = rows_for(facets)
    E = est({metric})
    nrow = max(len(row_keys), 1)
    fig, ax = plt.subplots(figsize=(0.36 * len(cols) + 2.4, 0.2 * nrow + 1.6))
    norm = TwoSlopeNorm(vcenter=0.90, vmin=0.84, vmax=0.96)
    cmap = plt.get_cmap("RdBu_r")
    data = []
    for i, (t, p) in enumerate(row_keys):
        if not produced(t, p):
            for j in range(len(cols)):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, **NYP_HATCH))
            data.append(dict(trait=t, score=p, status=T.NYP))
            continue
        e = E[(E.trait == t) & (E.score == p) & (E.metric == metric)].set_index(["facet", "subgroup"])
        for j, (f, s) in enumerate(cols):
            if (f, s) not in e.index:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, **NYP_HATCH))
                continue
            r = e.loc[(f, s)]
            data.append(dict(trait=t, score=p, category=cat_of(p), facet=f, subgroup=s, n=r.n, estimate=r.estimate,
                             ci_lo=r.ci_lo, ci_hi=r.ci_hi, status=r.status))
            if r.status != "可分析" or not np.isfinite(r.estimate):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, **GRAY_HATCH))
                continue
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=cmap(norm(np.clip(r.estimate, 0.84, 0.96))), edgecolor="white", lw=0.3))
            outside = r.estimate < 0.88 or r.estimate > 0.92
            ax.text(j, i, f"{r.estimate:.3f}", ha="center", va="center", fontsize=3.6,
                    color="black", weight="bold" if outside else "normal")
            if outside:
                ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, edgecolor="black", lw=0.7))
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(nrow - 0.5, -0.5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([row_label(f, s) for f, s in cols], rotation=60, ha="right", fontsize=5)
    ax.set_yticks(range(len(row_keys)))
    ax.set_yticklabels([f"{T.TRAIT_SHORT[t]} ({p}, {CAT_SHORT[cat_of(p)]})" for t, p in row_keys], fontsize=5)
    for lab, (t, p) in zip(ax.get_yticklabels(), row_keys):
        lab.set_color(T.CAT_COLOR[cat_of(p)])
    facet_separators(ax, cols, horizontal=False)
    # 面向標題
    prev, start = None, 0
    for j, (f, _) in enumerate(cols + [(None, None)]):
        if f != prev and prev is not None:
            ax.text((start + j - 1) / 2, -0.9, T.facet_en(prev), ha="center", va="bottom", fontsize=5.5)
            start = j
        if prev is None:
            start = j
        prev = f
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("90% PI coverage (centre 0.90; boxed band = 0.88–0.92 tolerance)", fontsize=5.5)
    cb.ax.axhspan(0.88, 0.92, facecolor="none", edgecolor="black", lw=0.8)
    cb.ax.tick_params(labelsize=5)
    ax.legend(handles=[LEG_INSUFF, LEG_NYP, Patch(facecolor="white", edgecolor="black", lw=0.7,
                                                     label="Point estimate outside 0.88–0.92 (bold); judgments in Figure 6")],
              loc="upper center", bbox_to_anchor=(0.5, -0.16 - 0.6 / nrow), ncol=3, frameon=False, fontsize=5)
    ax.set_title(title, fontsize=7, pad=14)
    fig.tight_layout()
    return fig, pd.DataFrame(data)


def oe_slope_forest(row_keys, facets, title):
    """二元性狀的 E4:每個 (trait, pgs) 一列子圖,左 O/E、右校準斜率;0.90–1.10 灰帶。"""
    rows = rows_for(facets)
    E = est({"oe", "cal_slope"})
    n = max(len(row_keys), 1)
    fig, axes = plt.subplots(n, 2, figsize=(4.6, 0.13 * len(rows) * n + 0.5 * n + 0.6), squeeze=False, sharey=True)
    data = []
    for i, (t, p) in enumerate(row_keys):
        for k, m in enumerate(["oe", "cal_slope"]):
            ax = axes[i][k]
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.axvspan(0.90, 1.10, color="#EEEEEE", zorder=0)
            ax.axvline(1.0, color="#777777", lw=0.4)
            facet_separators(ax, rows)
            ax.set_title(f"{T.TRAIT_SHORT[t]} ({p}): {'O/E' if m == 'oe' else 'calibration slope'}", fontsize=5.5, pad=2)
            if not produced(t, p):
                nyp_panel(ax)
                data.append(dict(trait=t, score=p, metric=m, status=T.NYP))
                continue
            e = E[(E.trait == t) & (E.score == p) & (E.metric == m)].set_index(["facet", "subgroup"])
            col = T.CAT_COLOR[cat_of(p)]
            for y, (f, s) in enumerate(rows):
                if (f, s) not in e.index:
                    continue
                r = e.loc[(f, s)]
                data.append(dict(trait=t, score=p, category=cat_of(p), metric=m, facet=f, subgroup=s, n=r.n, cases=r.cases,
                                 estimate=r.estimate, ci_lo=r.ci_lo, ci_hi=r.ci_hi, status=r.status))
                if r.status != "可分析" or not np.isfinite(r.estimate):
                    ax.axhspan(y - 0.4, y + 0.4, **GRAY_HATCH, zorder=0)
                    continue
                ci_point(ax, r.estimate, y, r.ci_lo, r.ci_hi, col, ms=2)
        axes[i][0].set_yticks(range(len(rows)))
        axes[i][0].set_yticklabels([row_label(f, s) for f, s in rows], fontsize=5)
    fig.suptitle(title, fontsize=7)
    fig.legend(handles=cat_handles() + [LEG_INSUFF, LEG_NYP, Patch(color="#EEEEEE", label="0.90–1.10")], loc="lower center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    return fig, pd.DataFrame(data)


def fig3():
    rep = rep_map()
    primary = ["全體"] + T.PRIMARY_FACETS
    rk = [(t, rep[t]) for t in quant_traits() if t in rep]
    fig, d = coverage_heatmap(rk, primary, "90% prediction-interval coverage (E2), representative independent scores")
    T.save_figure("Figure 3a", "fig3a_E2_coverage_heatmap_representative", fig, d, "Calibration of quantitative traits (E2 coverage heatmap)",
                  ["03_中間結果/analysis/*__estimates.csv", T.rel(T.agg_path("inference_judgments_representative.csv"))], "figures.fig3",
                  "Figure 3a. 90% prediction-interval coverage of the common model M0 by primary subgroup (diverging colour scale centred "
                  "at 0.90; the 0.88–0.92 tolerance is marked on the colour bar; bold boxed values = point estimate outside the tolerance). "
                  "All scores: Figure S9a; values and CIs: Table S8. POST HOC comparison with a covariates-only model (no PRS): Figure S11 "
                  "and Table S22.", count_cols=["n"])
    rb = [(t, rep[t]) for t in binary_traits() if t in rep]
    fig, d = oe_slope_forest(rb, primary, "O/E and calibration slope (E4), representative independent scores")
    T.save_figure("Figure 3b", "fig3b_E4_oe_slope_representative", fig, d, "Calibration of binary traits (E4 forest plot)",
                  ["03_中間結果/analysis/*__estimates.csv"], "figures.fig3",
                  "Figure 3b. O/E and calibration slope (95% CI) by primary subgroup for the representative independent score of each binary "
                  "trait with one (hypertension, gout and obesity: TPMI only, Figure S9b). Grey band: 0.90–1.10. Values: Table S8.",
                  count_cols=["n", "cases"])


def figS9():
    primary = ["全體"] + T.PRIMARY_FACETS
    rk = [(t, p) for t in quant_traits() for p in scores_of(t)]
    fig, d = coverage_heatmap(rk, primary, "90% prediction-interval coverage (E2), all quantitative-trait scores")
    T.save_figure("Figure S9a", "figS9a_E2_coverage_all_scores", fig, d, "Coverage heatmap, all scores",
                  ["03_中間結果/analysis/*__estimates.csv"], "figures.figS9",
                  "Figure S9a. Full version of main Figure 3a (Figure 3 in plan section 11) for all quantitative-trait scores (row labels coloured by source category). "
                  "Values: Table S8.", count_cols=["n"])
    rb = [(t, p) for t in binary_traits() for p in scores_of(t)]
    fig, d = oe_slope_forest(rb, primary, "O/E and calibration slope (E4), all binary-trait scores")
    T.save_figure("Figure S9b", "figS9b_E4_all_scores", fig, d, "E4 forest plot, all binary-trait scores",
                  ["03_中間結果/analysis/*__estimates.csv"], "figures.figS9",
                  "Figure S9b. Full version of main Figure 3b (Figure 3 in plan section 11) (all binary-trait scores, including TPMI, non-confirmatory). Values: Table S8.",
                  count_cols=["n", "cases"])


# ---------------------------------------------------------------- 十分位圖
_DEC = None


def deciles():
    global _DEC
    if _DEC is None:
        _DEC = T.load_analysis("deciles")
    return _DEC


def decile_grid(row_keys, facets, title, binary=True, ncols=None):
    D = deciles()
    ncols = ncols or len(facets)
    n = max(len(row_keys), 1)
    fig, axes = plt.subplots(n, len(facets), figsize=(1.55 * len(facets) + 0.4, 1.45 * n + 0.6), squeeze=False)
    data = []
    for i, (t, p) in enumerate(row_keys):
        for k, f in enumerate(facets):
            ax = axes[i][k]
            if i == 0:
                ax.set_title(T.facet_en(f), fontsize=6.5, pad=3)
            if not produced(t, p):
                nyp_panel(ax)
                data.append(dict(trait=t, score=p, facet=f, status=T.NYP))
                continue
            d = D[(D.trait == t) & (D.score == p) & (D.facet == f)]
            lo = np.nanmin([d.expected.min(), d.observed.min()]) if len(d) else 0
            hi = np.nanmax([d.expected.max(), d.observed.max()]) if len(d) else 1
            ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.5, ls="--")
            extra = []
            for c, s in enumerate(T.FACET_LEVELS[f]):
                g = d[d.subgroup == s].sort_values("bin")
                if not len(g) and len(d):
                    extra.append(Patch(**GRAY_HATCH, label=f"{row_label(f, s)}: insufficient N, not shown"))
                for _, r in g.iterrows():
                    data.append(dict(trait=t, score=p, facet=f, subgroup=s, bin=r["bin"], deciles=r.deciles, n=r.n, cases=r.cases,
                                     observed=r.observed, obs_lo=r.obs_lo, obs_hi=r.obs_hi, expected=r.expected))
                if not len(g):
                    continue
                col = SUBG_COLORS[c % len(SUBG_COLORS)] if f != "全體" else "#000000"
                ax.errorbar(g.expected, g.observed, yerr=[(g.observed - g.obs_lo).clip(lower=0), (g.obs_hi - g.observed).clip(lower=0)], fmt="o-", ms=1.5,
                            lw=0.6, elinewidth=0.4, color=col, label=row_label(f, s))
            ax.tick_params(labelsize=4.5, pad=1)
            if len(d):
                h_, l_ = ax.get_legend_handles_labels()
                ax.legend(handles=h_ + extra, fontsize=4, frameon=False, loc="upper left", handlelength=1)
            if i == n - 1:
                ax.set_xlabel("Expected (mean predicted" + (" risk)" if binary else " value)"), fontsize=5)
            if k == 0:
                ax.set_ylabel(f"{T.TRAIT_SHORT[t]} ({p})\nobserved" + (" proportion" if binary else " mean"), fontsize=5.5)
    fig.suptitle(title, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig, pd.DataFrame(data)


def fig4():
    rep = rep_map()
    rb = [(t, rep[t]) for t in binary_traits() if t in rep]
    fig, d = decile_grid(rb, T.PRIMARY_FACETS, "Observed versus expected risk by decile of predicted risk (representative independent scores)")
    T.save_figure("Figure 4", "fig4_deciles_binary_representative", fig, d, "Risk-decile calibration of binary traits by primary facet",
                  ["03_中間結果/analysis/*__deciles.csv"], "figures.fig4",
                  "Figure 4. Observed proportion (95% CI) versus mean expected risk of M0 by decile of overall predicted risk, per subgroup "
                  "of each primary facet (deciles merged when a subgroup had <10 cases or non-cases). All binary-trait scores: Figure S10; "
                  "values: Table S8b.", count_cols=["n", "cases"])


def figS10():
    rb = [(t, p) for t in binary_traits() for p in scores_of(t)]
    fig, d = decile_grid(rb, T.PRIMARY_FACETS, "Observed versus expected risk by decile, all binary-trait scores")
    T.save_figure("Figure S10", "figS10_deciles_binary_all_scores", fig, d, "Risk-decile calibration, all binary-trait scores",
                  ["03_中間結果/analysis/*__deciles.csv"], "figures.figS10",
                  "Figure S10. Full version of main Figure 4 (Figure 4 in plan section 11) (all binary-trait scores, including TPMI). Values: Table S8b.", count_cols=["n", "cases"])


def figS5():
    rep = rep_map()
    rq = [(t, rep[t]) for t in quant_traits() if t in rep]
    for letter, f in zip("abcd", T.PRIMARY_FACETS):
        D = deciles()
        n = len(rq)
        ncols = 6
        nr = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nr, ncols, figsize=(9.5, 1.55 * nr + 0.5), squeeze=False)
        data = []
        for i, (t, p) in enumerate(rq):
            ax = axes[i // ncols][i % ncols]
            ax.set_title(f"{T.TRAIT_SHORT[t]} ({p})", fontsize=5.5, pad=2)
            if not produced(t, p):
                nyp_panel(ax)
                data.append(dict(trait=t, score=p, facet=f, status=T.NYP))
                continue
            d = D[(D.trait == t) & (D.score == p) & (D.facet == f)]
            if len(d):
                lo, hi = np.nanmin([d.expected.min(), d.observed.min()]), np.nanmax([d.expected.max(), d.observed.max()])
                ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.5, ls="--")
            for c, s in enumerate(T.FACET_LEVELS[f]):
                g = d[d.subgroup == s].sort_values("bin")
                for _, r in g.iterrows():
                    data.append(dict(trait=t, score=p, facet=f, subgroup=s, bin=r["bin"], n=r.n, observed=r.observed,
                                     obs_lo=r.obs_lo, obs_hi=r.obs_hi, expected=r.expected, exp_lo=r.exp_lo, exp_hi=r.exp_hi))
                if len(g):
                    ax.errorbar(g.expected, g.observed, yerr=[(g.observed - g.obs_lo).clip(lower=0), (g.obs_hi - g.observed).clip(lower=0)], fmt="o-", ms=1.2,
                                lw=0.5, elinewidth=0.4, color=SUBG_COLORS[c], label=T.sub_en(s))
            ax.tick_params(labelsize=4.5, pad=1)
        for k in range(len(rq), nr * ncols):
            axes[k // ncols][k % ncols].axis("off")
        handles = [Line2D([], [], color=SUBG_COLORS[c], marker="o", ms=2, lw=0.6, label=T.sub_en(s)) for c, s in enumerate(T.FACET_LEVELS[f])]
        fig.legend(handles=handles + [LEG_NYP], loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.supxlabel("Expected (mean predicted value of M0, analysis scale)", fontsize=6, y=0.02)
        fig.supylabel("Observed mean (95% CI)", fontsize=6)
        fig.suptitle(f"Quantitative traits: observed versus predicted by decile, {T.facet_en(f)} (representative independent scores)", fontsize=7)
        fig.tight_layout(rect=(0.01, 0.04, 1, 0.98))
        T.save_figure(f"Figure S5{letter}", f"figS5{letter}_deciles_quant_{T.facet_en(f).lower().replace(' ', '_')}", fig, pd.DataFrame(data),
                      f"Decile calibration of quantitative traits by {T.facet_en(f)}", ["03_中間結果/analysis/*__deciles.csv"], "figures.figS5",
                      f"Figure S5{letter}. Observed mean (95% CI) versus mean prediction of M0 by decile of overall prediction, per {T.facet_en(f).lower()} "
                      "subgroup; log-transformed traits on the log scale. Values: Table S8b.", count_cols=["n"])


# ---------------------------------------------------------------- 圖 5
def fig5():
    p = os.path.join(T.SRC["recal"], "recal_compare_ALL.csv")
    rc = T.read_csv(p)
    rep = rep_map()
    keys = [(t, rep[t]) for t in T.TRAITS if t in rep]
    quants = [("D", "Mean |deviation from ideal|\nover 14 primary subgroups (D)"), ("全距", "Between-subgroup range"),
              ("平均區間寬度(全體)", "Mean interval width (overall),\nrelative to B0 (point estimates)")]
    meths = ["B0", "B1", "B2", "R1", "R2"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.17 * len(keys) + 1.3), sharey=True)
    data = []
    for k, (q, lab) in enumerate(quants):
        ax = axes[k]
        ax.set_ylim(len(keys) - 0.5, -0.5)
        for i, (t, s) in enumerate(keys):
            g = rc[(rc["性狀"] == t) & (rc["分數"] == s) & (rc["量"] == q) & rc["比較"].isin(meths)] if rc is not None else pd.DataFrame()
            if not len(g):
                if q == "平均區間寬度(全體)" and T.ttype_of(t) == "binary":
                    ax.axhspan(i - 0.45, i + 0.45, color="#F2F2F2", zorder=0)
                    ax.text(0.5, i, "Not applicable (binary trait)", transform=ax.get_yaxis_transform(), ha="center", va="center",
                            fontsize=4.5, color="#777777")
                    continue
                ax.axhspan(i - 0.45, i + 0.45, **NYP_HATCH, zorder=0)
                data.append(dict(trait=t, score=s, quantity=q, status=T.NYP))
                continue
            for j, mth in enumerate(meths):
                r = g[g["比較"] == mth]
                if not len(r):
                    continue
                r = r.iloc[0]
                y = i + (j - 2) * 0.15
                if q == "平均區間寬度(全體)":
                    b0 = g[g["比較"] == "B0"]["估計值"]
                    rel_w = r["估計值"] / b0.iloc[0] if len(b0) and b0.iloc[0] else np.nan
                    ax.plot([rel_w], [y], "o", ms=1.8, color=METHOD_COLORS[mth])
                    data.append(dict(trait=t, score=s, quantity=q, method=mth, estimate=r["估計值"], ci_lo=r["CI下界"],
                                     ci_hi=r["CI上界"], width_relative_to_B0=rel_w))
                    continue
                ci_point(ax, r["估計值"], y, r["CI下界"], r["CI上界"], METHOD_COLORS[mth])
                data.append(dict(trait=t, score=s, quantity=q, method=mth, estimate=r["估計值"], ci_lo=r["CI下界"], ci_hi=r["CI上界"]))
        ax.set_title(lab, fontsize=6)
        ax.tick_params(labelsize=5)
        nq = sum(T.ttype_of(t) == "quant" for t, _ in keys)
        if 0 < nq < len(keys):
            ax.axhline(nq - 0.5, color="black", lw=0.7)
        for i in range(1, len(keys)):
            ax.axhline(i - 0.5, color="#EEEEEE", lw=0.4)
    axes[0].set_yticks(range(len(keys)))
    axes[0].set_yticklabels([f"{T.TRAIT_SHORT[t]} ({s})" for t, s in keys], fontsize=5)
    for lab, (t, s) in zip(axes[0].get_yticklabels(), keys):
        lab.set_color(T.CAT_COLOR[cat_of(s)])
    handles = [Line2D([], [], marker="o", lw=0, color=METHOD_COLORS[m], label=m) for m in meths] + [LEG_NYP]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Recalibration methods: B0 none, B1 sex x age strata, B2 genetic distance, R1 context-dependent (CalPred-type), "
                 "R2 quantile boosting + conformal", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    cnt, wr = [], []
    if rc is not None:
        q = rc[(rc["類型"] == "quant") & (rc["量"] == "D")]
        for cmp in ["R2 − B0", "R1 − B0", "B1 − B0", "B2 − B0"]:
            x = q[q["比較"] == cmp]
            if len(x):
                cnt.append(f"{cmp.replace(' − ', ' vs ')}: {int((x['CI上界'] < 0).sum())} below zero, {int((x['CI下界'] > 0).sum())} above zero, of {len(x)}")
        w = rc[(rc["類型"] == "quant") & (rc["量"] == "平均區間寬度(全體)")]
        b0 = w[w["比較"] == "B0"].set_index("分數")["估計值"]
        for mth in ["R1", "R2"]:
            rr = (w[w["比較"] == mth].set_index("分數")["估計值"] / b0).dropna()
            if len(rr):
                wr.append(f"{mth}/B0 median {rr.median():.3f} (range {rr.min():.3f}–{rr.max():.3f})")
    extra = (" All quantitative scores (Table S11): number of scores whose paired-difference 95% interval of D lies entirely below (or above) "
             "zero, evaluation individuals resampled and predictions fixed (secondary comparison): " + "; ".join(cnt) + ". Mean overall "
             "interval width relative to B0: " + "; ".join(wr) + ".") if cnt else ""
    T.save_figure("Figure 5", "fig5_recalibration_comparison", fig, pd.DataFrame(data), "Comparison of recalibration methods",
                  [T.rel(p), T.rel(T.agg_path("inference_judgments_representative.csv"))], "figures.fig5",
                  "Figure 5. Quantitative traits above the black line, binary traits below (D on different scales). Mean absolute deviation from the ideal value over the 14 primary subgroups (D; coverage - 0.90 for quantitative, "
                  "log(O/E) for binary traits) and between-subgroup range with 95% CIs from "
                  "resampling evaluation individuals (predictions fixed); mean overall interval width of each method divided by that of B0 "
                  "(quantitative traits; point estimates, absolute widths and CIs in Table S11). Representative independent scores; all scores and paired "
                  "differences: Table S11." + extra)


# ---------------------------------------------------------------- 圖 6
JUDGE_COLOR = {"有實質差異": "#D55E00", "校準不良": "#D55E00", "等效": "#56B4E9", "可接受": "#56B4E9", "無法判定": "#BDBDBD"}


def fig6():
    p = T.agg_path("inference_judgments_representative.csv")
    J = T.read_csv(p)
    if J is None:
        J = pd.DataFrame(columns=["trait", "score", "facet", "endpoint", "judgment", "detail"])
    rep = rep_map()
    panels = [("quant", ["E1 增量 R²", "E2 90% 覆蓋率"]), ("binary", ["E3 AUC", "E4 合併(O/E 與斜率)"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.19 * len(quant_traits()) + 1.6),
                             gridspec_kw=dict(width_ratios=[1, 1]))
    data = []
    for ax, (tt, eps) in zip(axes, panels):
        traits = [t for t in T.TRAITS if T.ttype_of(t) == tt]
        cols = [(ep, f) for ep in eps for f in T.PRIMARY_FACETS]
        for i, t in enumerate(traits):
            for j, (ep, f) in enumerate(cols):
                if t not in rep:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor="#EEEEEE", lw=0.3))
                    if j == 0:
                        ax.text(len(cols) / 2 - 0.5, i, "No independent score (TPMI only; outside denominator)", ha="center",
                                va="center", fontsize=4.5, color="#777777", zorder=10,
                                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
                    data.append(dict(trait=t, score="", endpoint=ep, facet=f, judgment="No independent score"))
                    continue
                g = J[(J.trait == t) & (J.endpoint == ep) & (J.facet == f)]
                if not len(g):
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, **NYP_HATCH))
                    data.append(dict(trait=t, score=rep[t], endpoint=ep, facet=f, judgment=T.NYP))
                    continue
                r = g.iloc[0]
                data.append(dict(trait=t, score=rep[t], endpoint=ep, facet=f, judgment=r.judgment, detail=r.detail))
                if r.judgment == "效應過弱":
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor="#777777", hatch="\\\\\\", lw=0))
                    continue
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=JUDGE_COLOR.get(r.judgment, "#FFFFFF"), edgecolor="white", lw=0.6))
                if r.judgment == "校準不良" and isinstance(r.detail, str):
                    lo, hi = "偏低" in r.detail, "偏高" in r.detail
                    ax.text(j, i, "L/H" if lo and hi else ("L" if lo else ("H" if hi else "")), ha="center", va="center",
                            fontsize=4.5, color="white", weight="bold")
        ax.set_xlim(-0.5, len(cols) - 0.5)
        ax.set_ylim(len(traits) - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([T.facet_en(f) for _, f in cols], rotation=60, ha="right", fontsize=5)
        ax.set_yticks(range(len(traits)))
        ax.set_yticklabels([f"{T.TRAIT_SHORT[t]}" + (f" ({rep[t]})" if t in rep else "") for t in traits], fontsize=5)
        for k, ep in enumerate(eps):
            ax.text(k * 4 + 1.5, -0.7, T.ENDPOINT_EN.get(ep, ep).replace(" (O/E and slope)", "\n(O/E and slope)").replace(
                    "E1 incremental R2", "E1\nincremental R2").replace("E2 90% PI coverage", "E2\n90% PI coverage").replace("E3 AUC", "E3\nAUC"),
                    ha="center", va="bottom", fontsize=5)
            if k:
                ax.axvline(k * 4 - 0.5, color="black", lw=0.6, zorder=1)
        ax.set_title("Quantitative traits" if tt == "quant" else "Binary traits", fontsize=7, pad=24)
    handles = [Patch(color="#D55E00", label="Substantial difference / poorly calibrated"),
               Patch(color="#56B4E9", label="Equivalent / acceptable"), Patch(color="#BDBDBD", label="Indeterminate"),
               Patch(facecolor="white", edgecolor="#777777", hatch="\\\\\\", label="Effect too weak (no relative judgment)"), LEG_NYP]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Pre-specified interpretation rule: representative independent score per trait x primary facet", fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    T.save_figure("Figure 6", "fig6_judgment_overview", fig, pd.DataFrame(data), "Overview of judgments under the pre-specified rule",
                  [T.rel(p)], "figures.fig6",
                  "Figure 6. Judgments from inference_judgments_representative.csv (not recomputed): accuracy (E1, E3: substantial difference "
                  "/ equivalent / indeterminate) and calibration (E2, E4: poorly calibrated, with direction / acceptable / indeterminate), using "
                  "the within-facet simultaneous 95% intervals; for E2, H = coverage too high, L = too low, L/H = subgroups in both directions. Counts: Table 4b; TPMI scores (non-confirmatory): Table S17.")


# ---------------------------------------------------------------- 補充圖
def figS1():
    """PC1 × PC2 的分箱密度(全體;依父母籍貫、收案地區分面)。被遮蔽(<10)的格不畫。"""
    p = T.agg_path("figS1_pc_bins.csv")
    p0 = os.path.join(T.SRC["step0"], "pc1_meaning.csv")
    d = T.read_csv(p)
    panels = [("all", "all", "All (analysis population)")] + \
             [("origin", g, f"Parental origin: {T.sub_en(g)}") for g in ["皆閩南", "皆客家", "皆大陸各省", "其他組合"]] + \
             [("region", g, f"Region: {T.sub_en(g)}") for g in ["北", "中", "南", "東"]]
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.0), squeeze=False)
    if d is None or not len(d):
        for ax in axes.flat:
            nyp_panel(ax)
        data = pd.DataFrame()
    else:
        d = d.copy()
        d["count"] = pd.to_numeric(d["n"], errors="coerce")
        vmax = np.nanmax(d["count"])
        norm = LogNorm(vmin=10, vmax=max(vmax, 11))
        cmap = plt.get_cmap("viridis")
        x0, y0 = d.pc1_lo.min(), d.pc2_lo.min()
        sx, sy = float(d.pc1_step.iloc[0]), float(d.pc2_step.iloc[0])
        nx, ny = int(d.xb.max()), int(d.yb.max())
        xe = (x0 + sx * np.arange(nx + 1)) * 100
        ye = (y0 + sy * np.arange(ny + 1)) * 100
        for ax, (by, g, title) in zip(axes.flat, panels):
            x = d[(d.by == by) & (d.grp == g) & d["count"].notna()]
            Z = np.full((ny, nx), np.nan)
            Z[x.yb.astype(int).values - 1, x.xb.astype(int).values - 1] = x["count"].values
            ax.pcolormesh(xe, ye, np.ma.masked_invalid(Z), cmap=cmap, norm=norm, shading="flat")
            ax.set_xlim(xe[0], xe[-1])
            ax.set_ylim(ye[0], ye[-1])
            ax.set_title(title, fontsize=6, pad=3)
            ax.tick_params(labelsize=4.5)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.02)
        cb.set_label("Persons per bin (log scale; bins with <10 persons not drawn)", fontsize=5.5)
        cb.ax.tick_params(labelsize=5)
        data = d.drop(columns=["count"])
    fig.supxlabel("PC1 (official) x 100", fontsize=6.5)
    fig.supylabel("PC2 (official) x 100", fontsize=6.5)
    fig.suptitle("PC1 x PC2 binned density (40 x 40 bins), overall and by parental origin and recruitment region", fontsize=7)
    T.save_figure("Figure S1", "figS1_pc1_pc2_density", fig, data, "What PC1 represents: PC1 x PC2 density by parental origin and region",
                  [T.rel(p), T.rel(p0)], "figures.figS1",
                  "Figure S1. Binned joint density of official PC1 and PC2 in the analysis population (40 x 40 bins), overall and by "
                  "self-reported parental origin and recruitment region (stations mapped to regions; unassigned stations excluded); axes show PC x 100. Bins "
                  "with fewer than 10 persons are masked and not drawn; no individual points. PC1 quartile composition by origin and region: "
                  "pc1_meaning.csv (Table S6-related step-0 summary).", count_cols=["n"])


def figS2():
    """每個分數 × 晶片的 PRS_z 直方圖(彙總計數;<10 的格不畫)。69 個小面板。"""
    p = T.agg_path("figS2_prsz_hist.csv")
    d = T.read_csv(p)
    M = T.master()
    ncols = 9
    nr = int(np.ceil(len(M) / ncols))
    fig, axes = plt.subplots(nr, ncols, figsize=(7.2, 0.92 * nr + 0.7), squeeze=False, sharex=True)
    chip_col = {"TWB1": "#000000", "TWB2": "#D55E00"}
    zz = np.linspace(-4, 4, 200)
    phi = np.exp(-zz ** 2 / 2) / np.sqrt(2 * np.pi)
    for i, (_, r) in enumerate(M.iterrows()):
        ax = axes[i // ncols][i % ncols]
        ax.set_title(f"{T.TRAIT_SHORT[r.trait_key]}\n{r.pgs_id}", fontsize=4.3, pad=1.5, color=T.CAT_COLOR[r.category])
        g = d[d.pgs_id == r.pgs_id] if d is not None else pd.DataFrame()
        if not len(g):
            nyp_panel(ax, "Not yet produced")
            continue
        ax.plot(zz, phi, color="#999999", lw=0.4, ls="--")
        for ch, h in g.groupby("chip"):
            h = h.sort_values("z_lo")
            cnt = pd.to_numeric(h.n, errors="coerce")
            tot = pd.to_numeric(h.n_total, errors="coerce")
            dens = cnt / tot / (h.z_hi - h.z_lo)
            xs, ys = [], []
            for lo, hi, v in zip(h.z_lo, h.z_hi, dens):
                if np.isfinite(v):
                    xs += [lo, hi]
                    ys += [v, v]
                else:
                    xs.append(np.nan)
                    ys.append(np.nan)
            ax.plot(xs, ys, color=chip_col.get(ch, "k"), lw=0.5)
        ax.set_xlim(-4, 4)
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([])
        ax.tick_params(labelsize=4, pad=1, length=1.5)
    for k in range(len(M), nr * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.legend(handles=[Line2D([], [], color="#000000", lw=0.8, label="TWB1"), Line2D([], [], color="#D55E00", lw=0.8, label="TWB2"),
                        Line2D([], [], color="#999999", lw=0.8, ls="--", label="Standard normal (reference)")] + cat_handles(),
               loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.005), fontsize=5)
    fig.supxlabel("PRS_z (standardized in the analysis population; tails pooled into the outermost bins)", fontsize=6, y=0.025)
    fig.suptitle("PRS_z distribution by genotyping array (density of binned counts; bins with <10 persons not drawn)", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98), h_pad=0.3, w_pad=0.2)
    T.save_figure("Figure S2", "figS2_prsz_by_array", fig, d, "PRS_z distribution by array (binned counts)", [T.rel(p)], "figures.figS2",
                  "Figure S2. Distribution of PRS_z for each of the 69 scores by genotyping array: density = bin count / array total / bin "
                  "width (40 bins on -4 to 4; values beyond +/-4 pooled into the outermost bins, so edge bins are not pure density). Bins "
                  "with fewer than 10 persons are masked and not drawn (gaps). Dashed line: standard normal for reference. Panel titles "
                  "coloured by source category. Array means, SDs and skewness: 03_中間結果/scoring/all/score_distribution.csv.",
                  count_cols=["n", "n_total"])


def figS3():
    p = os.path.join(T.SRC["sens"], "match_rate_vs_accuracy.csv")
    d = T.read_csv(p)
    d = d.drop_duplicates() if d is not None else d
    mets = list(d.accuracy_metric.dropna().unique()) if d is not None else []
    fig, axes = plt.subplots(1, max(len(mets), 1), figsize=(3.4 * max(len(mets), 1), 2.6), squeeze=False)
    for ax, m in zip(axes[0], mets):
        g = d[d.accuracy_metric == m]
        for ch, mk in (("TWB1", "o"), ("TWB2", "^")):
            h = g[g.chip == ch]
            for _, r in h.iterrows():
                ci_point(ax, r.accuracy, r.wprop_S, r.acc_lo, r.acc_hi, T.CAT_COLOR.get(str(r.category), "#000000"),
                         ms=2.5, horizontal=False, marker=mk)
        ax.set_xlabel("|weight|-weighted proportion of variants in S")
        ax.set_ylabel(T.METRIC_EN.get(m, m) + " (95% CI)")
        ax.axvline(0.5, color="#999999", lw=0.4, ls="--")
    fig.legend(handles=cat_handles() + [Line2D([], [], marker="o", lw=0, color="k", label="TWB1"),
                                        Line2D([], [], marker="^", lw=0, color="k", label="TWB2")],
               loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Match rate versus overall accuracy (each point = one score x array)", fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    T.save_figure("Figure S3", "figS3_match_rate_vs_accuracy", fig, d, "Match rate versus accuracy", [T.rel(p)], "figures.figS3",
                  "Figure S3. Weighted match rate of the main variant set S versus overall accuracy of the score (plan 10.3). Dashed line: "
                  "low-match-rate threshold 0.5. Points are scores, not individuals. Values: Tables S4 and S7.")


def figS4():
    rep = rep_map()
    sec = T.SECONDARY_FACETS
    fig, d = forest_grid(quant_traits(), lambda t: [rep[t]] if t in rep else [], {"quant": "inc_r2"}, ["全體"] + sec,
                         "Incremental R2 (E1) by secondary subgroup, representative independent scores",
                         xlabel="Incremental R2 (95% CI)", row_h=0.085, legend_cats=("b", "c"))
    T.save_figure("Figure S4a", "figS4a_secondary_E1", fig, d, "Accuracy by secondary facets (quantitative traits)",
                  ["03_中間結果/analysis/*__estimates.csv"], "figures.figS4",
                  "Figure S4a. Incremental R2 by secondary facets (array, recruitment period, array x period, parental origin, region, "
                  "genetic-distance quartile, sex x age). Descriptive. Values: Table S7.", count_cols=["n"])
    rk = [(t, rep[t]) for t in quant_traits() if t in rep]
    fig, d = coverage_heatmap(rk, ["全體"] + sec, "90% PI coverage (E2) by secondary subgroup, representative independent scores")
    T.save_figure("Figure S4b", "figS4b_secondary_E2", fig, d, "Coverage by secondary facets", ["03_中間結果/analysis/*__estimates.csv"],
                  "figures.figS4", "Figure S4b. 90% PI coverage by secondary facets (descriptive). Values: Table S8.", count_cols=["n"])
    fig, d = forest_grid(binary_traits(), lambda t: [rep[t]] if t in rep else [], {"binary": "auc"}, ["全體"] + sec,
                         "AUC (E3) by secondary subgroup, representative independent scores", xlabel="AUC (95% CI)", row_h=0.085,
                         legend_cats=("b", "c"))
    T.save_figure("Figure S4c", "figS4c_secondary_E3", fig, d, "AUC by secondary facets", ["03_中間結果/analysis/*__estimates.csv"],
                  "figures.figS4", "Figure S4c. AUC by secondary facets (descriptive). Values: Table S7.", count_cols=["n"])
    rb = [(t, rep[t]) for t in binary_traits() if t in rep]
    fig, d = oe_slope_forest(rb, ["全體"] + sec, "O/E and calibration slope (E4) by secondary subgroup")
    T.save_figure("Figure S4d", "figS4d_secondary_E4", fig, d, "E4 by secondary facets", ["03_中間結果/analysis/*__estimates.csv"],
                  "figures.figS4", "Figure S4d. O/E and calibration slope by secondary facets (descriptive). Values: Table S8.",
                  count_cols=["n", "cases"])


def figS6():
    p1 = T.agg_path("source_comparison_9_5.csv")
    p2 = T.agg_path("h1b_genetic_distance_vs_context.csv")
    sc = T.read_csv(p1)
    hb = T.read_csv(p2)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.11 * max(len(sc) if sc is not None else 1, len(hb) if hb is not None else 1) + 1.2))
    data = []
    ax = axes[0]
    if sc is not None and len(sc):
        sc = sc.copy()
        sc["lab"] = [f"{T.TRAIT_SHORT.get(t, t)}: {CAT_SHORT[a]} - {CAT_SHORT[b]} | "
                     f"{'overall' if f == '全體' else 'RR ' + T.facet_en(f)}" for t, a, b, f in zip(sc.trait, sc.cat_1, sc.cat_2, sc.facet)]
        for i, (_, r) in enumerate(sc.iterrows()):
            ci_point(ax, r["diff"], i, r.lo, r.hi, "#000000" if r.facet == "全體" else "#0072B2", ms=2)
            data.append(dict(panel="source comparison", trait=r.trait, score_1=r.score_1, score_2=r.score_2, quantity=r.quantity,
                             facet=r.facet, diff=r["diff"], lo=r.lo, hi=r.hi))
        ax.set_yticks(range(len(sc)))
        ax.set_yticklabels(sc.lab, fontsize=4.2)
        ax.set_ylim(len(sc) - 0.5, -0.5)
    else:
        nyp_panel(ax)
    ax.axvline(0, color="#999999", lw=0.4)
    ax.set_title("Source-category comparison (9.5): difference (1 - 2), 95% CI\nblack: overall accuracy; blue: relative range (RR)", fontsize=5.5)
    ax = axes[1]
    if hb is not None and len(hb):
        hb = hb.copy()
        lab = [f"{T.TRAIT_SHORT.get(t, t)} {s} ({CAT_SHORT[c]}): "
               f"{str(cmp).replace('RR(遺傳距離四分位) − RR(', 'gdist - ').replace(')', '').replace('年齡層', 'age').replace('性別', 'sex').replace('教育程度', 'education')}"
               for t, s, c, cmp in zip(hb.trait, hb.score, hb.category, hb.comparison)]
        for i, (_, r) in enumerate(hb.iterrows()):
            ci_point(ax, r["diff"], i, r.lo, r.hi, T.CAT_COLOR.get(str(r.category), "k"), ms=2)
            data.append(dict(panel="H1b", trait=r.trait, score=r.score, metric=r.metric, comparison=r.comparison,
                             rr_gdist=r.rr_gdist, rr_context=r.rr_context, diff=r["diff"], lo=r.lo, hi=r.hi))
        ax.set_yticks(range(len(hb)))
        ax.set_yticklabels(lab, fontsize=4.2)
        ax.set_ylim(len(hb) - 0.5, -0.5)
    else:
        nyp_panel(ax)
    ax.axvline(0, color="#999999", lw=0.4)
    ax.set_title("H1b: RR(genetic-distance quartile) - RR(context facet), 95% CI", fontsize=5.5)
    fig.tight_layout()
    h1 = ""
    if hb is not None and len(hb):
        h1 = (f" H1b, {len(hb)} comparisons: RR of genetic-distance quartiles smaller than the context facet in {int((hb.hi < 0).sum())} "
              f"(difference CI entirely below 0), larger in {int((hb.lo > 0).sum())} (entirely above 0), indistinguishable in "
              f"{int(((hb.lo <= 0) & (hb.hi >= 0)).sum())} (CI includes 0).")
    T.save_figure("Figure S6", "figS6_source_and_genetic_distance", fig, pd.DataFrame(data),
                  "Source-category and genetic-distance comparisons", [T.rel(p1), T.rel(p2)], "figures.figS6",
                  "Figure S6. Left: paired bootstrap differences between source categories of the same trait (overall accuracy and RR per "
                  "primary facet; sparse scores excluded). Right: RR of genetic-distance quartiles minus RR of age, sex and education (H1b). "
                  "Descriptive (plan 9.5)." + h1)


def figS7():
    p = os.path.join(T.SRC["dual"], "score_pair_density.csv")
    p2 = os.path.join(T.SRC["dual"], "score_summary.csv")
    d = T.read_csv(p)
    s = T.read_csv(p2)
    ok = list(s[s.status == "ok"].pgs_id) if s is not None else []
    M = T.master()
    tk = dict(zip(M.pgs_id, M.trait_key))
    n = len(ok)
    ncols = 6
    nr = max(int(np.ceil(n / ncols)), 1)
    fig, axes = plt.subplots(nr, ncols, figsize=(7.2, 1.25 * nr + 0.6), squeeze=False)
    cnt_all = pd.to_numeric(d["count"], errors="coerce")
    vmax = np.nanmax(cnt_all) if len(cnt_all) else 1
    norm = LogNorm(vmin=10, vmax=max(vmax, 11))
    cmap = plt.get_cmap("viridis")
    for i, pg in enumerate(ok):
        ax = axes[i // ncols][i % ncols]
        g = d[d.pgs_id == pg]
        for _, r in g.iterrows():
            c = pd.to_numeric(r["count"], errors="coerce")
            w, h = r.z_TWB1_hi - r.z_TWB1_lo, r.z_TWB2_hi - r.z_TWB2_lo
            if np.isfinite(c):
                ax.add_patch(Rectangle((r.z_TWB1_lo, r.z_TWB2_lo), w, h, facecolor=cmap(norm(c)), lw=0))
            else:
                ax.add_patch(Rectangle((r.z_TWB1_lo, r.z_TWB2_lo), w, h, facecolor="#E0E0E0", edgecolor="#9E9E9E", hatch="////", lw=0))
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.plot([-4, 4], [-4, 4], color="#D55E00", lw=0.3)
        ax.set_title(f"{T.TRAIT_SHORT.get(tk.get(pg), pg)} {pg}", fontsize=5, pad=1.5,
                     color=T.CAT_COLOR.get(dict(zip(M.pgs_id, M.category)).get(pg), "k"))
        ax.tick_params(labelsize=4, pad=1)
        ax.set_aspect("equal")
    for k in range(n, nr * ncols):
        axes[k // ncols][k % ncols].axis("off")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("Persons per bin", fontsize=5.5)
    cb.ax.tick_params(labelsize=5)
    fig.supxlabel("Score z on TWB1 array (common directly genotyped positions)", fontsize=6)
    fig.supylabel("Score z on TWB2 array", fontsize=6)
    fig.legend(handles=[Patch(facecolor="#E0E0E0", edgecolor="#9E9E9E", hatch="////", label="Bin with <10 persons (masked)")],
               loc="lower center", frameon=False, bbox_to_anchor=(0.45, -0.01))
    fig.suptitle("Same-person dual-array scores: binned density (exploratory; 1,488 persons)", fontsize=7)
    T.save_figure("Figure S7", "figS7_dual_array_density", fig, d[d.pgs_id.isin(ok)], "Dual-array paired scores (binned density)",
                  [T.rel(p), T.rel(p2)], "figures.figS7",
                  f"Figure S7. Binned joint density of each person's score computed on TWB1 versus TWB2 directly genotyped common positions, "
                  f"for the {n} scores with enough usable variants (others 'too few usable variants', Table S14). Bins with <10 persons are "
                  "masked (grey hatching). No individual points are drawn.", count_cols=["count"])


def figS11():
    """POST HOC:M0 對 純共變項模型,各主要子群的校準偏差散布(點 = 子群格,不是個人)。"""
    d = T.posthoc_cells()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    fcol = {"Sex": "#0072B2", "Age group": "#D55E00", "Education": "#009E73", "PC1 quartile": "#CC79A7"}
    data = []
    for ax, (m, lab, ideal, tf) in zip(axes, [("cov90", "90% PI coverage - 0.90", 0.90, lambda v: v - 0.90),
                                              ("oe", "log(O/E)", 1.0, np.log),
                                              ("cal_slope", "calibration slope - 1", 1.0, lambda v: v - 1.0)]):
        g = d[d.m == m] if len(d) else pd.DataFrame()
        if not len(g):
            nyp_panel(ax)
            continue
        x, y = tf(g.covariates_only.astype(float)), tf(g.M0.astype(float))
        lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
        pad = (hi - lo) * 0.05
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#999999", lw=0.5, ls="--")
        band = {"cov90": 0.02, "cal_slope": 0.10}.get(m)
        if band:
            ax.add_patch(Rectangle((-band, -band), 2 * band, 2 * band, color="#EEEEEE", zorder=0, lw=0))
        for f, h in g.assign(x=x, y=y).groupby("facet_en"):
            ax.scatter(h.x, h.y, s=6, color=fcol.get(f, "k"), label=f, linewidths=0, alpha=0.85)
        r = np.corrcoef(x, y)[0, 1]
        ax.set_title(f"{'Quantitative: ' if m == 'cov90' else 'Binary: '}{lab}\n"
                     f"{len(g)} cells; r = {r:.3f}\nmean |dev| M0 {np.abs(y).mean():.4f}, covariates-only {np.abs(x).mean():.4f}",
                     fontsize=5.3)
        ax.set_xlabel(f"Covariates-only model: {lab}", fontsize=5.3)
        ax.set_ylabel(f"M0: {lab}", fontsize=5.3)
        ax.tick_params(labelsize=5)
        ax.legend(fontsize=5, frameon=False, loc="upper left")
        for _, rr in g.assign(x=x, y=y).iterrows():
            data.append(dict(trait=rr.trait, score=rr.score, metric=m, facet=rr.facet_en, subgroup=rr.subgroup, n=rr.n,
                             covariates_only=rr.covariates_only, M0=rr.M0, x_plotted=rr.x, y_plotted=rr.y))
    fig.suptitle("POST HOC: subgroup calibration of M0 versus a covariates-only common model (representative independent scores)",
                 fontsize=6.8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    T.save_figure("Figure S11", "figS11_posthoc_covariates_only_vs_M0", fig, pd.DataFrame(data),
                  "POST HOC: M0 versus covariates-only model, subgroup calibration deviations",
                  [T.rel(T.agg_path("posthoc_covariates_only_calibration.csv")), "03_中間結果/analysis/<trait>__<PGS>__estimates.csv",
                   T.rel(T.agg_path("inference_judgments_representative.csv"))], "figures.figS11",
                  "Figure S11 (POST HOC, not pre-specified). Each point is one primary subgroup of one trait (representative independent "
                  "score), not an individual. Left: deviation of 90% prediction-interval coverage from 0.90 for the covariates-only common "
                  "model (x) versus M0 (y); grey square = both within 0.88–0.92. Middle: log(O/E) for binary traits. Right: calibration slope - 1 for "
                  "binary traits; grey square = both within 0.90–1.10. Dashed line: identity. "
                  "Close agreement indicates that similar subgroup deviations are reproduced by a model without the PRS; this does not apportion "
                  "the deviation among possible causes. Values: Table S22 "
                  "(recomputed independently here). Related main figure: Figure 3a.", count_cols=["n"])


FIGURES = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6,
           "figS1": figS1, "figS2": figS2, "figS3": figS3, "figS4": figS4, "figS5": figS5, "figS6": figS6, "figS7": figS7,
           "figS8": figS8, "figS9": figS9, "figS10": figS10, "figS11": figS11}
