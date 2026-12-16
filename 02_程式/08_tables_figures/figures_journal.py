#!/usr/bin/env python3
"""期刊版主文圖 1–5(多面板合成圖)。

只讀彙總層級的檔案(04_表圖/tables、04_表圖/figures/data、03_中間結果/analysis 的判讀與同時區間),
不讀任何個人層級資料;不重新估計任何量,只重排既有的彙總結果。
每個面板用到的資料另存到 05_最終交付/期刊版/figures/data/。圖中出現的計數由程式從表算出,
並寫入 05_最終交付/期刊版/_build/figure_counts.json 供正文核對。

版面依據:雙欄寬 180 mm、Arial 6–7 pt、面板以粗體小寫字母標示、色盲友善配色(Okabe–Ito)、
發散色階以理想值為中心。
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "04_表圖", "tables")
FDATA = os.path.join(ROOT, "04_表圖", "figures", "data")
AGG = os.path.join(ROOT, "03_中間結果", "analysis")
OUT = os.path.join(ROOT, "05_最終交付", "期刊版", "figures")
OUTD = os.path.join(OUT, "data")
BUILD = os.path.join(ROOT, "05_最終交付", "期刊版", "_build")
NUMS = json.load(open(os.path.join(ROOT, "05_最終交付", "_build", "numbers.json"), encoding="utf-8"))
os.makedirs(OUTD, exist_ok=True)

for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    p = os.path.join("/mnt/c/Windows/Fonts", f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
FONT = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": FONT, "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "pdf.fonttype": 42, "lines.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "mathtext.default": "regular"})
MM = 1 / 25.4
W2 = 180 * MM
W3 = 178 * MM   # main-text figures: full text width of the 86-mm two-column design, so 7-pt text prints at 7 pt

# Okabe–Ito
C_BLUE, C_ORANGE, C_GREEN, C_VERM, C_PURPLE, C_SKY, C_YEL, C_GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#8C8C8C")
CAT_COLOR = {"Taiwan (TPMI)": C_ORANGE, "East Asian": C_BLUE, "European or multi-ancestry": C_GREEN}
CAT_SHORT = {"Taiwan (TPMI)": "TPMI (non-confirmatory)", "East Asian": "East Asian", "European or multi-ancestry": "European/multi-ancestry"}
METHOD_COLOR = {"B0": "#000000", "B1": C_SKY, "B2": C_PURPLE, "R1": C_VERM, "R2": C_GREEN}
METHOD_LABEL = {"B0": "B0\nnone", "B1": "B1\nsex × age", "B2": "B2\ngenetic\ndistance", "R1": "R1\ncontext\nmodel", "R2": "R2\nquantile +\nconformal"}

FACETS = ["性別", "年齡層", "教育程度", "PC1 四分位"]
FACET_EN = {"性別": "Sex", "年齡層": "Age group", "教育程度": "Education", "PC1 四分位": "PC1 quartile"}
LEVELS = {"性別": ["男", "女"], "年齡層": ["<40", "40–49", "50–59", "≥60"],
          "教育程度": ["國中以下", "高中職", "大學專科", "研究所以上"], "PC1 四分位": ["Q1", "Q2", "Q3", "Q4"]}
SUB_EN = {"男": "Male", "女": "Female", "國中以下": "≤Jr high", "高中職": "Senior high", "大學專科": "College",
          "研究所以上": "Graduate"}
EN2ZH_FACET = {v: k for k, v in FACET_EN.items()}
EN2ZH_SUB = {"Male": "男", "Female": "女", "Junior high or less": "國中以下", "Senior high/vocational": "高中職",
             "College/university": "大學專科", "Graduate school": "研究所以上"}
COLS = [(f, s) for f in FACETS for s in LEVELS[f]]
TRAIT_SHORT = {
    "height": "Height", "bmi": "BMI", "waist": "Waist circumference", "bodyfat": "Body fat %", "sbp": "Systolic BP",
    "dbp": "Diastolic BP", "hba1c": "HbA1c", "tc": "Total cholesterol", "tg": "Triglycerides", "hdl": "HDL-C",
    "ldl": "LDL-C", "ua": "Uric acid", "creat": "Creatinine", "egfr": "eGFR", "bun": "BUN", "ast": "AST", "alt": "ALT",
    "ggt": "GGT", "alb": "Albumin", "tbil": "Total bilirubin", "rbc": "RBC count", "wbc": "WBC count",
    "hb": "Hemoglobin", "hct": "Hematocrit", "plt": "Platelet count", "tscore": "Calcaneal T-score",
    "t2d": "Type 2 diabetes", "htn": "Hypertension", "gout": "Gout", "hchol": "Hypercholesterolemia",
    "lowegfr": "Low eGFR", "obesity": "Obesity"}
TRAIT_EN2KEY = {
    "Height": "height", "BMI": "bmi", "Waist circumference": "waist", "Body fat percentage": "bodyfat",
    "Systolic blood pressure": "sbp", "Diastolic blood pressure": "dbp", "HbA1c": "hba1c", "Total cholesterol": "tc",
    "Triglycerides (log)": "tg", "HDL-C": "hdl", "LDL-C": "ldl", "Uric acid": "ua", "Creatinine (log)": "creat",
    "eGFR": "egfr", "BUN": "bun", "AST (log)": "ast", "ALT (log)": "alt", "GGT (log)": "ggt", "Albumin": "alb",
    "Total bilirubin (log)": "tbil", "Red blood cell count": "rbc", "White blood cell count": "wbc",
    "Hemoglobin": "hb", "Hematocrit": "hct", "Platelet count": "plt", "Calcaneal bone density (T-score)": "tscore",
    "Type 2 diabetes": "t2d", "Hypertension": "htn", "Gout": "gout", "Hypercholesterolemia": "hchol",
    "Low eGFR (<60)": "lowegfr", "Obesity (BMI >=27)": "obesity"}
QUANT_ORDER = ["height", "bmi", "waist", "bodyfat", "tscore", "sbp", "dbp", "hba1c", "tc", "ldl", "hdl", "tg", "ua",
               "creat", "egfr", "bun", "ast", "alt", "ggt", "alb", "tbil", "rbc", "hb", "hct", "wbc", "plt"]
BIN_ORDER = ["t2d", "hchol", "lowegfr"]
BIN_COLOR = {"t2d": C_VERM, "hchol": C_BLUE, "lowegfr": C_GREEN}
COUNTS = {}
EXEMPLAR = ("HbA1c", "PGS002367")      # 代表分數中覆蓋率偏離最大的性狀(正文 3.4 節依同一規則點名)
METHOD_LEGEND = {"B0": "B0 none", "B1": "B1 sex × age strata", "B2": "B2 genetic distance", "R1": "R1 context model",
                 "R2": "R2 quantile + conformal"}


def rd(path, **kw):
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False, **kw)


def panel(ax, letter, dx=-0.02, dy=1.02, fig=None):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def save(fig, name, data=None):
    fig.savefig(os.path.join(OUT, name + ".pdf"), dpi=600)   # 600 dpi for the raster heat-map panels
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=400)
    plt.close(fig)
    if data is not None:
        d = (data if isinstance(data, pd.DataFrame) else pd.concat(data)).copy()
        # 釋出的圖資料一律四捨五入:比例類(覆蓋率、觀察比例)若保留全精度,可由 k/n 反推出人數,
        # 再與族群人數相減得到小於 10 的缺失人數。跨分數的彙總量(q1、median 等)保留 6 位。
        for c in d.columns:
            if pd.api.types.is_float_dtype(d[c]):
                d[c] = d[c].round(6 if c in ("q1", "median", "q3", "min", "max") else 4)
        d.to_csv(os.path.join(OUTD, name + ".csv"), index=False, encoding="utf-8-sig")
    print("saved", name)


def col_labels(ax, y0, rot=90, fs=7):
    ax.set_xticks(np.arange(len(COLS)))
    ax.set_xticklabels([SUB_EN.get(s, s) for _, s in COLS], rotation=rot, fontsize=fs, ha="center")


def facet_headers(ax, y, fs=7):
    x = 0
    for f in FACETS:
        n = len(LEVELS[f])
        ax.text(x + n / 2 - 0.5, y, FACET_EN[f], ha="center", va="bottom", fontsize=fs)
        x += n


def facet_vlines(ax, color="white", lw=2.0):
    x = 0
    for f in FACETS[:-1]:
        x += len(LEVELS[f])
        ax.axvline(x - 0.5, color=color, lw=lw)


def judgments():
    j = rd(os.path.join(AGG, "inference_judgments_representative.csv"))
    return j


# ============================================================ Figure 1
def fig1():
    fig = plt.figure(figsize=(W3, 86 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1], height_ratios=[1, 0.66], wspace=0.24, hspace=1.0,
                          left=0.005, right=0.985, top=0.95, bottom=0.215)
    # ---- a: design schematic
    ax = fig.add_subplot(gs[:, 0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    panel(ax, "a", dx=0.03, dy=0.985)

    def box(x, y, w, h, title, lines, fc, ec="#444444", tfs=7.5, fs=7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.4", fc=fc, ec=ec, lw=0.6))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=tfs, fontweight="bold")
        ax.text(x + w / 2, y + h - 7.2, "\n".join(lines), ha="center", va="top", fontsize=fs, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#444444",
                                                                    shrinkA=0, shrinkB=0, mutation_scale=7))
    n_cand, n_sc, n_tr, n_ind, n_pop, n_link = (NUMS["c_cand"], NUMS["n_scores"], NUMS["n_traits"], NUMS["n_ind"],
                                                NUMS["n_pop"], NUMS["c_kinlink"])
    box(3, 76, 45, 21, "Published scores", [f"{n_cand} PGS Catalog candidates", f"{n_sc} scores for {n_tr} traits",
        "three source categories"], "#EAF3FA")
    box(52, 76, 45, 21, "Taiwan Biobank", [f"{n_link} linkable participants", f"{n_pop} unrelated, analysed",
        "4 facets, 14 subgroups"], "#EAF6F1")
    box(3, 54.5, 45, 16.5, "Stage-wise overlap check", [f"{n_ind} independent: confirmatory",
        f"{int(n_sc) - int(n_ind)} TPMI: non-confirmatory"], "#EAF3FA")
    box(52, 54.5, 45, 16.5, "Common model M0", ["trait ~ covariates + PRS", "5-fold cross-fitted"], "#EAF6F1")
    arrow(25.5, 76, 25.5, 71.6)
    arrow(74.5, 76, 74.5, 71.6)
    box(3, 29.5, 94, 20, "Evaluated within every subgroup", [
        "Accuracy: incremental R² (E1), AUC (E3)",
        "Calibration: 90% interval coverage (E2), O/E and slope (E4)",
        f"{NUMS['c_nboot']} bootstraps · Holm-adjusted tests · simultaneous intervals"], "#FBF3E4")
    arrow(25.5, 54.5, 25.5, 50.1)
    arrow(74.5, 54.5, 74.5, 50.1)
    box(3, 3, 45, 21.5, "Pre-specified rule", ["difference / poorly calibrated", "equivalent / acceptable",
        "indeterminate"], "#F4ECF4")
    box(52, 3, 45, 21.5, "Secondary analyses", ["recalibration (B0–B2, R1, R2)", "temporal, regional, sensitivity",
        "model without PRS (post hoc)"], "#F2F2F2")
    arrow(25.5, 29.5, 25.5, 25.1)
    arrow(74.5, 29.5, 74.5, 25.1)

    # ---- b: overall accuracy of all scores
    acc = rd(os.path.join(TAB, "tableS7_accuracy_full.csv"))
    ov = acc[(acc["Facet"] == "Overall") & (acc["Metric code"].isin(["inc_r2", "auc"]))].copy()
    ov["key"] = ov["Trait"].map(TRAIT_EN2KEY)
    axb = fig.add_subplot(gs[0, 1])
    q = ov[ov["Metric code"] == "inc_r2"]
    order = q.groupby("key")["Estimate"].max().sort_values(ascending=False).index.tolist()
    for i, k in enumerate(order):
        d = q[q.key == k]
        axb.plot([i, i], [d["Estimate"].min(), d["Estimate"].max()], color="#CCCCCC", lw=0.6, zorder=1)
        for _, r in d.iterrows():
            axb.plot([i, i], [r["95% CI lower"], r["95% CI upper"]], color=CAT_COLOR[r["Source category"]], lw=0.6, zorder=2)
            axb.plot(i, r["Estimate"], "o", ms=2.6, color=CAT_COLOR[r["Source category"]], mec="white", mew=0.25, zorder=3)
    axb.set_xticks(range(len(order)))
    ABBR = {"Waist circumference": "Waist circ.", "Calcaneal T-score": "Calcaneal T", "Total cholesterol": "Total chol.", "Total bilirubin": "Total bilirubin"}
    axb.set_xticklabels([ABBR.get(TRAIT_SHORT[k], TRAIT_SHORT[k]) for k in order], rotation=90, fontsize=7)
    axb.set_ylabel("Incremental R²")
    axb.set_xlim(-0.7, len(order) - 0.3)
    axb.set_ylim(0, None)
    axb.legend(handles=[Line2D([], [], marker="o", lw=0, ms=3.2, color=c, label=CAT_SHORT[k]) for k, c in CAT_COLOR.items()],
               loc="upper right", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.3)
    panel(axb, "b", dx=-0.12, dy=1.04)
    COUNTS["fig1b_n_quant_scores"] = int(len(q))

    # ---- c: binary AUC ; d: rule illustration
    sub = gs[1, 1].subgridspec(1, 2, width_ratios=[1, 1.25], wspace=0.30)
    axc = fig.add_subplot(sub[0, 0])
    b = ov[ov["Metric code"] == "auc"]
    border = ["t2d", "htn", "hchol", "gout", "obesity", "lowegfr"]
    for i, k in enumerate(border):
        d = b[b.key == k].reset_index(drop=True)
        for j, r in d.iterrows():
            x = i + (j - (len(d) - 1) / 2) * 0.3
            axc.plot([x, x], [r["95% CI lower"], r["95% CI upper"]], color=CAT_COLOR[r["Source category"]], lw=0.6)
            axc.plot(x, r["Estimate"], "o", ms=2.6, color=CAT_COLOR[r["Source category"]], mec="white", mew=0.25)
    axc.axhline(0.5, color="#999999", lw=0.5, ls="--")
    axc.set_xticks(range(len(border)))
    axc.set_xticklabels(["T2D", "Hypertension", "Hyperchol.", "Gout", "Obesity", "Low eGFR"], rotation=90, fontsize=7)
    axc.set_ylabel("AUC (PRS alone)")
    axc.set_xlim(-0.6, len(border) - 0.4)
    panel(axc, "c", dx=-0.36, dy=1.06)
    COUNTS["fig1c_n_binary_scores"] = int(len(b))

    axd = fig.add_subplot(sub[0, 1])
    axd.axvspan(-1, 1, color="#DDDDDD", lw=0)
    axd.axvline(0, color="#777777", lw=0.5, ls="--")
    ex = [(0.15, 0.55, "#3B8FD9", "acceptable /\nequivalent"), (0.75, 1.0, C_GREY, "indeterminate"),
          (2.1, 0.6, C_VERM, "poorly calibrated /\ndifference")]
    for i, (c, hw, col, lab) in enumerate(ex):
        y = 2 - i
        axd.plot([c - hw, c + hw], [y, y], color=col, lw=1.4, solid_capstyle="butt")
        axd.plot(c, y, "o", color=col, ms=3)
        axd.text(3.2, y, lab, va="center", ha="left", fontsize=7, color=col)
    axd.set_ylim(-0.7, 2.7)
    axd.set_xlim(-1.8, 9.0)
    axd.set_yticks([])
    axd.set_xticks([-1, 0, 1])
    axd.set_xticklabels(["", "ideal", ""], fontsize=7)
    axd.spines["left"].set_visible(False)
    axd.set_xlabel("Simultaneous 95% interval\nvs tolerance band (grey)", fontsize=7)
    panel(axd, "d", dx=0.04)
    save(fig, "Fig1_design_and_overall_accuracy",
         ov[["Trait", "Source category", "PGS ID", "Metric code", "Estimate", "95% CI lower", "95% CI upper"]])


# ============================================================ Figure 2 (accuracy)
def block_outlines(ax, jz, traits, endpoint, hit, color="black", lw=1.0):
    """把判讀為 hit 的 性狀×面向 格外框起來。"""
    n = 0
    for yi, t in enumerate(traits):
        x = 0
        for f in FACETS:
            w = len(LEVELS[f])
            jj = jz[(jz.trait == t) & (jz.facet == f) & (jz.endpoint == endpoint)]
            if len(jj) and jj.judgment.iloc[0] in hit:
                ax.add_patch(Rectangle((x - 0.5 + 0.06, yi - 0.5 + 0.08), w - 0.12, 0.84, fill=False, ec=color, lw=lw, zorder=5))
                n += 1
            x += w
    return n


def fig2():
    e1 = rd(os.path.join(FDATA, "fig2a_E1_incremental_r2_representative.csv"))
    e3 = rd(os.path.join(FDATA, "fig2b_E3_auc_representative.csv"))
    jz = judgments()
    fig = plt.figure(figsize=(W3, 138 * MM))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 0.13, 0.25, 0.62], height_ratios=[1, 0.34], wspace=0.06, hspace=0.58,
                          left=0.15, right=0.985, top=0.96, bottom=0.125)
    # ---- a: heatmap of relative incremental R2
    ax = fig.add_subplot(gs[0, 0])
    ovr = e1[e1.facet == "全體"].set_index("trait")
    M = np.full((len(QUANT_ORDER), len(COLS)), np.nan)
    rows = []
    for yi, t in enumerate(QUANT_ORDER):
        for xi, (f, s) in enumerate(COLS):
            r = e1[(e1.trait == t) & (e1.facet == f) & (e1.subgroup == s)]
            if len(r) and r.status.iloc[0] == "可分析":
                M[yi, xi] = r.estimate.iloc[0] / ovr.loc[t, "estimate"]
                rows.append(dict(panel="a", trait=t, score=r.score.iloc[0], facet=FACET_EN[f], subgroup=SUB_EN.get(s, s),
                                 inc_r2=r.estimate.iloc[0], overall_inc_r2=ovr.loc[t, "estimate"], ratio=M[yi, xi]))
    L = np.log2(M)
    im = ax.imshow(L, cmap="PuOr_r", norm=TwoSlopeNorm(0, -1, 1), aspect="auto")
    ax.set_yticks(range(len(QUANT_ORDER)))
    ax.set_yticklabels([TRAIT_SHORT[t] for t in QUANT_ORDER])
    col_labels(ax, 0)
    facet_vlines(ax)
    facet_headers(ax, -0.62)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    n_sub = block_outlines(ax, jz, QUANT_ORDER, "E1 增量 R²", {"有實質差異"})
    weak = jz[(jz.endpoint == "E1 增量 R²") & (jz.judgment == "效應過弱")].trait.unique()
    for t in weak:
        yi = QUANT_ORDER.index(t)
        ax.add_patch(Rectangle((-0.5, yi - 0.5), len(COLS), 1, fill=False, hatch="////", ec="#666666", lw=0, zorder=4))
    COUNTS["fig2a_blocks_substantial_difference"] = n_sub
    COUNTS["fig2a_traits_effect_too_weak"] = int(len(weak))
    COUNTS["fig2a_ratio_min"] = float(np.nanmin(M))
    COUNTS["fig2a_ratio_max"] = float(np.nanmax(M))
    COUNTS["fig2a_cells_clipped"] = int(np.sum((M < 0.5) | (M > 2)))
    panel(ax, "a", dx=-0.27, dy=1.03)
    cax = ax.inset_axes([0.0, -0.27, 0.42, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, -0.585, 0, 0.585, 1])
    cb.ax.set_xticklabels(["0.5", "0.67", "1", "1.5", "2"])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.5, labelsize=7)
    cax.set_title("Subgroup / whole-sample\nincremental R²", fontsize=7, pad=2, loc="left")
    ax.legend(handles=[Patch(fc="white", ec="black", lw=1.0, label="Substantial difference (pre-specified rule)"),
                       Patch(fc="white", ec="#666666", hatch="////", lw=0.4, label="Effect too weak")],
              loc="upper left", bbox_to_anchor=(0.50, -0.205), handlelength=1.6, labelspacing=0.35, borderaxespad=0)
    # ---- overall bar
    axo = fig.add_subplot(gs[0, 1])
    v = [ovr.loc[t, "estimate"] for t in QUANT_ORDER]
    axo.barh(range(len(QUANT_ORDER)), v, color="#9A9A9A", height=0.62)
    axo.set_ylim(len(QUANT_ORDER) - 0.5, -0.5)
    axo.set_yticks([])
    axo.set_xticks([0, 0.1])
    axo.set_xticklabels(["0", "0.1"])
    axo.spines["left"].set_visible(False)
    axo.set_xlabel("Whole-sample\nincremental R²", fontsize=7)
    # ---- b: distribution of ratio per subgroup across traits
    axb = fig.add_subplot(gs[0, 3])
    axb.axvspan(0.9, 1.1, color="#E6E6E6", lw=0)
    axb.axvline(1, color="#777777", lw=0.5, ls="--")
    fcol = {"性別": C_VERM, "年齡層": C_BLUE, "教育程度": C_GREEN, "PC1 四分位": C_PURPLE}
    rng = np.random.default_rng(1)
    for xi, (f, s) in enumerate(COLS):
        vals = M[:, xi][np.isfinite(M[:, xi])]
        yj = xi + rng.uniform(-0.22, 0.22, len(vals))
        axb.plot(vals, yj, "o", ms=1.9, color=fcol[f], alpha=0.75, mec="none")
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        axb.plot([q1, q3], [xi, xi], color="black", lw=1.6, solid_capstyle="butt", zorder=4)
        axb.plot(med, xi, "o", ms=3.4, mfc="white", mec="black", mew=0.7, zorder=5)
        rows.append(dict(panel="b", facet=FACET_EN[f], subgroup=SUB_EN.get(s, s), n_traits=len(vals), q1=q1, median=med, q3=q3))
    axb.set_xscale("log")
    axb.set_xticks([0.5, 0.67, 1, 1.5, 2])
    axb.set_xticklabels(["0.5", "0.67", "1", "1.5", "2"])
    axb.minorticks_off()
    axb.set_xlim(0.42, 2.4)
    axb.set_ylim(len(COLS) - 0.5, -0.5)
    axb.set_yticks(range(len(COLS)))
    axb.set_yticklabels([SUB_EN.get(s, s) for _, s in COLS])
    y = 0
    for f in FACETS[:-1]:
        y += len(LEVELS[f])
        axb.axhline(y - 0.5, color="#BBBBBB", lw=0.4)
    axb.set_xlabel("Subgroup / whole-sample\nincremental R² (26 traits)")
    panel(axb, "b", dx=-0.30, dy=1.03)
    # ---- c: AUC
    gsb = gs[1, :].subgridspec(1, 2, width_ratios=[1.3, 1], wspace=0.56)
    axc = fig.add_subplot(gsb[0, 0])
    allc = [("全體", "全體")] + COLS
    for bi, t in enumerate(BIN_ORDER):
        d = e3[e3.trait == t]
        o = d[d.facet == "全體"].estimate.iloc[0]
        axc.axhline(o, color=BIN_COLOR[t], lw=0.4, ls=":")
        for xi, (f, s) in enumerate(allc):
            r = d[(d.facet == f) & (d.subgroup == s)]
            if not len(r) or r.status.iloc[0] != "可分析":
                continue
            x = xi + (bi - 1) * 0.24
            axc.plot([x, x], [r.ci_lo.iloc[0], r.ci_hi.iloc[0]], color=BIN_COLOR[t], lw=0.7)
            axc.plot(x, r.estimate.iloc[0], "o", ms=2.6, color=BIN_COLOR[t], mec="white", mew=0.25)
            rows.append(dict(panel="c", trait=t, score=r.score.iloc[0], facet=FACET_EN.get(f, "Overall"),
                             subgroup=SUB_EN.get(s, "All" if s == "全體" else s), auc=r.estimate.iloc[0],
                             ci_lo=r.ci_lo.iloc[0], ci_hi=r.ci_hi.iloc[0]))
    axc.axhline(0.5, color="#999999", lw=0.5, ls="--")
    axc.set_xticks(range(len(allc)))
    axc.set_xticklabels(["All"] + [SUB_EN.get(s, s) for _, s in COLS], rotation=90)
    for xv in (0.5, 2.5, 6.5, 10.5):
        axc.axvline(xv, color="#BBBBBB", lw=0.4)
    axc.set_ylabel("AUC of PRS alone (95% CI)")
    axc.set_xlim(-0.6, len(allc) - 0.4)
    axc.legend(handles=[Line2D([], [], marker="o", lw=0.7, ms=3, color=BIN_COLOR[t], label=TRAIT_SHORT[t]) for t in BIN_ORDER],
               loc="upper left", ncol=3, bbox_to_anchor=(-0.02, 1.14), columnspacing=0.7, handletextpad=0.2, handlelength=1.4, borderaxespad=0)
    panel(axc, "c", dx=-0.17, dy=1.12)
    # ---- d: judgment counts
    axd = fig.add_subplot(gsb[0, 1])
    cats = [("有實質差異", "Substantial difference", C_VERM), ("等效", "Equivalent", "#3B8FD9"), ("無法判定", "Indeterminate", "#BDBDBD"),
            ("效應過弱", "Effect too weak", "#666666")]
    bars = [("E1 增量 R²", f) for f in FACETS] + [("E3 AUC", f) for f in FACETS]
    for i, (ep, f) in enumerate(bars):
        left = 0
        jj = jz[(jz.endpoint == ep) & (jz.facet == f)]
        for zh, en, c in cats:
            n = int((jj.judgment == zh).sum())
            if n:
                axd.barh(i + (0.6 if i >= 4 else 0), n, left=left, color=c, height=0.7,
                         hatch="////" if zh == "效應過弱" else None, ec="white", lw=0.3)
                if n >= 2:
                    axd.text(left + n / 2, i + (0.6 if i >= 4 else 0), str(n), ha="center", va="center", fontsize=7,
                             color="white" if zh in ("有實質差異", "等效", "效應過弱") else "black")
            rows.append(dict(panel="d", endpoint="E1" if ep.startswith("E1") else "E3", facet=FACET_EN[f], judgment=en, n_traits=n))
            COUNTS[f"fig2d_{'E1' if ep.startswith('E1') else 'E3'}_{FACET_EN[f]}_{en}"] = n
            left += n
    axd.set_yticks([i + (0.6 if i >= 4 else 0) for i in range(8)])
    axd.set_yticklabels([FACET_EN[f] for _, f in bars])
    axd.set_ylim(8.2, -0.6)
    axd.text(-0.46, 0.77, "Incremental R²\n(26 traits)", transform=axd.transAxes, rotation=90, ha="center", va="center", fontsize=7)
    axd.text(-0.46, 0.22, "AUC\n(3 traits)", transform=axd.transAxes, rotation=90, ha="center", va="center", fontsize=7)
    axd.set_xlabel("Number of traits")
    axd.legend(handles=[Patch(fc=c, hatch="////" if zh == "效應過弱" else None, ec="white", label=en) for zh, en, c in cats],
               loc="upper left", ncol=2, bbox_to_anchor=(-0.05, 1.24), columnspacing=0.8, handlelength=1.2, handletextpad=0.4,
               labelspacing=0.3, borderaxespad=0)
    panel(axd, "d", dx=-0.58, dy=1.12)
    save(fig, "Fig2_accuracy_by_subgroup", pd.DataFrame(rows))


# ============================================================ Figure 3 (coverage)
def fig3():
    e2 = rd(os.path.join(FDATA, "fig3a_E2_coverage_heatmap_representative.csv"))
    ph = rd(os.path.join(FDATA, "figS11_posthoc_covariates_only_vs_M0.csv"))
    jz = judgments()
    fig = plt.figure(figsize=(W3, 106 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.86], wspace=0.24, left=0.16, right=0.985, top=0.95, bottom=0.215)
    ax = fig.add_subplot(gs[0, 0])
    M = np.full((len(QUANT_ORDER), len(COLS)), np.nan)
    rows = []
    for yi, t in enumerate(QUANT_ORDER):
        for xi, (f, s) in enumerate(COLS):
            r = e2[(e2.trait == t) & (e2.facet == f) & (e2.subgroup == s)]
            if len(r) and r.status.iloc[0] == "可分析":
                M[yi, xi] = r.estimate.iloc[0]
                rows.append(dict(panel="a", trait=t, score=r.score.iloc[0], facet=FACET_EN[f], subgroup=SUB_EN.get(s, s),
                                 coverage90=r.estimate.iloc[0], ci_lo=r.ci_lo.iloc[0], ci_hi=r.ci_hi.iloc[0]))
    im = ax.imshow((M - 0.90) * 100, cmap="RdBu_r", norm=TwoSlopeNorm(0, -8, 8), aspect="auto")
    ax.set_yticks(range(len(QUANT_ORDER)))
    ax.set_yticklabels([TRAIT_SHORT[t] for t in QUANT_ORDER])
    col_labels(ax, 0)
    facet_vlines(ax)
    facet_headers(ax, -0.62)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    n_poor = block_outlines(ax, jz, QUANT_ORDER, "E2 90% 覆蓋率", {"校準不良"})
    COUNTS["fig3a_blocks_poorly_calibrated"] = n_poor
    COUNTS["fig3a_cov_min"] = float(np.nanmin(M))
    COUNTS["fig3a_cov_max"] = float(np.nanmax(M))
    COUNTS["fig3a_cells_outside_88_92_point"] = int(np.sum((M < 0.88) | (M > 0.92)))
    COUNTS["fig3a_cells"] = int(np.isfinite(M).sum())
    panel(ax, "a", dx=-0.27, dy=1.02)
    cax = ax.inset_axes([0.0, -0.20, 0.46, 0.014])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-8, -4, -2, 0, 2, 4, 8])
    cb.ax.set_xticklabels(["82", "86", "88", "90", "92", "94", "98"])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.5, labelsize=7)
    cax.set_title("Coverage of 90% interval (%)", fontsize=7, pad=2, loc="left")
    ax.legend(handles=[Patch(fc="white", ec="black", lw=1.0, label="Poorly calibrated\n(pre-specified rule)")],
              loc="upper left", bbox_to_anchor=(0.60, -0.15), handlelength=1.6, borderaxespad=0)

    right = gs[0, 1].subgridspec(3, 1, height_ratios=[1, 1, 0.82], hspace=0.58)
    # ---- b: M0 vs covariates-only
    axb = fig.add_subplot(right[0, 0])
    c = ph[ph.metric == "cov90"]
    # 畫點用四捨五入到 4 位小數的比例(與釋出的圖資料相同),避免由向量圖座標反推人數
    x = (c.covariates_only.round(4) - 0.90) * 100
    y = (c.M0.round(4) - 0.90) * 100
    lim = [min(x.min(), y.min()) - 0.6, max(x.max(), y.max()) + 0.6]
    axb.fill_between([-2, 2], -2, 2, color="#E6E6E6", lw=0)
    axb.plot(lim, lim, color="#777777", lw=0.5, ls="--")
    fcol = {"Sex": C_VERM, "Age group": C_BLUE, "Education": C_GREEN, "PC1 quartile": C_PURPLE}
    for f, col in fcol.items():
        m = c.facet == f
        axb.plot(x[m], y[m], "o", ms=2.0, color=col, alpha=0.7, mec="none", label=f)
    r = float(np.corrcoef(c.covariates_only, c.M0)[0, 1])
    COUNTS["fig3b_pearson_r"] = r
    COUNTS["fig3b_cells"] = int(len(c))
    axb.text(0.04, 0.95, f"r = {r:.3f}\n{len(c)} subgroup cells", transform=axb.transAxes, va="top", fontsize=7)
    axb.set_xlim(lim)
    axb.set_ylim(lim)
    axb.set_xlabel("Model without PRS: coverage − 90 (% points)")
    axb.set_ylabel("Model with PRS (M0):\ncoverage − 90 (% points)")
    axb.legend(loc="lower right", handletextpad=0.1, labelspacing=0.25, borderaxespad=0.1, markerscale=1.3)
    panel(axb, "b", dx=-0.19, dy=1.03)
    rows += [dict(panel="b", trait=a.trait, score=a.score, facet=a.facet, subgroup=EN2ZH_SUB.get(a.subgroup, a.subgroup),
                  coverage_without_prs=a.covariates_only, coverage_M0=a.M0) for a in c.itertuples()]
    # ---- c: main vs RIN (all quantitative-trait scores, primary subgroups)
    axc = fig.add_subplot(right[1, 0])
    s13 = rd(os.path.join(TAB, "tableS13_sensitivity_vs_main.csv"),
             usecols=["Trait", "PGS ID", "Variant", "Facet", "Subgroup", "Metric", "Variant estimate", "Main estimate", "Variant status"])
    q = s13[(s13.Variant == "rint") & (s13.Metric == "90% PI coverage (E2)") & s13.Facet.isin(list(FACET_EN.values()))
            & s13["Variant estimate"].notna() & s13["Main estimate"].notna()]
    xm = q["Main estimate"].values * 100
    yr = q["Variant estimate"].values * 100
    out_m = (xm < 88) | (xm > 92)
    out_r = (yr < 88) | (yr > 92)
    COUNTS["fig3c_cells"] = int(len(q))
    COUNTS["fig3c_scores"] = int(q["PGS ID"].nunique())
    COUNTS["fig3c_outside_main"] = int(out_m.sum())
    COUNTS["fig3c_outside_rin"] = int(out_r.sum())
    COUNTS["fig3c_moved_inside"] = int((out_m & ~out_r).sum())
    COUNTS["fig3c_moved_outside"] = int((~out_m & out_r).sum())
    COUNTS["fig3c_rin_below88"] = int((yr < 88).sum())
    COUNTS["fig3c_rin_above92"] = int((yr > 92).sum())
    lo, hi = min(xm.min(), yr.min()) - 0.5, max(xm.max(), yr.max()) + 0.5
    axc.axhspan(88, 92, color="#E6E6E6", lw=0)
    axc.axvspan(88, 92, color="#E6E6E6", lw=0, alpha=0.6)
    axc.plot([lo, hi], [lo, hi], color="#777777", lw=0.5, ls="--")
    axc.plot(np.round(xm, 2), np.round(yr, 2), "o", ms=1.7, color="#333333", alpha=0.45, mec="none")
    axc.set_xlim(lo, hi)
    axc.set_ylim(lo, hi)
    axc.set_xlabel("Main-analysis trait scale: coverage (%)")
    axc.set_ylabel("Rank-inverse-normal scale:\ncoverage (%)")
    axc.text(0.04, 0.95, f"outside 88–92%:\n{int(out_m.sum())} → {int(out_r.sum())} of {len(q)} cells", transform=axc.transAxes,
             va="top", fontsize=7)
    panel(axc, "c", dx=-0.19, dy=1.03)
    # 帶內/帶外的標記在四捨五入之前算好一併匯出,資料檔才能重現圖上的計數
    rows += [dict(panel="c", trait=r["Trait"], score=r["PGS ID"], facet=r["Facet"], subgroup=r["Subgroup"],
                  coverage_main=r["Main estimate"], coverage_rin=r["Variant estimate"],
                  outside_88_92_main=bool(om), outside_88_92_rin=bool(orr))
             for (_, r), om, orr in zip(q.iterrows(), out_m, out_r)]
    # ---- d: PRS calibration slope (representative scores)
    axd = fig.add_subplot(right[2, 0])
    s8 = rd(os.path.join(TAB, "tableS8_calibration_full.csv"),
            usecols=["Trait", "PGS ID", "Facet", "Subgroup", "Metric code", "Estimate", "95% CI lower", "95% CI upper", "Status"])
    rep = set(jz.score.unique())
    p = s8[(s8["Metric code"] == "prs_cal_slope") & s8.Facet.isin(list(FACET_EN.values())) & s8["PGS ID"].isin(rep)
           & (s8.Status == "Analyzed")].copy()
    p["fz"] = p.Facet.map(EN2ZH_FACET)
    p["sz"] = p.Subgroup.map(lambda s: EN2ZH_SUB.get(s, s))
    axd.axhspan(0.9, 1.1, color="#E6E6E6", lw=0)
    axd.axhline(1, color="#777777", lw=0.5, ls="--")
    rng = np.random.default_rng(2)
    for xi, (f, s) in enumerate(COLS):
        d = p[(p.fz == f) & (p.sz == s)]
        xj = xi + rng.uniform(-0.25, 0.25, len(d))
        axd.plot(xj, d.Estimate, "o", ms=1.9, color={"性別": C_VERM, "年齡層": C_BLUE, "教育程度": C_GREEN, "PC1 四分位": C_PURPLE}[f],
                 alpha=0.75, mec="none")
    COUNTS["fig3d_cells"] = int(len(p))
    for _c in ("coverage_main", "coverage_rin"):
        assert pd.to_numeric(pd.DataFrame([r for r in rows if r.get("panel") == "c"])[_c], errors="coerce").notna().all()
    COUNTS["fig3d_point_outside_090_110"] = int(((p.Estimate < 0.9) | (p.Estimate > 1.1)).sum())
    axd.set_xticks(range(len(COLS)))
    axd.set_xticklabels([SUB_EN.get(s, s) for _, s in COLS], rotation=90)
    axd.set_ylabel("PRS calibration slope")
    axd.set_xlim(-0.6, len(COLS) - 0.4)
    panel(axd, "d", dx=-0.19, dy=1.03)
    rows += [dict(panel="d", trait=r["Trait"], score=r["PGS ID"], facet=r["Facet"], subgroup=r["Subgroup"], prs_cal_slope=r["Estimate"])
             for _, r in p.iterrows()]
    save(fig, "Fig3_coverage_of_common_model", pd.DataFrame(rows))


# ============================================================ Figure 4 (binary calibration)
def fig4():
    e4 = rd(os.path.join(FDATA, "fig3b_E4_oe_slope_representative.csv"))
    dec = rd(os.path.join(FDATA, "fig4_deciles_binary_representative.csv"))
    fig = plt.figure(figsize=(W2, 118 * MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.02], hspace=0.62, left=0.075, right=0.99, top=0.93, bottom=0.085)
    top = gs[0, 0].subgridspec(1, 2, wspace=0.22)
    allc = [("全體", "全體")] + COLS
    rows = []
    for k, (metric, lab, letter) in enumerate([("oe", "Observed / expected cases", "a"), ("cal_slope", "Calibration slope", "b")]):
        ax = fig.add_subplot(top[0, k])
        ax.axhspan(0.9, 1.1, color="#E6E6E6", lw=0)
        ax.axhline(1, color="#777777", lw=0.5, ls="--")
        for bi, t in enumerate(BIN_ORDER):
            d = e4[(e4.trait == t) & (e4.metric == metric)]
            for xi, (f, s) in enumerate(allc):
                r = d[(d.facet == f) & (d.subgroup == s)]
                if not len(r) or r.status.iloc[0] != "可分析":
                    continue
                x = xi + (bi - 1) * 0.24
                ax.plot([x, x], [r.ci_lo.iloc[0], r.ci_hi.iloc[0]], color=BIN_COLOR[t], lw=0.7)
                ax.plot(x, r.estimate.iloc[0], "o", ms=2.6, color=BIN_COLOR[t], mec="white", mew=0.25)
                rows.append(dict(panel=letter, trait=t, score=r.score.iloc[0], facet=FACET_EN.get(f, "Overall"),
                                 subgroup=SUB_EN.get(s, "All" if s == "全體" else s), estimate=r.estimate.iloc[0],
                                 ci_lo=r.ci_lo.iloc[0], ci_hi=r.ci_hi.iloc[0]))
        ax.set_xticks(range(len(allc)))
        ax.set_xticklabels(["All"] + [SUB_EN.get(s, s) for _, s in COLS], rotation=90)
        for xv in (0.5, 2.5, 6.5, 10.5):
            ax.axvline(xv, color="#BBBBBB", lw=0.4)
        ax.set_ylabel(lab + " (95% CI)")
        ax.set_xlim(-0.6, len(allc) - 0.4)
        panel(ax, letter, dx=-0.10, dy=1.04)
        if k == 0:
            ax.legend(handles=[Line2D([], [], marker="o", lw=0.7, ms=3, color=BIN_COLOR[t], label=TRAIT_SHORT[t]) for t in BIN_ORDER],
                      loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.16), columnspacing=1.0, handletextpad=0.3, borderaxespad=0)
    bot = gs[1, 0].subgridspec(1, 3, wspace=0.30)
    ecol = dict(zip(LEVELS["教育程度"], ["#08306B", "#2171B5", "#6BAED6", C_ORANGE]))
    for k, t in enumerate(BIN_ORDER):
        ax = fig.add_subplot(bot[0, k])
        d = dec[(dec.trait == t) & (dec.facet == "教育程度")]
        lo = min(d.expected.min(), d.observed[d.observed > 0].min()) * 0.8
        hi = max(d.expected.max(), d.observed.max()) * 1.25
        ax.plot([lo, hi], [lo, hi], color="#777777", lw=0.5, ls="--")
        for s in LEVELS["教育程度"]:
            dd = d[d.subgroup == s].sort_values("expected")
            dd = dd[dd.observed > 0]
            ax.plot(dd.expected, dd.observed, "-o", ms=2.2, lw=0.7, color=ecol[s], mec="white", mew=0.2, label=SUB_EN[s])
            for a in dd.itertuples():
                ax.plot([a.expected, a.expected], [max(a.obs_lo, lo), a.obs_hi], color=ecol[s], lw=0.4)
                rows.append(dict(panel="cde"[k], trait=t, score=a.score, facet="Education", subgroup=SUB_EN[s], estimate=a.observed,
                                 ci_lo=a.obs_lo, ci_hi=a.obs_hi, expected=a.expected))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(TRAIT_SHORT[t], fontsize=7, pad=3, color=BIN_COLOR[t])
        ax.set_xlabel("Expected risk (M0)")
        if k == 0:
            ax.set_ylabel("Observed proportion (95% CI)")
            ax.legend(loc="upper left", handletextpad=0.3, labelspacing=0.25, borderaxespad=0.2, title="Education", title_fontsize=7)
        panel(ax, "cde"[k], dx=-0.16, dy=1.04)
    save(fig, "Fig4_binary_calibration", pd.DataFrame(rows))


# ============================================================ Figure 5 (recalibration)
def fig5():
    rc = rd(os.path.join(TAB, "tableS11_recalibration_compare.csv"))
    ge = rd(os.path.join(TAB, "tableS12_generalization_compare.csv"))
    QD = "D (mean |deviation from ideal| over 14 primary subgroups)"
    quant_scores = set(rc[rc.Comparison == "R2"]["PGS ID"])          # R2 只用於數量性狀
    fig = plt.figure(figsize=(W2, 140 * MM))
    gs0 = fig.add_gridspec(2, 1, height_ratios=[1, 0.80], hspace=0.62, left=0.075, right=0.99, top=0.925, bottom=0.085)
    gs = gs0[0, 0].subgridspec(1, 4, width_ratios=[0.85, 0.85, 0.72, 2.1], wspace=0.60)
    methods = ["B0", "B1", "B2", "R1", "R2"]
    rows = []

    def dist_panel(ax, quantity, ylabel, letter, meths, log=True, rel=False):
        d = rc[(rc.Quantity == quantity) & rc["PGS ID"].isin(quant_scores)]
        piv = d[d.Comparison.isin(methods)].pivot_table(index=["Trait", "PGS ID"], columns="Comparison", values="Estimate")
        if rel:
            piv = piv.div(piv["B0"], axis=0)
        rng = np.random.default_rng(3)
        for i, m in enumerate(meths):
            v = piv[m].dropna().values
            xj = i + rng.uniform(-0.2, 0.2, len(v))
            ax.plot(xj, v, "o", ms=1.8, color=METHOD_COLOR[m], alpha=0.55, mec="none")
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([i - 0.3, i + 0.3], [med, med], color="black", lw=1.1, zorder=5)
            ax.add_patch(Rectangle((i - 0.3, q1), 0.6, q3 - q1, fill=False, ec="black", lw=0.5, zorder=4))
            rows.append(dict(panel=letter, method=m, n_scores=len(v), q1=q1, median=med, q3=q3, min=v.min(), max=v.max()))
            COUNTS[f"fig5{letter}_median_{m}"] = float(med)
            COUNTS[f"fig5{letter}_n_{m}"] = int(len(v))
        if log:
            ax.set_yscale("log")
        ax.set_xticks(range(len(meths)))
        ax.set_xticklabels(meths)
        ax.set_xlim(-0.6, len(meths) - 0.4)
        ax.set_ylabel(ylabel)
        panel(ax, letter, dx=-0.30, dy=1.03)

    ax = fig.add_subplot(gs[0, 0])
    dist_panel(ax, QD, "Mean |coverage − 0.90| over subgroups (D)", "a", methods)
    ax = fig.add_subplot(gs[0, 1])
    dist_panel(ax, "Between-subgroup range", "Between-subgroup range of coverage", "b", methods)
    ax = fig.add_subplot(gs[0, 2])
    dist_panel(ax, "Mean interval width (overall)", "Interval width relative to B0", "c", ["B1", "B2", "R1", "R2"], log=False, rel=True)
    ax.axhline(1, color="#777777", lw=0.5, ls="--")

    # ---- d: paired differences vs B0 across evaluation settings
    axd = fig.add_subplot(gs[0, 3])
    settings = [("Within\ncohort", rc[(rc.Quantity == QD)])]
    for split, lab in [("Time (train 2008–2017, evaluate 2018–2021)", "Later\nrecruits"),
                       ("Leave-one-region-out: North", "North"), ("Leave-one-region-out: Central", "Central"),
                       ("Leave-one-region-out: South", "South"), ("Leave-one-region-out: East", "East")]:
        settings.append((lab, ge[(ge.Split == split) & (ge.Quantity == QD)]))
    cols3 = [("better", "#3B8FD9"), ("no clear change", "#D0D0D0"), ("worse", C_VERM)]
    for si, (lab, d) in enumerate(settings):
        for mi, m in enumerate(["R1", "R2"]):
            dd = d[(d.Comparison == f"{m} - B0") & d["PGS ID"].isin(quant_scores)]
            dd = dd[dd["95% CI lower"].notna() & dd["95% CI upper"].notna()]
            nb = int((dd["95% CI upper"] < 0).sum())
            nw = int((dd["95% CI lower"] > 0).sum())
            nn = int(len(dd) - nb - nw)
            x = si + (mi - 0.5) * 0.44
            bottom = 0
            for (nm, col), n in zip(cols3, [nb, nn, nw]):
                axd.bar(x, n, bottom=bottom, width=0.38, color=col, ec="white", lw=0.3)
                bottom += n
            axd.text(x, bottom + 0.8, m, ha="center", va="bottom", fontsize=7, color=METHOD_COLOR[m], fontweight="bold")
            key = lab.replace("\n", " ")
            rows.append(dict(panel="d", setting=key, method=m, n_scores=len(dd), better=nb, no_clear_change=nn, worse=nw))
            COUNTS[f"fig5d_{key}_{m}_better"] = nb
            COUNTS[f"fig5d_{key}_{m}_worse"] = nw
            COUNTS[f"fig5d_{key}_{m}_n"] = int(len(dd))
    axd.set_xticks(range(len(settings)))
    axd.set_xticklabels([s[0] for s in settings], fontsize=7)
    axd.set_xlim(-0.6, len(settings) - 0.4)
    axd.set_ylabel("Number of quantitative-trait scores")
    axd.set_ylim(0, 67)
    axd.annotate("region held out", xy=(3.5, -0.27), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=7)
    axd.annotate("", xy=(1.6, -0.25), xytext=(5.4, -0.25), xycoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-", lw=0.5))
    axd.set_yticks([0, 20, 40, 60])
    axd.legend(handles=[Patch(fc=c, label=n) for n, c in cols3], loc="lower left", bbox_to_anchor=(-0.02, 1.04), ncol=3,
               title="D versus no recalibration (paired 95% interval)", title_fontsize=7, columnspacing=0.8,
               handlelength=1.2, handletextpad=0.4, borderaxespad=0)
    panel(axd, "d", dx=-0.10, dy=1.03)
    # ---- e: exemplar trait (largest coverage deviation among representative scores): coverage by subgroup and method
    sb = rd(os.path.join(TAB, "tableS11b_recalibration_subgroups.csv"))
    ex = sb[(sb["PGS ID"] == EXEMPLAR[1]) & (sb.Metric == "Coverage (90% interval)") & (sb.Analyzable == "Yes")]
    axe = fig.add_subplot(gs0[1, 0])
    axe.axhspan(88, 92, color="#E6E6E6", lw=0)
    axe.axhline(90, color="#777777", lw=0.5, ls="--")
    subs = ["All", "Male", "Female", "<40", "40–49", "50–59", "≥60", "Junior high or less", "Senior high/vocational",
            "College/university", "Graduate school", "Q1", "Q2", "Q3", "Q4"]
    for mi, m in enumerate(methods):
        for xi, sname in enumerate(subs):
            r = ex[(ex.Method == m) & (ex.Subgroup == sname)]
            if not len(r):
                continue
            x = xi + (mi - 2) * 0.15
            axe.plot([x, x], [round(r["95% CI lower"].iloc[0], 4) * 100, round(r["95% CI upper"].iloc[0], 4) * 100], color=METHOD_COLOR[m], lw=0.7)
            axe.plot(x, round(r.Estimate.iloc[0], 4) * 100, "o", ms=2.8, color=METHOD_COLOR[m], mec="white", mew=0.25)
            rows.append(dict(panel="e", trait=EXEMPLAR[0], score=EXEMPLAR[1], method=m, subgroup=sname,
                             coverage90=r.Estimate.iloc[0], ci_lo=r["95% CI lower"].iloc[0], ci_hi=r["95% CI upper"].iloc[0]))
    for xv in (0.5, 2.5, 6.5, 10.5):
        axe.axvline(xv, color="#BBBBBB", lw=0.4)
    axe.set_xticks(range(len(subs)))
    axe.set_xticklabels(["All", "Male", "Female", "<40", "40–49", "50–59", "≥60", "≤Junior\nhigh", "Senior\nhigh", "College",
                         "Graduate", "Q1", "Q2", "Q3", "Q4"])
    axe.set_xlim(-0.6, len(subs) - 0.4)
    axe.set_ylabel(f"{EXEMPLAR[0]}: coverage of 90%\nprediction interval (%, 95% CI)")
    axe.legend(handles=[Line2D([], [], marker="o", lw=0.7, ms=3.2, color=METHOD_COLOR[m], label=METHOD_LEGEND[m]) for m in methods],
               loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=5, columnspacing=1.2, handletextpad=0.3, borderaxespad=0)
    panel(axe, "e", dx=-0.045, dy=1.03)
    save(fig, "Fig5_recalibration", pd.DataFrame(rows))


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["1", "2", "3", "4", "5"]
    for w in which:
        {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5}[w]()
    path = os.path.join(BUILD, "figure_counts.json")
    old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    old.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in COUNTS.items()})   # 不釋出全精度比例
    json.dump(old, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(COUNTS), "counts written")
