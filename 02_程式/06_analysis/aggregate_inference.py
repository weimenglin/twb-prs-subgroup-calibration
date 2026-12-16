#!/usr/bin/env python3
"""跨分數的彙整步驟(9.3 多重比較與第 1 節判讀規則;9.1 隨機四組診斷的彙總)。

讀入各「性狀 × PRS」的 heterogeneity / simultaneous / estimates 結果檔後:
  1. 族的指派(9.3):
       A_獨立:E1(inc_r2)、E3(auc)的異質性檢定 × 4 個主要面向,獨立分數((b)(c) 類)
       B_獨立:E2(cov90)、E4(cal_slope、log_oe)× 4 個主要面向,獨立分數
       A_TPMI、B_TPMI:同上,(a) 類分數(非確認性)
       C_描述性:次要面向上的 E1–E4 檢定,以及計畫列為次要結果的指標(任何面向)
       未列入族:「主要報告但不做確認性檢定」的指標(勝算比、liability R²、Brier、校準截距等),只列未校正 p
     可分析子群 < 2 的組合不計入;「無法檢定」以 p = 1 計入。族內 Holm 校正、BH q 值(僅供參考)。
     另以凍結表(frozen_analyzable_summary.csv 的「可檢定」欄)核對族 A、B 的應有檢定數。
  2. 判讀規則(第 1 節的表):代表分數的選法、有實質差異/等效/無法判定、效應過弱、校準不良/可接受。
  3. 「某子群較差」(9.3):該面向的檢定通過 Holm,且該對差值的同步 95% 區間不含 0;校準指標附方向。
  4. 隨機四組診斷(若有 *__diag_random4.csv)。
用法:aggregate_inference.py [--synthetic] [--tag TAG]
"""
import os
import sys
import glob
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_lib as L  # noqa: E402

FAM_A = {"inc_r2", "auc"}
FAM_B = {"cov90", "cal_slope", "log_oe"}
CONFIRM = FAM_A | FAM_B
IDEAL = {"cov90": 0.90, "cal_slope": 1.0, "log_oe": 0.0, "prs_cal_slope": 1.0, "cov50": 0.5, "cov95": 0.95,
         "mean_bias": 0.0, "cal_intercept": 0.0}
REL_DELTA = 0.10
RANGE = {"cov90": (0.88, 0.92), "oe": (0.90, 1.10), "cal_slope": (0.90, 1.10)}
FROZEN_SUMMARY = os.path.join(L.C.MID, "step0_frozen", "frozen_analyzable_summary.csv")


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return p
    o = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, (m - np.arange(m)) * p[o])
    adj = np.maximum.accumulate(adj)
    out = np.empty(m)
    out[o] = adj
    return out


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return p
    o = np.argsort(p, kind="stable")
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1.0)
    return out


def load(kind, d, synthetic, tag):
    """讀入某一類結果檔。正式檔名為 [SYNTH_]<trait>__<PGS 編號><tag>__<kind>.csv;tag 預設空白(不含測試標記)。"""
    import re
    pat = re.compile(r"^" + ("SYNTH_" if synthetic else "") + r"[a-z0-9]+__PGS\d+" + re.escape(tag) + "__" + kind + r"\.csv$")
    fs = sorted(f for f in glob.glob(os.path.join(d, "*.csv")) if pat.match(os.path.basename(f)))
    if not fs:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def family_of(r):
    role = r.role
    if r.facet_class == "主要" and r.metric in CONFIRM:
        fam = "A" if r.metric in FAM_A else "B"
        return f"{fam}_{'獨立' if r.independent else 'TPMI'}"
    if (r.facet_class == "次要" and r.metric in CONFIRM) or role == "secondary":
        return "C_描述性"
    return "未列入族"


def assign_families(het, sel):
    h = het.merge(sel[["pgs_id", "independent", "sparse_flag"]], left_on="score", right_on="pgs_id", how="left")
    counted = h.test_status.astype(str).str.startswith("已檢定") | h.test_status.astype(str).str.startswith("無法檢定")
    h = h[counted].copy()
    h["p_used"] = np.where(h.test_status.str.startswith("無法檢定"), 1.0, h.p)
    h["family"] = h.apply(family_of, axis=1)
    h["p_holm"] = np.nan
    h["q_bh"] = np.nan
    for fam, idx in h.groupby("family").groups.items():
        if fam == "未列入族":
            continue
        h.loc[idx, "p_holm"] = holm(h.loc[idx, "p_used"].values)
        h.loc[idx, "q_bh"] = bh(h.loc[idx, "p_used"].values)
    h["holm_sig"] = h.p_holm < 0.05
    return h


def expected_counts(sel, present_scores):
    """依凍結表:每個分數在主要面向中「可檢定」的組合數 × 該族的指標數。"""
    if not os.path.exists(FROZEN_SUMMARY):
        return pd.DataFrame()
    fz = pd.read_csv(FROZEN_SUMMARY)
    fz = fz[(fz["面向類別"] == "主要") & (fz["可檢定(可分析子群≥2)"] == "是")]
    rows = []
    for _, s in sel.iterrows():
        nf = int((fz.trait == s.trait_key).sum())
        tt = L.trait_type(s.trait_key)
        src = "獨立" if s.independent else "TPMI"
        rows.append(dict(family=f"A_{src}", score=s.pgs_id, expected=nf))
        rows.append(dict(family=f"B_{src}", score=s.pgs_id, expected=nf * (1 if tt == "quant" else 2)))
    e = pd.DataFrame(rows)
    e["result_present"] = e.score.isin(present_scores)
    return e


def representative(sel):
    """第 1 節:非稀疏的獨立 (b) → 非稀疏的獨立 (c) → 稀疏的獨立 (b) → 稀疏的獨立 (c)。"""
    out = {}
    for t, g in sel[sel.independent].groupby("trait_key"):
        g = g.assign(rank=g.apply(lambda r: (1 if r.sparse_flag else 0) * 2 + (0 if r.category == "b" else 1), axis=1))
        out[t] = g.sort_values("rank").pgs_id.iloc[0]
    return out


def judge_rel(simf, all_analyzable):
    s = simf[simf.group == "rel_pair_diff"]
    if len(s) == 0:
        return "無法判定", "可分析子群 <2"
    outside = (s.lo > REL_DELTA) | (s.hi < -REL_DELTA)
    if outside.any():
        return "有實質差異", "; ".join(s.contrast[outside])
    if all_analyzable and ((s.lo >= -REL_DELTA) & (s.hi <= REL_DELTA)).all():
        return "等效", ""
    return "無法判定", "" if all_analyzable else "規定的子群有未分析者"


def judge_range(simf, metric, all_analyzable):
    lo_r, hi_r = RANGE[metric]
    s = simf[(simf.group == "value") & (simf.metric == metric)]
    if len(s) == 0:
        return "無法判定", "無可分析子群"
    low = s.hi < lo_r
    high = s.lo > hi_r
    if low.any() or high.any():
        dirs = [f"{c}:{'偏低' if l_ else '偏高'}" for c, l_, h_ in zip(s.contrast, low, high) if l_ or h_]
        return "校準不良", "; ".join(dirs)
    if all_analyzable and ((s.lo >= lo_r) & (s.hi <= hi_r)).all():
        return "可接受", ""
    return "無法判定", "" if all_analyzable else "規定的子群有未分析者"


def judgments(sel, est, sim, scores_subset, label):
    rows = []
    for trait, score in scores_subset.items():
        tt = L.trait_type(trait)
        e = est[(est.score == score) & (est.trait == trait)]
        s = sim[(sim.score == score) & (sim.trait == trait)]
        if len(e) == 0:
            rows.append(dict(set=label, trait=trait, score=score, facet="", endpoint="", judgment="結果檔不存在"))
            continue
        ov = e[(e.facet == "全體")].set_index("metric").estimate
        for facet in L.PRIMARY_FACETS:
            ef = e[e.facet == facet]
            sf = s[s.facet == facet]
            if tt == "quant":
                allan = (ef[ef.metric == "inc_r2"].status == "可分析").all()
                if not np.isfinite(ov.get("inc_r2", np.nan)) or ov["inc_r2"] < 0.01:
                    j, why = "效應過弱", f"全體增量 R² = {ov.get('inc_r2', np.nan):.4f}"
                else:
                    j, why = judge_rel(sf[sf.metric == "inc_r2"], allan)
                rows.append(dict(set=label, trait=trait, score=score, ttype=tt, facet=facet, endpoint="E1 增量 R²", judgment=j, detail=why))
                allan = (ef[ef.metric == "cov90"].status == "可分析").all()
                j, why = judge_range(sf, "cov90", allan)
                rows.append(dict(set=label, trait=trait, score=score, ttype=tt, facet=facet, endpoint="E2 90% 覆蓋率", judgment=j, detail=why))
            else:
                allan = (ef[ef.metric == "auc"].status == "可分析").all()
                if not np.isfinite(ov.get("auc", np.nan)) or ov["auc"] < 0.52:
                    j, why = "效應過弱", f"全體 AUC = {ov.get('auc', np.nan):.4f}"
                else:
                    j, why = judge_rel(sf[sf.metric == "auc"], allan)
                rows.append(dict(set=label, trait=trait, score=score, ttype=tt, facet=facet, endpoint="E3 AUC", judgment=j, detail=why))
                an_oe = (ef[ef.metric == "log_oe"].status == "可分析").all()
                an_sl = (ef[ef.metric == "cal_slope"].status == "可分析").all()
                j1, w1 = judge_range(sf, "oe", an_oe)
                j2, w2 = judge_range(sf, "cal_slope", an_sl)
                rows.append(dict(set=label, trait=trait, score=score, ttype=tt, facet=facet, endpoint="E4 O/E", judgment=j1, detail=w1))
                rows.append(dict(set=label, trait=trait, score=score, ttype=tt, facet=facet, endpoint="E4 校準斜率", judgment=j2, detail=w2))
                jc = "校準不良" if "校準不良" in (j1, j2) else ("可接受" if j1 == j2 == "可接受" else "無法判定")
                rows.append(dict(set=label, trait=trait, score=score, ttype=tt, facet=facet, endpoint="E4 合併(O/E 與斜率)", judgment=jc, detail=""))
    return pd.DataFrame(rows)


def wording(J, n_traits_by_type):
    """第 1 節整體措辭規則:依端點類別計數。"""
    rows = []
    for (tt, ep), g in J[J.endpoint.isin(["E1 增量 R²", "E2 90% 覆蓋率", "E3 AUC", "E4 合併(O/E 與斜率)"])].groupby(["ttype", "endpoint"]):
        cnt = g.judgment.value_counts().to_dict()
        bad = cnt.get("有實質差異", 0) + cnt.get("校準不良", 0)
        good_traits = g.groupby("trait").judgment.apply(lambda s: s.isin(["等效", "可接受"]).all() and len(s) == 4).sum()
        ntr = g.trait.nunique()
        und = cnt.get("無法判定", 0)
        if bad == 0 and good_traits > ntr / 2:
            w = "未發現具實質意義的子群差異"
        elif und > len(g) / 2:
            w = "資料不足以判定"
        else:
            w = "依計數報告(規則未指定其他措辭)"
        rows.append(dict(ttype=tt, endpoint=ep, n_traits=ntr, n_cells=len(g), **{f"n_{k}": v for k, v in cnt.items()},
                         n_traits_all4_equiv=int(good_traits), wording=w))
    return pd.DataFrame(rows)


def worse_subgroup(H, sim):
    """9.3:某子群較差 = 該面向檢定通過 Holm,且該對差值的同步 95% 區間不含 0。"""
    rows = []
    sig = H[H.holm_sig & (H.family != "未列入族")]
    for _, r in sig.iterrows():
        s = sim[(sim.trait == r.trait) & (sim.score == r.score) & (sim.facet == r.facet) & (sim.metric == r.metric)]
        pd_ = s[s.group == "pair_diff"]
        vals = s[s.group == "value"].set_index("contrast").estimate
        for _, c in pd_[(pd_.lo > 0) | (pd_.hi < 0)].iterrows():
            a, b = [x.strip() for x in c.contrast.split(" − ")]
            rec = dict(trait=r.trait, score=r.score, family=r.family, facet=r.facet, metric=r.metric, pair=c.contrast,
                       diff=c.estimate, lo=c.lo, hi=c.hi, p_holm=r.p_holm)
            if r.metric in IDEAL and a in vals and b in vals:
                ia, ib = abs(vals[a] - IDEAL[r.metric]), abs(vals[b] - IDEAL[r.metric])
                far = a if ia > ib else b
                v = vals[far]
                if r.metric == "log_oe":
                    dirn = "O/E > 1(低估風險)" if v > 0 else "O/E < 1(高估風險)"
                elif r.metric.startswith("cov"):
                    dirn = "覆蓋率偏高" if v > IDEAL[r.metric] else "覆蓋率偏低"
                else:
                    dirn = "斜率 > 1" if v > IDEAL[r.metric] else "斜率 < 1"
                rec.update(farther_from_ideal=far, direction=dirn)
            else:
                rec.update(lower=b if c.estimate > 0 else a)
            rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    d = L.OUT_DEV if a.synthetic else L.OUT_REAL
    pre = ("SYNTH_" if a.synthetic else "") + "inference" + a.tag + "_"
    sel = L.selected_scores()
    het = load("heterogeneity", d, a.synthetic, a.tag)
    sim = load("simultaneous", d, a.synthetic, a.tag)
    est = load("estimates", d, a.synthetic, a.tag)
    if het.empty:
        raise SystemExit(f"{d} 下沒有結果檔")
    present = set(het.score.unique())
    H = assign_families(het, sel)
    H.to_csv(os.path.join(d, pre + "family_tests.csv"), index=False)
    exp = expected_counts(sel, present)
    obs = H[H.family.isin(["A_獨立", "B_獨立", "A_TPMI", "B_TPMI"])].groupby(["family", "score"]).size().rename("observed")
    if not exp.empty:
        exp = exp.merge(obs.reset_index(), on=["family", "score"], how="left").fillna({"observed": 0})
        exp["match"] = exp.expected == exp.observed
        exp.to_csv(os.path.join(d, pre + "family_count_check.csv"), index=False)
    summ = H.groupby("family").agg(n_tests=("p_used", "size"), n_untestable=("test_status", lambda s: int(s.str.startswith("無法").sum())),
                                   n_holm_sig=("holm_sig", "sum")).reset_index()
    if not exp.empty:
        e2 = exp[exp.result_present].groupby("family").expected.sum().rename("expected_from_frozen_for_present_scores")
        e3 = exp.groupby("family").expected.sum().rename("expected_from_frozen_all_69_scores")
        summ = summ.merge(e2.reset_index(), on="family", how="left").merge(e3.reset_index(), on="family", how="left")
    summ.to_csv(os.path.join(d, pre + "family_summary.csv"), index=False)
    # 判讀規則
    rep = representative(sel)
    J = judgments(sel, est, sim, rep, "代表分數(確認性)")
    tp = {r.trait_key: r.pgs_id for _, r in sel[sel.category == "a"].iterrows()}
    JT = judgments(sel, est, sim, tp, "TPMI(非確認性,並列)")
    J.to_csv(os.path.join(d, pre + "judgments_representative.csv"), index=False)
    JT.to_csv(os.path.join(d, pre + "judgments_tpmi.csv"), index=False)
    no_rep = sorted(set(sel.trait_key) - set(rep))
    W = wording(J[J.judgment != "結果檔不存在"], None) if len(J) else pd.DataFrame()
    W.to_csv(os.path.join(d, pre + "judgment_counts.csv"), index=False)
    pd.DataFrame(dict(trait=no_rep, note="沒有獨立分數,不列入判讀分母")).to_csv(os.path.join(d, pre + "judgment_excluded_traits.csv"), index=False)
    WS = worse_subgroup(H, sim)
    WS.to_csv(os.path.join(d, pre + "worse_subgroups.csv"), index=False)
    # 隨機四組診斷
    dg = load("diag_random4", d, a.synthetic, a.tag)
    if not dg.empty:
        dg["endpoint_class"] = dg.metric.map({"inc_r2": "E1", "cov90": "E2", "auc": "E3", "log_oe": "E4", "cal_slope": "E4"})
        dg.to_csv(os.path.join(d, pre + "diag_random4_all.csv"), index=False)
        s = dg.groupby(["ttype", "endpoint_class"]).agg(n_runs=("reject_rate_5pct", "size"),
                                                         mean_reject=("reject_rate_5pct", "mean"),
                                                         max_reject=("reject_rate_5pct", "max")).reset_index()
        s["liberal_note"] = np.where(s.mean_reject > 0.075, "該類端點的檢定偏寬鬆,以同步信賴區間為主要依據", "")
        s.to_csv(os.path.join(d, pre + "diag_random4_summary.csv"), index=False)
    print(summ.to_string())
    if not exp.empty:
        print("族的檢定數核對(有結果檔的分數):", "全部一致" if exp[exp.result_present].match.all() else "有不一致,見 family_count_check")
    print(f"代表分數 {len(rep)} 個性狀;無獨立分數:{', '.join(no_rep)}")
    if len(W):
        print(W.to_string())


if __name__ == "__main__":
    main()
