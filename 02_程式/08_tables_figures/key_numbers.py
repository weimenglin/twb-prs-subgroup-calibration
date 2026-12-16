#!/usr/bin/env python3
"""產生 04_表圖/key_numbers.md(與 key_numbers.csv):論文與簡報會引用的關鍵數字。

每個數字都由程式從結果檔計算,並註明來源檔與篩選條件;不手填任何數字。來源檔缺時寫 "Not yet produced"。
"""
import os

import numpy as np
import pandas as pd

import tf_common as T

ROWS = []


def add(section, item, value, source, filt):
    ROWS.append(dict(section=section, item=item, value=value, source=source, filter=filt))


def fmt(x, d=4):
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "NA"
    return f"{x:,.{d}f}"


def _src(p):
    return T.rel(p) if p.startswith(T.C.PROJECT) else p


def population():
    p = os.path.join(T.SRC["step0"], "sample_flow.csv")
    d = T.read_csv(p)
    if d is not None:
        for _, r in d.iterrows():
            add("Sample", f"Sample flow: {r['步驟']}", fmt(int(r["人數"])), _src(p), "row 步驟 as shown")
    p = os.path.join(T.SRC["step0"], "table2_descriptives.csv")
    d = T.read_csv(p)
    if d is not None:
        for _, r in d[d["面向類別"].isin(["全體", "主要", "次要"])].iterrows():
            add("Sample", f"N {T.facet_en(r['面向'])}: {T.sub_en(r['子群'])}", T.count_str(r["人數"]), _src(p),
                f"面向 = {r['面向']}, 子群 = {r['子群']}")


def scores():
    M = T.master()
    s = _src(T.C.SELECTED)
    add("Scores", "Scores in study", fmt(len(M)), s, "in_study = yes")
    add("Scores", "Traits in study", fmt(M.trait_key.nunique()), s, "in_study = yes")
    add("Scores", "Traits: quantitative / binary", f"{M[M.ttype == 'quant'].trait_key.nunique()} / {M[M.ttype == 'binary'].trait_key.nunique()}",
        s, "in_study = yes; trait type from p0_lib")
    add("Scores", "Independent scores (b + c)", fmt(int(M.independent.sum())), s, "selected_category in (b, c)")
    add("Scores", "Independent scores: quantitative / binary",
        f"{int((M.independent & (M.ttype == 'quant')).sum())} / {int((M.independent & (M.ttype == 'binary')).sum())}", s, "")
    for c in "abc":
        add("Scores", f"Scores in category {c} ({T.CAT_EN[c]})", fmt(int((M.category == c).sum())), s, f"selected_category = {c}")
        add("Scores", f"Sparse scores in category {c}", fmt(int(((M.category == c) & M.sparse_flag).sum())), s, "sparse = yes")
    idx = T.analysis_index()
    add("Scores", "Trait x score with complete main-analysis results", fmt(sum(v["status"] == "complete" for v in idx.values())),
        "03_中間結果/analysis/*__meta.json", "meta.json present and all 4 CSVs not newer than meta.json")


def families():
    p = T.agg_path("inference_family_tests.csv")
    ft = T.read_csv(p)
    if ft is None:
        add("Tests", "Family tests", T.NYP, _src(p), "")
        return
    for fam in ["A_獨立", "B_獨立", "A_TPMI", "B_TPMI", "C_描述性"]:
        g = ft[ft.family == fam]
        add("Tests", f"{T.FAMILY_EN[fam]}: tests / Holm-significant", f"{len(g)} / {int(g.holm_sig.sum())}", _src(p), f"family = {fam}")
        if fam in ("A_獨立", "B_獨立", "A_TPMI", "B_TPMI"):
            for (f, m), h in g.groupby(["facet", "metric"]):
                add("Tests", f"{T.FAMILY_EN[fam]} | {T.facet_en(f)} | {T.METRIC_EN.get(m, m)}: tests / Holm-significant",
                    f"{len(h)} / {int(h.holm_sig.sum())}", _src(p), f"family = {fam}, facet = {f}, metric = {m}")
    p2 = T.agg_path("inference_family_summary.csv")
    fs = T.read_csv(p2)
    if fs is not None:
        for _, r in fs.iterrows():
            add("Tests", f"{T.FAMILY_EN.get(r.family, r.family)}: expected tests (frozen table, all 69 scores)",
                fmt(r.get("expected_from_frozen_all_69_scores", np.nan), 0), _src(p2), f"family = {r.family}")


def judgments():
    p = T.agg_path("inference_judgments_representative.csv")
    J = T.read_csv(p)
    if J is None:
        add("Judgments", "Judgments", T.NYP, _src(p), "")
        return
    add("Judgments", "Traits with a representative independent score", fmt(J.trait.nunique()), _src(p), "unique trait")
    add("Judgments", "Traits whose representative result file is missing", fmt(J[J.judgment == "結果檔不存在"].trait.nunique()), _src(p),
        "judgment = 結果檔不存在")
    ok = J[J.judgment != "結果檔不存在"]
    for ep, g in ok.groupby("endpoint"):
        cnt = g.judgment.value_counts()
        add("Judgments", f"{T.ENDPOINT_EN.get(ep, ep)}: trait x facet cells by judgment",
            "; ".join(f"{T.judge_en(k)} {v}" for k, v in cnt.items()) + f" (total {len(g)})", _src(p), f"endpoint = {ep}")
        for f, h in g.groupby("facet"):
            c2 = h.judgment.value_counts()
            add("Judgments", f"{T.ENDPOINT_EN.get(ep, ep)} | {T.facet_en(f)}", "; ".join(f"{T.judge_en(k)} {v}" for k, v in c2.items()),
                _src(p), f"endpoint = {ep}, facet = {f}")
    p2 = T.agg_path("inference_judgment_counts.csv")
    jc = T.read_csv(p2)
    if jc is not None:
        for _, r in jc.iterrows():
            add("Judgments", f"Pre-specified wording, {T.ENDPOINT_EN.get(r.endpoint, r.endpoint)}", T.WORDING_EN.get(r.wording, r.wording),
                _src(p2), f"ttype = {r.ttype}")
    p3 = T.agg_path("inference_judgments_tpmi.csv")
    jt = T.read_csv(p3)
    if jt is not None:
        for ep, g in jt[jt.judgment != "結果檔不存在"].groupby("endpoint"):
            add("Judgments", f"TPMI (non-confirmatory) {T.ENDPOINT_EN.get(ep, ep)}",
                "; ".join(f"{T.judge_en(k)} {v}" for k, v in g.judgment.value_counts().items()), _src(p3), f"endpoint = {ep}")


def overall_accuracy():
    p = T.agg_path("inference_judgments_representative.csv")
    J = T.read_csv(p)
    rep = dict(J[["trait", "score"]].drop_duplicates().values) if J is not None else {}
    E = T.load_analysis("estimates", keep=lambda x: x[(x.facet == "全體") & x.metric.isin(["inc_r2", "auc", "cov90"])])
    src = "03_中間結果/analysis/<trait>__<PGS>__estimates.csv"
    if not len(E):
        add("Accuracy", "Overall accuracy", T.NYP, src, "")
        return
    M = T.master()
    for m, tt, lab in (("inc_r2", "quant", "incremental R2"), ("auc", "binary", "AUC")):
        for setname, sel in (("representative independent scores", lambda d: d[[rep.get(t) == s for t, s in zip(d.trait, d.score)]]),
                             ("all scores", lambda d: d),
                             ("TPMI scores", lambda d: d[d.category == "a"])):
            d = sel(E[E.metric == m])
            if not len(d):
                continue
            lo, hi = d.loc[d.estimate.idxmin()], d.loc[d.estimate.idxmax()]
            add("Accuracy", f"Overall {lab}, {setname}: n scores / median / min (trait, score) / max (trait, score)",
                f"{len(d)} / {fmt(d.estimate.median())} / {fmt(lo.estimate)} ({T.TRAIT_SHORT[lo.trait]}, {lo.score}) / "
                f"{fmt(hi.estimate)} ({T.TRAIT_SHORT[hi.trait]}, {hi.score})", src, f"facet = 全體, metric = {m}; {setname}")
        if m == "inc_r2":
            d = E[(E.metric == m)]
            add("Accuracy", "Scores with overall incremental R2 < 0.01 ('effect too weak' threshold)",
                fmt(int((d.estimate < 0.01).sum())), src, "facet = 全體, metric = inc_r2")
        else:
            d = E[(E.metric == m)]
            add("Accuracy", "Scores with overall AUC < 0.52 ('effect too weak' threshold)", fmt(int((d.estimate < 0.52).sum())), src,
                "facet = 全體, metric = auc")
    # 覆蓋率偏離最大的子群
    C = T.load_analysis("estimates", keep=lambda x: x[(x.metric == "cov90") & (x.facet_class.isin(["主要", "全體"]))])
    C = C[C.status == "可分析"].copy()
    if len(C):
        C["dev"] = (C.estimate - 0.90).abs()
        for setname, d in (("representative independent scores", C[[rep.get(t) == s for t, s in zip(C.trait, C.score)]]), ("all scores", C)):
            if not len(d):
                continue
            top = d.sort_values("dev", ascending=False).head(5)
            for k, (_, r) in enumerate(top.iterrows(), start=1):
                add("Calibration", f"90% PI coverage, largest |coverage - 0.90| among primary subgroups ({setname}) #{k}",
                    f"{fmt(r.estimate, 3)} (95% CI {fmt(r.ci_lo, 3)}–{fmt(r.ci_hi, 3)}): {T.TRAIT_SHORT[r.trait]} {r.score}, "
                    f"{T.facet_en(r.facet)} = {T.sub_en(r.subgroup)}", src, f"metric = cov90, facet class 主要/全體, status 可分析; {setname}")
            n_out = int(((d.estimate < 0.88) | (d.estimate > 0.92)).sum())
            add("Calibration", f"Primary-subgroup cells with point estimate of coverage outside 0.88–0.92 ({setname})",
                f"{n_out} of {len(d)}", src, "point estimates only (descriptive; judgments use simultaneous CIs)")
    O = T.load_analysis("estimates", keep=lambda x: x[(x.metric.isin(["oe", "cal_slope"])) & (x.facet_class.isin(["主要", "全體"]))])
    O = O[O.status == "可分析"]
    for m in ("oe", "cal_slope"):
        d = O[O.metric == m]
        if len(d):
            d = d.assign(dev=(d.estimate - 1).abs()).sort_values("dev", ascending=False)
            r = d.iloc[0]
            add("Calibration", f"{T.METRIC_EN[m]}: largest deviation from 1 among primary subgroups (all binary scores)",
                f"{fmt(r.estimate, 3)} (95% CI {fmt(r.ci_lo, 3)}–{fmt(r.ci_hi, 3)}): {T.TRAIT_SHORT[r.trait]} {r.score}, "
                f"{T.facet_en(r.facet)} = {T.sub_en(r.subgroup)}", src, f"metric = {m}, status 可分析")


def recal():
    for key, fname, sec in (("recal", "recal_compare_ALL.csv", "Recalibration"), ("gen", "gen_compare_ALL.csv", "Internal generalization")):
        p = os.path.join(T.SRC[key], fname)
        d = T.read_csv(p)
        if d is None:
            add(sec, "Summary", T.NYP, _src(p), "")
            continue
        d = d[~d["合成"].astype(str).str.lower().eq("true")] if "合成" in d.columns else d
        splits = sorted(d["切分"].unique()) if "切分" in d.columns else [None]
        for sp in splits:
            g = d if sp is None else d[d["切分"] == sp]
            tag = "" if sp is None else f" [{sp}]"
            for tt in ("quant", "binary"):
                h = g[(g["類型"] == tt) & (g["量"] == "D")]
                if not len(h):
                    continue
                for mth in ["B0", "B1", "B2", "R1", "R2"]:
                    x = h[h["比較"] == mth]
                    if len(x):
                        add(sec, f"{tt}{tag}: median D, {mth} (n scores)", f"{fmt(x['估計值'].median())} ({x['分數'].nunique()})", _src(p),
                            f"類型 = {tt}, 量 = D, 比較 = {mth}" + ("" if sp is None else f", 切分 = {sp}"))
                for cmp in ["B1 − B0", "B2 − B0", "R1 − B0", "R2 − B0", "R1 − B1", "R1 − B2", "R2 − B1", "R2 − B2"]:
                    x = h[h["比較"] == cmp]
                    if len(x):
                        better = int((x["CI上界"] < 0).sum())
                        worse = int((x["CI下界"] > 0).sum())
                        add(sec, f"{tt}{tag}: D({cmp.replace(' − ', ') - D(')}): n scores whose paired-difference 95% interval lies entirely below zero / "
                            f"entirely above zero / includes zero",
                            f"{better} / {worse} / {len(x) - better - worse} (of {len(x)})", _src(p),
                            f"類型 = {tt}, 量 = D, 比較 = {cmp}" + ("" if sp is None else f", 切分 = {sp}") +
                            "; secondary comparison: evaluation individuals resampled, predictions fixed")
                wd = g[(g["類型"] == tt) & (g["量"] == "平均區間寬度(全體)")]
                b0 = wd[wd["比較"] == "B0"].set_index("分數")["估計值"]
                for mth in ["B1", "B2", "R1", "R2"]:
                    x = wd[wd["比較"] == mth].set_index("分數")["估計值"]
                    rr = (x / b0.reindex(x.index)).dropna()
                    if len(rr):
                        add(sec, f"{tt}{tag}: mean overall interval width, {mth} / B0 ratio: median (min–max) over scores",
                            f"{fmt(rr.median())} ({fmt(rr.min())}–{fmt(rr.max())}); n = {len(rr)}", _src(p),
                            f"類型 = {tt}, 量 = 平均區間寬度(全體), 比較 = {mth} divided by B0 (point estimates)" + ("" if sp is None else f", 切分 = {sp}"))
                w = g[(g["類型"] == tt) & (g["量"] == "全距")]
                for mth in ["B0", "R1", "R2"]:
                    x = w[w["比較"] == mth]
                    if len(x):
                        add(sec, f"{tt}{tag}: median between-subgroup range, {mth}", fmt(x["估計值"].median()), _src(p),
                            f"類型 = {tt}, 量 = 全距, 比較 = {mth}" + ("" if sp is None else f", 切分 = {sp}"))
    p = os.path.join(T.SRC["gen"], "gen_subgroup_ALL.csv")
    d = T.read_csv_filtered(p, lambda x: x[(x["面向"] == "全體") & (x["方法"] == "B0") & x["指標"].isin(["cov", "oe"])])
    if d is not None and len(d):
        for (sp, m), g in d.groupby(["切分", "指標"]):
            add("Internal generalization", f"B0 overall {'90% coverage' if m == 'cov' else 'O/E'} in evaluation part [{sp}]: median (min–max) over scores",
                f"{fmt(g['估計值'].median(), 3)} ({fmt(g['估計值'].min(), 3)}–{fmt(g['估計值'].max(), 3)}); n = {g['分數'].nunique()}", _src(p),
                f"面向 = 全體, 方法 = B0, 指標 = {m}, 切分 = {sp}")


def tpmi_vs_independent():
    p = T.agg_path("source_comparison_9_5.csv")
    d = T.read_csv(p)
    if d is None:
        add("TPMI vs independent", "Source comparison", T.NYP, _src(p), "")
        return
    ov = d[d.facet == "全體"]
    for (c1, c2), g in ov.groupby(["cat_1", "cat_2"]):
        hi = int((g.lo > 0).sum())
        lo = int((g.hi < 0).sum())
        add("TPMI vs independent", f"Overall accuracy, {T.CAT_EN[c1]} minus {T.CAT_EN[c2]}: CI > 0 / CI < 0 / includes 0 (n traits); median difference",
            f"{hi} / {lo} / {len(g) - hi - lo} ({g.trait.nunique()}); median {fmt(g['diff'].median())}", _src(p),
            f"facet = 全體, cat_1 = {c1}, cat_2 = {c2}; quantity = {', '.join(sorted(g.quantity.unique()))}; sparse scores excluded upstream")
    rr = d[d.facet != "全體"]
    for (c1, c2), g in rr.groupby(["cat_1", "cat_2"]):
        hi = int((g.lo > 0).sum())
        lo = int((g.hi < 0).sum())
        add("TPMI vs independent", f"Relative range RR, {T.CAT_EN[c1]} minus {T.CAT_EN[c2]}: CI > 0 / CI < 0 / includes 0 (trait x facet)",
            f"{hi} / {lo} / {len(g) - hi - lo}", _src(p), f"facet in primary facets, cat_1 = {c1}, cat_2 = {c2}")
    p2 = T.agg_path("h1b_genetic_distance_vs_context.csv")
    h = T.read_csv(p2)
    if h is not None and len(h):
        hi = int((h.lo > 0).sum())
        lo = int((h.hi < 0).sum())
        add("TPMI vs independent", "H1b: RR(genetic-distance quartiles) compared with RR(age, sex or education): smaller (CI of the difference "
            "entirely below 0) / larger (entirely above 0) / indistinguishable (CI includes 0); total comparisons",
            f"{lo} / {hi} / {len(h) - hi - lo}; {len(h)}", _src(p2), "all rows (score x context facet x metric)")


def dual_and_match():
    p = os.path.join(T.SRC["dual"], "score_summary.csv")
    d = T.read_csv(p)
    if d is not None:
        ok = d[d.status == "ok"]
        add("Dual array", "Scores analyzed / too few usable variants", f"{len(ok)} / {int((d.status == '位點不足,未分析').sum())}", _src(p), "status")
        if len(ok):
            for c, lab in (("corr", "Pearson correlation"), ("top10_agree_prop", "Top-10% agreement"), ("wprop_usable", "Usable |w|-weighted proportion"),
                           ("sd_ratio_TWB2_over_TWB1", "SD ratio TWB2/TWB1")):
                add("Dual array", f"{lab}: median (min–max) over analyzed scores",
                    f"{fmt(ok[c].median())} ({fmt(ok[c].min())}–{fmt(ok[c].max())})", _src(p), "status = ok")
            add("Dual array", "Persons in comparison", T.count_str(ok.n_people.iloc[0]), _src(p), "n_people (status = ok)")
    p = os.path.join(T.SRC["dual"], "genotype_concordance.csv")
    g = T.read_csv(p)
    if g is not None:
        r = g[g["項目"].astype(str).str.contains("一致率")]
        if len(r):
            add("Dual array", "Genotype concordance at common positions (non-missing pairs)", fmt(float(r["值"].iloc[0]), 5), _src(p), "項目 contains 一致率")
    p = os.path.join(T.SRC["scoring"], "match_report.csv")
    m = T.read_csv(p)
    if m is not None:
        for ch, g in m.groupby("chip"):
            lo, hi = g.loc[g.wprop_S.idxmin()], g.loc[g.wprop_S.idxmax()]
            add("Match rate", f"{ch}: |weight|-weighted proportion in S, median / min (score) / max (score)",
                f"{fmt(g.wprop_S.median())} / {fmt(lo.wprop_S)} ({lo.pgs_id}) / {fmt(hi.wprop_S)} ({hi.pgs_id})", _src(p), f"chip = {ch}")
        add("Match rate", "Scores flagged low match rate (<50% weighted in S)", fmt(m[m.low_match_flag.notna()].pgs_id.nunique()), _src(p),
            "low_match_flag not empty (either array)")


SENS_METRICS = ["inc_r2", "auc", "cov90", "oe", "cal_slope"]
TOL = {"cov90": (0.88, 0.92), "oe": (0.90, 1.10), "cal_slope": (0.90, 1.10)}


def _where(r):
    return f"{T.TRAIT_SHORT.get(r.trait, r.trait)} {r.score}, {T.facet_en(r.facet)} = {T.sub_en(r.subgroup)}"


def sensitivity():
    import tables_supp as TS
    sd = T.SRC["sens"]
    p = os.path.join(sd, "summary_vs_main.csv")
    keepf = set(["全體"] + T.PRIMARY_FACETS)
    cols = ["variant", "sec", "trait", "score", "facet", "subgroup", "metric", "var_est", "var_lo", "var_hi", "var_status",
            "main_est", "main_lo", "main_hi", "main_status", "diff_var_minus_main"]
    S = T.read_csv_filtered(p, lambda x: x[x.metric.isin(SENS_METRICS) & x.facet.isin(keepf)], usecols=cols)
    if S is None or not len(S):
        add("Sensitivity", "summary_vs_main.csv", T.NYP, _src(p), "")
        return
    n0 = len(S)
    S = S.drop_duplicates()
    add("Sensitivity", "Exact duplicate rows in summary_vs_main.csv (dropped before all calculations below)", fmt(n0 - len(S)), _src(p),
        "metrics inc_r2/auc/cov90/oe/cal_slope; overall + primary facets")
    na = T.read_csv(os.path.join(sd, "not_applicable.csv"))
    ok = S[(S.var_status == "可分析") & (S.main_status == "可分析")].copy()
    src = _src(p)
    for v in sorted(S.variant.unique()):
        g = ok[ok.variant == v]
        lab = f"{v} ({TS.SENS_DESC_EN.get(v, v)})"
        n_na = int((na.variant == v).sum()) if na is not None else 0
        add("Sensitivity", f"{lab}: scores with results / not applicable", f"{S[S.variant == v].score.nunique()} / {n_na}", src,
            f"variant = {v}; not applicable from not_applicable.csv")
        for m, en in (("inc_r2", "E1"), ("auc", "E3")):
            o = g[(g.facet == "全體") & (g.metric == m)]
            if len(o):
                lo_r, hi_r = o.loc[o.diff_var_minus_main.idxmin()], o.loc[o.diff_var_minus_main.idxmax()]
                outside = int(((o.var_est < o.main_lo) | (o.var_est > o.main_hi)).sum())
                add("Sensitivity", f"{lab}: overall {en} variant - main, n / median / min (score) / max (score)",
                    f"{len(o)} / {fmt(o.diff_var_minus_main.median(), 5)} / {fmt(lo_r.diff_var_minus_main, 5)} ({lo_r.score}) / "
                    f"{fmt(hi_r.diff_var_minus_main, 5)} ({hi_r.score})", src, f"variant = {v}, facet = 全體, metric = {m}")
                add("Sensitivity", f"{lab}: overall {en}, variant point estimate outside main 95% CI (n scores)", f"{outside} of {len(o)}",
                    src, "descriptive; not a test")
        pr = g[g.facet != "全體"]
        for m in SENS_METRICS:
            x = pr[pr.metric == m]
            if not len(x):
                continue
            r = x.loc[x.diff_var_minus_main.abs().idxmax()]
            add("Sensitivity", f"{lab}: primary subgroups, {T.METRIC_EN[m]}: max |variant - main| (where)",
                f"{fmt(r.diff_var_minus_main, 4)} (variant {fmt(r.var_est, 4)}, main {fmt(r.main_est, 4)}; {_where(r)})", src,
                f"variant = {v}, metric = {m}, primary facets, both analyzable")
            if m in TOL:
                a, b = TOL[m]
                vo = (x.var_est < a) | (x.var_est > b)
                mo = (x.main_est < a) | (x.main_est > b)
                add("Sensitivity", f"{lab}: primary-subgroup cells with point estimate outside {a:.2f}–{b:.2f}, {T.METRIC_EN[m]}: "
                    f"variant / main (paired cells); inside->outside / outside->inside",
                    f"{int(vo.sum())} / {int(mo.sum())} (of {len(x)}); {int((vo & ~mo).sum())} / {int((~vo & mo).sum())}", src,
                    f"variant = {v}, metric = {m}; point estimates only (the formal rule uses simultaneous CIs)")
    # 子群型態的方向是否改變(描述性):每個 分數 × 主要面向,最高與最低子群是否與主分析相同(E1、E3;E2 用 |覆蓋率 − 0.90|)
    rp = T.read_csv(T.agg_path("inference_judgments_representative.csv"))
    rep = dict(rp[["trait", "score"]].drop_duplicates().values) if rp is not None else {}
    pr_all = ok[ok.facet != "全體"].copy()
    pr_all["dev_v"] = np.where(pr_all.metric == "cov90", (pr_all.var_est - 0.9).abs(), pr_all.var_est)
    pr_all["dev_m"] = np.where(pr_all.metric == "cov90", (pr_all.main_est - 0.9).abs(), pr_all.main_est)
    for v in sorted(pr_all.variant.unique()):
        if v in ("main", "boot2000", "fold_alt"):
            continue
        for m in ("inc_r2", "auc", "cov90"):
            g = pr_all[(pr_all.variant == v) & (pr_all.metric == m)]
            if not len(g):
                continue
            chg, tot, ex = 0, 0, []
            for (t, sc, f), h in g.groupby(["trait", "score", "facet"]):
                if len(h) < 2:
                    continue
                tot += 1
                top_v, top_m = h.loc[h.dev_v.idxmax(), "subgroup"], h.loc[h.dev_m.idxmax(), "subgroup"]
                low_v, low_m = h.loc[h.dev_v.idxmin(), "subgroup"], h.loc[h.dev_m.idxmin(), "subgroup"]
                if top_v != top_m or low_v != low_m:
                    chg += 1
                    if rep.get(t) == sc and len(ex) < 8:
                        ex.append(f"{T.TRAIT_SHORT.get(t, t)} {sc} {T.facet_en(f)}: max {T.sub_en(top_m)}->{T.sub_en(top_v)}, "
                                  f"min {T.sub_en(low_m)}->{T.sub_en(low_v)}")
            what = "|coverage - 0.90|" if m == "cov90" else T.METRIC_EN[m]
            add("Sensitivity (pattern)", f"{v}: {what}, score x primary facet where the highest or lowest subgroup differs from main",
                f"{chg} of {tot}" + (f"; representative-score examples: {' | '.join(ex)}" if ex else ""), src,
                f"variant = {v}, metric = {m}; point estimates (descriptive, not the pre-specified rule)")
    # 10.2 成對比較
    p2 = os.path.join(sd, "pairs_10_2.csv")
    pr = T.read_csv_filtered(p2, lambda x: x[(x.facet == "全體") & x.metric.isin(["inc_r2", "auc"])])
    if pr is not None and len(pr):
        pr = pr.drop_duplicates()
        for (pair, m), g in pr.groupby(["pair", "metric"]):
            pos, neg = int((g.lo > 0).sum()), int((g.hi < 0).sum())
            a_, b_ = pair.split("-")[0], pair.split("-")[1]
            add("Sensitivity", f"10.2 {pair} ({g.sec.iloc[0]}): overall {'E1' if m == 'inc_r2' else 'E3'} difference (A - B) CI > 0 / CI < 0 / "
                f"includes 0 (n scores); median difference", f"{pos} / {neg} / {len(g) - pos - neg} ({len(g)}); median {fmt(g.diff_a_minus_b.median(), 5)}",
                _src(p2), f"pair = {pair} (A = {a_}, B = {b_}), facet = 全體, metric = {m}")
    # 10.7
    p3 = os.path.join(sd, "fold_alt_E2_E4.csv")
    fa = T.read_csv(p3)
    if fa is not None and len(fa):
        fa = fa.drop_duplicates()
        for m, g in fa[fa.var_status.eq("可分析") & fa.main_status.eq("可分析")].groupby("metric"):
            r = g.loc[g.diff_var_minus_main.abs().idxmax()]
            add("Sensitivity", f"10.7 alternative folds: {T.METRIC_EN.get(m, m)} max |variant - main| (where); median |difference|",
                f"{fmt(r.diff_var_minus_main, 5)} ({_where(r)}); median {fmt(g.diff_var_minus_main.abs().median(), 6)}", _src(p3),
                f"metric = {m}, all facets")
    p4 = os.path.join(sd, "boot1000_vs_2000.csv")
    bt = T.read_csv(p4)
    if bt is not None and len(bt):
        bt = bt.drop_duplicates()
        w = bt.width_ratio_2000_over_1000
        add("Sensitivity", "10.7 bootstrap: CI width ratio 2,000/1,000 replicates, median (min–max); n cells; n scores",
            f"{fmt(w.median())} ({fmt(w.min())}–{fmt(w.max())}); {len(bt)}; {bt.score.nunique()}", _src(p4), "all metrics and subgroups")
        for m in ("inc_r2", "auc", "cov90", "oe", "cal_slope"):
            x = bt[bt.metric == m].width_ratio_2000_over_1000
            if len(x):
                add("Sensitivity", f"10.7 bootstrap: width ratio 2,000/1,000, {T.METRIC_EN[m]}: median (min–max)",
                    f"{fmt(x.median())} ({fmt(x.min())}–{fmt(x.max())})", _src(p4), f"metric = {m}")


def posthoc():
    import tables_supp as TS
    d = T.posthoc_cells()
    src = f"{_src(T.agg_path('posthoc_covariates_only_calibration.csv'))} + estimates.csv (representative scores, primary subgroups)"
    if not len(d):
        add("Post hoc", "Covariates-only versus M0", T.NYP, src, "")
    for m, tf, lab in (("cov90", lambda v: v - 0.90, "coverage - 0.90"), ("oe", np.log, "log(O/E)"), ("oe", lambda v: v - 1.0, "O/E - 1"),
                       ("cal_slope", lambda v: v - 1.0, "calibration slope - 1")):
        g = d[d.m == m] if len(d) else pd.DataFrame()
        if not len(g):
            continue
        a, b = tf(g.M0.astype(float)), tf(g.covariates_only.astype(float))
        add("Post hoc", f"POST HOC {lab}: subgroup cells (trait x primary subgroup)", fmt(len(g)), src, "both models analyzable; recomputed here")
        add("Post hoc", f"POST HOC {lab}: Pearson r between M0 and covariates-only deviations", fmt(np.corrcoef(a, b)[0, 1], 3), src, "")
        add("Post hoc", f"POST HOC {lab}: mean |deviation| M0 / covariates-only", f"{fmt(a.abs().mean())} / {fmt(b.abs().mean())}", src, "")
        if m in ("cov90", "cal_slope"):
            tol = 0.02 if m == "cov90" else 0.10
            ao, bo = (a.abs() > tol), (b.abs() > tol)
            add("Post hoc", f"POST HOC {lab}: cells outside tolerance (point estimate): M0 / covariates-only / both",
                f"{int(ao.sum())} / {int(bo.sum())} / {int((ao & bo).sum())}", src, f"|deviation| > {tol}")
    # 與上游摘要核對
    ps = T.read_csv(T.agg_path("posthoc_covariates_only_vs_m0_summary.csv"))
    if ps is not None:
        for r in ps[(ps.scope == "代表分數") & (ps.cells != "全體")].itertuples():
            add("Post hoc", f"POST HOC upstream summary ({r.metric}, representative, primary subgroups): cells / r / mean |dev| M0 / covariates-only",
                f"{r.n_cells} / {fmt(r.corr, 3)} / {fmt(r.mean_abs_dev_m0)} / {fmt(r.mean_abs_dev_cov_only)}",
                _src(T.agg_path("posthoc_covariates_only_vs_m0_summary.csv")), "as reported upstream (cross-check of the recomputation above)")
    # 替代中心化
    p = T.agg_path("posthoc_e4_e2_judgment_alt_centering_summary.csv")
    sm = T.read_csv(p)
    if sm is not None:
        for r in sm.itertuples():
            add("Post hoc", f"POST HOC alternative centring [{'representative' if r.scope == '代表分數' else 'all scores'}] "
                f"{T.ENDPOINT_EN.get(r.endpoint, r.endpoint)}, {str(r.alternative).split(':')[0].replace('偏誤校正', 'bias-corrected').replace('(iii) mean(θ*)', '(iii) bootstrap mean')}: changed / cells",
                f"{r.n_changed} / {r.n_cells}" + (f"; {TS._judge_changes_en(r.changes)}" if isinstance(r.changes, str) else ""), _src(p),
                f"scope = {r.scope}, endpoint = {r.endpoint}, alternative = {r.alternative}")
    # 校準斜率 bootstrap 偏移
    p = T.agg_path("posthoc_cal_slope_bootstrap_shift.csv")
    b = T.read_csv(p)
    if b is not None:
        o = b[b.facet == "全體"]
        sub = b[b.facet != "全體"]
        add("Post hoc", "POST HOC calibration slope: overall point estimates outside their percentile 95% CI (n of binary scores); shift/SD median (min–max)",
            f"{int(o.point_outside_pct_ci.sum())} of {len(o)}; {fmt(o.shift_over_sd.median(), 2)} ({fmt(o.shift_over_sd.min(), 2)} to {fmt(o.shift_over_sd.max(), 2)})",
            _src(p), "facet = 全體")
        add("Post hoc", "POST HOC calibration slope: subgroup point estimates outside their percentile 95% CI", f"{int(sub.point_outside_pct_ci.sum())} of {len(sub)}",
            _src(p), "facet != 全體")
    p = T.agg_path("posthoc_cal_slope_shift_fixed_m0.csv")
    f = T.read_csv(p)
    if f is not None:
        for r in f.itertuples():
            add("Post hoc", f"POST HOC calibration slope shift, {T.TRAIT_SHORT.get(r.trait, r.trait)} {r.score}, "
                f"{'M0 refitted' if '重擬合' in r.scheme else 'M0 fixed'}: shift / SD (shift in SD units); point outside percentile CI",
                f"{fmt(r.shift, 5)} / {fmt(r.boot_sd, 5)} ({fmt(r.shift_over_sd, 2)} SD); {'yes' if r.point_outside_pct_ci else 'no'}",
                _src(p), f"scheme = {r.scheme}, nboot = {r.nboot}")
    # 親屬配對涵蓋
    p = T.agg_path("posthoc_kin_pairs_coverage.csv")
    k = T.read_csv(p)
    if k is not None:
        kv = dict(zip(k["item"], k["value"]))
        for key, lab in (("涵蓋率", "coverage of officially listed relatives by the pair file"),
                         ("未涵蓋者(當成各自獨立的群集)", "relatives not covered (treated as singletons)"),
                         ("官方 kinship 列為親屬者(in_unrelated = False)", "persons listed as relatives (official kinship)"),
                         ("群集數", "family clusters"), ("最大群集人數", "largest cluster size")):
            if key in kv:
                add("Post hoc", f"POST HOC kinship sensitivity: {lab}", kv[key], _src(p), f"item = {key}")
    # 執行清單對帳
    p = os.path.join(T.SRC["sens"], "execution_reconciliation.csv")
    r = T.read_csv(p)
    if r is not None:
        for it in r.itertuples():
            add("Sensitivity execution", str(it.item), "" if pd.isna(it.count) else fmt(int(float(it.count))), _src(p), "")
    p = os.path.join(T.SRC["sens"], "posthoc_dedup_check.csv")
    dd = T.read_csv(p)
    if dd is not None:
        for it in dd.itertuples():
            add("Sensitivity execution", f"Upstream de-duplication, {it.file}: rows before / unique / rows now", f"{it.rows_before} / {it.unique_before} / {it.rows_after}",
                _src(p), str(it.note) if isinstance(it.note, str) else "")
    for fn in ("summary_vs_main.csv", "fold_alt_E2_E4.csv", "boot1000_vs_2000.csv", "match_rate_vs_accuracy.csv", "pairs_10_2.csv"):
        pp = os.path.join(T.SRC["sens"], fn)
        n_all = n_uni = 0
        try:
            for ch in pd.read_csv(pp, chunksize=200_000, low_memory=False):
                n_all += len(ch)
            dfu = T.read_csv_filtered(pp, lambda x: x)
            n_uni = len(dfu.drop_duplicates()) if dfu is not None else 0
            del dfu
        except Exception as e:  # noqa: BLE001
            n_all, n_uni = repr(e), ""
        add("Sensitivity execution", f"Downstream check, {fn}: rows read / rows after drop_duplicates", f"{n_all} / {n_uni}", _src(pp),
            "equal counts = no duplicate rows reach the tables")


def diagnostic():
    pa, ps_ = T.agg_path("inference_diag4_diag_random4_all.csv"), T.agg_path("inference_diag4_diag_random4_summary.csv")
    da, ds = T.read_csv(pa), T.read_csv(ps_)
    if da is None:
        add("Diagnostic", "Random four-group diagnostic", T.NYP, _src(pa), "")
        return
    add("Diagnostic", "Score x endpoint-metric runs / scores", f"{len(da)} / {da.score.nunique()}", _src(pa), "all rows")
    fl = da[da.reject_rate_5pct > 0.075]
    add("Diagnostic", "Runs with rejection rate > 7.5% at nominal 5% (which)",
        f"{len(fl)}: " + "; ".join(f"{T.TRAIT_SHORT.get(r.trait, r.trait)} {r.score} {r.metric} {r.reject_rate_5pct:.3f}" for r in fl.itertuples()),
        _src(pa), "reject_rate_5pct > 0.075 (computed; also equals flag_liberal = True: "
        f"{int(da.flag_liberal.astype(str).str.lower().eq('true').sum())})")
    if ds is not None:
        for r in ds.itertuples():
            add("Diagnostic", f"{r.ttype} {r.endpoint_class}: runs / mean rejection rate / max rejection rate",
                f"{r.n_runs} / {fmt(r.mean_reject, 4)} / {fmt(r.max_reject, 3)}" + (f"; note: {r.liberal_note}" if isinstance(r.liberal_note, str) and r.liberal_note else ""),
                _src(ps_), f"ttype = {r.ttype}, endpoint_class = {r.endpoint_class}")
    add("Diagnostic", "Binomial SE of a rejection rate of 5% with 200 splits", fmt(float(np.sqrt(0.05 * 0.95 / 200)), 4), "computed", "sqrt(0.05 x 0.95 / 200)")


def write_key_numbers():
    ROWS.clear()
    for f in (population, scores, families, judgments, overall_accuracy, recal, tpmi_vs_independent, dual_and_match, sensitivity, posthoc, diagnostic):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            add(f.__name__, "ERROR while computing", repr(e), "", "")
    d = pd.DataFrame(ROWS)
    d.to_csv(os.path.join(T.OUT, "key_numbers.csv"), index=False, encoding="utf-8-sig")
    L = ["# Key numbers(程式自結果檔計算;勿手改)\n", f"- 產生時間:{T.now()};產生程式:`02_程式/08_tables_figures/key_numbers.py`"
         "(`make_all.py` 的 keynumbers 項)。同內容的 CSV:`key_numbers.csv`。",
         "- 每一列註明來源檔與篩選條件。人數 1–9 一律為 `<10`。CI 皆為來源檔中的 95% 區間。\n"]
    for sec, g in d.groupby("section", sort=False):
        L.append(f"## {sec}\n")
        L.append("| Item | Value | Source | Filter |")
        L.append("|---|---|---|---|")
        for _, r in g.iterrows():
            L.append(f"| {r['item']} | {r['value']} | `{r['source']}` | {r['filter']} |")
        L.append("")
    with open(os.path.join(T.OUT, "key_numbers.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    return d
