#!/usr/bin/env python3
"""主文表 1–4(分析計畫第 11 節)。每張表一個函式;只讀彙總結果檔。"""
import os
import re

import numpy as np
import pandas as pd

import tf_common as T

MATCH_EN = {"相符": "Concordant", "近似": "Approximate", "不符": "Discordant"}


def _gwas_n(s):
    """prs_selected.csv 的 gwas_n 欄:開頭的整數(TPMI 為 PheWeb 數字);其餘原樣保留於備註欄。"""
    if not isinstance(s, str):
        return "" if pd.isna(s) else str(int(s)) if float(s).is_integer() else str(s)
    m = re.match(r"^\s*([0-9][0-9,]*)", s)
    return m.group(1).replace(",", "") if m else ""


def _match_wide():
    m = T.read_csv(os.path.join(T.SRC["scoring"], "match_report.csv"))
    if m is None:
        return pd.DataFrame(columns=["pgs_id"])
    out = None
    for chip, g in m.groupby("chip"):
        g = g.set_index("pgs_id")
        w = pd.DataFrame({
            f"{chip}: variants in scoring set S, n": g.n_S,
            f"{chip}: proportion of file variants in S": g.prop_S.round(4),
            f"{chip}: |weight|-weighted proportion in S": g.wprop_S.round(4),
            f"{chip}: matched to imputed data (|weight|-weighted)": g.wprop_matched.round(4),
        })
        out = w if out is None else out.join(w, how="outer")
    low = m.groupby("pgs_id").low_match_flag.apply(lambda s: "Low match rate (<50% |weight|-weighted in S)"
                                                   if s.notna().any() else "")
    out = out.join(low.rename("match_flag"))
    return out.reset_index()


def table1():
    M = T.master()
    src = [T.C.SELECTED, os.path.join(T.SRC["prs_survey"], "overlap_evidence_selected.csv"),
           os.path.join(T.SRC["scores_check"], "score_file_check.csv"),
           os.path.join(T.SRC["scores_check"], "phenotype_mapping.csv"),
           os.path.join(T.SRC["scoring"], "match_report.csv")]
    ov = T.read_csv(src[1])
    sf = T.read_csv(src[2])
    pm = T.read_csv(src[3])
    mw = _match_wide()
    d = M.copy()
    if ov is not None:
        ov = ov.drop_duplicates("pgs_id")[["pgs_id", "gwas_stage_status", "tuning_stage_status", "final_stage_status",
                                           "other_taiwan_cohorts"]]
        d = d.merge(ov, on="pgs_id", how="left")
    if sf is not None:
        d = d.merge(sf[["pgs_id_selected", "variants_number", "n_rows"]].rename(columns={"pgs_id_selected": "pgs_id"}),
                    on="pgs_id", how="left")
    if pm is not None:
        d = d.merge(pm[["pgs_id", "suggested_match"]], on="pgs_id", how="left")
    d = d.merge(mw, on="pgs_id", how="left")
    rows = []
    for _, r in d.iterrows():
        notes = []
        if r.category == "a":
            stages = ["Not applicable (TPMI; see note)"] * 3
            notes.append(T.TPMI_NOTE)
            if "PRSmix" in str(r.method):
                notes.append("PRSmix+ (multi-trait method) retained because it is the TPMI authors' designated method")
            notes.append("GWAS N from TPMI PheWeb (not checked against the GWAS subset in the original paper)")
        else:
            stages = [T.STAGE_EN.get(r.get(c), r.get(c) if isinstance(r.get(c), str) else "Not recorded")
                      for c in ("gwas_stage_status", "tuning_stage_status", "final_stage_status")]
        if "PRS-CSx" in str(r.method) and r.category == "b":
            notes.append("East Asian weights from PRS-CSx joint estimation with other-ancestry GWAS; "
                         "overlap check covers all GWAS used")
        if r.sparse_flag:
            notes.append("Sparse score (<50,000 variants); excluded from source-category comparison (9.5)")
        if isinstance(r.get("match_flag"), str) and r.match_flag:
            notes.append(r.match_flag)
        rows.append({
            "Trait": r.trait_en, "Trait (Chinese)": r.trait_zh, "Trait type": "Quantitative" if r.ttype == "quant" else "Binary",
            "Source category": r.cat_label, "PGS ID": r.pgs_id, "PGS name": r.pgs_name, "Publication": r.publication,
            "DOI": r.doi, "Method": r.method, "Development ancestry": r.gwas_ancestry,
            "GWAS N": _gwas_n(r.gwas_n), "GWAS N (source text)": r.gwas_n,
            "Variants in scoring file": r.get("variants_number"),
            "Sparse": "Yes" if r.sparse_flag else "No",
            "Independent score (confirmatory)": "Yes" if r.independent else "No (TPMI)",
            "Overlap check: GWAS stage": stages[0], "Overlap check: tuning stage": stages[1],
            "Overlap check: final-combination stage": stages[2],
            "Other Taiwanese cohorts in source GWAS (residual risk)": r.get("other_taiwan_cohorts") if r.category != "a" else "",
            "Phenotype concordance (Table S3)": MATCH_EN.get(r.get("suggested_match"), r.get("suggested_match")),
            **{c: r.get(c) for c in mw.columns if c not in ("pgs_id", "match_flag")},
            "Notes": "; ".join(notes),
        })
    df = pd.DataFrame(rows)
    T.write_table("Table 1", "table1_traits_and_prs", df,
                  "Traits and polygenic scores: source, method, stage-wise overlap check and TWB match rate",
                  [T.rel(p) for p in src], "tables_main.table1",
                  note="Overlap stages for (b)/(c) scores from overlap_evidence_selected.csv; TPMI scores carry the "
                       "non-confirmatory note. Match rates per array from match_report.csv (main variant set S).",
                  order=1)
    return df


def table2():
    s0 = T.SRC["step0"]
    src = [os.path.join(s0, "table2_descriptives.csv"), os.path.join(s0, "frozen_counts.csv"),
           os.path.join(s0, "phenotype_definitions.csv")]
    t2 = T.read_csv(src[0])
    fc = T.read_csv_filtered(src[1], lambda x: x[(x["資料角色"] == "all") & (x["面向"] == "全體")])
    pdef = T.read_csv(src[2])
    # 2a:母群與子群
    a = pd.DataFrame({
        "Facet class": t2["面向類別"].map(T.FACET_CLASS_EN), "Facet": t2["面向"].map(T.facet_en),
        "Subgroup": t2["子群"].map(T.sub_en), "N": t2["人數"],
        "Age, mean (SD)": [f"{m:.2f} ({s:.2f})" if pd.notna(m) else "" for m, s in zip(t2["年齡平均"], t2["年齡標準差"])],
        "Female, proportion": t2["女性比例"],
    })
    T.write_table("Table 2a", "table2a_population", a,
                  "Analysis population and subgroups: size and characteristics",
                  [T.rel(src[0])], "tables_main.table2", count_cols=["N"], order=2.1)
    # 2b:各性狀
    prim = t2[t2["面向類別"].isin(["全體", "主要"])].reset_index(drop=True)
    rows = []
    for t in T.trait_list():
        tt = T.ttype_of(t)
        zh = T.TRAIT_ZH[t]
        f = fc[fc.trait == t] if fc is not None else pd.DataFrame()
        rec = {"Trait": T.TRAIT_EN[t], "Trait (Chinese)": zh, "Trait type": "Quantitative" if tt == "quant" else "Binary",
               "Transformation in analysis": "",
               "Determinable N (analysis population)": f["可判定人數"].iloc[0] if len(f) else "",
               "Cases": f["病例數"].iloc[0] if (len(f) and tt == "binary") else "",
               "Controls": f["對照數"].iloc[0] if (len(f) and tt == "binary") else ""}
        if pdef is not None and (pdef.trait == t).any():
            tr = pdef.loc[pdef.trait == t, "轉換"].iloc[0]
            rec["Transformation in analysis"] = ("Natural log (summaries below on original scale)" if isinstance(tr, str) and "自然對數" in tr
                                                 else ("None" if tr == "無" else tr))
        for _, r in prim.iterrows():
            lab = "Overall" if r["面向"] == "全體" else f"{T.facet_en(r['面向'])}: {T.sub_en(r['子群'])}"
            if tt == "quant":
                m, s = r.get(f"{zh} 平均"), r.get(f"{zh} 標準差")
                rec[f"{lab}, mean (SD)"] = f"{float(m):.3f} ({float(s):.3f})" if pd.notna(m) and str(m) != "" else ""
            else:
                rec[f"{lab}, case proportion"] = r.get(f"{zh} 病例比例", "")
        rows.append(rec)
    b = pd.DataFrame(rows)
    T.write_table("Table 2b", "table2b_traits", b,
                  "Determinable sample size, cases and phenotype summaries by trait and primary subgroup",
                  [T.rel(p) for p in src], "tables_main.table2",
                  note="Quantitative columns: mean (SD); binary columns: case proportion (role 'all' of the frozen table). "
                       "Full counts by subgroup and data role: Table S6.",
                  count_cols=["Determinable N (analysis population)", "Cases", "Controls"], order=2.2)
    return a, b


def _overall(est):
    o = est[est.facet == "全體"].copy()
    return {(r.trait, r.score, r.metric): r for r in o.itertuples(index=False)}


def table3():
    M = T.master()
    idx = T.analysis_index()
    est = T.load_analysis("estimates", keep=lambda x: x[x.facet == "全體"])
    ov = _overall(est) if len(est) else {}
    cols_q = [("inc_r2", "Incremental R2 (E1)"), ("beta_prs", "PRS_z coefficient per SD (trait units)"),
              ("cov90", "90% PI coverage (E2)"), ("mean_bias", "Mean bias (observed - predicted)")]
    cols_b = [("auc", "AUC (E3)"), ("or_per_sd", "OR per SD"), ("r2_l_kall", "Liability R2 (scenario ii)"),
              ("oe", "O/E (E4)"), ("cal_slope", "Calibration slope (E4)")]
    rows = []
    for _, r in M.iterrows():
        info = idx[(r.trait_key, r.pgs_id)]
        rec = {"Trait": r.trait_en, "Trait (Chinese)": r.trait_zh,
               "Trait type": "Quantitative" if r.ttype == "quant" else "Binary",
               "Source category": r.cat_label, "PGS ID": r.pgs_id,
               "Independent score": "Yes" if r.independent else "No (TPMI)", "Sparse": "Yes" if r.sparse_flag else "No"}
        done = info["status"] == "complete"
        key0 = "inc_r2" if r.ttype == "quant" else "auc"
        e0 = ov.get((r.trait_key, r.pgs_id, key0))
        rec["N"] = e0.n if (done and e0 is not None) else ""
        rec["Cases"] = e0.cases if (done and e0 is not None and r.ttype == "binary") else ""
        for m, lab in cols_q + cols_b + [("prs_cal_slope", "PRS calibration slope")]:
            applicable = (m == "prs_cal_slope") or ((m, lab) in cols_q and r.ttype == "quant") or \
                         ((m, lab) in cols_b and r.ttype == "binary")
            if not applicable:
                rec[lab] = "-"
                continue
            if not done:
                rec[lab] = T.NYP
                continue
            e = ov.get((r.trait_key, r.pgs_id, m))
            if e is None:
                rec[lab] = "Not in result file"
            elif e.status != "可分析":
                rec[lab] = T.status_en(e.status) + (f" ({e.reason})" if isinstance(e.reason, str) else "")
            else:
                rec[lab] = T.fci(e.estimate, e.ci_lo, e.ci_hi, T.DEC[m])
        rec["Result status"] = "Available" if done else f"{T.NYP} ({info['note']})"
        rec["Score file version (analysis meta)"] = info["tag"] or ""
        rec["Notes"] = T.TPMI_NOTE if r.category == "a" else ""
        rows.append(rec)
    df = pd.DataFrame(rows)
    T.write_table("Table 3", "table3_overall_accuracy_calibration", df,
                  "Overall accuracy and calibration for each trait x PRS (estimate and 95% bootstrap CI)",
                  ["03_中間結果/analysis/<trait>__<PGS>__estimates.csv (facet 全體)",
                   "03_中間結果/analysis/<trait>__<PGS>__meta.json"], "tables_main.table3",
                  note="'-' = metric not applicable to this trait type. 'Not yet produced' = main-analysis result file "
                       "absent or being rewritten; no value is filled in. Full results: Tables S7 (accuracy) and S8 (calibration).",
                  count_cols=["N", "Cases"], order=3)
    return df


def table4():
    src = [T.agg_path("inference_family_tests.csv"), T.agg_path("inference_family_summary.csv"),
           T.agg_path("inference_judgments_representative.csv"), T.agg_path("inference_judgment_counts.csv")]
    ft = T.read_csv(src[0])
    fs = T.read_csv(src[1])
    jr = T.read_csv(src[2])
    jc = T.read_csv(src[3])
    out = []
    # 4a:族 × 端點的檢定數與 Holm 顯著數
    rows = []
    if ft is not None:
        f = ft[ft.family.isin(["A_獨立", "B_獨立", "A_TPMI", "B_TPMI"])]
        for (fam, met), g in f.groupby(["family", "metric"]):
            rows.append({"Family": T.FAMILY_EN.get(fam, fam), "Endpoint metric": T.METRIC_EN.get(met, met),
                         "Tests": len(g), "Untestable (p = 1)": int(g.test_status.astype(str).str.startswith("無法").sum()),
                         "Holm-significant (family-wise 5%)": int(g.holm_sig.sum()),
                         "BH q < 0.05 (reference only)": int((g.q_bh < 0.05).sum()),
                         "Expected tests, scores with results (frozen table)": "", "Expected tests, all 69 scores (frozen table)": ""})
    if fs is not None:
        for _, r in fs.iterrows():
            rows.append({"Family": T.FAMILY_EN.get(r.family, r.family), "Endpoint metric": "All endpoints in family",
                         "Tests": r.n_tests, "Untestable (p = 1)": r.n_untestable,
                         "Holm-significant (family-wise 5%)": r.n_holm_sig, "BH q < 0.05 (reference only)": "",
                         "Expected tests, scores with results (frozen table)": r.get("expected_from_frozen_for_present_scores", ""),
                         "Expected tests, all 69 scores (frozen table)": r.get("expected_from_frozen_all_69_scores", "")})
    a = pd.DataFrame(rows)
    if a.empty:
        a = pd.DataFrame([{"Family": T.NYP}])
    T.write_table("Table 4a", "table4a_family_tests", a,
                  "Confirmatory heterogeneity tests by family and endpoint: number of tests and Holm-significant results",
                  [T.rel(src[0]), T.rel(src[1])], "tables_main.table4",
                  note="Families per plan 9.3; TPMI families are non-confirmatory. Counts reflect result files present when "
                       "aggregate_inference.py was last run.", order=4.1)
    out.append(a)
    # 4b:判讀規則(代表分數)各類計數,依端點 × 面向
    rows = []
    M = T.master()
    if jr is not None:
        jr = jr.copy()
        jr["ttype"] = jr.trait.map(lambda t: T.ttype_of(t))
        nyp = jr[jr.judgment == "結果檔不存在"]
        ok = jr[jr.judgment != "結果檔不存在"]
        n_rep = jr.groupby("ttype").trait.nunique()
        eps = {"quant": ["E1 增量 R²", "E2 90% 覆蓋率"], "binary": ["E3 AUC", "E4 O/E", "E4 校準斜率", "E4 合併(O/E 與斜率)"]}
        for tt in ("quant", "binary"):
            for ep in eps[tt]:
                for fac in T.PRIMARY_FACETS:
                    g = ok[(ok.endpoint == ep) & (ok.facet == fac)]
                    rec = {"Trait type": "Quantitative" if tt == "quant" else "Binary", "Endpoint": T.ENDPOINT_EN.get(ep, ep),
                           "Facet": T.facet_en(fac), "Traits with a representative score": int(n_rep.get(tt, 0)),
                           "Traits with results": int(g.trait.nunique()),
                           f"Traits without results ({T.NYP})": int(nyp[nyp.ttype == tt].trait.nunique())}
                    for zh in ["有實質差異", "校準不良", "等效", "可接受", "無法判定", "效應過弱"]:
                        rec[T.JUDGE_EN[zh]] = int((g.judgment == zh).sum())
                    for zh in ["有實質差異", "校準不良"]:
                        tl = g[g.judgment == zh]
                        rec[f"{T.JUDGE_EN[zh]}: traits (detail)"] = "; ".join(
                            f"{T.TRAIT_SHORT[t]} [{T.contrast_en(d) if isinstance(d, str) else ''}]" for t, d in zip(tl.trait, tl.detail))
                    rows.append(rec)
    b = pd.DataFrame(rows)
    T.write_table("Table 4b", "table4b_judgment_counts", b,
                  "Pre-specified interpretation rule (plan section 1): counts of traits per category, representative independent scores",
                  [T.rel(src[2])], "tables_main.table4",
                  note="Judgments are read from inference_judgments_representative.csv (not recomputed). "
                       "Representative score per trait chosen per plan section 1. Gout, hypertension and obesity have no "
                       "independent score and are outside the denominator.", order=4.2)
    out.append(b)
    # 4c:整體措辭
    if jc is not None:
        c = jc.rename(columns={"ttype": "Trait type", "endpoint": "Endpoint", "n_traits": "Traits", "n_cells": "Trait x facet cells",
                               "n_traits_all4_equiv": "Traits equivalent/acceptable in all 4 facets", "wording": "Pre-specified wording"})
        c["Trait type"] = c["Trait type"].map({"quant": "Quantitative", "binary": "Binary"})
        c["Endpoint"] = c["Endpoint"].map(lambda s: T.ENDPOINT_EN.get(s, s))
        c["Pre-specified wording"] = c["Pre-specified wording"].map(lambda s: T.WORDING_EN.get(s, s))
        c = c.rename(columns={f"n_{k}": f"Cells: {v}" for k, v in T.JUDGE_EN.items()})
    else:
        c = pd.DataFrame([{"Endpoint": T.NYP}])
    T.write_table("Table 4c", "table4c_overall_wording", c,
                  "Overall wording per endpoint class according to the pre-specified rule",
                  [T.rel(src[3])], "tables_main.table4", order=4.3)
    out.append(c)
    return out


TABLES = {"table1": table1, "table2": table2, "table3": table3, "table4": table4}
