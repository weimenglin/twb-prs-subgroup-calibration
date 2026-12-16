#!/usr/bin/env python3
"""補充表 S1–S20(分析計畫第 11 節)。每張表一個函式;只讀彙總結果檔。

大表(S6b、S9b、S12b、S13a 等)在 CSV 中完整輸出;Excel 檔中超過列數上限者以說明列代替(見 make_xlsx.py)。
"""
import os
import re
import sys
import glob
import json
import platform
import importlib

import numpy as np
import pandas as pd

import tf_common as T

EXTRA_TRAIT_EN = {"腰臀比": "Waist-hip ratio", "空腹血糖": "Fasting glucose", "FEV1": "FEV1", "氣喘": "Asthma",
                  "冠狀動脈疾病": "Coronary artery disease", "骨質疏鬆": "Osteoporosis", "腎結石": "Kidney stones",
                  "膽結石": "Gallstones"}
PRS2KEY = {v: k for k, v in T.TRAIT_PRS_NAME.items()}


def prs_trait_en(zh):
    k = PRS2KEY.get(zh)
    return T.TRAIT_EN[k] if k else EXTRA_TRAIT_EN.get(zh, "")


def key_cols(trait, pgs):
    M = T.master()
    r = M[(M.trait_key == trait) & (M.pgs_id == pgs)]
    if len(r):
        r = r.iloc[0]
        return {"Trait": r.trait_en, "Trait (Chinese)": r.trait_zh, "Source category": r.cat_label, "PGS ID": pgs}
    return {"Trait": T.TRAIT_EN.get(trait, trait), "Trait (Chinese)": T.TRAIT_ZH.get(trait, ""), "Source category": "",
            "PGS ID": pgs}


def add_keys(df, tcol="trait", scol="score"):
    """在長表前面加上 性狀英/中名、來源類別、PGS 編號(不改動原欄)。"""
    M = T.master()[["trait_key", "pgs_id", "trait_en", "trait_zh", "cat_label"]]
    M = M.rename(columns={c: "__k_" + c for c in M.columns})
    d = df.reset_index(drop=True).merge(M, left_on=[tcol, scol], right_on=["__k_trait_key", "__k_pgs_id"], how="left")
    keys = pd.DataFrame({"Trait": d["__k_trait_en"], "Trait (Chinese)": d["__k_trait_zh"],
                         "Source category": d["__k_cat_label"], "PGS ID": d[scol]})
    d = d.drop(columns=[c for c in d.columns if c.startswith("__k_")] + [c for c in keys.columns if c in d.columns])
    return pd.concat([keys, d], axis=1)


def placeholders(present, extra=None, why=None):
    """69 個分數中在 present(集合,元素為 (trait, pgs))以外者,各給一列「尚未產生」。"""
    rows = []
    idx = T.analysis_index()
    for _, r in T.master().iterrows():
        k = (r.trait_key, r.pgs_id)
        if k in present:
            continue
        note = why(k) if why else (idx[k]["note"] if idx[k]["status"] != "complete" else "result row absent from source file")
        rows.append({"Trait": r.trait_en, "Trait (Chinese)": r.trait_zh, "Source category": r.cat_label,
                     "PGS ID": r.pgs_id, "Status": f"{T.NYP} ({note})", **(extra or {})})
    return pd.DataFrame(rows)


def _sublist(s):
    """'女 <40(人數不足,未分析)、女 40–49(...)' → 英文。"""
    if not isinstance(s, str):
        return ""
    out = []
    for x in s.split("、"):
        x = x.strip()
        suf = ""
        if x.endswith("(人數不足,未分析)"):
            x, suf = x[: -len("(人數不足,未分析)")], " (insufficient)"
        out.append(T.sub_en(x) + suf)
    return ", ".join(out)


def reason_en(s):
    if not isinstance(s, str):
        return s
    return s.replace("病例", "cases").replace("對照", "controls").replace("人數", "N")


def est_long(e):
    """estimates.csv 的長表 → 英文欄名。"""
    d = add_keys(e)
    out = pd.DataFrame({
        "Trait": d.Trait, "Trait (Chinese)": d["Trait (Chinese)"], "Source category": d["Source category"],
        "PGS ID": d["PGS ID"], "Facet class": d.facet_class.map(T.FACET_CLASS_EN), "Facet": d.facet.map(T.facet_en),
        "Subgroup": d.subgroup.map(T.sub_en), "Metric": d.metric.map(lambda m: T.METRIC_EN.get(m, m)),
        "Metric code": d.metric, "Role": d.role, "N": d.n, "Cases": d.cases, "Controls": d.controls,
        "Estimate": d.estimate, "95% CI lower": d.ci_lo, "95% CI upper": d.ci_hi,
        "Bootstrap replicates OK": d.n_boot_ok, "Status": d.status.map(T.status_en), "Reason": d.reason.map(reason_en),
    })
    return out


def _est_table(tid, fname, metrics, title, order, note):
    M = T.master()
    keepm = set(metrics["quant"]) | set(metrics["binary"])
    e = T.load_analysis("estimates", keep=lambda x: x[x.metric.isin(keepm)])
    if len(e):
        e = e[[(m in metrics[tt]) for m, tt in zip(e.metric, e.ttype)]]
        e["_t"] = e.trait.map({t: i for i, t in enumerate(T.TRAITS)})
        e["_f"] = e.facet.map({f: i for i, f in enumerate(T.FACET_ORDER)})
        e = e.sort_values(["_t", "category", "_f"], kind="stable")
        d = est_long(e)
        present = set(zip(e.trait, e.score))
    else:
        d, present = pd.DataFrame(), set()
    ph = placeholders(present)
    d = pd.concat([d, ph], ignore_index=True)
    T.write_table(tid, fname, d, title, ["03_中間結果/analysis/<trait>__<PGS>__estimates.csv"],
                  f"tables_supp.{fname.split('_')[0]}", note=note, count_cols=["N", "Cases", "Controls"], order=order)
    return d


# ---------------------------------------------------------------- S1–S3
def tableS1():
    ps = T.SRC["prs_survey"]
    src = [os.path.join(ps, "prs_candidates.csv"), os.path.join(ps, "prs_selection_log.csv"), T.C.SELECTED]
    c, lg, s = (T.read_csv(p) for p in src)
    k = c.merge(lg, on=["trait", "category", "pgs_id"], how="left")
    k = k.merge(s[["trait", "category", "pgs_id", "in_study", "selected_category"]], on=["trait", "category", "pgs_id"], how="left")

    def dec(r):
        if r.in_study == "yes":
            return "Selected (in study)"
        if isinstance(r.in_study, str):
            return "Selected, but trait not included in the study"
        return {"未選": "Not selected", "排除": "Excluded"}.get(r.decision, r.decision if isinstance(r.decision, str) else "")
    k["Decision"] = k.apply(dec, axis=1)
    k["Reason (original)"] = np.where(k.in_study.notna() & (k.in_study != "yes"), k.in_study, k.reason)
    out = pd.DataFrame({"Trait": k.trait.map(prs_trait_en), "Trait (Chinese)": k.trait, "Trait type": k.trait_type,
                        "Source category": k.category.map(T.CAT_EN), "PGS ID": k.pgs_id, "PGS name": k.pgs_name,
                        "Publication": k.publication, "DOI": k.doi, "Method": k.method, "Variants": k.n_variants,
                        "Genome build": k.genome_build, "GWAS ancestry": k.gwas_ancestry, "GWAS N (source text)": k.gwas_n,
                        "TWB in GWAS (preliminary)": k.twb_in_gwas, "TWB in tuning (preliminary)": k.twb_in_tuning,
                        "Decision": k.Decision, "Reason (original)": k["Reason (original)"]})
    none = lg[lg.pgs_id.isna()]
    if len(none):
        out = pd.concat([out, pd.DataFrame({"Trait": none.trait.map(prs_trait_en), "Trait (Chinese)": none.trait,
                                            "Source category": none.category.map(T.CAT_EN), "PGS ID": "",
                                            "Decision": "No eligible score in this category",
                                            "Reason (original)": none.reason})], ignore_index=True)
    T.write_table("Table S1", "tableS1_candidate_prs", out,
                  "All candidate PRS (360) and the reason each unselected score was not used",
                  [T.rel(p) for p in src], "tables_supp.tableS1",
                  note="Reasons are the original (Chinese) text of prs_selection_log.csv.", order=101)
    return out


def tableS2():
    p = os.path.join(T.SRC["prs_survey"], "overlap_evidence_selected.csv")
    o = T.read_csv(p)
    M = T.master()
    out = pd.DataFrame({
        "Trait": o.trait.map(prs_trait_en), "Trait (Chinese)": o.trait, "Source category": o.selected_category.map(T.CAT_EN),
        "PGS ID": o.pgs_id, "In final study (69 scores)": o.pgs_id.isin(M.pgs_id).map({True: "Yes", False: "No"}),
        "Weight GWAS sources": o.weights_gwas_sources,
        "GWAS stage": o.gwas_stage_status.map(lambda s: T.STAGE_EN.get(s, s)), "GWAS stage evidence (original)": o.gwas_stage_evidence,
        "Tuning samples": o.tuning_stage_samples, "Tuning stage": o.tuning_stage_status.map(lambda s: T.STAGE_EN.get(s, s)),
        "Tuning stage evidence (original)": o.tuning_stage_evidence, "Final-combination samples": o.final_combination_samples,
        "Final-combination stage": o.final_stage_status.map(lambda s: T.STAGE_EN.get(s, s)),
        "Other Taiwanese cohorts in source GWAS": o.other_taiwan_cohorts,
        "Phenotype definition in source": o.phenotype_definition_in_source, "Sources checked": o.sources_checked})
    T.write_table("Table S2", "tableS2_overlap_check", out, "Stage-wise sample-overlap check for (b)/(c) scores",
                  [T.rel(p)], "tables_supp.tableS2",
                  note="TPMI scores: see Table 1 note (unidentifiable individual-level overlap; non-confirmatory).", order=102)
    return out


def tableS3():
    p = os.path.join(T.SRC["scores_check"], "phenotype_mapping.csv")
    d = T.read_csv(p)
    out = d.rename(columns={"pgs_id": "PGS ID", "trait": "Trait (Chinese)", "category": "Source category",
                            "pgs_trait_reported": "PGS Catalog trait reported", "pgs_trait_mapped": "PGS Catalog trait mapped",
                            "source_gwas": "Source GWAS", "source_pheno_definition": "Source phenotype definition",
                            "source_measurement_conditions": "Source measurement conditions",
                            "source_transform": "Source transformation", "twb_definition": "TWB definition",
                            "suggested_match": "Match", "match_reason": "Match reason (original)",
                            "binary_case_def_diff": "Binary case-definition difference", "evidence": "Evidence",
                            "evidence_type": "Evidence type"})
    out.insert(0, "Trait", out["Trait (Chinese)"].map(prs_trait_en))
    out["Source category"] = out["Source category"].map(T.CAT_EN)
    out["Match"] = out["Match"].map({"相符": "Concordant", "近似": "Approximate", "不符": "Discordant"}).fillna(out["Match"])
    T.write_table("Table S3", "tableS3_phenotype_mapping", out,
                  "Phenotype mapping: original definition of each score versus the TWB definition",
                  [T.rel(p)], "tables_supp.tableS3", order=103)
    return out


def tableS3b():
    """6.5 的合理性對照:外部文獻報告的表現,並列本研究同一分數的全體結果(增量 R²、partial R² = partial_r²、AUC)。"""
    p = os.path.join(T.SRC["scores_check"], "published_twb_performance.csv")
    pp = T.read_csv(p)
    if pp is None:
        T.write_nyp("Table S3b", "tableS3b_published_vs_this_study", "Published performance versus this study (plausibility reference)",
                    [T.rel(p)], "tables_supp.tableS3b", order=103.2)
        return None
    E = T.load_analysis("estimates", keep=lambda x: x[(x.facet == "全體") & x.metric.isin(["inc_r2", "partial_r", "auc"])])
    ov = {(r.score, r.metric): r for r in E.itertuples(index=False)} if len(E) else {}
    idx = T.analysis_index()
    M = T.master()
    tk = dict(zip(M.pgs_id, M.trait_key))
    rows = []
    for _, r in pp.iterrows():
        pg = r.pgs_id
        rec = {"Trait": prs_trait_en(r.trait), "Trait (Chinese)": r.trait, "PGS ID": pg,
               "In this study": "Yes" if pg in tk else "No", "Section (original)": r.section, "Method": r.method,
               "Published metric": r.metric_name, "Published metric definition (original)": r.metric_definition,
               "Published value": r.value, "Published CI or SE": r.ci_or_se, "Published validation sample": r.validation_sample,
               "Published N": r.n, "Source": r.source, "Verification (original)": r.verification, "Note (original)": r.note}
        done = pg in tk and idx.get((tk[pg], pg), {}).get("status") == "complete"
        for m, lab in (("inc_r2", "This study: incremental R2 (overall, 95% CI)"), ("auc", "This study: AUC of PRS_z alone (overall, 95% CI)")):
            e = ov.get((pg, m))
            rec[lab] = T.fci(e.estimate, e.ci_lo, e.ci_hi, T.DEC[m]) if (done and e is not None) else ("" if pg not in tk else (T.NYP if not done else "-"))
        e = ov.get((pg, "partial_r"))
        rec["This study: partial R2 = (partial r of PRS_z)^2 (overall, point estimate)"] = (
            f"{e.estimate ** 2:.4f}" if (done and e is not None and np.isfinite(e.estimate)) else ("" if pg not in tk else (T.NYP if not done else "-")))
        rec["This study: N"] = (ov.get((pg, "inc_r2")) or ov.get((pg, "auc"))).n if (done and ((pg, "inc_r2") in ov or (pg, "auc") in ov)) else ""
        rows.append(rec)
    d = pd.DataFrame(rows)
    T.write_table("Table S3b", "tableS3b_published_vs_this_study", d,
                  "Published performance of the selected scores versus this study's overall results (plausibility reference only, plan 6.5)",
                  [T.rel(p), "03_中間結果/analysis/<trait>__<PGS>__estimates.csv (facet 全體)"], "tables_supp.tableS3b",
                  note="Definitions, samples, covariates and phenotype definitions differ between the published values and this study; "
                       "shown only as a plausibility reference, not expected to be equal. Partial R2 is the square of the reported partial "
                       "correlation (point estimate; no CI). '-' = metric not applicable to this trait type.",
                  count_cols=["This study: N"], order=103.2)
    return d


# ---------------------------------------------------------------- S4–S6
def tableS4():
    sc = T.SRC["scoring"]
    src = [os.path.join(sc, "match_report.csv"), os.path.join(sc, "variant_stats_summary.csv"),
           os.path.join(sc, "check_result_TWB1.csv"), os.path.join(sc, "check_result_TWB2.csv")]
    m = T.read_csv(src[0])
    v = T.read_csv(src[1])
    if v is not None:
        m = m.merge(v[["chip", "pgs_id", "missrate_mean", "missrate_P50", "missrate_P95", "n_monomorphic"]],
                    on=["chip", "pgs_id"], how="left")
    ren = {"pgs_id": "PGS ID", "chip": "Array", "status": "Status", "weight_type": "Weight type",
           "log_transformed": "Weights log-transformed", "n_file": "Variants in file", "sum_abs_w": "Sum |weight|",
           "n_matched": "Matched", "prop_matched": "Matched, proportion", "wprop_matched": "Matched, |w|-weighted",
           "n_S": "In S", "prop_S": "In S, proportion", "wprop_S": "In S, |w|-weighted",
           "n_S_info03": "In S (INFO>=0.3)", "wprop_S_info03": "In S (INFO>=0.3), |w|-weighted",
           "n_S_info09": "In S (INFO>=0.9)", "wprop_S_info09": "In S (INFO>=0.9), |w|-weighted",
           "n_S_amb": "In S incl. ambiguous", "wprop_S_amb": "In S incl. ambiguous, |w|-weighted",
           "n_S_chipmax": "In S_chipmax", "wprop_S_chipmax": "In S_chipmax, |w|-weighted",
           "excl_weight_na": "Excluded: weight missing", "excl_no_hm": "Excluded: no harmonized position",
           "excl_nonauto": "Excluded: non-autosomal", "excl_no_oa": "Excluded: no other allele",
           "excl_oa_inf_pos_absent": "Excluded: OA inference, position absent",
           "excl_oa_inf_ea_not_in_bim": "Excluded: OA inference, EA not in imputed alleles",
           "excl_oa_inf_multi": "Excluded: OA inference, multiple", "excl_oa_inf_disagree": "Excluded: OA inference, arrays disagree",
           "excl_pos_absent": "Excluded: position absent", "excl_allele_mismatch": "Excluded: allele mismatch",
           "excl_dup_multi": "Excluded: duplicate/multi-allelic", "excl_ambiguous": "Excluded: strand-ambiguous",
           "excl_other_unmatched": "Excluded: other unmatched", "excl_info_low": "Excluded: INFO < 0.8",
           "n_flip_matched": "Matched after complement", "n_nonamb_matched": "Non-ambiguous matched",
           "prop_flip_nonamb": "Complement among non-ambiguous, proportion", "n_flip_in_S": "Complement in S",
           "n_ambiguous_matched": "Ambiguous matched", "n_indel_in_S": "Indels in S",
           "n_oa_inferred_both_chips": "OA inferred from imputed data (both arrays)",
           "n_oa_inferred_both_chips_in_S": "OA inferred, in S", "n_oa_inferred_this_chip_only": "OA inferred, this array only",
           "n_oa_inferred_this_chip_only_in_chipmax": "OA inferred this array only, in S_chipmax",
           "low_match_flag": "Low match flag", "missrate_mean": "Genotype missing rate in S, mean over variants",
           "missrate_P50": "Genotype missing rate in S, median", "missrate_P95": "Genotype missing rate in S, P95",
           "n_monomorphic": "Monomorphic variants in S"}
    out = m.rename(columns=ren).drop(columns=[c for c in m.columns if c in ("trait", "category", "prop_S_info03", "prop_S_info09",
                                                                             "prop_S_amb", "prop_S_chipmax")])
    out = out.drop(columns=[c for c in ("trait", "category") if c in out.columns])
    out = add_keys(out.assign(_t=out["PGS ID"].map(dict(zip(T.master().pgs_id, T.master().trait_key)))), "_t", "PGS ID").drop(columns=["_t"])
    out = out.loc[:, ~out.columns.duplicated()]
    out["Low match flag"] = out["Low match flag"].map(lambda s: "Low match rate" if isinstance(s, str) else "")
    out["Status"] = out["Status"].map(T.status_en)
    T.write_table("Table S4", "tableS4_match_rate", out,
                  "Variant matching per score and array: matched, in main set S, |weight|-weighted proportions and reasons for exclusion",
                  [T.rel(p) for p in src[:2]], "tables_supp.tableS4",
                  note="Variant counts (not person counts). S = variants matched on both arrays, INFO >= 0.8 on both, not strand-ambiguous.",
                  order=104)
    # S4b:管線檢核(6.5)
    parts = [T.read_csv(p) for p in src[2:]]
    parts = [p for p in parts if p is not None]
    if parts:
        ck = pd.concat(parts, ignore_index=True)
        b = ck.rename(columns={"chip": "Array", "category": "Check category", "pgs_id": "PGS ID", "chr": "Chr", "pos": "Position (GRCh38)",
                               "ea": "Effect allele", "oa": "Other allele", "a1": "A1", "a2": "A2", "effect_is": "Effect allele is",
                               "complement": "Complement", "engine_effect_is": "Engine: effect allele is", "engine_flip": "Engine: flip",
                               "atom": "Atom", "n_agree": "Persons agreeing", "n_disagree": "Persons disagreeing",
                               "n_missing_genotypes": "Persons with missing genotype", "has_missing": "Has missing", "note": "Note"})
        b["Note"] = b["Note"].replace({"全部在預定容差內(相對 1e-9)": "all within the pre-set tolerance (relative 1e-9)"})
        b["Array"] = b["Array"].astype(str)
        b["PGS ID"] = b["PGS ID"].replace({"虛擬分數(引擎全路徑 vs 獨立逐人加總)": "pseudo-score (full engine path vs independent per-person sum)"})
        if "Check category" in b.columns:
            b["Check category"] = b["Check category"].map(lambda x: "_CHECK_ pseudo-score (full engine path versus independent per-person sum)"
                                                          if isinstance(x, str) and x.startswith("_CHECK_") else x)
        T.write_table("Table S4b", "tableS4b_pipeline_check", b,
                      "Pipeline check (plan 6.5): effect-allele counts of the engine versus independent decoding at pre-selected check variants",
                      [T.rel(p) for p in src[2:]], "tables_supp.tableS4",
                      note="Pseudo-score check rows (_CHECK_): engine scoring versus an independent per-person sum; reported only as "
                           "'all within the pre-set tolerance (relative 1e-9)' (no per-person maxima are published).",
                      count_cols=["Persons agreeing", "Persons disagreeing", "Persons with missing genotype"], order=104.2)
    return out


def tableS5():
    p = T.agg_path("table_S5_missing_by_subgroup.csv")
    d = T.read_csv(p)
    M = T.master()
    if d is None:
        out = placeholders(set())
    else:
        d = d.assign(_t=d.score.map(dict(zip(M.pgs_id, M.trait_key))))
        d2 = add_keys(d, "_t", "score")
        out = pd.DataFrame({"Trait": d2.Trait, "Trait (Chinese)": d2["Trait (Chinese)"], "Source category": d2["Source category"],
                            "PGS ID": d2["PGS ID"], "Score file version": d2.score_tag,
                            "Facet class": d2.facet_class.map(T.FACET_CLASS_EN), "Facet": d2.facet.map(T.facet_en),
                            "Subgroup": d2.subgroup.map(T.sub_en), "N": d2.n,
                            "|weight|-weighted missing genotype proportion, mean": d2["mean"],
                            "P5": d2.P5, "P25": d2.P25, "P50": d2.P50, "P75": d2.P75, "P95": d2.P95})
        present = set(zip(d._t, d.score))
        out = pd.concat([out, placeholders(present, why=lambda k: "not in table_S5_missing_by_subgroup.csv")], ignore_index=True)
    T.write_table("Table S5", "tableS5_missing_by_subgroup", out,
                  "Individual-level missing-genotype proportion within S (|weight|-weighted), by score and subgroup (summary statistics)",
                  [T.rel(p)], "tables_supp.tableS5", count_cols=["N"], order=105)
    return out


def tableS6():
    s0 = T.SRC["step0"]
    src = {k: os.path.join(s0, f"{k}.csv") for k in ("phenotype_definitions", "frozen_counts", "frozen_analyzable_summary",
                                                     "trait_availability", "binary_truth_tables")}
    pdef = T.read_csv(src["phenotype_definitions"])
    a = pdef.rename(columns={"trait": "Trait code", "性狀": "Trait (Chinese)", "類型": "Type", "來源欄位": "Source field",
                             "單位欄": "Unit field", "接受的單位寫法(皆為同一單位)": "Accepted unit spellings",
                             "轉換": "Transformation", "定義說明": "Definition (original)", "原始缺失": "Raw missing (persons)",
                             "非數值字串設缺失": "Non-numeric set missing (persons)",
                             "偵測下限字串以一半代入": "Below-detection strings set to half limit (persons)",
                             "合理範圍外設缺失": "Out of plausible range set missing (persons)",
                             "單位不符設缺失": "Unit mismatch set missing (persons)",
                             "有值但單位欄缺失(保留)": "Value with missing unit field, kept (persons)",
                             "最終非缺失": "Final non-missing (persons)", "合理範圍": "Plausible range",
                             "原始缺失(讀數次數合計)": "Raw missing (readings)",
                             "非數值字串設缺失(讀數次數合計)": "Non-numeric set missing (readings)",
                             "偵測下限字串以一半代入(讀數次數合計)": "Below-detection set to half (readings)",
                             "合理範圍外設缺失(讀數次數合計)": "Out of range set missing (readings)"})
    a.insert(0, "Trait", a["Trait code"].map(T.TRAIT_EN))
    a["Type"] = a["Type"].map({"數量": "Quantitative", "二元": "Binary", "輔助": "Auxiliary",
                               "二元(敏感度)": "Binary (sensitivity definition)"}).fillna(a["Type"])
    a["Plausible range"] = a["Plausible range"].astype(str).str.replace("(每回讀數)", " (per reading)", regex=False).replace("nan", "")
    a["Transformation"] = a["Transformation"].replace({"無": "None"})
    pc = [c for c in a.columns if "(persons)" in c or "(readings)" in c]
    T.write_table("Table S6a", "tableS6a_phenotype_definitions", a, "Phenotype definitions and data cleaning counts (frozen before scoring)",
                  [T.rel(src["phenotype_definitions"])], "tables_supp.tableS6", count_cols=pc, order=106.1)
    fc = T.read_csv(src["frozen_counts"])
    b = pd.DataFrame({"Trait": fc.trait.map(T.TRAIT_EN), "Trait (Chinese)": fc["性狀"],
                      "Type": fc["類型"].map({"數量": "Quantitative", "二元": "Binary"}),
                      "Facet class": fc["面向類別"].map(T.FACET_CLASS_EN), "Facet": fc["面向"].map(T.facet_en),
                      "Subgroup": fc["子群"].map(T.sub_en), "Data role": fc["資料角色"].map(T.contrast_en), "Data role (description, original)": fc["資料角色說明"],
                      "Determinable N": fc["可判定人數"], "Cases": fc["病例數"], "Controls": fc["對照數"],
                      "Analyzable": fc["判定"].map(T.status_en), "Reason (original)": fc["不足原因"]})
    del fc
    T.SUPPRESS_LOG.clear()
    b = T.complement_suppress(b, ["Trait", "Data role"], ["Determinable N", "Cases", "Controls"])
    pd.DataFrame(T.SUPPRESS_LOG, columns=["column", "key", "facet", "protected", "additionally_masked"]).to_csv(
        os.path.join(T.OUT, "mask_scan_secondary_suppression.csv"), index=False, encoding="utf-8-sig")
    T.write_table("Table S6b", "tableS6b_frozen_counts", b,
                  "Frozen table (plan 4.4): determinable N, cases and controls per trait x subgroup x data role, and analyzability",
                  [T.rel(src["frozen_counts"])], "tables_supp.tableS6", count_cols=["Determinable N", "Cases", "Controls"],
                  note="Frozen before scoring; not changed afterwards. Additional secondary suppression is applied where a masked cell could be derived by subtraction from the overall row (see mask_scan_scope.md).", order=106.2)
    del b
    fs = T.read_csv(src["frozen_analyzable_summary"])
    c = pd.DataFrame({"Trait": fs.trait.map(T.TRAIT_EN), "Trait (Chinese)": fs["性狀"],
                      "Type": fs["類型"].map({"數量": "Quantitative", "二元": "Binary"}),
                      "Facet": fs["面向"].map(T.facet_en), "Facet class": fs["面向類別"].map(T.FACET_CLASS_EN),
                      "Specified subgroups": fs["規定子群數"], "Analyzable subgroups": fs["可分析子群數"],
                      "Analyzable subgroup list": fs["可分析子群"].map(lambda s: ", ".join(T.sub_en(x) for x in s.split("、")) if isinstance(s, str) else ""),
                      "Insufficient subgroups": fs["人數不足子群"].map(lambda s: ", ".join(T.sub_en(x) for x in s.split("、")) if isinstance(s, str) else ""),
                      "Testable (>=2 analyzable)": fs["可檢定(可分析子群≥2)"].map({"是": "Yes", "否": "No"}),
                      "All subgroups analyzable": fs["全部子群可分析"].map({"是": "Yes", "否": "No"}),
                      "Analyzable but insufficient in some data roles": fs["可分析但在某些資料角色人數不足的子群"].map(
                          lambda s: ", ".join(T.sub_en(x) for x in s.split("、")) if isinstance(s, str) else "")})
    T.write_table("Table S6c", "tableS6c_analyzable_summary", c, "Analyzable subgroups per trait and facet (frozen table summary)",
                  [T.rel(src["frozen_analyzable_summary"])], "tables_supp.tableS6", order=106.3)
    ta = T.read_csv(src["trait_availability"])
    d = ta.rename(columns={"trait": "Trait code", "性狀": "Trait (Chinese)", "類型": "Type", "可連結樣本可判定人數": "Determinable N (linkable sample)",
                           "可連結樣本人數": "Linkable sample N", "可用率(可連結)": "Availability (linkable)", "≥90%": ">=90%",
                           "分析母群可判定人數": "Determinable N (analysis population)", "可用率(分析母群)": "Availability (analysis population)",
                           "分析樣本人數(另需基本共變項不缺)": "Analysis sample N (covariates complete)"})
    d.insert(0, "Trait", d["Trait code"].map(T.TRAIT_EN))
    d["Type"] = d["Type"].map({"數量": "Quantitative", "二元": "Binary"})
    d[">=90%"] = d[">=90%"].map({"是": "Yes", "否": "No"}).fillna(d[">=90%"])
    T.write_table("Table S6d", "tableS6d_trait_availability", d, "Trait availability under the final phenotype definitions (inclusion threshold 90%)",
                  [T.rel(src["trait_availability"])], "tables_supp.tableS6",
                  count_cols=["Determinable N (linkable sample)", "Linkable sample N", "Determinable N (analysis population)",
                              "Analysis sample N (covariates complete)"], order=106.4)
    bt = T.read_csv(src["binary_truth_tables"])
    e = bt.rename(columns={"性狀/邏輯": "Trait / logic (original)", "組合": "Combination (original)", "判定": "Classification (original)", "人數": "N"})
    T.write_table("Table S6e", "tableS6e_binary_truth_tables", e, "Binary trait definitions: truth tables of the case/control logic (linkable sample)",
                  [T.rel(src["binary_truth_tables"])], "tables_supp.tableS6", count_cols=["N"], order=106.5)


# ---------------------------------------------------------------- S7–S9
def tableS7():
    d = _est_table("Table S7", "tableS7_accuracy_full", T.ACC_METRICS,
                   "Accuracy: all metrics, all subgroups, with 95% bootstrap CI", 107,
                   "E1/E3 and the reported accuracy metrics. Rows 'Not yet produced' = result file absent; no value filled in.")
    return d


def tableS8():
    d = _est_table("Table S8", "tableS8_calibration_full", T.CAL_METRICS,
                   "Calibration: all metrics, all subgroups, with 95% bootstrap CI", 108,
                   "E2/E4 and secondary calibration metrics (out-of-fold predictions of the common model M0).")
    dec = T.load_analysis("deciles")
    if len(dec):
        dd = add_keys(dec)
        b = pd.DataFrame({"Trait": dd.Trait, "Trait (Chinese)": dd["Trait (Chinese)"], "Source category": dd["Source category"],
                          "PGS ID": dd["PGS ID"], "Facet": dd.facet.map(T.facet_en), "Subgroup": dd.subgroup.map(T.sub_en),
                          "Bin": dd["bin"], "Deciles merged": dd.deciles, "N": dd.n, "Cases": dd.cases,
                          "Observed": dd.observed, "Observed 95% CI lower": dd.obs_lo, "Observed 95% CI upper": dd.obs_hi,
                          "Expected": dd.expected, "Expected 95% CI lower": dd.exp_lo, "Expected 95% CI upper": dd.exp_hi,
                          "Bootstrap replicates OK": dd.n_boot_ok})
        present = set(zip(dec.trait, dec.score))
    else:
        b, present = pd.DataFrame(), set()
    b = pd.concat([b, placeholders(present)], ignore_index=True)
    T.write_table("Table S8b", "tableS8b_deciles", b,
                  "Observed versus expected by decile of predicted value/risk (deciles cut on overall predictions; merged when <10 cases or non-cases)",
                  ["03_中間結果/analysis/<trait>__<PGS>__deciles.csv"], "tables_supp.tableS8",
                  count_cols=["N", "Cases"], order=108.2)
    return d


def _opt(d, c):
    """來源檔較舊版本可能缺某欄;缺時回傳空欄(不填值)。"""
    return d[c] if c in d.columns else pd.Series([np.nan] * len(d), index=d.index)


def tableS9():
    p = T.agg_path("inference_family_tests.csv")
    ft = T.read_csv(p)
    if ft is not None:
        d = add_keys(ft)
        a = pd.DataFrame({"Trait": d.Trait, "Trait (Chinese)": d["Trait (Chinese)"], "Source category": d["Source category"],
                          "PGS ID": d["PGS ID"], "Facet class": d.facet_class.map(T.FACET_CLASS_EN), "Facet": d.facet.map(T.facet_en),
                          "Metric": d.metric.map(lambda m: T.METRIC_EN.get(m, m)), "Metric code": d.metric, "Role": d.role,
                          "Analyzable subgroups (k)": d.k,
                          "Subgroups tested": d.subgroups.map(_sublist),
                          "Subgroups excluded (insufficient)": d.excluded.map(_sublist),
                          "Wald T": d["T"], "df": d.df, "p (unadjusted)": d.p, "p used (untestable = 1)": d.p_used,
                          "Family": d.family.map(lambda s: T.FAMILY_EN.get(s, s)), "p (Holm, within family)": d.p_holm,
                          "q (BH, reference only)": d.q_bh, "Holm-significant": d.holm_sig.map({True: "Yes", False: "No"}),
                          "Test status": d.test_status.map(T.status_en), "Failed-replicate fraction": _opt(d, "fail_frac"),
                          "Bootstrap replicates OK": d.n_boot_ok, "Relative range RR": _opt(d, "RR"), "RR 95% CI lower": _opt(d, "RR_lo"),
                          "RR 95% CI upper": _opt(d, "RR_hi"), "Absolute range": _opt(d, "abs_range"), "Absolute range 95% CI lower": _opt(d, "abs_range_lo"),
                          "Absolute range 95% CI upper": _opt(d, "abs_range_hi")})
        present = set(zip(ft.trait, ft.score))
    else:
        a, present = pd.DataFrame(), set()
    a = pd.concat([a, placeholders(present, why=lambda k: "not in inference_family_tests.csv; rerun aggregate_inference.py after the main analysis")],
                  ignore_index=True)
    T.write_table("Table S9", "tableS9_heterogeneity_tests", a,
                  "Heterogeneity tests: Wald statistic, unadjusted p, Holm-adjusted p (within family), BH q, relative/absolute range",
                  [T.rel(p)], "tables_supp.tableS9",
                  note="Holm within each family (plan 9.3); BH q reference only. 'Not in a family' metrics: unadjusted p only.",
                  order=109)
    sim = T.load_analysis("simultaneous")
    if len(sim):
        sd = add_keys(sim)
        b = pd.DataFrame({"Trait": sd.Trait, "Trait (Chinese)": sd["Trait (Chinese)"], "Source category": sd["Source category"],
                          "PGS ID": sd["PGS ID"], "Facet class": sd.facet_class.map(T.FACET_CLASS_EN), "Facet": sd.facet.map(T.facet_en),
                          "Metric": sd.metric.map(lambda m: T.METRIC_EN.get(m, m)), "Metric code": sd.metric,
                          "Contrast set": sd.group.map({"value": "Subgroup values", "pair_diff": "Pairwise differences",
                                                        "rel_pair_diff": "Relative pairwise differences"}),
                          "Contrast": sd.contrast.map(T.contrast_en), "Estimate": sd.estimate, "Bootstrap SE": sd.se,
                          "Critical value (max-|t|)": sd.crit, "Simultaneous 95% CI lower": sd.lo,
                          "Simultaneous 95% CI upper": sd.hi, "Bootstrap replicates OK": sd.n_boot_ok})
        present = set(zip(sim.trait, sim.score))
        del sim, sd
    else:
        b, present = pd.DataFrame(), set()
    b = pd.concat([b, placeholders(present)], ignore_index=True)
    T.write_table("Table S9b", "tableS9b_simultaneous_intervals", b,
                  "Simultaneous 95% intervals within facet (bootstrap max-|t|): subgroup values, pairwise and relative pairwise differences",
                  ["03_中間結果/analysis/<trait>__<PGS>__simultaneous.csv"], "tables_supp.tableS9", order=109.2)
    p3 = T.agg_path("inference_worse_subgroups.csv")
    w = T.read_csv(p3)
    if w is not None and len(w):
        wd = add_keys(w)
        c = pd.DataFrame({"Trait": wd.Trait, "Trait (Chinese)": wd["Trait (Chinese)"], "Source category": wd["Source category"],
                          "PGS ID": wd["PGS ID"], "Family": wd.family.map(lambda s: T.FAMILY_EN.get(s, s)),
                          "Facet": wd.facet.map(T.facet_en), "Metric": wd.metric.map(lambda m: T.METRIC_EN.get(m, m)),
                          "Pair": wd.pair.map(T.contrast_en), "Difference": wd["diff"], "Simultaneous 95% CI lower": wd.lo,
                          "Simultaneous 95% CI upper": wd.hi, "p (Holm)": wd.p_holm,
                          "Farther from ideal": wd.farther_from_ideal.map(T.sub_en),
                          "Direction": wd.direction.map(lambda s: T.DIRECTION_EN.get(s, s)), "Lower subgroup": wd.lower.map(T.sub_en)})
    else:
        c = pd.DataFrame([{"Trait": T.NYP}])
    T.write_table("Table S9d", "tableS9d_worse_subgroups", c,
                  "Subgroup pairs meeting the plan 9.3 condition (Holm-significant facet test and simultaneous CI of the pair excluding 0)",
                  [T.rel(p3)], "tables_supp.tableS9", order=109.4)
    # S9c:9.1 隨機四組診斷(正式檔名 inference_diag4_diag_random4_all / _summary;逐分數的 *_diag4__* 檔不屬正式結果,不讀)
    pa, ps_ = T.agg_path("inference_diag4_diag_random4_all.csv"), T.agg_path("inference_diag4_diag_random4_summary.csv")
    da, ds = T.read_csv(pa), T.read_csv(ps_)
    se5 = float(np.sqrt(0.05 * 0.95 / 200))
    note = ("Plan 9.1 diagnostic (not used to change methods): individuals randomly split into four groups unrelated to any variable, "
            "200 splits; the heterogeneity test is applied to the random groups. If the rejection rate at nominal 5% exceeds 7.5%, the test "
            "for that endpoint class is flagged as liberal and the within-facet simultaneous CIs are the primary basis. Each rate is based "
            f"on 200 splits (binomial SE about {100 * se5:.1f} percentage points at a true rate of 5%). Run only for one score of each "
            "of the three pilot traits and of the six binary traits, as specified in the plan.")
    if da is not None and len(da):
        d2 = add_keys(da)
        a9 = pd.DataFrame({"Trait": d2.Trait, "Trait (Chinese)": d2["Trait (Chinese)"], "Source category": d2["Source category"],
                           "PGS ID": d2["PGS ID"], "Trait type": d2.ttype.map({"quant": "Quantitative", "binary": "Binary"}),
                           "Endpoint class": d2.endpoint_class, "Metric": d2.metric.map(lambda m: T.METRIC_EN.get(m, m)),
                           "Random splits": d2.n_partitions, "Splits tested": d2.n_tested, "Splits untestable": d2.n_untestable,
                           "Rejection rate at nominal 5%": d2.reject_rate_5pct,
                           "Rejection rate > 7.5% (liberal flag)": d2.flag_liberal.map({True: "Yes", False: "No"}).fillna(d2.flag_liberal)})
        T.write_table("Table S9c", "tableS9c_random_four_group_diagnostic", a9,
                      "Random four-group diagnostic of the heterogeneity test (plan 9.1): rejection rate under a null split, per score and endpoint",
                      [T.rel(pa)], "tables_supp.tableS9", note=note, order=109.3)
    else:
        T.write_nyp("Table S9c", "tableS9c_random_four_group_diagnostic",
                    "Random four-group diagnostic of the heterogeneity test (plan 9.1): rejection rate under a null split",
                    [T.rel(pa)], "tables_supp.tableS9", order=109.3, why="diagnostic result file not available")
    if ds is not None and len(ds):
        b9 = pd.DataFrame({"Trait type": ds.ttype.map({"quant": "Quantitative", "binary": "Binary"}), "Endpoint class": ds.endpoint_class,
                           "Score x metric runs": ds.n_runs, "Mean rejection rate": ds.mean_reject, "Max rejection rate": ds.max_reject,
                           "Liberal note (mean > 7.5%)": ds.liberal_note.fillna("").map(lambda x: "Test liberal for this endpoint class; "
                                                                                       "simultaneous CIs are the primary basis" if x else "None")})
        T.write_table("Table S9c-summary", "tableS9c_summary_random_four_group_diagnostic", b9,
                      "Random four-group diagnostic (plan 9.1): mean and maximum rejection rate by endpoint class",
                      [T.rel(ps_)], "tables_supp.tableS9", note=note, order=109.35)
    else:
        T.write_nyp("Table S9c-summary", "tableS9c_summary_random_four_group_diagnostic",
                    "Random four-group diagnostic (plan 9.1): summary by endpoint class", [T.rel(ps_)], "tables_supp.tableS9", order=109.35,
                    why="diagnostic summary file not available")
    return a


# ---------------------------------------------------------------- S10–S13
def _per_score_files(folder, pattern_fmt):
    """依 69 個分數找 folder 下的每分數檔;回傳 (DataFrame, present 集合)。"""
    parts, present = [], set()
    for _, r in T.master().iterrows():
        p = os.path.join(folder, pattern_fmt.format(trait=r.trait_key, pgs=r.pgs_id))
        if not os.path.exists(p):
            continue
        d = T.read_csv(p)
        if d is None:
            continue
        d = d.assign(_trait=r.trait_key, _score=r.pgs_id)
        parts.append(d)
        present.add((r.trait_key, r.pgs_id))
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()), present


def tableS10():
    f = T.SRC["interaction"]
    w, pw = _per_score_files(f, "{trait}__{pgs}__wald.csv")
    if len(w):
        wd = add_keys(w, "_trait", "_score")
        a = pd.DataFrame({"Trait": wd.Trait, "Trait (Chinese)": wd["Trait (Chinese)"], "Source category": wd["Source category"],
                          "PGS ID": wd["PGS ID"], "Facet (interaction with PRS_z)": wd.facet.map(T.facet_en), "df": wd.df,
                          "Wald chi2": wd.chi2, "p": wd.p, "Terms": wd.terms.map(T.contrast_en), "N": wd.n, "SE type": wd.cov_type,
                          "Converged": wd.converged})
    else:
        a = pd.DataFrame()
    a = pd.concat([a, placeholders(pw, why=lambda k: "interaction_94 result file not found")], ignore_index=True)
    T.write_table("Table S10", "tableS10_interaction_tests", a,
                  "Mutually adjusted PRS x facet interaction: joint Wald test per facet (plan 9.4)",
                  ["03_中間結果/interaction_94/<trait>__<PGS>__wald.csv"], "tables_supp.tableS10",
                  note="Quantitative traits: linear model with HC3 SE; binary: logistic model.", count_cols=["N"], order=110)
    c, pc = _per_score_files(f, "{trait}__{pgs}__coef.csv")
    if len(c):
        cd = add_keys(c, "_trait", "_score")
        b = pd.DataFrame({"Trait": cd.Trait, "Trait (Chinese)": cd["Trait (Chinese)"], "Source category": cd["Source category"],
                          "PGS ID": cd["PGS ID"], "Term": cd.term.map(T.contrast_en), "Coefficient": cd.coef, "SE": cd.se,
                          "z": cd.z, "p": cd.p, "N": cd.n, "SE type": cd.cov_type, "Converged": cd.converged})
    else:
        b = pd.DataFrame()
    b = pd.concat([b, placeholders(pc, why=lambda k: "interaction_94 result file not found")], ignore_index=True)
    T.write_table("Table S10b", "tableS10b_interaction_coefficients", b, "Interaction model coefficients (PRS_z and PRS_z x subgroup terms)",
                  ["03_中間結果/interaction_94/<trait>__<PGS>__coef.csv"], "tables_supp.tableS10", count_cols=["N"], order=110.2)
    return a


def _all_or_per_score(folder, all_name, per_fmt, trait_col="性狀", score_col="分數"):
    p = os.path.join(folder, all_name)
    d = T.read_csv(p)
    if d is None or not len(d):
        d, _ = _per_score_files(folder, per_fmt)
        if len(d):
            d[trait_col], d[score_col] = d._trait, d._score
    if d is not None and len(d) and "合成" in d.columns:
        d = d[~d["合成"].astype(str).str.lower().eq("true")]
    present = set(zip(d[trait_col], d[score_col])) if (d is not None and len(d) and trait_col in d.columns) else set()
    return d, present, p


RECAL_Q = {"D": "D (mean |deviation from ideal| over 14 primary subgroups)", "全距": "Between-subgroup range",
           "平均區間寬度(全體)": "Mean interval width (overall)", "平均區間評分(全體)": "Mean interval score (overall)"}
RECAL_IND = {"cov": "Coverage (90% interval)", "width": "Mean interval width", "is": "Interval score", "bias": "Mean bias",
             "cov−0.90": "Coverage - 0.90", "oe": "O/E", "log_oe": "log(O/E)", "cal_slope": "Calibration slope"}
SPLIT_EN = {"time": "Time (train 2008–2017, evaluate 2018–2021)", "twb2": "TWB2-only training (evaluate 2018–2021)",
            "region_北": "Leave-one-region-out: North", "region_中": "Leave-one-region-out: Central",
            "region_南": "Leave-one-region-out: South", "region_東": "Leave-one-region-out: East"}


def _recal_cols(d, with_split=False):
    d2 = add_keys(d, "性狀", "分數")
    out = {"Trait": d2.Trait, "Trait (Chinese)": d2["Trait (Chinese)"], "Source category": d2["Source category"], "PGS ID": d2["PGS ID"]}
    if with_split:
        out["Split"] = d2["切分"].map(lambda s: SPLIT_EN.get(s, s))
    return d2, out


def tableS11():
    f = T.SRC["recal"]
    c, pc, p1 = _all_or_per_score(f, "recal_compare_ALL.csv", "recal_compare__{trait}__{pgs}.csv")
    if len(c):
        d2, o = _recal_cols(c)
        o.update({"Quantity": d2["量"].map(lambda s: RECAL_Q.get(s, s)), "Comparison": d2["比較"].str.replace("−", "-"),
                  "Estimate": d2["估計值"], "95% CI lower": d2["CI下界"], "95% CI upper": d2["CI上界"],
                  "Bootstrap replicates OK": d2["有效重抽數"], "Subgroups used in D": d2["D 所用子群數"],
                  "Analysis sample N": d2["分析樣本"], "R2 engine": d2["R2引擎"]})
        a = pd.DataFrame(o)
    else:
        a = pd.DataFrame()
    a = pd.concat([a, placeholders(pc, why=lambda k: "recalibration result not found")], ignore_index=True)
    T.write_table("Table S11", "tableS11_recalibration_compare", a,
                  "Recalibration methods (B0, B1, B2, R1, R2): mean deviation D, between-subgroup range, interval width and score; paired differences",
                  [T.rel(p1)], "tables_supp.tableS11",
                  note="Secondary comparison (plan 8.4): CIs reflect sampling variation of evaluation individuals only (evaluation individuals "
                       "resampled, predictions fixed). Counts quoted elsewhere (e.g. key_numbers) are numbers of scores whose paired-difference "
                       "95% interval lies entirely below (or above) zero. Interval widths are summarized as the median ratio to B0 with its range.",
                  count_cols=["Analysis sample N"], order=111)
    s, ps, p2 = _all_or_per_score(f, "recal_subgroup_ALL.csv", "recal_subgroup__{trait}__{pgs}.csv")
    if len(s):
        d2, o = _recal_cols(s)
        o.update({"Method": d2["方法"], "Metric": d2["指標"].map(lambda m: RECAL_IND.get(m, m)), "Facet": d2["面向"].map(T.facet_en),
                  "Subgroup": d2["子群"].map(T.sub_en), "N": d2["n"],
                  "Analyzable": d2["可分析"].map({True: "Yes", False: "No"}).fillna(d2["可分析"]),
                  "Estimate": d2["估計值"], "95% CI lower": d2["CI下界"], "95% CI upper": d2["CI上界"],
                  "Bootstrap replicates OK": d2["有效重抽數"], "Reason (original)": d2["不足原因"]})
        b = pd.DataFrame(o)
    else:
        b = pd.DataFrame()
    b = pd.concat([b, placeholders(ps, why=lambda k: "recalibration result not found")], ignore_index=True)
    T.write_table("Table S11b", "tableS11b_recalibration_subgroups", b, "Recalibration methods: subgroup coverage/width/score/bias (or O/E, slope)",
                  [T.rel(p2)], "tables_supp.tableS11", count_cols=["N"], order=111.2)
    return a


def tableS12():
    f = T.SRC["gen"]
    c, pc, p1 = _all_or_per_score(f, "gen_compare_ALL.csv", "gen_compare__{trait}__{pgs}.csv")
    if len(c):
        d2, o = _recal_cols(c, True)
        o.update({"Quantity": d2["量"].map(lambda s: RECAL_Q.get(s, s)), "Comparison": d2["比較"].str.replace("−", "-"),
                  "Estimate": d2["估計值"], "95% CI lower": d2["CI下界"], "95% CI upper": d2["CI上界"],
                  "Bootstrap replicates OK": d2["有效重抽數"], "Subgroups used in D": d2["D 所用子群數"]})
        a = pd.DataFrame(o)
    else:
        a = pd.DataFrame()
    a = pd.concat([a, placeholders(pc, why=lambda k: "internal-generalization result not found")], ignore_index=True)
    T.write_table("Table S12", "tableS12_generalization_compare", a,
                  "Internal generalization (time, TWB2-only training, leave-one-region-out): D, range, width and score per method",
                  [T.rel(p1)], "tables_supp.tableS12", order=112)
    s, ps, p2 = _all_or_per_score(f, "gen_subgroup_ALL.csv", "gen_subgroup__{trait}__{pgs}.csv")
    if len(s):
        d2, o = _recal_cols(s, True)
        o.update({"Method": d2["方法"], "Metric": d2["指標"].map(lambda m: RECAL_IND.get(m, m)), "Facet": d2["面向"].map(T.facet_en),
                  "Subgroup": d2["子群"].map(T.sub_en), "N": d2["n"],
                  "Analyzable": d2["可分析"].map({True: "Yes", False: "No"}).fillna(d2["可分析"]),
                  "Estimate": d2["估計值"], "95% CI lower": d2["CI下界"], "95% CI upper": d2["CI上界"],
                  "Bootstrap replicates OK": d2["有效重抽數"], "Reason (original)": d2["不足原因"]})
        b = pd.DataFrame(o)
        del s, d2
    else:
        b = pd.DataFrame()
    b = pd.concat([b, placeholders(ps, why=lambda k: "internal-generalization result not found")], ignore_index=True)
    T.write_table("Table S12b", "tableS12b_generalization_subgroups", b, "Internal generalization: subgroup results in the evaluation part",
                  [T.rel(p2)], "tables_supp.tableS12", count_cols=["N"], order=112.2)
    pre, pp, p3 = _all_or_per_score(f, "gen_preprocessing_ALL.csv", "gen_preprocessing__{trait}__{pgs}.csv")
    if pre is not None and len(pre) and "來源檔" in pre.columns:
        pre = pre.copy()
        tk = pre["來源檔"].str.extract(r"gen_preprocessing__([a-z0-9]+)__(PGS\d+)\.csv")
        pre["性狀"], pre["分數"] = tk[0], tk[1]
        d2, o = _recal_cols(pre, True)
        o.update({"Training N (analysis sample)": d2["訓練人數_分析樣本"], "Evaluation N (analysis sample)": d2["評估人數_分析樣本"],
                  "Training N (population)": d2["訓練人數_分析母群"], "Evaluation N (population)": d2["評估人數_分析母群"],
                  "PRS mean (training)": d2["PRS平均_訓練"], "PRS SD (training)": d2["PRS標準差_訓練"],
                  "PC1 quartile cut points (training)": d2["PC1切點_訓練"], "Genetic-distance centre PC1–PC10": d2["遺傳距離中心_PC1至PC10"]})
        c3 = pd.DataFrame(o)
        T.write_table("Table S12c", "tableS12c_generalization_preprocessing", c3, "Internal generalization: preprocessing re-estimated in each training part",
                      [T.rel(p3)], "tables_supp.tableS12",
                      count_cols=["Training N (analysis sample)", "Evaluation N (analysis sample)", "Training N (population)", "Evaluation N (population)"],
                      order=112.3)
    return a


SENS_DESC_EN = {"amb": "Keep strand-ambiguous variants (10.3)", "boot2000": "Main setting, 2,000 bootstrap replicates (10.7, pilot traits)",
                "chipmax": "Variant set S_chipmax, per-array maximal set (10.2 iv)", "chipstd": "PRS standardized within array (10.2 v)",
                "early_twb1": "Recruited 2008–2017, TWB1 (10.2 ii)", "early_twb2": "Recruited 2008–2017, TWB2 (10.2 ii)",
                "excl_sr": "Quantitative traits excluding self-reported related disease (10.4)",
                "fold_alt": "Alternative 5-fold split, seed 20261208 (10.7)", "info03": "INFO threshold 0.3 (10.3)",
                "info09": "INFO threshold 0.9 (10.3)", "main": "Main setting (consistency check)",
                "nopc": "Covariates without PCs (10.1)", "norelate": "Relatives retained; folds and bootstrap by family cluster (10.6 i)",
                "pc20": "Covariates with PC1–PC20 (10.1)", "rint": "Sex-specific rank-inverse-normal quantitative traits (10.4)",
                "twb1": "TWB1 only (10.2 i)", "twb2": "TWB2 only (10.2 i)", "twb2_early": "TWB2, recruited 2008–2017 (10.2 iii)",
                "twb2_late": "TWB2, recruited 2018–2021 (10.2 iii)", "with_wgs": "Sequenced participants added back (10.6 ii)",
                "labdef": "Binary traits with laboratory-only definitions (10.4)", "obesity30": "Obesity defined as BMI >= 30 (10.4)"}


def tableS13():
    sd = T.SRC["sens"]
    src = {k: os.path.join(sd, k + ".csv") for k in ("summary_vs_main", "pairs_10_2", "fold_alt_E2_E4", "boot1000_vs_2000",
                                                     "not_applicable", "match_rate_vs_accuracy")}
    conf = set(T.CONFIRM)
    s = T.read_csv_filtered(src["summary_vs_main"], lambda x: x[x.metric.isin(conf)])
    if s is not None and len(s):
        n0 = len(s)
        s = s.drop_duplicates()
        T.log_read(src["summary_vs_main"], "note", f"exact duplicate rows dropped: {n0 - len(s)}")
        d2 = add_keys(s)
        a = pd.DataFrame({"Trait": d2.Trait, "Trait (Chinese)": d2["Trait (Chinese)"], "Source category": d2["Source category"],
                          "PGS ID": d2["PGS ID"], "Variant": d2.variant, "Plan section": d2.sec.replace({"主設定(一致性檢查)": "Main (consistency check)"}),
                          "Variant description": d2.variant.map(lambda v: SENS_DESC_EN.get(v, v)),
                          "Facet": d2.facet.map(T.facet_en), "Subgroup": d2.subgroup.map(T.sub_en),
                          "Metric": d2.metric.map(lambda m: T.METRIC_EN.get(m, m)), "Variant N": d2.var_n,
                          "Variant estimate": d2.var_est, "Variant 95% CI lower": d2.var_lo, "Variant 95% CI upper": d2.var_hi,
                          "Variant bootstrap replicates": d2.var_nboot, "Variant status": d2.var_status.map(T.status_en),
                          "Main N": d2.main_n, "Main estimate": d2.main_est, "Main 95% CI lower": d2.main_lo,
                          "Main 95% CI upper": d2.main_hi, "Difference (variant - main)": d2.diff_var_minus_main,
                          "Score file version": d2.score_tag})
        present_pairs = set(zip(s.variant, s.trait, s.score))
        del s, d2
    else:
        a, present_pairs = pd.DataFrame(), set()
    a = pd.concat([a, placeholders({(t, p) for _, t, p in present_pairs},
                                   why=lambda k: "sensitivity summary_vs_main.csv not yet available (sensitivity analyses running)")],
                  ignore_index=True)
    T.write_table("Table S13", "tableS13_sensitivity_vs_main", a,
                  "Sensitivity analyses (plan 10): E1–E4 under each variant versus the main analysis",
                  [T.rel(src["summary_vs_main"])], "tables_supp.tableS13",
                  note="Confirmatory metrics only (incremental R2, 90% coverage, AUC, O/E, log(O/E), calibration slope); all metrics are in "
                       "03_中間結果/sensitivity/summary_vs_main.csv. Variant CIs use the first 200 replicates of the same resampling sequence.",
                  count_cols=["Variant N", "Main N"], order=113)
    pr = T.read_csv_filtered(src["pairs_10_2"], lambda x: x[x.metric.isin(conf)])
    if pr is not None and len(pr):
        d2 = add_keys(pr)
        b = pd.DataFrame({"Trait": d2.Trait, "Trait (Chinese)": d2["Trait (Chinese)"], "Source category": d2["Source category"],
                          "PGS ID": d2["PGS ID"], "Comparison": d2.pair, "Plan section": d2.sec,
                          "Group A": d2.group_a.map(lambda v: SENS_DESC_EN.get(v, v)), "Group B": d2.group_b.map(lambda v: SENS_DESC_EN.get(v, v)),
                          "Facet": d2.facet.map(T.facet_en), "Subgroup": d2.subgroup.map(T.sub_en),
                          "Metric": d2.metric.map(lambda m: T.METRIC_EN.get(m, m)), "Estimate A": d2.est_a, "Estimate B": d2.est_b,
                          "Difference (A - B)": d2.diff_a_minus_b, "95% CI lower": d2.lo, "95% CI upper": d2.hi,
                          "Bootstrap replicates OK": d2.n_boot_ok})
        T.write_table("Table S13b", "tableS13b_array_period_pairs", b, "Array and period contrasts (plan 10.2 i–iii): differences between groups",
                      [T.rel(src["pairs_10_2"])], "tables_supp.tableS13", order=113.2)
    else:
        T.write_nyp("Table S13b", "tableS13b_array_period_pairs", "Array and period contrasts (plan 10.2 i–iii): differences between groups", [T.rel(src["pairs_10_2"])], "tables_supp.tableS13", order=113.2)
    bt = T.read_csv(src["boot1000_vs_2000"])
    if bt is not None:
        bt = bt.drop_duplicates()
        d2 = add_keys(bt)
        c = pd.DataFrame({"Trait": d2.Trait, "PGS ID": d2["PGS ID"], "Facet": d2.facet.map(T.facet_en), "Subgroup": d2.subgroup.map(T.sub_en),
                          "Metric": d2.metric.map(lambda m: T.METRIC_EN.get(m, m)), "Estimate": d2.main_est,
                          "CI lower (1,000)": d2.lo_1000, "CI upper (1,000)": d2.hi_1000, "CI lower (2,000)": d2.lo_2000,
                          "CI upper (2,000)": d2.hi_2000, "Width ratio 2,000/1,000": d2.width_ratio_2000_over_1000})
        T.write_table("Table S13c", "tableS13c_boot1000_vs_2000", c, "Bootstrap 1,000 versus 2,000 replicates (plan 10.7, pilot traits)",
                      [T.rel(src["boot1000_vs_2000"])], "tables_supp.tableS13", order=113.3)
    else:
        T.write_nyp("Table S13c", "tableS13c_boot1000_vs_2000", "Bootstrap 1,000 versus 2,000 replicates (plan 10.7, pilot traits)", [T.rel(src["boot1000_vs_2000"])], "tables_supp.tableS13", order=113.3)
    na = T.read_csv(src["not_applicable"])
    if na is not None:
        d2 = add_keys(na)
        e = pd.DataFrame({"Trait": d2.Trait, "PGS ID": d2["PGS ID"], "Variant": d2.variant, "Plan section": d2.sec.replace({"主設定(一致性檢查)": "Main (consistency check)"}),
                          "Status": d2.status.map(T.status_en), "Reason (original)": d2.reason})
        T.write_table("Table S13d", "tableS13d_not_applicable", e, "Sensitivity analyses not applicable or not run, with reasons",
                      [T.rel(src["not_applicable"])], "tables_supp.tableS13", order=113.4)
    else:
        T.write_nyp("Table S13d", "tableS13d_not_applicable", "Sensitivity analyses not applicable or not run, with reasons", [T.rel(src["not_applicable"])], "tables_supp.tableS13", order=113.4)
    # 覆蓋表:變體 × 分數
    variants = sorted(set(SENS_DESC_EN) | {d for d in os.listdir(sd) if os.path.isdir(os.path.join(sd, d))})
    na_set = set(zip(na.variant, na.trait, na.score)) if na is not None else set()
    rows = []
    for _, r in T.master().iterrows():
        rec = {"Trait": r.trait_en, "PGS ID": r.pgs_id, "Source category": r.cat_label}
        for v in variants:
            k = (v, r.trait_key, r.pgs_id)
            if k in present_pairs:
                rec[v] = "In Table S13"
            elif k in na_set:
                rec[v] = "Not applicable (Table S13d)"
            elif v == "main":
                rec[v] = "Not run by design (consistency check for representative scores only)"
            elif os.path.exists(os.path.join(sd, v, f"{r.trait_key}__{r.pgs_id}__estimates.csv")):
                rec[v] = "Result file present; not yet in summary_vs_main.csv"
            else:
                rec[v] = T.NYP
        rows.append(rec)
    T.write_table("Table S13e", "tableS13e_sensitivity_coverage", pd.DataFrame(rows),
                  "Sensitivity analyses: availability per variant x score", [T.rel(src["summary_vs_main"]), "03_中間結果/sensitivity/<variant>/"],
                  "tables_supp.tableS13", order=113.5)
    return a


PH = "POST HOC (not in the pre-specified plan)"
JUDGE_COLS = {"judgment (i) 現行:θ̂": "Judgment (i) current centring: theta-hat",
              "judgment (ii) 偏誤校正:2θ̂ − mean(θ*)": "Judgment (ii) bias-corrected: 2 theta-hat - mean(theta*)",
              "judgment (iii) mean(θ*)": "Judgment (iii) bootstrap mean: mean(theta*)",
              "direction (i) 現行:θ̂": "Direction (i)", "direction (ii) 偏誤校正:2θ̂ − mean(θ*)": "Direction (ii)",
              "direction (iii) mean(θ*)": "Direction (iii)"}


def _ph_keys(d, tcol="trait", scol="score"):
    d2 = add_keys(d, tcol, scol)
    return d2


def _ph(tid, fname, d, title, sources, order, note, count_cols=()):
    if d is None:
        T.write_nyp(tid, fname, title, sources, "tables_supp." + fname.split("_")[0], order=order)
        return None
    d = d.copy()
    d.insert(0, "Analysis", PH)
    T.write_table(tid, fname, d, f"POST HOC: {title}", sources, "tables_supp." + fname.split("_")[0],
                  note="POST HOC analysis (not pre-specified; added after review). " + note, count_cols=count_cols, order=order)
    return d


def _fac(d, col="facet"):
    return d[col].map(T.facet_en)


def tableS22():
    """POST HOC:純共變項共同模型對 M0(posthoc_covariates_only_vs_m0_cells.csv;覆蓋率、O/E、校準斜率;一格一列)。"""
    p = T.agg_path("posthoc_covariates_only_vs_m0_cells.csv")
    p2 = T.agg_path("posthoc_covariates_only_vs_m0_summary.csv")
    d, sm = T.read_csv(p), T.read_csv(p2)
    a = None
    if d is not None:
        k = _ph_keys(d)
        a = pd.DataFrame({"Trait": k.Trait, "Trait (Chinese)": k["Trait (Chinese)"], "Source category": k["Source category"],
                          "PGS ID": k["PGS ID"], "Representative score": k.representative.map({True: "Yes", False: "No"}),
                          "Facet": _fac(k), "Subgroup": k.subgroup.map(T.sub_en),
                          "Metric": k.metric_m0.map(lambda m: T.METRIC_EN.get(m, m)), "N (M0)": k.m0_n, "M0 (with PRS)": k.m0,
                          "M0 status": k.m0_status.map(T.status_en), "Covariates-only (no PRS)": k.cov_only,
                          "Covariates-only status": k.cov_only_status.map(lambda x: "Analyzed" if x == "ok" else T.status_en(x)), "N (covariates-only)": k.cov_only_n,
                          "M0 - covariates-only": k.diff_m0_minus_cov_only,
                          "M0 point estimate outside tolerance": k.m0_outside_range.map({True: "Yes", False: "No"}),
                          "Covariates-only point estimate outside tolerance": k.cov_only_outside_range.map({True: "Yes", False: "No"})})
    _ph("Table S22", "tableS22_posthoc_covariates_only_vs_M0", a,
        "calibration of a covariates-only common model versus M0 (90% PI coverage, O/E, calibration slope), overall and primary subgroups, all scores",
        [T.rel(p)], 122,
        "One row per cell. Tolerance: coverage 0.88–0.92; O/E and calibration slope 0.90–1.10 (point estimates only). Figure S11 recomputes the "
        "representative-score comparison independently from posthoc_covariates_only_calibration.csv and the main estimates.",
        count_cols=["N (M0)", "N (covariates-only)"])
    b = None
    if sm is not None:
        b = sm.rename(columns={"scope": "Scope (original)", "cells": "Cells (original)", "metric": "Metric code", "n_cells": "Cells",
                               "corr": "Pearson r (M0 vs covariates-only)", "mean_abs_diff": "Mean |M0 - covariates-only|",
                               "mean_abs_dev_m0": "Mean |deviation from ideal|, M0", "mean_abs_dev_cov_only": "Mean |deviation from ideal|, covariates-only",
                               "n_outside_m0": "Cells outside tolerance, M0", "n_outside_cov_only": "Cells outside tolerance, covariates-only",
                               "n_outside_both": "Cells outside tolerance, both"})
        b["Scope (original)"] = b["Scope (original)"].replace({"代表分數": "Representative scores", "全部分數": "All scores"})
        b["Cells (original)"] = b["Cells (original)"].replace({"主要子群(不含全體)": "Primary subgroups (excluding overall)", "全體": "Overall"})
        b = b.rename(columns={"Scope (original)": "Scope", "Cells (original)": "Cells scope"})
    _ph("Table S22-summary", "tableS22_summary_posthoc_covariates_only_vs_M0", b, "covariates-only versus M0, summary by scope and metric",
        [T.rel(p2)], 122.1, "Deviation from ideal: coverage - 0.90, O/E - 1 and slope - 1 as defined in the source file.")
    return a


def tableS23():
    p, p2 = T.agg_path("posthoc_e4_e2_judgment_alt_centering.csv"), T.agg_path("posthoc_e4_e2_judgment_alt_centering_summary.csv")
    d, sm = T.read_csv(p), T.read_csv(p2)
    a = None
    if d is not None:
        k = _ph_keys(d)
        a = pd.DataFrame({"Trait": k.Trait, "Trait (Chinese)": k["Trait (Chinese)"], "Source category": k["Source category"],
                          "PGS ID": k["PGS ID"], "Representative score": k.representative.map({True: "Yes", False: "No"}),
                          "Facet": _fac(k), "Endpoint": k.endpoint.map(lambda x: T.ENDPOINT_EN.get(x, x)), "Subgroups (k)": k.k,
                          "All required subgroups analyzable": k.all_required_analyzable.map({True: "Yes", False: "No"}),
                          "Critical value (max-|t|)": k.crit})
        for zh, en in JUDGE_COLS.items():
            if zh in k.columns:
                a[en] = k[zh].map(T.judge_en) if zh.startswith("judgment") else k[zh].map(lambda x: T.contrast_en(x) if isinstance(x, str) else x)
        a["Changed under (ii)"] = k.changed_ii.map({True: "Yes", False: "No"})
        a["Changed under (iii)"] = k.changed_iii.map({True: "Yes", False: "No"})
    _ph("Table S23", "tableS23_posthoc_alt_centering_judgments", a,
        "interpretation-rule judgments for E2 and E4 under alternative centring of the simultaneous intervals",
        [T.rel(p)], 123,
        "(i) current pre-specified centring at the point estimate; (ii) bias-corrected centre 2 theta-hat - mean(theta*); (iii) bootstrap mean. "
        "Centre-sensitivity check with fixed half-width: all three intervals use the original centred max-|t| critical value and "
        "bootstrap standard errors, so the half-width is unchanged and only the centre moves; these are not re-constructed intervals. "
        "Same tolerance ranges; the pre-specified result is (i).")
    b = None
    if sm is not None:
        b = pd.DataFrame({"Scope": sm.scope.replace({"代表分數": "Representative scores", "全部分數": "All scores"}),
                          "Endpoint": sm.endpoint.map(lambda x: T.ENDPOINT_EN.get(x, x)),
                          "Alternative centring": sm.alternative.map(lambda x: x.replace("偏誤校正:", "bias-corrected: ") if isinstance(x, str) else x),
                          "Trait x facet cells": sm.n_cells, "Cells whose judgment changes": sm.n_changed,
                          "Changes (trait/score/facet: from -> to)": sm.changes.map(lambda x: _judge_changes_en(x)),
                          "Method": "Centre-sensitivity check (fixed half-width; only the centre moves)" if "method_note" in sm.columns else ""})
    _ph("Table S23-summary", "tableS23_summary_posthoc_alt_centering", b, "alternative centring: number of changed judgments",
        [T.rel(p2)], 123.1, "Counts of trait x facet cells whose judgment differs from the pre-specified centring (i).")
    return a


def _judge_changes_en(x):
    if not isinstance(x, str):
        return ""
    out = x
    for zh, en in sorted(T.JUDGE_EN.items(), key=lambda kv: -len(kv[0])):
        out = out.replace(zh, en)
    for zh, en in T.FACET_EN.items():
        out = out.replace("/" + zh, "/" + en)
    return out.replace("→", " -> ")


def tableS24():
    p, p2 = T.agg_path("posthoc_cal_slope_bootstrap_shift.csv"), T.agg_path("posthoc_cal_slope_shift_fixed_m0.csv")
    d, f = T.read_csv(p), T.read_csv(p2)
    a = None
    if d is not None:
        k = _ph_keys(d)
        a = pd.DataFrame({"Trait": k.Trait, "Trait (Chinese)": k["Trait (Chinese)"], "Source category": k["Source category"],
                          "PGS ID": k["PGS ID"], "Facet": _fac(k), "Subgroup": k.subgroup.map(T.sub_en),
                          "Calibration slope, point estimate": k.point, "Bootstrap mean": k.boot_mean,
                          "Shift (bootstrap mean - point)": k["shift"], "Bootstrap SD": k.boot_sd, "Shift / SD": k.shift_over_sd,
                          "Percentile 95% CI lower": k.pct_lo, "Percentile 95% CI upper": k.pct_hi,
                          "Point estimate outside percentile CI": k.point_outside_pct_ci.map({True: "Yes", False: "No"})})
    _ph("Table S24", "tableS24_posthoc_cal_slope_bootstrap_shift", a,
        "calibration-slope (E4) bootstrap shift: point estimate, bootstrap centre, shift and percentile CI, all binary scores",
        [T.rel(p)], 124, "Main-analysis bootstrap (M0 refitted in each replicate).")
    b = None
    if f is not None:
        k = _ph_keys(f)
        b = pd.DataFrame({"Trait": k.Trait, "PGS ID": k["PGS ID"],
                          "Resampling scheme": k.scheme.replace({"主分析:每次重抽都重擬合 M0(前 200 次)": "Main: M0 refitted in each replicate (first 200 replicates)",
                                                                 "事後:M0 預測固定,只重抽評估個案": "Post hoc: M0 predictions fixed, evaluation individuals resampled"}),
                          "Replicates": k.nboot, "Point estimate": k.point, "Bootstrap mean": k.boot_mean, "Shift": k["shift"],
                          "Bootstrap SD": k.boot_sd, "Shift / SD": k.shift_over_sd, "Percentile 95% CI lower": k.pct_lo,
                          "Percentile 95% CI upper": k.pct_hi,
                          "Point estimate outside percentile CI": k.point_outside_pct_ci.map({True: "Yes", False: "No"})})
    _ph("Table S24b", "tableS24b_posthoc_cal_slope_fixed_m0", b,
        "calibration-slope shift with M0 refitted versus M0 predictions fixed (overall, one score)", [T.rel(p2)], 124.1,
        "Tests whether the bootstrap shift arises from refitting M0 within each replicate.")
    return a


def tableS25():
    p = T.agg_path("posthoc_kin_pairs_coverage.csv")
    d = T.read_csv(p)
    a = None
    if d is not None:
        a = d.rename(columns={"item": "Item (original)", "value": "Value"})
    _ph("Table S25", "tableS25_posthoc_kinship_pair_coverage", a,
        "relative-pair file coverage for the kinship sensitivity analysis (10.6 i): aggregate counts and ID-mapping steps", [T.rel(p)], 125,
        "Aggregate counts only (no identifiers). Fallback rule stated post hoc: cluster folds and cluster bootstrap only if coverage >= 95%, "
        "otherwise report E1 and E3 only.", count_cols=["Value"])
    return a


def tableS26():
    sd = T.SRC["sens"]
    p, p2 = os.path.join(sd, "execution_manifest.csv"), os.path.join(sd, "execution_reconciliation.csv")
    d, r = T.read_csv(p), T.read_csv(p2)
    if d is not None:
        k = _ph_keys(d)
        a = pd.DataFrame({"Trait": k.Trait, "PGS ID": k["PGS ID"], "Variant": k.variant,
                          "Variant description": k.variant.map(lambda v: SENS_DESC_EN.get(v, v)),
                          "Plan section": k.sec.replace({"主設定(一致性檢查)": "Main (consistency check)"}),
                          "Status": k.status.replace({"完成": "Done", "不適用": "Not applicable", "依設計未跑": "Not run by design"}),
                          "Reason (original)": k.reason, "Estimates file present": k.has_estimates.map({True: "Yes", False: "No"}),
                          "Batch-log entries": k.n_log_entries, "Batch return code": k.log_rc, "Batch log": k.logs})
        T.write_table("Table S26", "tableS26_sensitivity_execution_manifest", a,
                      "Sensitivity analyses: execution manifest (variant x score; done, not applicable, not run by design)",
                      [T.rel(p)], "tables_supp.tableS26",
                      note="Execution record added after review; reconciles Table S13e and the batch logs (Table S26b).", order=126)
    else:
        T.write_nyp("Table S26", "tableS26_sensitivity_execution_manifest", "Sensitivity execution manifest", [T.rel(p)], "tables_supp.tableS26", order=126)
    if r is not None:
        r = r.copy()
        r["count"] = r["count"].map(lambda v: "" if pd.isna(v) else int(v))
        T.write_table("Table S26b", "tableS26b_sensitivity_execution_reconciliation",
                      r.rename(columns={"item": "Item (original)", "count": "Number of jobs or variant x score combinations"}),
                      "Sensitivity analyses: reconciliation of the execution manifest with batch logs", [T.rel(p2)], "tables_supp.tableS26",
                      note="Counts are jobs or variant x score combinations, not persons. Table S13 contains 1,230 variant x score combinations "
                           "(PGS ID x variant), of which 1,192 belong to variants other than the main-setting consistency check (29) and the "
                           "2,000-replicate pilot diagnostic (9). 1,345 is the number of jobs returning successfully in the second batch log "
                           "(1,097 now done, 248 not applicable). Status is taken from the result folders (meta.json); batch logs are used only "
                           "for reconciliation.", order=126.1)
    return None


def tableS27():
    p, p2 = T.agg_path("posthoc_check_failfrac_boundary.csv"), T.agg_path("posthoc_rint_infold_check.csv")
    d, r = T.read_csv(p), T.read_csv(p2)
    a = None
    if d is not None:
        a = d.rename(columns={"source": "Source (original)", "n_tests": "Tests", "max_fail_frac": "Max failed-replicate fraction",
                              "n_fail_frac_gt0": "Tests with any failed replicate", "n_between_4_and_6pct": "Tests with failed fraction 4–6%",
                              "n_exactly_5pct": "Tests with failed fraction exactly 5%", "n_status_changed_by_fix": "Tests whose status changes with the integer-count fix",
                              "n_untestable_in_file": "Untestable tests in file", "note": "Note (original)"})
    _ph("Table S27", "tableS27_posthoc_failfrac_boundary", a,
        "check of the 5% failed-replicate boundary (plan 9.1) after switching to integer failure counts", [T.rel(p)], 127,
        "The previous floating-point comparison could classify exactly 5% failures as untestable; counts of tests, not persons.")
    b = None
    if r is not None:
        k = _ph_keys(r)
        b = pd.DataFrame({"Trait": k.Trait, "PGS ID": k["PGS ID"], "Facet": _fac(k), "Subgroup": k.subgroup.map(T.sub_en), "N": k.n,
                          "90% PI coverage, rank-inverse-normal (current: ranks on whole population)": k.cov90_rint_current,
                          "90% PI coverage, rank-inverse-normal (ranks within training folds)": k.cov90_rint_infold,
                          "Difference (in-fold - current)": k.diff_infold_minus_current})
    _ph("Table S27b", "tableS27b_posthoc_rint_infold_check", b,
        "rank-inverse-normal sensitivity (10.4): ranks computed on the whole population versus within training folds (pilot traits)",
        [T.rel(p2)], 127.1, "Checks whether computing ranks before fold splitting affects coverage.", count_cols=["N"])
    return a


# ---------------------------------------------------------------- S14–S20
def tableS14():
    dd = T.SRC["dual"]
    src = [os.path.join(dd, f) for f in ("score_summary.csv", "genotype_concordance.csv", "site_mapping_steps.csv", "check_summary.csv")]
    s = T.read_csv(src[0])
    M = T.master()
    s = s.assign(_t=s.pgs_id.map(dict(zip(M.pgs_id, M.trait_key))))
    d2 = add_keys(s, "_t", "pgs_id")
    keep = [c for c in s.columns if c not in ("pgs_id", "trait", "category", "_t")]
    ren = {"n_file": "Variants in file", "sum_abs_w": "Sum |weight|", "n_rows_at_common_positions": "Rows at common directly genotyped positions",
           "n_oa_inferred_used": "OA inferred (used)", "n_flip_TWB1": "Complemented (TWB1)", "n_flip_TWB2": "Complemented (TWB2)",
           "excl_oa_inf_pos_absent": "Excluded: OA inference, position absent", "n_dropped_all_missing": "Variants dropped: all genotypes missing",
           "n_usable": "Usable variants", "wprop_usable": "Usable, |w|-weighted proportion",
           "excl_oa_inf_ea_not_in_bim": "Excluded: OA inference, EA not in alleles", "excl_allele_mismatch": "Excluded: allele mismatch",
           "status": "Status", "n_people": "N (dual-array persons)", "corr": "Pearson correlation", "mean_TWB1": "Mean (TWB1)",
           "mean_TWB2": "Mean (TWB2)", "mean_diff_TWB2_minus_TWB1": "Mean difference (TWB2 - TWB1)", "sd_TWB1": "SD (TWB1)",
           "sd_TWB2": "SD (TWB2)", "sd_ratio_TWB2_over_TWB1": "SD ratio (TWB2/TWB1)", "n_top10_TWB1": "N in top 10% (TWB1)",
           "top10_agree_prop": "Top-10% agreement", "spearman": "Spearman correlation"}
    ren.update({c: c.replace("zdiff_common_", "z difference (common standardization) ").replace("zdiff_within_", "z difference (within-array standardization) ")
                for c in keep if c.startswith("zdiff")})
    a = pd.concat([d2[["Trait", "Trait (Chinese)", "Source category", "PGS ID"]], d2[keep].rename(columns=ren)], axis=1)
    a["Status"] = a["Status"].map(T.status_en)
    T.write_table("Table S14", "tableS14_dual_array", a,
                  "Same-person dual-array comparison (exploratory, plan 10.8): scores computed on directly genotyped common positions",
                  [T.rel(src[0])], "tables_supp.tableS14",
                  note="1,488 persons with both arrays (mostly imputation-panel members; not representative). Decoding checks (Table S14d) are "
                       "reported as all within the pre-set tolerance (relative 1e-9). Plan 10.8 point 4 "
                       "(conversion of both scores to M0 predictions and the proportion crossing risk-decile boundaries) was NOT run: "
                       "the common directly genotyped positions carry only 5–15% of each score's weight, and the mean, SD and M0 "
                       "coefficient of such a subset score do not exist in the analysis population (the main analysis uses the full "
                       "variant set S), so applying the S coefficient would conflate two different scores. Reported instead: paired "
                       "differences after standardizing within these persons and top-10% agreement (plan change log, 2026-12-08; Table S19). "
                       f"{int((s.status == '位點不足,未分析').sum())} of {len(s)} scores are 'too few usable variants' by the plan rule.",
                  count_cols=["N (dual-array persons)", "N in top 10% (TWB1)"], order=114)
    for i, (tid, nm, title) in enumerate([("Table S14b", "tableS14b_dual_array_genotype_concordance", "Dual-array genotype concordance at common positions"),
                                          ("Table S14c", "tableS14c_dual_array_site_mapping", "Dual-array common-position mapping steps"),
                                          ("Table S14d", "tableS14d_dual_array_check", "Dual-array decoding check summary")]):
        d = T.read_csv(src[i + 1])
        if d is None:
            continue
        d = d.rename(columns={"項目": "Item (original)", "值": "Value", "步驟": "Step (original)", "位點數": "Variants", "說明": "Note (original)"})
        if "Value" in d.columns:
            d["Value"] = d["Value"].replace({"是": "Yes (all within the pre-set tolerance, relative 1e-9)", "否": "No"})
        T.write_table(tid, nm, d, title, [T.rel(src[i + 1])], "tables_supp.tableS14", order=114.1 + i / 10)
    return a


def tableS15():
    p = T.agg_path("batch_icc_10_9.csv")
    d = T.read_csv(p)
    if d is not None:
        d2 = add_keys(d)
        a = pd.DataFrame({"Trait": d2.Trait, "Trait (Chinese)": d2["Trait (Chinese)"], "Source category": d2["Source category"],
                          "PGS ID": d2["PGS ID"], "Array": d2.chip,
                          "Outcome": d2.value.map({"PRS_z": "PRS_z", "M0 折外殘差": "M0 out-of-fold residual"}).fillna(d2.value),
                          "N": d2.n, "Batches": d2.n_batches, "Batches excluded (<100 persons)": d2.n_batches_excluded_lt_min,
                          "Between-batch variance": d2.var_batch, "Residual variance": d2.var_resid, "ICC (REML)": d2.icc,
                          "Converged": d2.converged, "ICC (ANOVA)": d2.icc_anova, "ANOVA F": d2.anova_F, "Method (original)": d2.method})
        present = set(zip(d.trait, d.score))
    else:
        a, present = pd.DataFrame(), set()
    a = pd.concat([a, placeholders(present, why=lambda k: "not in batch_icc_10_9.csv")], ignore_index=True)
    T.write_table("Table S15", "tableS15_batch_icc", a, "Between-batch variation within array (exploratory, plan 10.9)",
                  [T.rel(p)], "tables_supp.tableS15", count_cols=["N"], order=115)
    return a


def tableS16():
    p = T.agg_path("table_S16_power.csv")
    d = T.read_csv(p)
    if d is None:
        a = pd.DataFrame([{"Trait": T.NYP}])
    else:
        a = pd.DataFrame({"Trait": d.trait.map(T.TRAIT_EN), "Trait type": d.ttype.map({"quant": "Quantitative", "binary": "Binary"}),
                          "Facet": d.facet.map(T.facet_en), "Pair": d.pair.map(lambda s: " vs ".join(T.sub_en(x) for x in str(s).split(" vs "))),
                          "N group 1": d.n_1, "N group 2": d.n_2, "Cases group 1": d.cases_1, "Cases group 2": d.cases_2,
                          "Critical value (original)": d.critical_value, "Critical value": d.crit, "Endpoint": d.endpoint.map(lambda s: T.ENDPOINT_EN.get(s, s)),
                          "Assumed true value": d.assumed, "Minimum detectable difference": d.mdd,
                          "Minimum detectable relative difference": d.mdd_relative, "Note (original)": d.note,
                          "Critical value source (original)": d.crit_source})
    T.write_table("Table S16", "tableS16_power", a, "Precision: minimum detectable differences with the frozen subgroup sizes (plan 9.6)",
                  [T.rel(p)], "tables_supp.tableS16", count_cols=["N group 1", "N group 2", "Cases group 1", "Cases group 2"],
                  note="Illustrates precision only; does not change any analysis.", order=116)
    return a


def tableS17():
    src = [T.agg_path("inference_judgments_tpmi.csv"), T.agg_path("inference_family_tests.csv")]
    jt = T.read_csv(src[0])
    M = T.master()
    tp = M[M.category == "a"]
    # S17:TPMI 的判讀(並列,非確認性)
    if jt is not None:
        d2 = add_keys(jt)
        a = pd.DataFrame({"Trait": d2.Trait, "Trait (Chinese)": d2["Trait (Chinese)"], "PGS ID": d2["PGS ID"],
                          "Facet": d2.facet.map(T.facet_en), "Endpoint": d2.endpoint.map(lambda s: T.ENDPOINT_EN.get(s, s)),
                          "Judgment (same rule, non-confirmatory)": d2.judgment.map(T.judge_en),
                          "Detail": d2.detail.map(lambda s: T.contrast_en(s) if isinstance(s, str) else "")})
        present = set(zip(jt.trait, jt.score))
    else:
        a, present = pd.DataFrame(), set()
    miss = [dict(Trait=r.trait_en, **{"Trait (Chinese)": r.trait_zh, "PGS ID": r.pgs_id,
                                       "Judgment (same rule, non-confirmatory)": f"{T.NYP} (not in inference_judgments_tpmi.csv)"})
            for _, r in tp.iterrows() if (r.trait_key, r.pgs_id) not in present]
    a = pd.concat([a, pd.DataFrame(miss)], ignore_index=True)
    a["Note"] = T.TPMI_NOTE
    T.write_table("Table S17", "tableS17_tpmi_judgments", a,
                  "TPMI scores: interpretation rule applied in parallel (non-confirmatory; individual overlap with TWB)",
                  [T.rel(src[0])], "tables_supp.tableS17", order=117)
    ft = T.read_csv(src[1])
    if ft is not None:
        f = ft[ft.family.isin(["A_TPMI", "B_TPMI"])]
        d2 = add_keys(f)
        b = pd.DataFrame({"Trait": d2.Trait, "PGS ID": d2["PGS ID"], "Facet": d2.facet.map(T.facet_en),
                          "Metric": d2.metric.map(lambda m: T.METRIC_EN.get(m, m)), "Family": d2.family.map(lambda s: T.FAMILY_EN.get(s, s)),
                          "Wald T": d2["T"], "df": d2.df, "p (unadjusted)": d2.p, "p (Holm, within TPMI family)": d2.p_holm,
                          "q (BH, reference only)": d2.q_bh, "Holm-significant": d2.holm_sig.map({True: "Yes", False: "No"}),
                          "Relative range RR": _opt(d2, "RR"), "RR 95% CI lower": _opt(d2, "RR_lo"), "RR 95% CI upper": _opt(d2, "RR_hi"),
                          "Absolute range": _opt(d2, "abs_range"), "Absolute range 95% CI lower": _opt(d2, "abs_range_lo"),
                          "Absolute range 95% CI upper": _opt(d2, "abs_range_hi"), "Note": T.TPMI_NOTE})
        T.write_table("Table S17b", "tableS17b_tpmi_tests", b, "TPMI scores: heterogeneity tests (separate Holm families; non-confirmatory)",
                      [T.rel(src[1])], "tables_supp.tableS17", order=117.2)
    return a


def _md_hash(path):
    import hashlib
    h1, h2 = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h1.update(b)
            h2.update(b)
    return h1.hexdigest(), h2.hexdigest()


def tableS18():
    rows = [dict(Item="Python", Version=platform.python_version(), Source="this run (make_all.py)"),
            dict(Item="Platform", Version=platform.platform(), Source="this run (make_all.py)")]
    for m in ["numpy", "pandas", "scipy", "matplotlib", "openpyxl", "statsmodels", "sklearn", "pyarrow"]:
        try:
            v = importlib.import_module(m).__version__
        except Exception as e:  # noqa: BLE001
            v = f"not available ({type(e).__name__})"
        rows.append(dict(Item=("scikit-learn" if m == "sklearn" else m), Version=v, Source="this run (make_all.py)"))
    # 主分析各分數 meta.json 記錄的版本
    vers = {}
    for (t, p), info in T.analysis_index().items():
        for k, v in ((info.get("meta") or {}).get("versions") or {}).items():
            vers.setdefault((k, str(v)), []).append(p)
    for (k, v), ps in sorted(vers.items()):
        rows.append(dict(Item=f"{k} (recorded by main analysis)", Version=v, Source=f"analysis meta.json ({len(ps)} scores)"))
    a = pd.DataFrame(rows)
    T.write_table("Table S18", "tableS18a_software", a, "Software versions", ["this run", "03_中間結果/analysis/*__meta.json"],
                  "tables_supp.tableS18", order=118)
    # 種子
    seeds = [dict(Item="Main seed (config.SEED; folds, bootstrap)", Value=T.C.SEED, Source="02_程式/config.py"),
             dict(Item="Bootstrap replicates (main)", Value=T.C.N_BOOT, Source="02_程式/config.py"),
             dict(Item="Outer folds", Value=T.C.N_FOLDS, Source="02_程式/config.py")]
    ms = sorted({(info.get("meta") or {}).get("seed") for info in T.analysis_index().values() if info.get("meta")} - {None})
    for s in ms:
        seeds.append(dict(Item="Seed recorded in analysis meta.json", Value=s, Source="03_中間結果/analysis/*__meta.json"))
    br = sorted({(info.get("meta") or {}).get("boot_rng") for info in T.analysis_index().values() if info.get("meta")} - {None})
    for s in br:
        seeds.append(dict(Item="Bootstrap generator (original)", Value=s, Source="03_中間結果/analysis/*__meta.json"))
    sm = T.read_csv_filtered(os.path.join(T.SRC["sens"], "summary_vs_main.csv"), lambda x: x.drop_duplicates(["variant", "variant_desc"]),
                             usecols=["variant", "variant_desc"])
    if sm is not None:
        for _, r in sm.drop_duplicates().iterrows():
            m = re.search(r"(種子 \d+|SEED\+\d+)", str(r.variant_desc))
            if m:
                seeds.append(dict(Item=f"Sensitivity variant '{r.variant}'", Value=m.group(1).replace("種子", "seed"),
                                  Source="03_中間結果/sensitivity/summary_vs_main.csv"))
    b = pd.DataFrame(seeds)
    T.write_table("Table S18b", "tableS18b_seeds", b, "Random seeds and resampling settings", ["02_程式/config.py", "analysis meta.json"],
                  "tables_supp.tableS18", order=118.1)
    p = os.path.join(T.SRC["scores_check"], "download_log.csv")
    d = T.read_csv(p)
    c = pd.DataFrame({"Source": d.source, "ID": d.id, "Trait (Chinese)": d.trait, "URL": d.url, "Status": d.status,
                      "Downloaded (UTC)": d.download_time_utc, "Bytes": d.bytes, "MD5": d.md5, "SHA256": d.sha256,
                      "Official MD5": d.official_md5, "MD5 matches official": d.md5_match, "Note (original)": d.note})
    c.insert(2, "Trait", c["Trait (Chinese)"].map(prs_trait_en))
    T.write_table("Table S18c", "tableS18c_download_hashes", c, "Downloaded scoring files: MD5 and SHA256",
                  [T.rel(p)], "tables_supp.tableS18", order=118.2)
    return a


def tableS19():
    text = open(T.PLAN, encoding="utf-8").read()
    m = re.search(r"## 12\. 更改紀錄\n(.*?)\n## 13\.", text, re.S)
    rows = []
    if m:
        for line in m.group(1).splitlines():
            line = line.strip()
            if not line.startswith("|") or set(line) <= set("|-: "):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cells[0] == "日期時間":
                continue
            rows.append(cells)
    d = pd.DataFrame(rows, columns=["Date", "Change (original)", "Reason (original)", "Results seen at the time (original)"][:len(rows[0])] if rows else None)
    d.insert(0, "No.", range(1, len(d) + 1))
    T.write_table("Table S19", "tableS19_change_log", d, "Analysis plan change log (plan section 12; transcribed verbatim)",
                  [T.rel(T.PLAN)], "tables_supp.tableS19",
                  note="Text transcribed verbatim from the finalized plan (Chinese); translate for submission.", order=119)
    return d


def tableS20():
    p = os.path.join(T.SRC["step0"], "retention_by_subgroup.csv")
    p2 = os.path.join(T.SRC["step0"], "sample_flow.csv")
    d = T.read_csv(p)
    a = pd.DataFrame({"Facet": d["面向"].map(T.facet_en), "Subgroup": d["子群"].map(T.sub_en), "Linkable N": d["可連結人數"],
                      "Analysis population N": d["分析母群人數"], "Retention": d["保留率"]})
    T.write_table("Table S20", "tableS20_retention", a, "Retention from the linkable sample (145,949) to the analysis population, by subgroup",
                  [T.rel(p)], "tables_supp.tableS20", count_cols=["Linkable N", "Analysis population N"], order=120)
    f = T.read_csv(p2)
    if f is not None:
        b = f.rename(columns={"步驟": "Step (original)", "人數": "N", "已知人數": "N known from inventory", "一致": "Consistent"})
        b["Consistent"] = b["Consistent"].map({"是": "Yes", "否": "No"}).fillna("")
        T.write_table("Table S20b", "tableS20b_sample_flow", b, "Sample flow (plan 4.1)", [T.rel(p2)], "tables_supp.tableS20",
                      count_cols=["N", "N known from inventory"], order=120.1)
    return a


TABLES = {f"tableS{i}": globals()[f"tableS{i}"] for i in range(1, 21)}
TABLES = {**{k: v for k, v in TABLES.items() if k in ("tableS1", "tableS2", "tableS3")}, "tableS3b": tableS3b,
          **{k: v for k, v in TABLES.items() if k not in ("tableS1", "tableS2", "tableS3")}, "tableS22": tableS22,
          "tableS23": tableS23, "tableS24": tableS24, "tableS25": tableS25, "tableS26": tableS26, "tableS27": tableS27}
