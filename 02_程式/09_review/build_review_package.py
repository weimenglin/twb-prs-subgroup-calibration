#!/usr/bin/env python3
"""(GCST 加六位數字是 GWAS Catalog 編號,與 Release_No 同型態,已排除;位點數、檢定數、判讀格數等非人數的 n_ 欄不檢查。)
建立 Codex 第二次審查的材料夾(06_Codex審查材料/round2/),只放檢查過的彙總層級材料,並逐檔檢查:
(1) 沒有個人層級格式(parquet/bed/fam/npz);(2) 沒有像樣本編號的欄名或字串;(3) 人數欄沒有 1–9 的值。
檢查結果寫到 round2/_package_check.csv;有任何問題就以非零碼結束。"""
import os, re, shutil, sys, csv, glob
import pandas as pd
P = "/mnt/d/aris/twb_prs_calibration"; OUT = f"{P}/06_Codex審查材料/" + (sys.argv[1] if len(sys.argv) > 1 else "round2")
if os.path.exists(OUT): shutil.rmtree(OUT)
os.makedirs(OUT)
def cp(src, dst):
    d = os.path.join(OUT, dst); os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copy2(src, d)
# 1 定義與計畫
for f in ("00_A研究定義摘要.md", "01_分析計畫.md", "02_Codex第一次審查處理紀錄.md", "03_Codex第二次審查處理紀錄.md"): cp(f"{P}/01_分析計畫/{f}", f"plan/{f}")
# 2 程式
for root, _, files in os.walk(f"{P}/02_程式"):
    if "__pycache__" in root: continue
    for f in files:
        if f.endswith((".py", ".sh", ".md", ".ps1")): cp(os.path.join(root, f), "code/" + os.path.relpath(os.path.join(root, f), f"{P}/02_程式"))
for f in glob.glob(f"{P}/05_最終交付/_build/*.py") + glob.glob(f"{P}/05_最終交付/_build_slides/*.py"): cp(f, "code/deliverable_build/" + os.path.basename(f))
# 3 彙總結果
M = f"{P}/03_中間結果"
sel = [("prs_survey", ["prs_selected.csv", "prs_selection_log.csv", "overlap_evidence_selected.csv", "prs_candidates.csv", "tpmi_twb_relationship.md", "references_verified.csv"]),
       ("scores_check", ["score_file_check.csv", "download_log.csv", "phenotype_mapping.csv", "phenotype_mapping_notes.md", "published_twb_performance.csv", "references_added_phenomap.csv", "tpmi_pheweb_vs_catalog.csv"]),
       ("step0_frozen", None), ("scoring/all", None), ("dualchip", None),
       ("analysis", ["inference_*.csv", "source_comparison_9_5.csv", "h1b_genetic_distance_vs_context.csv", "table_S5_missing_by_subgroup.csv", "batch_icc_10_9.csv", "table_S16_power.csv", "posthoc_*.csv", "check_egfr_score_direction.csv"]),
       ("recalibration", ["recal_compare_ALL.csv", "recal_notes_ALL.csv", "b0_vs_main_engine.csv"]),
       ("internal_generalization", ["gen_compare_ALL.csv", "gen_notes_ALL.csv"]),
       ("sensitivity", ["execution_manifest.csv", "execution_reconciliation.csv", "not_applicable.csv", "check_main_consistency.csv", "fold_alt_E2_E4.csv", "boot1000_vs_2000.csv", "match_rate_vs_accuracy.csv"])]
for sub, pats in sel:
    files = []
    if pats is None: files = [f for f in glob.glob(f"{M}/{sub}/*") if os.path.isfile(f)]
    else:
        for p in pats: files += glob.glob(f"{M}/{sub}/{p}")
    for f in files:
        if f.endswith((".csv", ".md", ".json")): cp(f, f"results/{sub}/" + os.path.basename(f))
# 代表分數的逐子群結果(主分析原始輸出)
rep = pd.read_csv(f"{M}/analysis/inference_judgments_representative.csv")[["trait", "score"]].drop_duplicates()
for r in rep.itertuples():
    for k in ("estimates", "heterogeneity", "simultaneous"): cp(f"{M}/analysis/{r.trait}__{r.score}__{k}.csv", f"results/analysis_representative/{r.trait}__{r.score}__{k}.csv")
# 4 表圖(大表只放 <8 MB 的;完整清單在 README)
T = f"{P}/04_表圖"
for f in glob.glob(f"{T}/tables/*.csv"):
    cp(f, "tables/" + os.path.basename(f))   # 全部表(含大表),不設大小上限(Codex 第二次審查第 6 點)
for f in ("README.md", "key_numbers.md", "key_numbers.csv", "completeness_check.csv", "mask_scan.csv", "mask_scan_columns.csv", "mask_scan_files.csv", "spotcheck_result.csv"): cp(f"{T}/{f}", "tables_meta/" + f)
for f in glob.glob(f"{T}/figures/*.png"): cp(f, "figures/" + os.path.basename(f))
# 5 論文與簡報文字
D = f"{P}/05_最終交付"
for f in ("Manuscript_draft.md", "Supplementary_text.md", "manuscript_numbers_log.csv", "references_verified_manuscript.csv", "簡報逐頁文字.md"): cp(f"{D}/{f}", "deliverables/" + f)
for f in ("README.md", "_check_report.txt"):
    if os.path.exists(f"{D}/_build_slides/{f}"): cp(f"{D}/_build_slides/{f}", "deliverables/slides_build_" + f)
for f in ("C1_quant_traits.csv", "A3_callrate.csv", "INVENTORY_REPORT.md"): cp(f"{M}/twb_inventory/{f}", "results/twb_inventory/" + f)
for f in ("Manuscript_draft.md", "Supplementary_text.md"):   # 圖片連結改指本包的 figures/
    q = os.path.join(OUT, "deliverables", f); t = open(q, encoding="utf-8").read()
    t = re.sub(r"\]\((?:\.\./)*04_表圖/figures/", "](../figures/", t); open(q, "w", encoding="utf-8").write(t)
# ---- 檢查 ----
ID_COL = re.compile(r"(geno_id|^iid$|^fid$|release_no|twb[12]_id|sample_name|sample_id|個案編號|樣本編號)", re.I)
ID_VAL = re.compile(r"\b(?:[A-Z]{3}\d_\d{8}[A-Z]|[A-Z]{2}\d[A-Z]_\d{8}[A-Z]|[A-Z]{2}\d{2}_\d{8}[A-Z]|(?!GCST|AAAA)[A-Z]{4}\d{6}|\d{4}[A-Z]{3}\d-\d{2}-[A-Z]\d{2}|\d{4}-\d{2}-[A-Z]\d{2}|[A-Z]{3}\d{4}[A-Z]\d{2})\b")
CNT = re.compile(r"^(n|n_.*|cases?|controls?|人數|病例數?|對照數?|n_total|N|Cases|Controls|n_case|n_ctrl|n_eval|n_train|n_missing_genotypes|缺失人數|一致人數|不一致人數|.*人數)$")
SKIPCNT = re.compile(r"(n_boot|n_tests|n_holm|n_file|n_S|n_match|n_var|n_flip|n_amb|n_indel|n_oa|n_diff|n_traits|n_cells|n_scores|n_untest|n_rows|n_cand|n_weight|n_non|n_hm|n_allele|n_dup|n_nonfinite|n_param|n_iter|n_feature|n_folds|n_sub|n_groups|n_batches|n_pairs|n_swapped|n_cross|n_boot_ok|n_nonamb|n_strata|n_fallback|n_cols|n_variants|n_ambiguous|n_usable|n_common|n_used|n_sites|n_無法判定|n_校準不良|n_可接受|n_效應過弱|n_有實質差異|n_等效|n_dropped|n_position|n_ea|n_of|n_other|n_runs|n_fail_frac|n_between|n_outside|n_changed|n_log_entries|n_digits|n_reps|n_datasets|n_splits|n_variant)", re.I)
rows = []; bad = 0
for root, _, files in os.walk(OUT):
    for f in files:
        p = os.path.join(root, f); rel = os.path.relpath(p, OUT); issue = []
        if f.endswith((".parquet", ".bed", ".fam", ".npz", ".pkl", ".npy", ".feather")): issue.append("個人層級格式")
        if f.endswith((".csv", ".md", ".py", ".json", ".sh", ".ps1")):
            txt = open(p, encoding="utf-8", errors="replace").read()
            m = ID_VAL.findall(txt)
            if m: issue.append(f"疑似樣本編號字串 {len(m)} 處,例型態 {re.sub(r'[A-Z]', 'A', re.sub(r'[0-9]', '9', m[0]))}")
        nrow = ""
        if f.endswith(".csv"):
            try:
                d = pd.read_csv(p, dtype=str, keep_default_na=False); nrow = len(d)
                idc = [c for c in d.columns if ID_COL.search(str(c))]
                if idc: issue.append(f"疑似編號欄 {idc}")
                for c in d.columns:
                    if CNT.match(str(c)) and not SKIPCNT.search(str(c)):
                        v = pd.to_numeric(d[c], errors="coerce"); k = int(((v >= 1) & (v <= 9) & (v == v.round())).sum())
                        if k: issue.append(f"人數欄 {c} 有 {k} 格為 1–9")
            except Exception as e: issue.append(f"讀取失敗 {type(e).__name__}")
        rows.append(dict(file=rel, bytes=os.path.getsize(p), rows=nrow, issues=";".join(issue))); bad += bool(issue)
pd.DataFrame(rows).sort_values("file").to_csv(f"{OUT}/_package_check.csv", index=False, encoding="utf-8-sig")
tot = sum(r["bytes"] for r in rows)
print(f"files {len(rows)}; total {tot/1e6:.1f} MB; files with issues {bad}")
for r in rows:
    if r["issues"]: print("  ", r["file"], "->", r["issues"][:200])
sys.exit(1 if bad else 0)
