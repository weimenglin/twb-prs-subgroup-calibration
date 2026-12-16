#!/usr/bin/env python3
"""逐檔核對入選 PRS 計分檔(分析計畫 2.2 末段、2.4、6.2)。只讀公開計分檔,不碰任何 TWB 個人層級資料。

輸入:config.SELECTED(in_study == "yes" 的 69 列)、03_中間結果/scores_check/download_log.csv、
      config.SCORE_PGS 下的 <ID>_hmPOS_GRCh38.txt.gz、config.SCORE_TPMI 下的 PheWeb 檔。
輸出(03_中間結果/scores_check/):
  score_file_check.csv          一檔一列(69 列)
  tpmi_pheweb_vs_catalog.csv    三個先導 TPMI 分數:PheWeb 版 vs PGS Catalog 版逐位點比對
執行:~/twb_work/venv/bin/python -I 02_verify_scores.py
"""
import gzip
import io
import os
import re
import sys
import zipfile

sys.path.insert(0, "/mnt/d/aris/twb_prs_calibration/02_程式")
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT_DIR = os.path.join(config.MID, "scores_check")
DL_LOG = os.path.join(OUT_DIR, "download_log.csv")
OUT_CHECK = os.path.join(OUT_DIR, "score_file_check.csv")
OUT_TPMI = os.path.join(OUT_DIR, "tpmi_pheweb_vs_catalog.csv")

AUTOSOMES = {str(i) for i in range(1, 23)}
NON_ADDITIVE_COLS = ["is_dominant", "is_recessive", "is_interaction", "is_haplotype", "is_diplotype",
                     "dosage_0_weight", "dosage_1_weight", "dosage_2_weight"]

# ---------------------------------------------------------------------------------------------
# 性狀相符判定(逐一人工判斷;依據 = 檔頭 trait_reported、pgs_name 與本研究性狀定義)。
# 每列:pgs_id -> (審閱時看到的 trait_reported, 審閱時看到的 pgs_name, 判定, 依據)
# 程式只在檔頭字串與審閱時完全相同時採用判定;不同則標「需重審」(usable = no)。
# 審閱字串來自 PGS Catalog REST API(2026-12-07,prs_survey/raw/),下載後再以檔頭核對。
# TPMI 分數另核對 pgs_name 中的性狀代碼(PheWeb 代碼或 phecode)與方法(2.2:T2D、高血壓、痛風用 PRSmix+,其餘 LDpred2)。
# ---------------------------------------------------------------------------------------------
TRAIT_JUDGE = {
    # 身高
    "PGS019823": ("Body height", "TPMI_HT_LDPred2", "yes", "TPMI 代碼 HT = Body height(PheWeb);性狀即身高"),
    "PGS002803": ("Height", "GIANT_HEIGHT_YENGO_2022_PGS_WEIGHTS_EAS", "yes", "GIANT 身高 GWAS(Yengo 2022)EAS 權重;性狀即身高"),
    "PGS002802": ("Height", "GIANT_HEIGHT_YENGO_2022_PGS_WEIGHTS_ALL", "yes", "GIANT 身高 GWAS(Yengo 2022)全族群權重;性狀即身高"),
    # BMI
    "PGS019815": ("Body mass index (BMI)", "TPMI_BMI_LDPred2", "yes", "TPMI 代碼 BMI;性狀即 BMI"),
    "PGS005202": ("Body mass index (BMI)", "G23_BMI_2025_PRSCSx_LC_EAS", "yes", "BMI GWAS 的 PRS-CSx EAS 權重;性狀即 BMI"),
    "PGS005199": ("Body mass index (BMI)", "G23_BMI_2025_PRSCSx_META", "yes", "BMI GWAS 的 PRS-CSx 統合權重;性狀即 BMI"),
    # LDL-C
    "PGS019825": ("LDL cholesterol", "TPMI_LDL-C_LDPred2", "yes", "TPMI 代碼 LDL-C;trait_reported 為 LDL cholesterol;性狀即 LDL-C"),
    "PGS003872": ("LDL cholesterol", "LDL_PRScsx_ARB_EASweights", "yes", "分數名稱 LDL_…EASweights、trait_reported LDL cholesterol;性狀即 LDL-C"),
    "PGS003873": ("LDL cholesterol", "LDL_PRScsx_ARB_EURweights", "yes", "分數名稱 LDL_…EURweights、trait_reported LDL cholesterol;性狀即 LDL-C"),
    # HbA1c
    "PGS019820": ("Glycated hemoglobin", "TPMI_HbA1c_LDPred2", "yes", "TPMI 代碼 HbA1c;Glycated hemoglobin = HbA1c"),
    "PGS002367": ("HbA1c", "biochemistry_HbA1c.BOLT-LMM-BBJ", "yes", "UKB 生化 HbA1c;性狀即 HbA1c"),
    "PGS002331": ("HbA1c", "biochemistry_HbA1c.BOLT-LMM", "yes", "UKB 生化 HbA1c;性狀即 HbA1c"),
    # 尿酸
    "PGS019834": ("Uric acid, blood", "TPMI_UA_LDPred2", "yes", "TPMI 代碼 UA = 血中尿酸;性狀即尿酸"),
    "PGS000755": ("Serum uric acid levels", "PRS_SUA", "yes", "SUA = 血清尿酸;性狀即尿酸"),
    "PGS003991": ("Urate", "dbslmm.auto.GCST008972.Urate", "yes", "Urate = 尿酸(鹽);GCST008972 為血清尿酸 GWAS;性狀即尿酸"),
    # 第二型糖尿病
    "PGS018727": ("Type 2 diabetes (T2D)", "TPMI_250.2_PRSmix+", "yes", "phecode 250.2 = Type 2 diabetes;方法 PRSmix+ 符合 2.2 指定"),
    "PGS003728": ("Type 2 diabetes (T2D)", "PS_T2D_183-AGEN", "yes", "AGEN T2D GWAS 的 183 位點分數;性狀即第二型糖尿病"),
    # 高血壓、痛風
    "PGS019130": ("Hypertension", "TPMI_401_PRSmix+", "yes", "phecode 401 = Hypertension;方法 PRSmix+ 符合 2.2 指定"),
    "PGS018826": ("Gout", "TPMI_274.1_PRSmix+", "yes", "phecode 274.1 = Gout;方法 PRSmix+ 符合 2.2 指定(TWB 為自述,表型對應表標近似)"),
    # 腰圍、體脂率
    "PGS003555": ("Waist circumference", "cont-decay-log_waist_circ", "yes", "腰圍(名稱中 log 為原研究的轉換);性狀即腰圍"),
    "PGS003509": ("Body fat percentage", "cont-decay-fat_perc", "yes", "體脂率;性狀即體脂率"),
    # 血壓
    "PGS019830": ("Systolic blood pressure", "TPMI_SBP_LDPred2", "yes", "TPMI 代碼 SBP;性狀即收縮壓"),
    "PGS002376": ("Systolic blood pressure", "bp_SYSTOLICadjMEDz.BOLT-LMM-BBJ", "yes", "收縮壓(用藥校正後;TWB 無法校正,表型對應表標近似);性狀即收縮壓"),
    "PGS019817": ("Diastolic blood pressure", "TPMI_DBP_LDPred2", "yes", "TPMI 代碼 DBP;性狀即舒張壓"),
    "PGS002362": ("Diastolic blood pressure", "bp_DIASTOLICadjMEDz.BOLT-LMM-BBJ", "yes", "舒張壓(用藥校正後;同上標近似);性狀即舒張壓"),
    # 血脂
    "PGS019832": ("Total cholesterol", "TPMI_TC_LDPred2", "yes", "TPMI 代碼 TC;性狀即總膽固醇"),
    "PGS004672": ("Total cholesterol", "TC_EAS_lassosum2", "yes", "TC EAS 權重;性狀即總膽固醇"),
    "PGS002783": ("Total cholesterol", "GLGC_2021_ALL_TC_PRS_weights_PT", "yes", "GLGC 2021 TC;性狀即總膽固醇"),
    "PGS019833": ("Triglycerides", "TPMI_TG_LDPred2", "yes", "TPMI 代碼 TG;性狀即三酸甘油酯"),
    "PGS002378": ("Triglycerides", "biochemistry_Triglycerides.BOLT-LMM-BBJ", "yes", "UKB 生化三酸甘油酯;性狀即三酸甘油酯"),
    "PGS003881": ("Triglyceride", "TG_lassosum2_ARB", "yes", "TG;性狀即三酸甘油酯"),
    "PGS019822": ("HDL cholesterol", "TPMI_HDL-C_LDPred2", "yes",
                  "trait_reported 為 HDL cholesterol、名稱代碼 HDL-C,性狀即 HDL-C;trait_mapped 標成 LDL cholesterol 是 PGS Catalog 已知的對應錯誤(2.4),不影響判定"),
    "PGS003878": ("HDL cholesterol", "HDL_PRScsx_ARB_EASweights", "yes", "HDL EAS 權重;性狀即 HDL-C"),
    "PGS002781": ("HDL cholesterol", "GLGC_2021_ALL_HDL_PRS_weights_PRS-CS", "yes", "GLGC 2021 HDL;性狀即 HDL-C"),
    # 腎功能
    "PGS019831": ("Serum creatinine", "TPMI_sCR_LDPred2", "yes", "TPMI 代碼 sCR;性狀即血清肌酸酐"),
    "PGS003526": ("Creatinine", "cont-decay-log_creatinine", "yes", "(血清)肌酸酐;性狀即肌酸酐"),
    "PGS000883": ("Estimated glomerular filtration rate", "eGFR_LDpredPRS", "yes", "eGFR;性狀即 eGFR"),
    "PGS019816": ("Blood urea nitrogen", "TPMI_BUN_LDPred2", "yes", "TPMI 代碼 BUN;性狀即 BUN"),
    "PGS004331": ("Urea (mmol/L)", "X30670.score", "yes", "UKB 30670 = 血中尿素;BUN = 尿素 × 2.8 為線性換算(2.3 已記為近似)"),
    # 肝功能
    "PGS019812": ("Serum glutamic oxaloacetic transaminase", "TPMI_AST_LDPred2", "yes", "SGOT = AST;性狀即 AST"),
    "PGS003343": ("Aspartate aminotransferase level", "CVGRS_AST", "yes", "AST;性狀即 AST"),
    "PGS003523": ("Aspartate aminotransferase level", "cont-decay-log_AST", "yes", "AST;性狀即 AST"),
    "PGS019813": ("Serum glutamate pyruvate transaminase", "TPMI_ALT_LDPred2", "yes", "SGPT = ALT;性狀即 ALT"),
    "PGS003342": ("Alanine aminotransferase level", "CVGRS_ALT", "yes", "ALT;性狀即 ALT"),
    "PGS003522": ("Alanine aminotransferase", "cont-decay-log_ALT", "yes", "ALT;性狀即 ALT"),
    "PGS003344": ("Gamma-glutamyl transferase", "CVGRS_GGT", "yes", "GGT;性狀即 GGT"),
    "PGS003543": ("Gamma-glutamyl transferase", "cont-decay-log_log_gammaGT", "yes", "GGT;性狀即 GGT"),
    "PGS004328": ("Albumin", "X30600.score", "yes", "UKB 30600 = 血清白蛋白;性狀即白蛋白"),
    "PGS019814": ("Total bilirubin", "TPMI_T-BIL_LDPred2", "yes", "TPMI 代碼 T-BIL;性狀即總膽紅素"),
    "PGS003524": ("Total bilirubin", "cont-decay-log_bilirubin", "yes", "總膽紅素;性狀即總膽紅素"),
    # 血球
    "PGS019829": ("Red blood cell count", "TPMI_RBC_LDPred2", "yes", "TPMI 代碼 RBC;性狀即紅血球數"),
    "PGS002374": ("Red blood cell count", "blood_RED_COUNT.BOLT-LMM-BBJ", "yes", "紅血球數"),
    "PGS003478": ("Red blood cell count", "LDPred2_RBC", "yes", "紅血球數"),
    "PGS019835": ("White blood cell count", "TPMI_WBC_LDPred2", "yes", "TPMI 代碼 WBC;性狀即白血球數"),
    "PGS002380": ("White Blood Count", "blood_WHITE_COUNT.BOLT-LMM-BBJ", "yes", "白血球數"),
    "PGS003483": ("White blood cell count", "LDPred2_WBC", "yes", "白血球數"),
    "PGS019819": ("Hemoglobin", "TPMI_HB_LDPred2", "yes", "TPMI 代碼 HB;性狀即血紅素"),
    "PGS003468": ("Hemoglobin", "LDPred2_HGB", "yes", "血紅素"),
    "PGS019821": ("Hematocrit", "TPMI_HCT_LDPred2", "yes", "TPMI 代碼 HCT;性狀即血比容"),
    "PGS003467": ("Hematocrit", "LDPred2_HCT", "yes", "血比容"),
    "PGS019827": ("Platelet count", "TPMI_PLT_LDPred2", "yes", "TPMI 代碼 PLT;性狀即血小板數"),
    "PGS002373": ("Platelet count", "blood_PLATELET_COUNT.BOLT-LMM-BBJ", "yes", "血小板數"),
    "PGS000186": ("Platelet count", "plt", "yes", "血小板數(Vuckovic 2020 plt)"),
    # 骨密度
    "PGS001955": ("Heel bone mineral density (BMD)", "portability-PLR_log_heel_BMD", "yes",
                  "跟骨骨密度;TWB 為超音波 T-score(2.3 已記為近似,表型對應表處理)"),
    # 二元
    "PGS018802": ("Hypercholesterolemia", "TPMI_272.11_LDpred2", "yes", "phecode 272.11 = Hypercholesterolemia;方法 LDpred2 符合 2.2"),
    "PGS002334": ("High cholesterol", "disease_HI_CHOL_SELF_REP.BOLT-LMM", "yes", "UKB 自述高膽固醇 = 高膽固醇血症(2.3 已記為近似)"),
    "PGS019433": ("Chronic renal failure CKD", "TPMI_585.3_LDpred2", "yes",
                  "phecode 585.3 = Chronic renal failure [CKD];本研究的低 eGFR 對應慢性腎臟病分數(2.1);方法 LDpred2 符合 2.2"),
    "PGS004889": ("Chronic kidney disease", "CKD_gePGS", "yes", "CKD(來源 GWAS 定義 eGFR < 60,2.3);對應低 eGFR"),
    "PGS018851": ("Obesity", "TPMI_278.1_LDpred2", "yes", "phecode 278.1 = Obesity;方法 LDpred2 符合 2.2"),
}
TPMI_PRSMIX = {"PGS018727", "PGS019130", "PGS018826"}  # 2.2:這三個用 PRSmix+,其餘 TPMI 用 LDpred2


def read_scoring(path):
    """回傳 (header dict, 欄位 DataFrame[str])。"""
    hdr, n_hdr = {}, 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            n_hdr += 1
            m = re.match(r"^#+\s*([^=]+?)\s*=\s*(.*?)\s*$", line.rstrip("\n"))
            if m:
                hdr[m.group(1)] = m.group(2)
    df = pd.read_csv(path, sep="\t", skiprows=n_hdr, dtype=str, keep_default_na=False, na_values=[],
                     compression="gzip", low_memory=False)
    return hdr, df


def dist(s, top=8):
    vc = s.replace("", "<empty>").value_counts()
    return ";".join(f"{k}:{v}" for k, v in vc.head(top).items()) + (";…" if len(vc) > top else "")


def is_truthy(s):
    v = s.str.strip().str.lower()
    return ~v.isin(["", "false", "0", "na", "nan", "none", "f"])


def site_stats(df):
    r = {}
    n = len(df)
    col = lambda c: df[c] if c in df.columns else pd.Series([""] * n, index=df.index)  # noqa: E731
    chr_, pos = col("hm_chr").str.strip(), col("hm_pos").str.strip()
    miss_pos = (chr_ == "") | (pos == "")
    r["n_hm_chrpos_missing"] = int(miss_pos.sum())
    chr_norm = chr_.str.replace("^chr", "", regex=True)
    nonauto = ~miss_pos & ~chr_norm.isin(AUTOSOMES)
    r["n_non_autosomal"] = int(nonauto.sum())
    r["non_autosomal_values"] = dist(chr_norm[nonauto]) if nonauto.any() else ""

    ea = col("effect_allele").str.strip().str.upper()
    oa = col("other_allele").str.strip().str.upper()
    inf = col("hm_inferOtherAllele").str.strip().str.upper()
    r["n_effect_allele_missing"] = int((ea == "").sum())
    oa_miss = oa == ""
    r["n_other_allele_missing"] = int(oa_miss.sum())
    inf_unique = (inf != "") & ~inf.str.contains("/", regex=False)
    r["n_other_missing_infer_unique"] = int((oa_miss & inf_unique).sum())
    r["n_other_missing_infer_not_unique_or_absent"] = int((oa_miss & ~inf_unique).sum())
    other = oa.where(~oa_miss, inf.where(inf_unique, ""))
    resolved = (ea != "") & (other != "")
    r["n_allele_pair_unresolved"] = int((~resolved).sum())  # 缺 effect,或缺 other 且無唯一推斷值(6.2 第 3 條剔除)
    snv = resolved & ea.str.fullmatch("[ACGT]") & other.str.fullmatch("[ACGT]")
    r["n_indel_or_nonSNV"] = int((resolved & ~snv).sum())
    pair = ea + other
    ambig = snv & pair.isin(["AT", "TA", "CG", "GC"])
    r["n_strand_ambiguous_SNV"] = int(ambig.sum())

    key = chr_norm + ":" + pos
    dup = ~miss_pos & key.duplicated(keep=False)
    r["n_rows_dup_position"] = int(dup.sum())
    r["n_positions_duplicated"] = int(key[dup].nunique())
    r["hm_match_chr_dist"] = dist(col("hm_match_chr")) if "hm_match_chr" in df.columns else "欄位不存在"
    r["hm_match_pos_dist"] = dist(col("hm_match_pos")) if "hm_match_pos" in df.columns else "欄位不存在"
    r["hm_source_dist"] = dist(col("hm_source")) if "hm_source" in df.columns else "欄位不存在"

    w_raw = col("effect_weight").str.strip()
    w = pd.to_numeric(w_raw, errors="coerce")
    r["n_weight_missing"] = int((w_raw == "").sum())
    r["n_weight_nonnumeric"] = int(((w_raw != "") & w.isna()).sum())
    r["n_weight_zero"] = int((w == 0).sum())
    r["weight_min"] = float(w.min()) if w.notna().any() else np.nan
    r["weight_max"] = float(w.max()) if w.notna().any() else np.nan
    r["weight_abs_sum"] = float(w.abs().sum())
    # 主分析可候選位點(計分檔本身條件,尚未與 TWB 比對):體染色體、有位置、等位基因可解析、SNV、非股向不明、位置唯一、權重為數值
    cand = ~miss_pos & ~nonauto & snv & ~ambig & ~dup & w.notna()
    r["n_candidate_rows_file_level"] = int(cand.sum())
    r["abs_weight_frac_candidate"] = float(w[cand].abs().sum() / r["weight_abs_sum"]) if r["weight_abs_sum"] > 0 else np.nan
    return r


def check_one(sel_row, dl):
    pid = sel_row["pgs_id"]
    r = {"pgs_id_selected": pid, "trait_selected": sel_row["trait"], "category": sel_row["category"],
         "n_variants_selected_csv": sel_row["n_variants"]}
    path = os.path.join(config.SCORE_PGS, f"{pid}_hmPOS_GRCh38.txt.gz")
    d = dl.get(pid, {})
    r["download_status"] = d.get("status", "not_in_log")
    r["md5_match_official"] = d.get("md5_match", "")
    r["sha256"] = d.get("sha256", "")
    reasons, notes = [], []
    if not os.path.exists(path) or d.get("md5_match") != "yes":
        r["usable"] = "no"
        r["reason"] = f"計分檔未取得或 MD5 與官方不符(download_status={r['download_status']}, md5_match={r['md5_match_official']})"
        return r
    hdr, df = read_scoring(path)
    for k_out, k_in in [("pgs_id", "pgs_id"), ("pgs_name", "pgs_name"), ("trait_reported", "trait_reported"),
                        ("trait_mapped", "trait_mapped"), ("trait_efo", "trait_efo"),
                        ("genome_build", "genome_build"), ("HmPOS_build", "HmPOS_build"),
                        ("HmPOS_date", "HmPOS_date"), ("variants_number", "variants_number"),
                        ("weight_type", "weight_type"), ("format_version", "format_version"),
                        ("pgp_id", "pgp_id"), ("citation", "citation")]:
        r[k_out] = hdr.get(k_in, "")
    r["columns"] = "|".join(df.columns)
    r["n_rows"] = len(df)

    # 1. 編號
    r["pgs_id_match"] = "yes" if r["pgs_id"] == pid else "no"
    if r["pgs_id_match"] != "yes":
        reasons.append(f"檔頭 pgs_id={r['pgs_id']} 與入選 {pid} 不符")
    # 2. 性狀
    j = TRAIT_JUDGE.get(pid)
    if j is None:
        r["trait_match"], r["trait_match_basis"] = "needs_review", "無人工判定紀錄"
        reasons.append("性狀未判定")
    elif r["trait_reported"] != j[0] or r["pgs_name"] != j[1]:
        r["trait_match"] = "needs_review"
        r["trait_match_basis"] = f"檔頭與審閱時字串不同(審閱:{j[0]} / {j[1]})"
        reasons.append("檔頭性狀或名稱與審閱字串不同,需重審")
    else:
        r["trait_match"], r["trait_match_basis"] = j[2], j[3]
        if j[2] != "yes":
            reasons.append("性狀不符")
    # TPMI:方法核對
    if sel_row["category"] == "a":
        exp = "PRSmix+" if pid in TPMI_PRSMIX else "LDpred2"
        got = r["pgs_name"].split("_")[-1] if r["pgs_name"].startswith("TPMI_") else ""
        r["tpmi_method_expected"], r["tpmi_method_in_name"] = exp, got
        r["tpmi_method_match"] = "yes" if got.lower() == exp.lower() else "no"
        if r["tpmi_method_match"] != "yes":
            reasons.append(f"TPMI 方法不符(預期 {exp},名稱為 {got or r['pgs_name']})")
    # 3. 版本
    if r["HmPOS_build"] != "GRCh38":
        reasons.append(f"HmPOS_build={r['HmPOS_build']} 非 GRCh38")
    # 4. 位點數
    try:
        vn = int(r["variants_number"])
    except ValueError:
        vn = None
    r["n_rows_eq_variants_number"] = "yes" if vn == len(df) else "no"
    if vn != len(df):
        reasons.append(f"實際列數 {len(df):,} ≠ 檔頭 variants_number {r['variants_number']}")
    if str(vn) != str(sel_row["n_variants"]).split(".")[0]:
        notes.append(f"檔頭 variants_number {vn} 與 prs_selected.csv 的 {sel_row['n_variants']} 不同")
    # 5. 權重編碼
    unsup = []
    for c in NON_ADDITIVE_COLS:
        if c in df.columns:
            k = int(is_truthy(df[c]).sum())
            if k:
                unsup.append(f"{c}:{k}")
    if "effect_weight" not in df.columns:
        unsup.append("無 effect_weight 欄")
    r["nonadditive_encoding"] = ";".join(unsup)
    if unsup:
        reasons.append("編碼不支援,未分析(" + ";".join(unsup) + ")")
    wt = r["weight_type"].strip()
    wt_l = wt.lower()
    if wt_l in ("or", "hr", "odds ratio", "hazard ratio"):
        r["weight_type_flag"] = f"檔頭 weight_type 原文「{wt}」:權重為 OR/HR,計分前須取 log"
    elif wt_l in ("beta", "log(or)", "log(hr)", "logor", "loghr", "log_or", "log_hr"):
        r["weight_type_flag"] = f"檔頭原文「{wt}」:加性權重,直接使用"
    elif wt_l in ("", "nr"):
        r["weight_type_flag"] = f"檔頭原文「{wt or '(空白)'}」:未載明;依方法視為加性權重(推斷,未驗證)"
        notes.append("weight_type 未載明")
    else:
        r["weight_type_flag"] = f"檔頭原文「{wt}」:非預期型態,需 lead 判斷"
        reasons.append(f"weight_type 非預期:{wt}")
    # 6. 位點統計
    s = site_stats(df) if "effect_weight" in df.columns else {}
    r.update(s)
    if s:
        if s["n_weight_nonnumeric"] or s["n_weight_missing"]:
            notes.append(f"權重缺失 {s['n_weight_missing']} 列、非數值 {s['n_weight_nonnumeric']} 列(計分時剔除)")
        # 2026-12-08 計畫更改(第 12 節):缺 other allele 的位點改由兩晶片插補檔推得,不再因此判為不可用
        if s["n_allele_pair_unresolved"]:
            notes.append(f"{s['n_allele_pair_unresolved']:,} 列缺 other_allele 且 hm_inferOtherAllele 無唯一值"
                         "(依 2026-12-08 更改後的 6.2 第 3 點,計分時由兩晶片插補檔推得;推不出者剔除)")
        if s["n_candidate_rows_file_level"] == 0 and not s["n_allele_pair_unresolved"]:
            reasons.append("檔案層級沒有可計分位點")
        if s["n_non_autosomal"]:
            notes.append(f"非體染色體 {s['n_non_autosomal']} 列(依 6.2 剔除)")
        if s["n_hm_chrpos_missing"]:
            notes.append(f"無 GRCh38 座標 {s['n_hm_chrpos_missing']} 列(剔除)")
    r["usable"] = "no" if reasons else "yes"
    r["reason"] = ";".join(reasons) if reasons else "通過:" + ("" if not notes else ";".join(notes))
    if reasons and notes:
        r["reason"] += ";其他:" + ";".join(notes)
    if not reasons and not notes:
        r["reason"] = "通過全部檢查"
    return r


# ------------------------------- TPMI PheWeb vs PGS Catalog ----------------------------------
def open_text(path):
    with open(path, "rb") as f:
        head = f.read(4)
    if head[:2] == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    if head == b"PK\x03\x04":
        z = zipfile.ZipFile(path)
        names = [n for n in z.namelist() if not n.endswith("/")]
        if len(names) != 1:
            raise ValueError(f"zip 內有 {len(names)} 個檔:{names[:5]}")
        return io.TextIOWrapper(z.open(names[0]), encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def read_pheweb(path):
    """PheWeb 計分檔格式事先未知:讀檔頭註解與欄位,猜測 chr/pos/effect/other/weight 欄。"""
    meta, n_skip = [], 0
    with open_text(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                meta.append(line.rstrip("\n"))
                n_skip += 1
                continue
            break
    with open_text(path) as f:
        df = pd.read_csv(f, sep=r"\s+|\t|,", engine="python", skiprows=n_skip, dtype=str, keep_default_na=False)
    cols = {c.lower(): c for c in df.columns}

    def pick(*cands):
        for c in cands:
            if c in cols:
                return cols[c]
        return None
    m = {"chr": pick("hm_chr", "chr_name", "chr", "chrom", "chromosome", "#chrom"),
         "pos": pick("hm_pos", "chr_position", "pos", "position", "bp", "pos_grch38"),
         "ea": pick("effect_allele", "a1", "alt", "effect"),
         "oa": pick("other_allele", "a2", "ref", "a0", "other"),
         "w": pick("effect_weight", "weight", "beta", "beta_ldpred2", "ldpred2", "score")}
    return meta, df, m


def compare_tpmi(dl_rows):
    rows = []
    for code, pid in [("HT", "PGS019823"), ("BMI", "PGS019815"), ("LDL-C", "PGS019825")]:
        d = dl_rows.get(code, {})
        r = {"pheweb_code": code, "pgs_id": pid, "pheweb_status": d.get("status", "not_in_log"),
             "pheweb_url": d.get("url", ""), "pheweb_sha256": d.get("sha256", "")}
        cat_path = os.path.join(config.SCORE_PGS, f"{pid}_hmPOS_GRCh38.txt.gz")
        cat = None
        if os.path.exists(cat_path):
            _, cdf = read_scoring(cat_path)
            cat = pd.DataFrame({"chr": cdf["hm_chr"].str.replace("^chr", "", regex=True), "pos": cdf["hm_pos"],
                                "ea": cdf["effect_allele"].str.upper(),
                                "oa": (cdf["other_allele"] if "other_allele" in cdf.columns
                                       else pd.Series([""] * len(cdf), index=cdf.index)).str.upper(),
                                "w": pd.to_numeric(cdf["effect_weight"], errors="coerce")})
            cat = cat[(cat.chr != "") & (cat.pos != "")]
            r["n_catalog"] = len(cat)
        else:
            r["n_catalog"] = ""
        p = d.get("local_path", "")
        if not p or not os.path.exists(p):
            r["same_model"] = "無法判斷"
            r["note"] = f"PheWeb 檔未取得({d.get('note', '')});無法比對"
            rows.append(r)
            continue
        try:
            meta, pdf, m = read_pheweb(p)
        except Exception as e:  # noqa: BLE001
            r.update(same_model="無法判斷", note=f"PheWeb 檔無法解析:{e}")
            rows.append(r)
            continue
        r["pheweb_columns"] = "|".join(pdf.columns)
        r["pheweb_header_meta"] = " / ".join(meta)[:500]
        r["n_pheweb"] = len(pdf)
        if None in (m["chr"], m["pos"], m["ea"], m["w"]) or cat is None:
            r.update(same_model="無法判斷",
                     note=f"PheWeb 檔缺座標/等位基因/權重欄(辨識結果 {m})或 Catalog 檔不在;未自行 liftOver")
            rows.append(r)
            continue
        ph = pd.DataFrame({"chr": pdf[m["chr"]].str.replace("^chr", "", regex=True), "pos": pdf[m["pos"]],
                           "ea": pdf[m["ea"]].str.upper(),
                           "oa": pdf[m["oa"]].str.upper() if m["oa"] else "",
                           "w": pd.to_numeric(pdf[m["w"]], errors="coerce")})
        r["pheweb_column_map"] = str(m)
        cat["k"] = cat.chr + ":" + cat.pos
        ph["k"] = ph.chr + ":" + ph.pos
        # 以位置 + 無序等位基因對為鍵
        cat["key"] = cat.k + ":" + [":".join(sorted(x)) for x in zip(cat.ea, cat.oa)]
        ph["key"] = ph.k + ":" + [":".join(sorted(x)) for x in zip(ph.ea, ph.oa)]
        cat_u = cat.drop_duplicates("key", keep=False)
        ph_u = ph.drop_duplicates("key", keep=False)
        mg = cat_u.merge(ph_u, on="key", suffixes=("_c", "_p"))
        r["n_catalog_unique_key"], r["n_pheweb_unique_key"] = len(cat_u), len(ph_u)
        r["n_intersect"] = len(mg)
        r["n_catalog_only"] = len(cat_u) - len(mg)
        r["n_pheweb_only"] = len(ph_u) - len(mg)
        r["n_position_only_match"] = int(ph_u.k.isin(set(cat_u.k)).sum() - len(mg))
        flip = mg.ea_c != mg.ea_p
        r["n_effect_allele_opposite"] = int(flip.sum())
        wp_aligned = np.where(flip, -mg.w_p, mg.w_p)
        ok = mg.w_c.notna() & pd.notna(wp_aligned)
        if ok.sum() > 2:
            r["corr_weight_aligned"] = float(np.corrcoef(mg.w_c[ok], wp_aligned[ok])[0, 1])
            r["max_abs_diff_aligned"] = float(np.max(np.abs(mg.w_c[ok] - wp_aligned[ok])))
        same = (r["n_catalog_only"] == 0 and r["n_pheweb_only"] == 0 and r.get("max_abs_diff_aligned", 1) < 1e-6)
        if same:
            r["same_model"] = "是(位點集合相同,權重在數值精度內相同)"
        elif r.get("corr_weight_aligned", 0) > 0.999 and r["n_intersect"] > 0.99 * min(len(cat_u), len(ph_u)):
            r["same_model"] = "大致相同(需 lead 檢視差異)"
        else:
            r["same_model"] = "否或無法確認(需 lead 判斷;計畫 2.4:不是同一模型時以 PheWeb 版為準)"
        r["note"] = "效應方向相反者已把 PheWeb 權重取負號後比較"
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    sel = pd.read_csv(config.SELECTED, dtype=str)
    sel = sel[sel["in_study"] == "yes"].reset_index(drop=True)
    assert len(sel) == 69
    dl = pd.read_csv(DL_LOG, dtype=str, keep_default_na=False) if os.path.exists(DL_LOG) else pd.DataFrame(
        columns=["source", "id"])
    dl_pgs = {r["id"]: r for _, r in dl[dl.source == "pgs_catalog"].iterrows()}
    dl_tpmi = {r["id"]: r for _, r in dl[dl.source == "tpmi_pheweb"].iterrows()}
    out = []
    for _, row in sel.iterrows():
        print("checking", row["pgs_id"], flush=True)
        out.append(check_one(row, dl_pgs))
    res = pd.DataFrame(out)
    first = ["pgs_id_selected", "trait_selected", "category", "usable", "reason", "download_status",
             "md5_match_official", "pgs_id", "pgs_id_match", "pgs_name", "trait_reported", "trait_mapped",
             "trait_match", "trait_match_basis", "tpmi_method_expected", "tpmi_method_in_name", "tpmi_method_match",
             "genome_build", "HmPOS_build", "variants_number", "n_variants_selected_csv", "n_rows",
             "n_rows_eq_variants_number", "weight_type", "weight_type_flag", "nonadditive_encoding"]
    res = res[[c for c in first if c in res.columns] + [c for c in res.columns if c not in first]]
    for c in res.columns:
        if c.startswith("n_") and c != "n_variants_selected_csv":
            res[c] = pd.to_numeric(res[c], errors="coerce").astype("Int64")
    res.to_csv(OUT_CHECK, index=False, encoding="utf-8")
    print(res["usable"].value_counts().to_string())
    tp = compare_tpmi(dl_tpmi)
    tp.to_csv(OUT_TPMI, index=False, encoding="utf-8")
    print(tp[["pheweb_code", "pgs_id", "pheweb_status", "same_model"]].to_string(index=False))


if __name__ == "__main__":
    main()
