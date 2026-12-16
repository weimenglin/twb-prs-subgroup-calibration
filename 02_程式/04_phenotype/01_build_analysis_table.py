#!/usr/bin/env python3
"""步驟 0-1:建立個人層級分析資料表 analysis_base.parquet(只寫到 config.DERIVED)。

範圍:可連結、每人一筆(雙晶片者保留 TWB1)的 145,949 人;以旗標標出各層母群。
內容:識別、共變項、26 個數量性狀、6 個二元性狀、10.4 敏感度變體、子群、折別與切分角色。
依分析計畫 v1.2(定案)第 4、5、8.1、8.4、8.5、10.4、10.6 節。不計算任何 PRS,不讀取基因型 bed。
終端機只印彙總(人數)。另寫兩個彙總檔供 02 使用:phenotype_processing_counts(各性狀設為缺失的原因計數)
與 build_meta(PC1/遺傳距離切點等);兩者都只含彙總且已遮蔽。
"""
import os, sys, re
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p0_lib import *  # noqa

P = C.PHENO_NEW


def say(*a):
    print("[01]", *a, flush=True)


# ================================================================ 1. 樣本與連結
def read_ids(path):
    return set(pd.read_csv(path, sep=r"\s+", header=None, usecols=[1], dtype=str)[1])


f1, f2 = read_ids(GENO_FILES["TWB1_fam"]), read_ids(GENO_FILES["TWB2_fam"])
li = pd.read_csv(os.path.join(P, "lab_info.csv"), dtype=str, encoding="utf-8-sig",
                 usecols=["Release_No", "FOLLOW", "TWB1_ID", "TWB1_Batch", "TWB2_ID", "TWB2_Batch", "Sample_Name"])
li = li[li.FOLLOW == "Baseline"].drop_duplicates("Release_No", keep="first")
for c in ("TWB1_ID", "TWB2_ID", "Sample_Name"):
    li[c] = li[c].str.strip().replace("", np.nan)
li["in1"] = li.TWB1_ID.isin(f1)
li["in2"] = li.TWB2_ID.isin(f2)
D = li[li.in1 | li.in2].copy()
say("可連結人數", len(D))
D["chip"] = np.where(D.in1, "TWB1", "TWB2")                      # 雙晶片者保留 TWB1(計畫 4.1 第 2 步)
D["geno_id"] = np.where(D.in1, D.TWB1_ID, D.TWB2_ID)
D["dual_chip"] = D.in1 & D.in2
D["batch"] = np.where(D.in1, D.TWB1_Batch, D.TWB2_Batch)
D["has_wgs_name"] = D.Sample_Name.notna()
kin = set(pd.read_csv(GENO_FILES["kinship"], sep=r"\s+", dtype=str, usecols=["IID"]).IID)
pca = pd.read_csv(GENO_FILES["pca"], sep=r"\s+", dtype={"FID": str, "IID": str})
pcs = [f"PC{i}" for i in range(1, 21)]
pca = pca.drop_duplicates("IID").set_index("IID")[pcs].astype(float)
D["in_unrelated"] = ~D.geno_id.isin(kin)
D["in_pca"] = D.geno_id.isin(pca.index)
D = D.drop(columns=["FOLLOW", "TWB1_Batch", "TWB2_Batch", "Sample_Name", "in1", "in2"]).set_index("Release_No")
D = D.join(pca, on="geno_id")

# ================================================================ 2. 問卷、體檢檢驗、駐站
SR_ITEMS = {"DM": (None, "DIABETES", "DIABETES_SELF"), "HT": ("HEART_BLOOD_TUBE", "HYPERTENSION", "HYPERTENSION_SELF"),
            "HL": ("HEART_BLOOD_TUBE", "HYPERLIPIDEMIA", "HYPERLIPIDEMIA_SELF"), "GOUT": ("ORTHOPEDICS_ARTICULUS", "GOUT", "GOUT_SELF")}
sv_cols = (["Release_No", "FOLLOW", "SURVEY_DATE", "AGE", "SEX", "EDUCATION", "DIABETES_SELF_KIND"]
           + [f"NATIVE_{p}_{k}" for p in ("FA", "MOM") for k in ("F", "H", "CHINA", "AB", "O")]
           + sorted({c for t in SR_ITEMS.values() for c in t if c}))
sv = pd.read_csv(os.path.join(P, "release_list_survey.csv"), dtype=str, encoding="utf-8-sig", usecols=sv_cols)
sv = sv[(sv.FOLLOW == "Baseline") & sv.Release_No.isin(D.index)].drop_duplicates("Release_No").set_index("Release_No").drop(columns="FOLLOW")
say("問卷 Baseline 對到", len(sv))
ms_cols = ["Release_No", "FOLLOW", "FAST_TIME", "FASTING_GLUCOSE", "FASTING_GLUCOSE_UNIT"]
for k, v in QUANT.items():
    if k in ("sbp", "dbp", "egfr"):
        continue
    ms_cols.append(v[1])
    if v[3]:
        ms_cols.append(v[3])
ms_cols += [f"SIT_{i}_{t}_PRESSURE" for i in (1, 2, 3) for t in ("SYSTOLIC", "DIASTOLIC")]
ms = pd.read_csv(os.path.join(P, "release_list_measure.csv"), dtype=str, encoding="utf-8-sig", usecols=ms_cols)
ms = ms[(ms.FOLLOW == "Baseline") & ms.Release_No.isin(D.index)].drop_duplicates("Release_No").set_index("Release_No").drop(columns="FOLLOW")
say("體檢檢驗 Baseline 對到", len(ms))
lr = pd.read_csv(os.path.join(P, "lab_data_ref.csv"), dtype=str, encoding="utf-8-sig", usecols=["Release_No", "FOLLOW", "RECRUIT_CENTER"])
lr = lr[(lr.FOLLOW == "Baseline") & lr.Release_No.isin(D.index)].drop_duplicates("Release_No").set_index("Release_No")
say("參考值檔(駐站)Baseline 對到", len(lr))
S = sv.reindex(D.index)
M = ms.reindex(D.index)

# ---------------- 共變項
D["age"] = pd.to_numeric(S.AGE, errors="coerce")
D["sex"] = pd.to_numeric(S.SEX, errors="coerce").where(S.SEX.isin(["1", "2"]))   # 1 男 2 女
D["female"] = (D.sex == 2).astype(float).where(D.sex.notna())
D["age_sex_ok"] = D.age.notna() & D.sex.notna()
D["in_analysis_pop"] = D.in_unrelated & D.age_sex_ok & ~D.has_wgs_name & D.in_pca
D["in_pop_norelate"] = D.age_sex_ok & ~D.has_wgs_name & D.in_pca                 # 10.6(i) 不去親緣
D["in_pop_with_wgs"] = D.in_unrelated & D.age_sex_ok & D.in_pca                    # 10.6(ii) 定序者加回
say("分析母群", int(D.in_analysis_pop.sum()), "不去親緣母群", int(D.in_pop_norelate.sum()), "定序者加回", int(D.in_pop_with_wgs.sum()))

# ================================================================ 3. 數量性狀(計畫 5.1)
rng_tab = pd.read_csv(QUANT_RANGE_FILE, encoding="utf-8")
RANGES = {}
for _, r in rng_tab.iterrows():
    s = str(r["寬鬆合理範圍"])
    m = re.match(r"^\s*(-?[\d.]+)\s*–\s*(-?[\d.]+)\s*$", s)
    if m and str(r["變項"]) in set(rng_tab["變項"]):
        RANGES[str(r["變項"])] = (float(m.group(1)), float(m.group(2)))

proc_rows = []   # 彙總計數(可連結 145,949 人內)


def parse_value(raw):
    """偵測下限字串(<x)以 x/2 代入;其他非數值字串設為缺失。回傳 (數值, 是否下限代入, 是否非數值字串)。"""
    s = raw.astype("string").str.strip()
    x = pd.to_numeric(s, errors="coerce").astype(float)
    lod = pd.to_numeric(s.str.extract(r"^<\s*([0-9]*\.?[0-9]+)\s*$")[0], errors="coerce").astype(float)
    is_lod = x.isna() & lod.notna()
    x = x.where(~is_lod, lod / 2.0)
    nonnum = s.notna() & (s != "") & x.isna()
    return x.astype(float), is_lod.fillna(False).astype(bool), nonnum.fillna(False).astype(bool)


def proc_trait(key, col, unit_col, ok_units):
    raw = M[col]
    x, is_lod, nonnum = parse_value(raw)
    n_raw_missing = int((raw.isna() | (raw.astype("string").str.strip() == "")).sum())
    lo, hi = RANGES[col]
    oor = x.notna() & ((x < lo) | (x > hi))
    x = x.where(~oor)
    unit_bad = pd.Series(False, index=x.index); unit_missing = pd.Series(False, index=x.index)
    if unit_col:
        u = M[unit_col].astype("string").str.strip()
        unit_missing = x.notna() & u.isna()
        unit_bad = x.notna() & u.notna() & ~u.isin(ok_units)
        x = x.where(~unit_bad)
    proc_rows.append({"trait": key, "來源欄位": col, "原始缺失": n_raw_missing, "非數值字串設缺失": int(nonnum.sum()),
                      "偵測下限字串以一半代入": int(is_lod.sum()), "合理範圍外設缺失": int(oor.sum()),
                      "單位不符設缺失": int(unit_bad.sum()), "有值但單位欄缺失(保留)": int(unit_missing.sum()),
                      "最終非缺失": int(x.notna().sum()), "合理範圍": f"{lo:g}–{hi:g}", "單位欄": unit_col or "(無單位欄)"})
    return x


for key, (zh, col, logt, ucol, uok, _) in QUANT.items():
    if key in ("sbp", "dbp", "egfr"):
        continue
    x = proc_trait(key, col, ucol, uok)
    if logt:
        D[f"{key}_raw"] = x
        D[key] = np.log(x)
    else:
        D[key] = x

# 血壓:每一回讀數先做合理範圍檢查,再取可得讀數的平均
for key, t in (("sbp", "SYSTOLIC"), ("dbp", "DIASTOLIC")):
    reads = []
    tot = {"原始缺失": 0, "非數值字串設缺失": 0, "偵測下限字串以一半代入": 0, "合理範圍外設缺失": 0}
    for i in (1, 2, 3):
        col = f"SIT_{i}_{t}_PRESSURE"
        raw = M[col]
        x, is_lod, nonnum = parse_value(raw)
        lo, hi = RANGES[col]
        oor = x.notna() & ((x < lo) | (x > hi))
        x = x.where(~oor)
        tot["原始缺失"] += int(raw.isna().sum()); tot["非數值字串設缺失"] += int(nonnum.sum())
        tot["偵測下限字串以一半代入"] += int(is_lod.sum()); tot["合理範圍外設缺失"] += int(oor.sum())
        reads.append(x)
    R = pd.concat(reads, axis=1)
    D[key] = R.mean(axis=1)
    D[f"{key}_nread"] = R.notna().sum(axis=1).astype("int8")
    proc_rows.append({"trait": key, "來源欄位": f"SIT_1/2/3_{t}_PRESSURE(可得讀數平均)", **{k + "(讀數次數合計)": v for k, v in tot.items()},
                      "最終非缺失": int(D[key].notna().sum()), "合理範圍": f"{RANGES[f'SIT_1_{t}_PRESSURE'][0]:g}–{RANGES[f'SIT_1_{t}_PRESSURE'][1]:g}(每回讀數)",
                      "單位欄": "(無單位欄;mmHg)"})

# eGFR(CKD-EPI 2021):肌酸酐已過單位核對與合理範圍
D["egfr"] = egfr_ckdepi2021(D.creat_raw.values, D.age.values, (D.sex == 2).values)
D.loc[D.sex.isna() | D.age.isna(), "egfr"] = np.nan
proc_rows.append({"trait": "egfr", "來源欄位": "CREATININE(mg/dL,單位核對後)+ AGE + SEX", "最終非缺失": int(D.egfr.notna().sum()),
                  "合理範圍": "(無獨立範圍;肌酸酐 0.1–15)", "單位欄": "CREATININE_UNIT"})

# 空腹血糖(只用於第二型糖尿病)
fpg = proc_trait("fpg(只用於T2D)", "FASTING_GLUCOSE", "FASTING_GLUCOSE_UNIT", ["mg/dL"])
D["fpg"] = fpg
fm = M.FAST_TIME.astype("string").str.extract(r"^\s*(\d+)\s*小時\s*(\d+)\s*分\s*$")
D["fast_hours"] = (pd.to_numeric(fm[0], errors="coerce").astype(float) + pd.to_numeric(fm[1], errors="coerce").astype(float) / 60.0).astype(float)
D["fasting8"] = (D.fast_hours >= 8).fillna(False).astype(bool)          # 空腹時間未知 → False(視同未空腹)
proc_rows.append({"trait": "fast_hours", "來源欄位": "FAST_TIME(「X 小時 Y 分」)", "原始缺失": int(M.FAST_TIME.isna().sum()),
                  "非數值字串設缺失": int((M.FAST_TIME.notna() & D.fast_hours.isna()).sum()), "最終非缺失": int(D.fast_hours.notna().sum()),
                  "合理範圍": "", "單位欄": ""})

# ================================================================ 4. 自述(兩層題)與二元性狀(計畫 5.2)
def selfrep(gate, self_):
    g = S[gate]; s = S[self_]
    yes = (s == "1") & (g != "0")                     # 第二層答有(第一層為有或缺)
    no = ((g == "0") & (s != "1")) | ((g == "1") & (s == "0"))
    return pd.Series(np.where(yes, 1.0, np.where(no, 0.0, np.nan)), index=S.index)


for k, (g0, g1, sf) in SR_ITEMS.items():
    D[f"sr_{k.lower()}"] = selfrep(g1, sf)
    # 原始層級(供真值表)
    D[f"sr_{k.lower()}_l1"] = S[g1]
    D[f"sr_{k.lower()}_l2"] = S[sf]
    if g0:
        D[f"sr_{k.lower()}_l0"] = S[g0]
D["dm_kind"] = S.DIABETES_SELF_KIND.astype("string").str.strip()
D["dm_kind_excl"] = D.dm_kind.isin(["第一型", "妊娠型"])         # 只填第一型或只填妊娠型 → 排除


def tri(cond, avail):
    return pd.Series(np.where(~avail, np.nan, cond.astype(float)), index=D.index)


def combine(case_conds, ctrl_conds):
    case = np.zeros(len(D), bool)
    for c in case_conds:
        case |= (c == 1).values
    ctrl = np.ones(len(D), bool)
    for c in ctrl_conds:
        ctrl &= c.values
    return pd.Series(np.where(case, 1.0, np.where(ctrl, 0.0, np.nan)), index=D.index)


h = D.hba1c; f = D.fpg
D["c_hba1c"] = tri(h >= 6.5, h.notna())
D["c_fpg"] = tri(f >= 126, f.notna() & D.fasting8)                # 未空腹/空腹未知/血糖缺 → 略過(NaN)
fpg_ok = (D.c_fpg != 1)                                            # 對照:有空腹血糖者須 <126,否則略過
D["t2d"] = combine([D.c_hba1c, D.c_fpg, D.sr_dm], [D.c_hba1c == 0, D.sr_dm == 0, fpg_ok])
D.loc[D.dm_kind_excl, "t2d"] = np.nan
D["t2d_lab"] = combine([D.c_hba1c, D.c_fpg], [D.c_hba1c == 0, fpg_ok])
D.loc[D.dm_kind_excl, "t2d_lab"] = np.nan

s_, d_ = D.sbp, D.dbp
bp_pos = (s_ >= 140) | (d_ >= 90)
D["c_bp"] = pd.Series(np.where(bp_pos, 1.0, np.where(s_.notna() & d_.notna(), 0.0, np.nan)), index=D.index)
D["htn"] = combine([D.c_bp, D.sr_ht], [D.c_bp == 0, D.sr_ht == 0])
D["htn_lab"] = combine([D.c_bp], [D.c_bp == 0])

D["gout"] = D.sr_gout.copy()

l_, t_ = D.ldl, D.tc
lip_pos = (l_ >= 160) | (t_ >= 240)
D["c_lipid"] = pd.Series(np.where(lip_pos, 1.0, np.where(l_.notna() & t_.notna(), 0.0, np.nan)), index=D.index)
D["hchol"] = combine([D.c_lipid, D.sr_hl], [D.c_lipid == 0, D.sr_hl == 0])
D["hchol_lab"] = combine([D.c_lipid], [D.c_lipid == 0])

D["lowegfr"] = tri(D.egfr < 60, D.egfr.notna())
D["obesity"] = tri(D.bmi >= 27, D.bmi.notna())
D["obesity30"] = tri(D.bmi >= 30, D.bmi.notna())
for k in ("t2d", "htn", "gout", "hchol", "lowegfr", "obesity"):
    say(f"{k}: 病例 {int((D[k] == 1).sum())} 對照 {int((D[k] == 0).sum())} 未定 {int(D[k].isna().sum())}(可連結全體)")

# ================================================================ 5. 子群
D["sex_lab"] = D.sex.map({1: "男", 2: "女"})
D["age_grp"] = pd.Series(np.select([D.age < 40, D.age < 50, D.age < 60, D.age >= 60], AGE_LEVELS, default=""), index=D.index).replace("", np.nan)
edu = S.EDUCATION.astype("string").str.strip()
D["edu_raw"] = pd.to_numeric(edu, errors="coerce").astype(float)
D["edu4"] = edu.map({"1": "國中以下", "2": "國中以下", "3": "國中以下", "4": "國中以下", "5": "高中職", "6": "大學專科", "7": "研究所以上"}).astype(object)
yr = S.SURVEY_DATE.astype("string").str.extract(r"((?:19|20)\d\d)")[0]
D["enroll_year"] = pd.to_numeric(yr, errors="coerce").astype(float)
y = D.enroll_year
D["period"] = pd.Series(np.select([(y >= 2008) & (y <= 2014), (y >= 2015) & (y <= 2017), (y >= 2018) & (y <= 2021)], PERIOD_LEVELS, default=""), index=D.index).replace("", np.nan)
D["chip_period"] = (D.chip + " " + D.period).where(D.period.notna())
D["sex_age"] = (D.sex_lab + " " + D.age_grp).where(D.sex_lab.notna() & D.age_grp.notna())


def origin(p):
    pat = tuple(S[f"NATIVE_{p}_{k}"] for k in ("F", "H", "CHINA", "AB", "O"))
    def is_(v):
        m = pd.Series(True, index=S.index)
        for col, want in zip(pat, v):
            m &= (col == want)
        return m
    return pd.Series(np.select([is_(("1", "0", "0", "0", "0")), is_(("0", "1", "0", "0", "0")), is_(("0", "0", "1", "0", "0"))],
                               ["閩南", "客家", "大陸各省"], default="其他"), index=S.index)


fa, mo = origin("FA"), origin("MOM")
D["origin"] = np.where((fa == mo) & (fa != "其他"), "皆" + fa, "其他組合")

st = lr.RECRUIT_CENTER.reindex(D.index).astype("string").str.strip()
D["station"] = st
cty = st.map(lambda c: STATION_COUNTY.get(c, (None, "X", "代碼表無此代碼"))[0] if isinstance(c, str) else None)
basis = st.map(lambda c: STATION_COUNTY.get(c, (None, "X", ""))[1] if isinstance(c, str) else "X")
D["station_county"] = cty
D["station_basis"] = basis
D["region"] = pd.Series([REGION_OF_COUNTY.get(c) if (b in INCLUDE_BASIS and c) else None for c, b in zip(cty, basis)], index=D.index, dtype=object)

# PC1 四分位與遺傳距離四分位:切點在分析母群內算,同值歸較低組
A = D.in_analysis_pop.values


def quart_low(x, ref):
    r = np.sort(ref[np.isfinite(ref)]); n = len(r)
    cuts = [r[int(np.ceil(p * n)) - 1] for p in (0.25, 0.5, 0.75)]
    g = np.where(np.isfinite(x), 1 + (x > cuts[0]) + (x > cuts[1]) + (x > cuts[2]), 0)
    lab = np.array(["", "Q1", "Q2", "Q3", "Q4"], dtype=object)[g]
    return pd.Series(lab, index=D.index).replace("", np.nan), cuts


D["pc1_q"], pc1_cuts = quart_low(D.PC1.values, D.PC1.values[A])
pcz = D[[f"PC{i}" for i in range(1, 11)]].values
mu = pcz[A].mean(axis=0); sd = pcz[A].std(axis=0, ddof=1)
D["gdist"] = np.sqrt((((pcz - mu) / sd) ** 2).sum(axis=1))
D["gdist_q"], gd_cuts = quart_low(D.gdist.values, D.gdist.values[A])

# ================================================================ 6. 折別與切分(只在分析母群)
D = D.reset_index().sort_values("geno_id", kind="mergesort").reset_index(drop=True)   # 以樣本編號排序後再抽
A = D.in_analysis_pop.values
ai = np.flatnonzero(A)
strat = (D.chip + "|" + D.sex_lab.fillna("") + "|" + D.age_grp.fillna("")).values


def strat_folds(rng, k=5):
    out = np.full(len(D), -1)
    off = 0
    for key in sorted(set(strat[ai])):
        idx = ai[strat[ai] == key]
        perm = rng.permutation(len(idx))
        out[idx[perm]] = (np.arange(len(idx)) + off) % k + 1
        off = (off + len(idx)) % k
    return out


rng = np.random.default_rng(C.SEED)
fold5 = strat_folds(rng)
# conf_cal:同一個產生器接著抽;在 fold5 × 晶片 × 性別 × 年齡層 內各取 round(20%)
conf = np.zeros(len(D), bool)
s2 = np.array([f"{a}|{b}" for a, b in zip(fold5, strat)], dtype=object)
for key in sorted(set(s2[ai])):
    idx = ai[s2[ai] == key]
    perm = rng.permutation(len(idx))
    m = int(np.floor(0.2 * len(idx) + 0.5))
    conf[idx[perm[:m]]] = True
fold5_alt = strat_folds(np.random.default_rng(C.SEED + 1))
D["fold5"] = pd.array(np.where(A, fold5, pd.NA), dtype="Int8")
D["fold5_alt"] = pd.array(np.where(A, fold5_alt, pd.NA), dtype="Int8")
D["conf_cal"] = pd.array(np.where(A, conf, pd.NA), dtype="boolean")

# 8.5 三種切分的角色(只在分析母群;其他人為缺失)
early = D.enroll_year <= 2017; late = D.enroll_year >= 2018
D["split_time"] = np.where(~A, None, np.where(early, "train", np.where(late, "eval", None)))
D["split_twb2"] = np.where(~A, None, np.where(early & (D.chip == "TWB2"), "train", np.where(late, "eval", None)))
D["split_region"] = np.where(A, D.region, None)       # 留一區:評估區 = 該值;訓練 = 其餘有地區者

# ================================================================ 7. 輸出
keep = (["Release_No", "geno_id", "chip", "dual_chip", "batch", "has_wgs_name", "in_unrelated", "age_sex_ok", "in_pca",
         "in_analysis_pop", "in_pop_norelate", "in_pop_with_wgs",
         "age", "sex", "female"] + pcs
        + [k for k in QUANT] + [f"{k}_raw" for k, v in QUANT.items() if v[2]] + ["sbp_nread", "dbp_nread", "fpg", "fast_hours", "fasting8"]
        + ["t2d", "htn", "gout", "hchol", "lowegfr", "obesity", "t2d_lab", "htn_lab", "hchol_lab", "obesity30",
           "c_hba1c", "c_fpg", "c_bp", "c_lipid", "sr_dm", "sr_ht", "sr_hl", "sr_gout",
           "sr_dm_l1", "sr_dm_l2", "sr_ht_l0", "sr_ht_l1", "sr_ht_l2", "sr_hl_l0", "sr_hl_l1", "sr_hl_l2", "sr_gout_l0", "sr_gout_l1", "sr_gout_l2",
           "dm_kind", "dm_kind_excl"]
        + ["sex_lab", "age_grp", "edu_raw", "edu4", "pc1_q", "enroll_year", "period", "chip_period", "origin", "station", "station_county",
           "station_basis", "region", "gdist", "gdist_q", "sex_age"]
        + ["fold5", "conf_cal", "fold5_alt", "split_time", "split_twb2", "split_region"])
out = D[keep].copy()
for c in out.columns:
    if out[c].dtype == object:
        out[c] = out[c].astype("string")
out.to_parquet(BASE_PARQUET, index=False)
say("寫出", BASE_PARQUET, "列數", len(out), "欄數", out.shape[1])

# 彙總副產品(供 02;皆為人數或切點,經遮蔽)
pr = pd.DataFrame(proc_rows)
for c in pr.columns:
    if c not in ("trait", "來源欄位", "合理範圍", "單位欄"):
        pr[c] = pr[c].map(lambda v: mask_val(v) if pd.notna(v) else "")
pr.to_csv(os.path.join(C.DERIVED, "_phenotype_processing_counts.csv"), index=False)
sig = lambda v: float(f"{v:.3g}")
meta = pd.DataFrame([{"項目": "PC1 四分位切點(Q1|Q2|Q3 上界,3 位有效數字)", "值": ";".join(str(sig(c)) for c in pc1_cuts)},
                     {"項目": "遺傳距離四分位切點(3 位有效數字)", "值": ";".join(str(sig(c)) for c in gd_cuts)},
                     {"項目": "遺傳距離:PC1–PC10 在分析母群的標準差(3 位有效數字)", "值": ";".join(str(sig(v)) for v in sd)}])
meta.to_csv(os.path.join(C.DERIVED, "_build_meta.csv"), index=False)
say("完成")
