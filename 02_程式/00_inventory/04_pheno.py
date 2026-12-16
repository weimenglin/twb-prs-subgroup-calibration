#!/usr/bin/env python3
"""C1–C5:表型、共變項、自述疾病、暫定二元性狀、子群交叉表(只輸出彙總,<10 遮蔽)。

母群:03_samples_link.py 存的 ~/twb_work/derived/prs_calib/population.parquet(插補可連結 145,949 人)。
去重複規則:主表用「TWB1 優先」(雙晶片者保留 TWB1 那份;理由見 B3:kinship 清單把雙晶片者的 TWB2 那份列為重複)。
所有表型以 FOLLOW == "Baseline" 為準;另報 Follow 1 有值人數。
不計算任何 PRS,也不做任何與基因型的關聯。
"""
import os, sys, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

log = Log("04_pheno")
pop = pd.read_parquet(os.path.join(TMP, "population.parquet"))
pop["chip"] = np.where(pop.in1, "TWB1", "TWB2")              # TWB1 優先
pop["kin_drop"] = pop.kin_drop_rule_TWB1.astype(bool)
pop["wgs"] = pop.Sample_Name.notna()
N = len(pop)
log("母群人數(插補可連結、去重複)", N)

QUANT = {  # 欄位: (中文, 合理範圍下限, 上限)  範圍只用來數「明顯不合理」個數,不做任何剔除
    "BODY_HEIGHT": ("身高 cm", 120, 210), "BODY_WEIGHT": ("體重 kg", 25, 250), "BMI": ("BMI", 12, 70),
    "BODY_WAISTLINE": ("腰圍 cm", 40, 200), "BODY_BUTTOCKS": ("臀圍 cm", 50, 200), "WHR": ("腰臀比", 0.5, 1.5),
    "BODY_FAT_RATE": ("體脂率 %(體檢檔)", 3, 70),
    "SIT_1_SYSTOLIC_PRESSURE": ("收縮壓 第1次", 60, 260), "SIT_2_SYSTOLIC_PRESSURE": ("收縮壓 第2次", 60, 260), "SIT_3_SYSTOLIC_PRESSURE": ("收縮壓 第3次", 60, 260),
    "SIT_1_DIASTOLIC_PRESSURE": ("舒張壓 第1次", 30, 160), "SIT_2_DIASTOLIC_PRESSURE": ("舒張壓 第2次", 30, 160), "SIT_3_DIASTOLIC_PRESSURE": ("舒張壓 第3次", 30, 160),
    "FASTING_GLUCOSE": ("空腹血糖", 30, 600), "HBA1C": ("HbA1c", 3, 20), "T_CHO": ("總膽固醇", 50, 600), "TG": ("三酸甘油酯", 10, 5000),
    "HDL_C": ("HDL-C", 5, 200), "LDL_C": ("LDL-C", 5, 500), "URIC_ACID": ("尿酸", 0.5, 20), "CREATININE": ("肌酸酐", 0.1, 15),
    "BUN": ("BUN", 1, 150), "SGOT": ("AST(SGOT)", 1, 2000), "SGPT": ("ALT(SGPT)", 1, 2000), "GAMMA_GT": ("GGT", 1, 3000),
    "ALBUMIN": ("白蛋白", 1, 7), "T_BILIRUBIN": ("總膽紅素", 0.05, 30), "RBC": ("紅血球", 1, 9), "WBC": ("白血球", 0.5, 100),
    "HB": ("血紅素", 3, 25), "HCT": ("血比容", 10, 70), "PLATELET": ("血小板", 5, 1500),
    "T_SCORE": ("跟骨 T-score", -8, 8), "Z_SCORE": ("跟骨 Z-score", -8, 8), "BONE_EXAM_RESULT": ("骨硬度指數 SI", 10, 200),
    "SOS": ("SOS", 1300, 1800), "BUA": ("BUA", 20, 200),
    "FEV10": ("FEV1 L", 0.3, 7), "FVC": ("FVC L", 0.3, 8), "FEV10_FVC": ("FEV1/FVC %", 20, 100),
}
UNITS = ["RBC_UNIT", "WBC_UNIT", "PLATELET_UNIT", "HB_UNIT", "HCT_UNIT", "HBA1C_UNIT", "FASTING_GLUCOSE_UNIT", "T_CHO_UNIT", "TG_UNIT",
         "HDL_C_UNIT", "LDL_C_UNIT", "T_BILIRUBIN_UNIT", "ALBUMIN_UNIT", "SGOT_UNIT", "SGPT_UNIT", "GAMMA_UNIT", "BUN_UNIT",
         "CREATININE_UNIT", "URIC_ACID_UNIT"]
DIS = {  # 疾病: (上層閘門欄, 本病閘門欄)
    "DIABETES": (None, "DIABETES"), "HYPERTENSION": ("HEART_BLOOD_TUBE", "HYPERTENSION"), "HYPERLIPIDEMIA": ("HEART_BLOOD_TUBE", "HYPERLIPIDEMIA"),
    "GOUT": ("ORTHOPEDICS_ARTICULUS", "GOUT"), "ASTHMA": ("LUNG_RESPIRATORY", "ASTHMA"), "CORONARY_ARTERY_DIS": ("HEART_BLOOD_TUBE", "CORONARY_ARTERY_DIS"),
    "OSTEOPOROSIS": ("ORTHOPEDICS_ARTICULUS", "OSTEOPOROSIS"), "KIDNEY_STONE": ("OTHER_DIS", "KIDNEY_STONE"),
    "LIVER_GALL_STONE": ("OTHER_DIS", "LIVER_GALL_STONE"), "RENAL_FAILURE": ("OTHER_DIS", "RENAL_FAILURE"),
}
gates = sorted({g for a, b in DIS.values() for g in (a, b) if g})
SV_COLS = (["CRF_NAME_QN", "SURVEY_DATE", "AGE", "SEX", "EDUCATION", "MARRIAGE", "PLACE_CURR", "PLACE_LGST"]
           + [f"NATIVE_{p}_{k}" for p in ("FA", "MOM") for k in ("F", "H", "CHINA", "AB", "O")]
           + gates + [f"{d}_SELF" for d in DIS] + [f"{d}_SELF_YR" for d in DIS] + ["DIABETES_SELF_KIND",
           "DRUG_USE", "DRUG_KIND_A", "DRUG_NAME_A", "ALLERGIC_SELF_MED", "HORMOME_MED", "HERBAL_MED"])
ms_cols = list(QUANT) + UNITS + ["SURVEY_DATE", "FAST_TIME", "MEASURE_POSE", "INTERPRETATION"]


def rd(name, cols):
    hdr = pd.read_csv(os.path.join(PHENO_NEW, name), nrows=0, encoding="utf-8-sig").columns
    use = [c for c in cols if c in hdr]
    miss = [c for c in cols if c not in hdr]
    if miss:
        log(f"{name} 不存在的欄位", ";".join(miss))
    df = pd.read_csv(os.path.join(PHENO_NEW, name), dtype=str, encoding="utf-8-sig", usecols=["Release_No", "FOLLOW"] + use)
    return df[df.Release_No.isin(pop.Release_No)]


sv = rd("release_list_survey.csv", SV_COLS)
ms = rd("release_list_measure.csv", ms_cols)
lr = rd("lab_data_ref.csv", ["RECRUIT_CENTER", "MEDICAL_LAB"])
bf = rd("body_fat.csv", ["BODY_FAT_RATE", "MODEL"])
for nm, d in (("問卷", sv), ("體檢檢驗", ms), ("參考值檔", lr), ("體脂檔", bf)):
    vc = d.FOLLOW.value_counts()
    log(f"{nm}:母群的列數 by FOLLOW", "; ".join(f"{k}={mask_n(v)}" for k, v in vc.items()),
        f"Baseline 每人多列 {mask_n(int(d[d.FOLLOW == 'Baseline'].Release_No.duplicated().sum()))}")
B = lambda d: d[d.FOLLOW == "Baseline"].drop_duplicates("Release_No").set_index("Release_No")
svb, msb, lrb, bfb = B(sv), B(ms), B(lr), B(bf)
fu = ms[ms.FOLLOW == "Follow 1"].drop_duplicates("Release_No").set_index("Release_No")
P = pop.set_index("Release_No")
P = P.join(svb.drop(columns=["FOLLOW"]).add_prefix("sv_")).join(msb.drop(columns=["FOLLOW"]).add_prefix("ms_"))
P = P.join(lrb.drop(columns=["FOLLOW"]).add_prefix("lr_")).join(bfb.drop(columns=["FOLLOW"]).add_prefix("bf_"))
del sv
num = lambda c: pd.to_numeric(P[c], errors="coerce")

# ---------- 共變項 ----------
P["age"] = num("sv_AGE")
P["sex"] = P.sv_SEX.map({"1": "男", "2": "女"})
P["age4"] = pd.cut(P.age, [-np.inf, 39.999, 49.999, 59.999, np.inf], labels=["<40", "40–49", "50–59", ">=60"])
P["age5"] = pd.cut(P.age, list(range(25, 75, 5)) + [np.inf], right=False,
                   labels=[f"{a}–{a + 4}" for a in range(25, 70, 5)] + [">=70"]).astype(str).replace("nan", "(缺失或<25)")
sdate = pd.to_datetime(P.sv_SURVEY_DATE, errors="coerce")
P["year"] = sdate.dt.year.astype("Int64").astype(str).replace("<NA>", "(缺失)")
P["edu"] = P.sv_EDUCATION.fillna("(缺失)")
EDU = {"1": "未受正規教育,不識字", "2": "自修,識字", "3": "小學", "4": "國(初)中", "5": "高中(職)", "6": "大學(專)", "7": "研究所及以上"}

cov = []
def add(t, var):
    t = t.copy(); t.insert(0, "變項", var); cov.append(t)
add(freq_table(P.sex.fillna("(缺失)"), "值"), "性別")
add(freq_table(P.age4.astype(str).replace("nan", "(缺失)"), "值", order=["<40", "40–49", "50–59", ">=60"]), "年齡四組")
add(freq_table(P.age5, "值", order=[f"{a}–{a + 4}" for a in range(25, 70, 5)] + [">=70"]), "年齡 5 歲組")
add(freq_table(P.edu, "值", order=list("1234567"), labels=EDU), "教育程度(原始編碼)")
add(freq_table(P.year, "值", order=[str(y) for y in range(2008, 2027)]), "收案年(問卷 SURVEY_DATE)")
add(freq_table(P.sv_CRF_NAME_QN.fillna("(缺失)"), "值"), "問卷版本 CRF_NAME_QN")
add(freq_table(P.sv_MARRIAGE.fillna("(缺失)"), "值"), "婚姻")
add(freq_table(P.chip, "值"), "晶片(去重複後)")
cb = os.path.join(CODEBOOK, "代碼表.xlsx")
ctr = pd.read_excel(cb, sheet_name="駐站代碼", dtype=str).iloc[:, :2]; ctr.columns = ["code", "name"]
add(freq_table(P.lr_RECRUIT_CENTER.fillna("(缺失)"), "值", labels=dict(zip(ctr.code, ctr.name))), "收案駐站 RECRUIT_CENTER")
add(freq_table(P.lr_MEDICAL_LAB.fillna("(缺失)"), "值"), "檢驗中心 MEDICAL_LAB")
area = pd.read_excel(cb, sheet_name="居住區域", header=None, dtype=str).iloc[:, :2]; area.columns = ["name", "code"]
area["county"] = area.name.str.extract(r"^\[(.+?)\]")[0].fillna(area.name)
amap = dict(zip(area.code.str.strip().str.lstrip("0"), area.county))        # 代碼表為 4 位(前導 0),資料為 3–4 位
for c, lab in (("sv_PLACE_CURR", "目前居住縣市(由 PLACE_CURR 對代碼表)"), ("sv_PLACE_LGST", "居住最久縣市(由 PLACE_LGST 對代碼表)")):
    v = P[c].str.strip().str.lstrip("0")
    cty = v.map(amap).where(v.notna(), "(缺失)").fillna("(代碼對不到)")
    add(freq_table(cty, "值"), lab)
# 父母籍貫
def origin(p):
    cols = {k: P[f"sv_NATIVE_{p}_{k}"] == "1" for k in ("F", "H", "CHINA", "AB", "O")}
    nsel = sum(v.astype(int) for v in cols.values())
    anyobs = pd.concat([P[f"sv_NATIVE_{p}_{k}"].notna() for k in cols], axis=1).any(axis=1)
    lab = np.select([nsel > 1, cols["F"], cols["H"], cols["CHINA"], cols["AB"], cols["O"], anyobs],
                    ["多選", "閩南", "客家", "大陸各省", "原住民", "其他", "皆未勾選"], "(缺失)")
    return pd.Series(lab, index=P.index)
P["fa"] = origin("FA"); P["mo"] = origin("MOM")
for p in ("FA", "MOM"):
    for k in ("F", "H", "CHINA", "AB", "O"):
        add(freq_table(P[f"sv_NATIVE_{p}_{k}"].fillna("(缺失)"), "值"), f"NATIVE_{p}_{k} 原始值")
add(freq_table(P.fa, "值"), "父親籍貫(歸類)")
add(freq_table(P.mo, "值"), "母親籍貫(歸類)")
write_csv(pd.concat(cov, ignore_index=True), "C2_covariates_freq.csv")
order_o = ["閩南", "客家", "大陸各省", "原住民", "其他", "多選", "皆未勾選", "(缺失)"]
ct = pd.crosstab(P.fa, P.mo).reindex(index=[o for o in order_o if o in set(P.fa)], columns=[o for o in order_o if o in set(P.mo)]).fillna(0)
write_csv(mask_table(ct).rename_axis(index="父\\母").reset_index(), "C2_parent_origin_cross.csv")
a = P.age
write_csv(pd.DataFrame([num_summary(a, "年齡(問卷 AGE)")]), "C2_age_summary.csv")
bt = []
for chip, col in (("TWB1", "TWB1_Batch"), ("TWB2", "TWB2_Batch")):
    vc = P.loc[P.chip == chip, col].value_counts()
    bt.append({"晶片(去重複後)": chip, "人數": int((P.chip == chip).sum()), "批次數": int(vc.size), "最小批人數": mask_n(int(vc.min())), "最大批人數": int(vc.max())})
write_csv(pd.DataFrame(bt), "C2_batches_after_dedup.csv")

# ---------- C1 數量性狀 ----------
qrows, nonnum = [], []
for c, (lab, lo, hi) in QUANT.items():
    raw = P[f"ms_{c}"]
    x = pd.to_numeric(raw, errors="coerce")
    d = num_summary(x, c); d["中文"] = lab
    d["寬鬆合理範圍"] = f"{lo}–{hi}"; d["範圍外個數"] = mask_n(int(((x < lo) | (x > hi)).sum()))
    bad = raw.notna() & x.isna()
    d["非數值字串"] = mask_n(int(bad.sum()))
    d["Follow1 有值(可連結者)"] = str(mask_n(int(pd.to_numeric(fu[c], errors="coerce").reindex(P.index).notna().sum()))) if c in fu.columns else ""
    qrows.append(d)
    if bad.sum() > 0:
        t = freq_table(raw[bad].map(lambda s: re.sub(r"\d", "9", s)), "字元型態(9=數字)"); t.insert(0, "欄位", c); nonnum.append(t)
x = pd.to_numeric(P.bf_BODY_FAT_RATE, errors="coerce"); d = num_summary(x, "BODY_FAT_RATE(body_fat.csv,Tanita)"); d["中文"] = "體脂率 %(體脂檔)"
d["寬鬆合理範圍"] = "3–70"; d["範圍外個數"] = mask_n(int(((x < 3) | (x > 70)).sum())); qrows.append(d)
# 血壓平均
sbp = pd.concat([num(f"ms_SIT_{i}_SYSTOLIC_PRESSURE") for i in (1, 2, 3)], axis=1)
dbp = pd.concat([num(f"ms_SIT_{i}_DIASTOLIC_PRESSURE") for i in (1, 2, 3)], axis=1)
sbp.columns = [0, 1, 2]; dbp.columns = [0, 1, 2]
P["SBP"] = sbp.mean(axis=1); P["DBP"] = dbp.mean(axis=1)
for v, lab in (("SBP", "收縮壓 可得讀數平均"), ("DBP", "舒張壓 可得讀數平均")):
    d = num_summary(P[v], v); d["中文"] = lab; qrows.append(d)
h = num("ms_BODY_HEIGHT") / 100; w = num("ms_BODY_WEIGHT"); bmi = num("ms_BMI")
d = num_summary(bmi - w / h ** 2, "BMI − 體重/身高²"); d["中文"] = "BMI 欄與重算之差"; qrows.append(d)
write_csv(pd.DataFrame(qrows), "C1_quant_traits.csv")
if nonnum:
    write_csv(pd.concat(nonnum, ignore_index=True), "C1_nonnumeric_patterns.csv")
nread = sbp.notna().sum(axis=1)
bp = [{"項目": f"收縮壓讀數個數={k}", "人數": mask_n(int((nread == k).sum()))} for k in range(4)]
bp.append({"項目": "收縮壓第1、2次差的絕對值 P50 / P95", "人數": f"{(sbp[0] - sbp[1]).abs().median():.1f} / {(sbp[0] - sbp[1]).abs().quantile(.95):.1f}"})
write_csv(pd.DataFrame(bp), "C1_bp_readings.csv")
ut = []
for u in UNITS:
    t = freq_table(P[f"ms_{u}"].fillna("(缺失)"), "值"); t.insert(0, "單位欄", u); ut.append(t)
write_csv(pd.concat(ut, ignore_index=True), "C1_units.csv")
ft = P.ms_FAST_TIME
pat = ft.dropna().map(lambda s: re.sub(r"\d", "9", s))
fpat = freq_table(pat, "FAST_TIME 字元型態")
def fast_hours(s):
    if not isinstance(s, str): return np.nan
    m = re.match(r"^\s*(\d+)\s*(?:小時|[/:])\s*(\d+)\s*分?\s*$", s)
    if m: return int(m.group(1)) + int(m.group(2)) / 60
    m = re.match(r"^\s*(\d+(\.\d+)?)\s*$", s)
    return float(m.group(1)) if m else np.nan
P["fast_h"] = ft.map(fast_hours)
fh = [{"項目": "FAST_TIME 非缺失", "值": mask_n(int(ft.notna().sum()))}, {"項目": "可解析為小時", "值": mask_n(int(P.fast_h.notna().sum()))},
      {"項目": "空腹 >= 8 小時", "值": mask_n(int((P.fast_h >= 8).sum()))}, {"項目": "空腹 < 8 小時", "值": mask_n(int((P.fast_h < 8).sum()))},
      {"項目": "空腹小時 P5 / P50 / P95", "值": f"{P.fast_h.quantile(.05):.1f} / {P.fast_h.median():.1f} / {P.fast_h.quantile(.95):.1f}"},
      {"項目": "空腹血糖有值且空腹 >= 8 小時", "值": mask_n(int((num("ms_FASTING_GLUCOSE").notna() & (P.fast_h >= 8)).sum()))}]
write_csv(pd.concat([pd.DataFrame(fh), fpat.rename(columns={"FAST_TIME 字元型態": "項目", "人數": "值"})], ignore_index=True), "C1_fasting.csv")

# ---------- C3 自述疾病與用藥 ----------
srows = []
for dname, (g0, g1) in DIS.items():
    for c in ([g0] if g0 else []) + [g1, f"{dname}_SELF"]:
        t = freq_table(P[f"sv_{c}"].fillna("(缺失)"), "值"); t.insert(0, "欄位", c); t.insert(0, "疾病", dname); srows.append(t)
write_csv(pd.concat(srows, ignore_index=True), "C3_selfreport_raw.csv")
def selfrep(dname):
    g0, g1 = DIS[dname]
    yes = P[f"sv_{dname}_SELF"] == "1"
    no = (P[f"sv_{dname}_SELF"] == "0") | (P[f"sv_{g1}"] == "0") | ((P[f"sv_{g1}"] == "1") & P[f"sv_{dname}_SELF"].isna())
    if g0:
        no = no | (P[f"sv_{g0}"] == "0")
    return pd.Series(np.where(yes, 1.0, np.where(no, 0.0, np.nan)), index=P.index)
for dname in DIS:
    P[f"SR_{dname}"] = selfrep(dname)
# 糖尿病類型與診斷年齡
k = P.sv_DIABETES_SELF_KIND
kind = [{"項目": "DIABETES_SELF_KIND 非缺失", "值": mask_n(int(k.notna().sum())), "備註": ""}, {"項目": "DIABETES_SELF_KIND 不同值數", "值": int(k.nunique()), "備註": ""}]
if k.nunique() <= 10:      # 少數固定選項才列次數(<10 合併)
    kt = freq_table(k.dropna(), "值"); kind += [{"項目": f"類型={r['值']}", "值": r["人數"], "備註": r["說明"]} for _, r in kt.iterrows()]
else:
    kind.append({"項目": "類型", "值": "自由文字,不列內容", "備註": ""})
byear = sdate.dt.year - P.age
for dname in ("DIABETES", "HYPERTENSION", "HYPERLIPIDEMIA", "GOUT"):
    yr = num(f"sv_{dname}_SELF_YR")
    yr = yr.where(yr > 1900, yr + 1911)      # 3 位數視為民國年
    agedx = (yr - byear).where(P[f"SR_{dname}"] == 1)
    kind += [{"項目": f"{dname} 自述者有診斷年", "值": mask_n(int(agedx.notna().sum())), "備註": "診斷年(3 位數視為民國年)− 出生年(收案年−年齡)"},
             {"項目": f"{dname} 診斷年齡 P5/P25/P50/P75/P95", "值": " / ".join(f"{agedx.quantile(q):.0f}" for q in (.05, .25, .5, .75, .95)) if agedx.notna().sum() >= 10 else "<10", "備註": ""},
             {"項目": f"{dname} 診斷年齡 <30", "值": mask_n(int((agedx < 30).sum())), "備註": ""},
             {"項目": f"{dname} 診斷年齡 <40", "值": mask_n(int((agedx < 40).sum())), "備註": ""},
             {"項目": f"{dname} 診斷年齡 <0 或 > 收案年齡(不合理)", "值": mask_n(int(((agedx < 0) | (agedx > P.age + 1)).sum())), "備註": ""}]
write_csv(pd.DataFrame(kind), "C3_diabetes_kind_dxage.csv")
med = [{"欄位": "DRUG_USE / DRUG_KIND_A", "內容": "依賴性物質(咳嗽糖漿、鎮靜安眠藥、止痛藥),非慢性病用藥", "非缺失": mask_n(int(P.sv_DRUG_USE.notna().sum()))},
       {"欄位": "DRUG_NAME_A", "內容": "自由文字(依賴性物質名稱),不列內容", "非缺失": mask_n(int(P.sv_DRUG_NAME_A.notna().sum()))},
       {"欄位": "ALLERGIC_SELF_MED", "內容": "過敏用藥", "非缺失": mask_n(int(P.sv_ALLERGIC_SELF_MED.notna().sum()))},
       {"欄位": "HORMOME_MED", "內容": "女性荷爾蒙西藥", "非缺失": mask_n(int(P.sv_HORMOME_MED.notna().sum()))},
       {"欄位": "HERBAL_MED", "內容": "女性調理中藥", "非缺失": mask_n(int(P.sv_HERBAL_MED.notna().sum()))},
       {"欄位": "降血糖/降血壓/降血脂/降尿酸用藥", "內容": "問卷 1,046 欄與譯碼簿中均無結構化欄位", "非缺失": ""}]
write_csv(pd.DataFrame(med), "C3_medication_fields.csv")

# ---------- C4 暫定二元性狀 ----------
hba1c = num("ms_HBA1C"); fpg = num("ms_FASTING_GLUCOSE"); ua = num("ms_URIC_ACID"); ldl = num("ms_LDL_C"); tc = num("ms_T_CHO")
scr = num("ms_CREATININE"); male = P.sex == "男"; female = P.sex == "女"


def thr(x, cond):
    return pd.Series(np.where(x.isna(), np.nan, cond.astype(float)), index=P.index)
kap = np.where(female, 0.7, 0.9); alp = np.where(female, -0.241, -0.302)
r = scr / kap
egfr = 142 * np.minimum(r, 1) ** alp * np.maximum(r, 1) ** -1.200 * 0.9938 ** P.age * np.where(female, 1.012, 1.0)
egfr = egfr.where(scr.notna() & P.age.notna() & P.sex.notna() & (scr > 0))
qrows2 = [num_summary(egfr, "eGFR CKD-EPI 2021")]
write_csv(pd.DataFrame(qrows2), "C4_egfr_summary.csv")
ua_sex = pd.Series(np.where(ua.isna() | P.sex.isna(), np.nan, np.where(male, ua > 7.0, ua > 6.0).astype(float)), index=P.index)
COMP = {
    "第二型糖尿病": {"HbA1c>=6.5": thr(hba1c, hba1c >= 6.5), "空腹血糖>=126": thr(fpg, fpg >= 126), "自述糖尿病": P.SR_DIABETES},
    "高血壓": {"SBP>=140 或 DBP>=90(讀數平均)": pd.Series(np.where(P.SBP.isna() & P.DBP.isna(), np.nan, ((P.SBP >= 140) | (P.DBP >= 90)).astype(float)), index=P.index),
             "SBP>=140 或 DBP>=90(只用第1次)": pd.Series(np.where(sbp[0].isna() & dbp[0].isna(), np.nan, ((sbp[0] >= 140) | (dbp[0] >= 90)).astype(float)), index=P.index),
             "自述高血壓": P.SR_HYPERTENSION},
    "高尿酸血症(男>7、女>6)": {"尿酸(男>7.0、女>6.0)": ua_sex},
    "高尿酸血症(兩性>7)": {"尿酸>7.0": thr(ua, ua > 7.0)},
    "痛風": {"自述痛風": P.SR_GOUT},
    "高膽固醇血症": {"LDL-C>=160": thr(ldl, ldl >= 160), "總膽固醇>=240": thr(tc, tc >= 240), "自述高血脂": P.SR_HYPERLIPIDEMIA},
    "慢性腎臟病": {"eGFR<60": thr(egfr, egfr < 60)},
    "肥胖(BMI>=27)": {"BMI>=27": thr(bmi, bmi >= 27)},
    "肥胖(BMI>=30)": {"BMI>=30": thr(bmi, bmi >= 30)},
    "自述氣喘": {"自述": P.SR_ASTHMA}, "自述冠心症": {"自述": P.SR_CORONARY_ARTERY_DIS}, "自述骨質疏鬆": {"自述": P.SR_OSTEOPOROSIS},
    "自述腎結石": {"自述": P.SR_KIDNEY_STONE}, "自述肝膽結石": {"自述": P.SR_LIVER_GALL_STONE}, "自述腎衰竭": {"自述": P.SR_RENAL_FAILURE},
}
UNION_EXCL = {"SBP>=140 或 DBP>=90(只用第1次)"}       # 敏感度版本,不進聯集
P["all"] = "全部"
STRATA = [("all", "全部", None), ("sex", "性別", ["男", "女"]), ("age4", "年齡四組", ["<40", "40–49", "50–59", ">=60"]), ("chip", "晶片", ["TWB1", "TWB2"])]


def counts(series, mask):
    s = series[mask]
    return int((s == 1).sum()), int(s.notna().sum()), int(mask.sum())


bin_rows = []
for popname, pm in (("可連結去重複", pd.Series(True, index=P.index)), ("去親緣後", ~P.kin_drop)):
    for trait, comps in COMP.items():
        items = list(comps.items())
        if len(comps) > 1:
            u = [v for k, v in comps.items() if k not in UNION_EXCL]
            M = pd.concat(u, axis=1)
            case = (M == 1).any(axis=1); evaluable = case | M.notna().all(axis=1); anyobs = M.notna().any(axis=1)
            un = pd.Series(np.where(evaluable, case.astype(float), np.nan), index=P.index)
            items.append(("聯集(任一為是)", un))
        for comp, s in items:
            for var, vlab, levels in STRATA:
                cells = []
                levs = levels or ["全部"]
                for lv in levs:
                    m = pm & (P[var].astype(str) == lv)
                    nc, nd, nt = counts(s, m)
                    cells.append([nc, nd, nt])
                # 次級遮蔽:同一分層變項內,若恰一格 <10,遮蔽次小格
                arr = np.array(cells)
                masks = arr < 10
                if levels:
                    for col in range(3):
                        if masks[:, col].sum() == 1 and len(levs) > 1:
                            cand = [(arr[i, col], i) for i in range(len(levs)) if not masks[i, col]]
                            if cand: masks[min(cand)[1], col] = True
                for i, lv in enumerate(levs):
                    nc, nd, nt = arr[i]
                    bin_rows.append({"母群": popname, "性狀": trait, "條件": comp, "分層變項": vlab, "分層": lv,
                                     "陽性人數": LT10 if masks[i, 0] else int(nc), "可判定人數(分母)": LT10 if masks[i, 1] else int(nd),
                                     "分層總人數": LT10 if masks[i, 2] else int(nt),
                                     "陽性比例(陽性/可判定)": "" if (masks[i, 0] or masks[i, 1] or nd == 0) else round(nc / nd, 4)})
write_csv(pd.DataFrame(bin_rows), "C4_binary_traits.csv")
log("聯集分母定義", "可判定 = 任一條件為是,或所有條件皆非缺失;高血壓聯集只用讀數平均版本")
log("自述疾病編碼", "是 = X_SELF==1;否 = X_SELF==0,或本病閘門==0,或閘門==1 但 X_SELF 缺,或上層閘門==0;其他 = 缺失")

# ---------- C5 交叉表 ----------
xt = []
age_o = ["<40", "40–49", "50–59", ">=60"]
for popname, pm in (("可連結去重複(去親緣前)", pd.Series(True, index=P.index)), ("去親緣後", ~P.kin_drop)):
    Q = P[pm]
    specs = [("性別×年齡四組", Q.sex.fillna("(缺失)"), Q.age4.astype(str), None, age_o),
             ("教育(原始)×性別", Q.edu, Q.sex.fillna("(缺失)"), list("1234567") + ["(缺失)"], None),
             ("晶片×收案年", Q.chip, Q.year, None, None),
             ("晶片×年齡四組", Q.chip, Q.age4.astype(str), None, age_o),
             ("晶片×性別", Q.chip, Q.sex.fillna("(缺失)"), None, None)]
    for name, a, b, ro, co in specs:
        ct = pd.crosstab(a, b)
        if ro: ct = ct.reindex([r for r in ro if r in ct.index] + [r for r in ct.index if r not in ro]).fillna(0)
        if co: ct = ct.reindex(columns=[c for c in co if c in ct.columns] + [c for c in ct.columns if c not in co]).fillna(0)
        t = mask_table(ct).reset_index().rename(columns={ct.index.name or "index": "列"})
        t.columns = [str(c) for c in t.columns]
        t.insert(0, "表", name); t.insert(0, "母群", popname)
        write_csv(t, f"C5_{'pre' if '前' in popname else 'post'}_{['sex_age', 'edu_sex', 'chip_year', 'chip_age', 'chip_sex'][[s[0] for s in specs].index(name)]}.csv")
log.save("C_facts.csv")
print("done; peak MB", round(peak_mem_mb()), flush=True)
