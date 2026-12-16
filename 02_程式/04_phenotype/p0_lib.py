#!/usr/bin/env python3
"""步驟 0 的共用定義:性狀清單、子群與資料角色的名稱、遮蔽(含次級遮蔽)工具。

依分析計畫 v1.2(定案)第 2.1、4、5、8.1、8.4、8.5、10.4、10.6 節。
本模組不讀取任何個人層級資料;只放定義與彙總用的工具函式。
"""
import os, sys, re, hashlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # 02_程式
import config as C  # noqa: E402

OUT = os.path.join(C.MID, "step0_frozen")          # 只放彙總
BASE_PARQUET = os.path.join(C.DERIVED, "analysis_base.parquet")   # 個人層級(只在 ~/twb_work/derived/prs_calib)
os.makedirs(OUT, exist_ok=True)

GENO_FILES = {
    "TWB1_fam": os.path.join(C.GENO, "TWB1_imp", "TWB1.liftOverTohg38.impu.GP.20251211.fam"),
    "TWB2_fam": os.path.join(C.GENO, "TWB2_imp", "TWB2.hg38.impu.GP.20251211.fam"),
    "kinship": os.path.join(C.GENO, "combined", "combined.TWB1.TWB2.high.confidence.20251211.kinship.txt"),
    "pca": os.path.join(C.GENO, "combined", "combined.TWB1.TWB2.high.confidence.20251211.PCA.txt"),
}
QUANT_RANGE_FILE = os.path.join(C.INVENTORY, "C1_quant_traits.csv")    # 「寬鬆合理範圍」欄(計畫 5.1)
STATION_CODEBOOK = os.path.join(C.CODEBOOK, "代碼表.xlsx")

# ---------------------------------------------------------------- 已知人數(lead 提供;計畫 4.1–4.3)
KNOWN_FLOW = [("1 可連結", 145949), ("2 每人一筆(雙晶片者保留 TWB1)", 145949), ("3 去親緣", 103734),
              ("4 年齡性別不缺", 103734), ("5 排除有定序樣本名稱者", 101827), ("6 在官方 PCA 檔(分析母群)", 101051)]
KNOWN_SUB = {("性別", "男"): 38233, ("性別", "女"): 62818,
             ("年齡層", "<40"): 24439, ("年齡層", "40–49"): 25587, ("年齡層", "50–59"): 29029, ("年齡層", "≥60"): 21996,
             ("教育程度", "國中以下"): 11313, ("教育程度", "高中職"): 28442, ("教育程度", "大學專科"): 49438, ("教育程度", "研究所以上"): 11836,
             ("晶片", "TWB1"): 22340, ("晶片", "TWB2"): 78711,
             ("收案期", "2008–2014"): 19835, ("收案期", "2015–2017"): 38309, ("收案期", "2018–2021"): 42907,
             ("晶片×收案期", "TWB1 2008–2014"): 12147, ("晶片×收案期", "TWB1 2015–2017"): 10193,
             ("晶片×收案期", "TWB2 2008–2014"): 7688, ("晶片×收案期", "TWB2 2015–2017"): 28116, ("晶片×收案期", "TWB2 2018–2021"): 42907,
             ("父母籍貫", "皆閩南"): 66973, ("父母籍貫", "皆客家"): 9480, ("父母籍貫", "皆大陸各省"): 7691, ("父母籍貫", "其他組合"): 16907}
KNOWN_EDU_MISSING = 22

# ---------------------------------------------------------------- 數量性狀(計畫 2.1、5.1)
# key: (中文, 來源欄位, 是否取對數, 單位欄, 可接受單位(皆為同一單位的不同寫法), prs_selected.csv 的性狀名)
QUANT = {
    "height": ("身高", "BODY_HEIGHT", False, None, None, "身高"),
    "bmi": ("BMI", "BMI", False, None, None, "BMI"),
    "waist": ("腰圍", "BODY_WAISTLINE", False, None, None, "腰圍"),
    "bodyfat": ("體脂率", "BODY_FAT_RATE", False, None, None, "體脂率"),
    "sbp": ("收縮壓", "SIT_k_SYSTOLIC_PRESSURE", False, None, None, "收縮壓"),
    "dbp": ("舒張壓", "SIT_k_DIASTOLIC_PRESSURE", False, None, None, "舒張壓"),
    "hba1c": ("HbA1c", "HBA1C", False, "HBA1C_UNIT", ["%"], "HbA1c"),
    "tc": ("總膽固醇", "T_CHO", False, "T_CHO_UNIT", ["mg/dL"], "總膽固醇"),
    "tg": ("三酸甘油酯", "TG", True, "TG_UNIT", ["mg/dL"], "三酸甘油酯"),
    "hdl": ("HDL-C", "HDL_C", False, "HDL_C_UNIT", ["mg/dL"], "HDL-C"),
    "ldl": ("LDL-C", "LDL_C", False, "LDL_C_UNIT", ["mg/dL"], "LDL-C"),
    "ua": ("尿酸", "URIC_ACID", False, "URIC_ACID_UNIT", ["mg/dL"], "尿酸"),
    "creat": ("肌酸酐", "CREATININE", True, "CREATININE_UNIT", ["mg/dL"], "肌酸酐"),
    "egfr": ("eGFR", "由肌酸酐、年齡、性別計算(CKD-EPI 2021)", False, None, None, "eGFR"),
    "bun": ("BUN", "BUN", False, "BUN_UNIT", ["mg/dL"], "BUN"),
    "ast": ("AST", "SGOT", True, "SGOT_UNIT", ["U/L", "IU/L", "mu/mL"], "AST"),
    "alt": ("ALT", "SGPT", True, "SGPT_UNIT", ["U/L", "IU/L", "mu/mL"], "ALT"),
    "ggt": ("GGT", "GAMMA_GT", True, "GAMMA_UNIT", ["U/L", "IU/L", "mu/mL"], "GGT"),
    "alb": ("白蛋白", "ALBUMIN", False, "ALBUMIN_UNIT", ["g/dL", "gm/dL"], "白蛋白"),
    "tbil": ("總膽紅素", "T_BILIRUBIN", True, "T_BILIRUBIN_UNIT", ["mg/dL"], "總膽紅素"),
    "rbc": ("紅血球數", "RBC", False, "RBC_UNIT", ["MILON/uL", "million/uL", "10^6/uL", "*10^6/μl", "x10⁶/mm³", "*10^6/μL"], "紅血球數"),
    "wbc": ("白血球數", "WBC", False, "WBC_UNIT", ["1000/uL", "10^3/uL", "*10^3/μl", "x10³/mm³", "*10^3/μL"], "白血球數"),
    "hb": ("血紅素", "HB", False, "HB_UNIT", ["g/dL", "gm/dL"], "血紅素"),
    "hct": ("血比容", "HCT", False, "HCT_UNIT", ["%"], "血比容"),
    "plt": ("血小板數", "PLATELET", False, "PLATELET_UNIT", ["1000/uL", "10^3/uL", "*10^3/uL", "x10³/mm³"], "血小板數"),
    "tscore": ("跟骨骨密度 T-score", "T_SCORE", False, None, None, "跟骨骨密度"),
}
# 二元性狀(計畫 5.2)
BINARY = {
    "t2d": ("第二型糖尿病", "第二型糖尿病"),
    "htn": ("高血壓", "高血壓"),
    "gout": ("痛風", "痛風/高尿酸血症"),
    "hchol": ("高膽固醇血症", "高膽固醇血症/血脂異常"),
    "lowegfr": ("低 eGFR(<60)", "慢性腎臟病"),
    "obesity": ("肥胖(BMI≥27)", "肥胖"),
}
TRAITS = list(QUANT) + list(BINARY)
TRAIT_ZH = {**{k: v[0] for k, v in QUANT.items()}, **{k: v[0] for k, v in BINARY.items()}}
TRAIT_PRS_NAME = {**{k: v[5] for k, v in QUANT.items()}, **{k: v[1] for k, v in BINARY.items()}}

# 基本共變項組 C 需要的原始欄(計畫 5.3):年齡、性別、晶片、PC1–PC10
BASIC_COV = ["age", "sex", "chip"] + [f"PC{i}" for i in range(1, 11)]

# ---------------------------------------------------------------- 子群面向
AGE_LEVELS = ["<40", "40–49", "50–59", "≥60"]
EDU_LEVELS = ["國中以下", "高中職", "大學專科", "研究所以上"]
Q_LEVELS = ["Q1", "Q2", "Q3", "Q4"]
PERIOD_LEVELS = ["2008–2014", "2015–2017", "2018–2021"]
ORIGIN_LEVELS = ["皆閩南", "皆客家", "皆大陸各省", "其他組合"]
REGION_LEVELS = ["北", "中", "南", "東"]
# (面向名稱, 欄位, 層級, 主要/次要)
FACETS = [
    ("性別", "sex_lab", ["男", "女"], "主要"),
    ("年齡層", "age_grp", AGE_LEVELS, "主要"),
    ("教育程度", "edu4", EDU_LEVELS, "主要"),
    ("PC1 四分位", "pc1_q", Q_LEVELS, "主要"),
    ("晶片", "chip", ["TWB1", "TWB2"], "次要"),
    ("收案期", "period", PERIOD_LEVELS, "次要"),
    ("晶片×收案期", "chip_period", ["TWB1 2008–2014", "TWB1 2015–2017", "TWB2 2008–2014", "TWB2 2015–2017", "TWB2 2018–2021"], "次要"),
    ("父母籍貫", "origin", ORIGIN_LEVELS, "次要"),
    ("收案地區", "region", REGION_LEVELS, "次要"),
    ("遺傳距離四分位", "gdist_q", Q_LEVELS, "次要"),
    ("性別×年齡層", "sex_age", [f"{s} {a}" for s in ("男", "女") for a in AGE_LEVELS], "次要"),
]

# ---------------------------------------------------------------- 收案駐站 → 縣市 → 地區(計畫 4.3)
# 依據:A = 站名含縣市名;B = 站名含可唯一對應縣市的鄉鎮市區名或地方簡稱;
#       K = 站名不含地名,依站名所指醫院/單位的所在地(一般知識)判定 —— 交 lead 確認是否納入;
#       X = 無法由站名或代碼表判定縣市,不納入地區面向;
#       Z = 縣市可判定但不在計畫 4.3 的北中南東對應表內(金門),不納入地區面向。
REGION_OF_COUNTY = {**{c: "北" for c in ("基隆市", "臺北市", "新北市", "桃園市", "新竹市", "新竹縣", "宜蘭縣")},
                    **{c: "中" for c in ("苗栗縣", "臺中市", "彰化縣", "南投縣", "雲林縣")},
                    **{c: "南" for c in ("嘉義市", "嘉義縣", "臺南市", "高雄市", "屏東縣", "澎湖縣")},
                    **{c: "東" for c in ("花蓮縣", "臺東縣")}}
STATION_COUNTY = {  # 代碼: (縣市, 依據, 說明)
    "1001": ("嘉義市", "A", "嘉義"), "1002": ("嘉義市", "A", "嘉義"), "1003": (None, "X", "生醫所:站名無地名"),
    "1004": (None, "X", "資策會:站名無地名"), "1005": ("苗栗縣", "A", "苗栗"), "1006": ("嘉義縣", "B", "大林=嘉義縣大林鎮"),
    "1008": ("花蓮縣", "A", "花蓮"), "1009": (None, "X", "長庚:多院區,站名無地名"), "1029": ("嘉義縣", "B", "补子(朴子)=嘉義縣朴子市"),
    "1101": ("臺南市", "A", "台南"), "1103": ("臺南市", "B", "柳營=臺南市柳營區"), "1201": ("臺南市", "B", "麻豆=臺南市麻豆區"),
    "1207": ("臺南市", "A", "台南"), "1209": ("彰化縣", "B", "彰濱=彰化濱海"), "1211": ("臺中市", "K", "中港澄清=澄清醫院中港院區(臺中市)"),
    "1213": ("高雄市", "A", "高雄"), "1215": ("桃園市", "A", "桃園"), "1217": ("臺南市", "A", "台南"), "1219": ("新竹市", "A", "新竹(台大新竹分院;新竹市)"),
    "1221": ("宜蘭縣", "B", "羅東=宜蘭縣羅東鎮"), "1223": ("屏東縣", "A", "屏東"), "1225": ("新北市", "B", "新店=新北市新店區"),
    "1227": ("臺中市", "A", "台中"), "1229": ("臺北市", "K", "台大北護=臺大醫院北護分院(臺北市)"), "1230": ("高雄市", "A", "高雄"),
    "1232": ("臺中市", "B", "豐原=臺中市豐原區"), "1234": ("苗栗縣", "A", "苗栗"), "1236": ("高雄市", "A", "高雄"),
    "1238": ("南投縣", "A", "南投"), "1240": ("新北市", "B", "雙和=新北市中和、永和"), "1242": ("彰化縣", "A", "彰化"),
    "1244": ("臺東縣", "A", "台東"), "1246": ("彰化縣", "A", "彰化"), "1248": ("花蓮縣", "A", "花蓮"), "1250": ("花蓮縣", "A", "花蓮"),
    "1252": ("臺北市", "K", "三總汀洲=三軍總醫院汀州院區(臺北市)"), "1254": ("澎湖縣", "A", "澎湖"), "1256": ("高雄市", "A", "高雄"),
    "1258": ("新北市", "B", "新莊=新北市新莊區"), "1260": ("嘉義市", "A", "嘉義"), "1262": ("臺北市", "A", "台北"),
    "1264": ("金門縣", "Z", "金門"), "1266": ("新北市", "B", "淡水=新北市淡水區"), "1268": ("花蓮縣", "A", "花蓮"),
    "1270": ("雲林縣", "A", "雲林"), "1272": ("臺南市", "A", "台南"), "1274": ("臺北市", "B", "內湖=臺北市內湖區"),
    "1276": ("臺中市", "A", "台中"), "1278": ("臺中市", "A", "台中"), "1280": ("彰化縣", "B", "彰基=彰化基督教醫院"),
    "1282": ("高雄市", "A", "高雄"), "1284": ("高雄市", "A", "高雄"), "1286": ("花蓮縣", "A", "花蓮"),
    "1288": ("臺中市", "K", "中山附醫=中山醫學大學附設醫院(臺中市)"), "1290": ("臺中市", "A", "台中"),
    "1292": (None, "X", "大能唯:站名無地名"), "1294": ("新北市", "K", "台北慈濟=臺北慈濟醫院,位於新北市新店區(站名含「台北」,兩者皆屬北區)"),
    "1296": ("臺北市", "A", "台北"), "1298": (None, "X", "全心醫學聯合診所:站名無地名"), "1300": ("花蓮縣", "A", "花蓮"),
    "1302": (None, "X", "聯安診所:站名無地名"), "1304": ("桃園市", "A", "桃園"), "1306": ("桃園市", "B", "桃榮=臺北榮總桃園分院"),
    "1308": ("新北市", "K", "亞東=亞東紀念醫院(新北市板橋區)"), "1310": ("臺北市", "A", "台北"), "1312": ("金門縣", "Z", "金門"),
    "1314": ("臺北市", "A", "台北"), "1318": ("臺北市", "K", "中研生醫=中央研究院生物醫學科學研究所(臺北市南港區)"),
}
INCLUDE_BASIS = {"A", "B", "K"}       # K 類是否納入交 lead 決定;程式預設納入(見回報)

# ---------------------------------------------------------------- 遮蔽
LT10 = "<10"


def mask_val(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return LT10 if int(v) < 10 else int(v)


def suppress(values, published, sensitive_aux, relations):
    """次級遮蔽(單一關係式的差分保護)。
    values: 1D int array;published: 會輸出的格;非 published 的格(輔助格)視為本來就不公開。
    sensitive_aux: 輔助格是否需保護(人數 1–9,或非結構性的 0)。
    relations: list of int arrays,每個代表「第一格 = 其餘格之和」(只需知道同屬一個加總關係)。
    規則:published 且 <10 的格先遮蔽;任一關係式中若恰有一個隱藏格,且該格需保護(已遮蔽的公開格或敏感的輔助格),
    則再遮蔽該關係式中數值最小的公開格(先選部分格,再選總和格),重複到穩定。回傳 hidden(bool)。"""
    values = np.asarray(values)
    hidden = (~published) | (published & (values < 10))
    need = (published & hidden) | ((~published) & sensitive_aux)
    rels = [np.asarray(r, dtype=np.int64) for r in relations if len(r) > 1]
    changed = True
    while changed:
        changed = False
        for r in rels:
            h = hidden[r]
            if h.sum() == 1:
                c = r[h][0]
                if need[c]:
                    cand_parts = [i for i in r[1:] if not hidden[i]]
                    cand = cand_parts if cand_parts else [i for i in r if not hidden[i]]
                    j = min(cand, key=lambda i: (values[i], i))
                    hidden[j] = True; need[j] = True; changed = True
    return hidden


def mask_table(ct, total_row=True, total_col=True):
    """交叉表加總並遮蔽(<10),以 suppress 做列、欄的次級遮蔽。輸出物件型 DataFrame。"""
    ct = ct.astype(int).copy()
    if total_col:
        ct["合計"] = ct.sum(axis=1)
    if total_row:
        ct.loc["合計"] = ct.sum(axis=0)
    v = ct.values.ravel()
    R, Cn = ct.shape
    idx = np.arange(R * Cn).reshape(R, Cn)
    rels = []
    if total_col:
        rels += [np.r_[idx[i, -1], idx[i, :-1]] for i in range(R)]
    if total_row:
        rels += [np.r_[idx[-1, j], idx[:-1, j]] for j in range(Cn)]
    hid = suppress(v, np.ones_like(v, dtype=bool), np.zeros_like(v, dtype=bool), rels).reshape(R, Cn)
    out = pd.DataFrame(index=ct.index, columns=ct.columns, dtype=object)
    for i in range(R):
        for j in range(Cn):
            out.iat[i, j] = LT10 if hid[i, j] else int(ct.iat[i, j])
    return out


def write_csv(df, name):
    p = os.path.join(OUT, name)
    df.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
    print(f"  wrote {name} ({len(df)} rows)", flush=True)
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- eGFR(CKD-EPI 2021,不含種族係數)
def egfr_ckdepi2021(scr, age, female):
    scr = np.asarray(scr, dtype=float); age = np.asarray(age, dtype=float); female = np.asarray(female, dtype=bool)
    kap = np.where(female, 0.7, 0.9); alp = np.where(female, -0.241, -0.302)
    r = scr / kap
    e = 142.0 * np.minimum(r, 1.0) ** alp * np.maximum(r, 1.0) ** -1.200 * 0.9938 ** age * np.where(female, 1.012, 1.0)
    return np.where(np.isfinite(scr) & np.isfinite(age) & (scr > 0), e, np.nan)


def egfr_scalar(scr, age, female):
    """獨立寫法(逐項分支),供檢核。"""
    import math
    if female:
        k, a, s = 0.7, -0.241, 1.012
    else:
        k, a, s = 0.9, -0.302, 1.0
    r = scr / k
    if r <= 1:
        term = math.pow(r, a)
    else:
        term = math.pow(r, -1.2)
    return 142.0 * term * math.pow(0.9938, age) * s
