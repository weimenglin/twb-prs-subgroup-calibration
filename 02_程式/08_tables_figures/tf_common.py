#!/usr/bin/env python3
"""表與圖(分析計畫第 11 節)的共用工具:路徑、英文對照、讀檔(容忍不完整)、格式、寫檔與登錄。

只讀 03_中間結果/ 下的彙總檔;不讀任何個人層級檔(~/twb_work/derived、/mnt/f 一律不碰)。
環境變數(只供開發測試用):
  TF_OUT   輸出資料夾(預設 04_表圖/)
  TF_DEV=1 主分析結果改讀 03_中間結果/analysis_dev 的合成結果(檔名前綴 SYNTH_);只用來測試二元性狀的程式路徑,
           輸出必須另指 TF_OUT,不可寫進 04_表圖/。
"""
import os
import re
import sys
import json
import glob
import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "04_phenotype"))
import config as C  # noqa: E402
from p0_lib import QUANT, BINARY, TRAITS, TRAIT_ZH, TRAIT_PRS_NAME, FACETS as P0_FACETS  # noqa: E402

DEV = os.environ.get("TF_DEV") == "1"
OUT = os.environ.get("TF_OUT", os.path.join(C.PROJECT, "04_表圖"))
if DEV and os.path.abspath(OUT) == os.path.abspath(os.path.join(C.PROJECT, "04_表圖")):
    raise SystemExit("TF_DEV=1 時必須以 TF_OUT 指定 04_表圖/ 以外的輸出資料夾")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
FIGDATA = os.path.join(FIG, "data")
for _d in (TAB, FIG, FIGDATA):
    os.makedirs(_d, exist_ok=True)

MID = C.MID
SRC = dict(
    prs_survey=os.path.join(MID, "prs_survey"),
    scores_check=os.path.join(MID, "scores_check"),
    scoring=os.path.join(MID, "scoring", "all"),
    step0=os.path.join(MID, "step0_frozen"),
    analysis=os.path.join(MID, "analysis_dev" if DEV else "analysis"),
    interaction=os.path.join(MID, "interaction_94"),
    recal=os.path.join(MID, "recalibration"),
    gen=os.path.join(MID, "internal_generalization"),
    sens=os.path.join(MID, "sensitivity"),
    dual=os.path.join(MID, "dualchip"),
)
APREFIX = "SYNTH_" if DEV else ""
PLAN = os.path.join(C.PROJECT, "01_分析計畫", "01_分析計畫.md")
NYP = "Not yet produced"          # 結果檔尚未產生(不可填任何估計值)
INSUFF = "Insufficient sample size; not analyzed"
MIN_CELL = C.MIN_CELL

# ---------------------------------------------------------------- 英文對照
TRAIT_EN = {
    "height": "Height", "bmi": "BMI", "waist": "Waist circumference", "bodyfat": "Body fat percentage",
    "sbp": "Systolic blood pressure", "dbp": "Diastolic blood pressure", "hba1c": "HbA1c",
    "tc": "Total cholesterol", "tg": "Triglycerides (log)", "hdl": "HDL-C", "ldl": "LDL-C", "ua": "Uric acid",
    "creat": "Creatinine (log)", "egfr": "eGFR", "bun": "BUN", "ast": "AST (log)", "alt": "ALT (log)",
    "ggt": "GGT (log)", "alb": "Albumin", "tbil": "Total bilirubin (log)", "rbc": "Red blood cell count",
    "wbc": "White blood cell count", "hb": "Hemoglobin", "hct": "Hematocrit", "plt": "Platelet count",
    "tscore": "Calcaneal bone density (T-score)", "t2d": "Type 2 diabetes", "htn": "Hypertension",
    "gout": "Gout", "hchol": "Hypercholesterolemia", "lowegfr": "Low eGFR (<60)", "obesity": "Obesity (BMI >=27)",
}
TRAIT_SHORT = {**{k: v.replace(" (log)", "") for k, v in TRAIT_EN.items()},
               "sbp": "SBP", "dbp": "DBP", "rbc": "RBC count", "wbc": "WBC count", "plt": "Platelet count",
               "tscore": "Calcaneal T-score", "bodyfat": "Body fat %", "waist": "Waist circ.",
               "obesity": "Obesity", "lowegfr": "Low eGFR", "hchol": "Hypercholesterol.", "t2d": "T2D"}
CAT_EN = {"a": "Taiwan (TPMI)", "b": "East Asian", "c": "European or multi-ancestry"}
CAT_COLOR = {"a": "#E69F00", "b": "#0072B2", "c": "#009E73"}       # Okabe–Ito(色盲友善),三類固定
TPMI_NOTE = "Unidentifiable individual-level overlap with TWB; non-confirmatory"
FACET_EN = {"全體": "Overall", "性別": "Sex", "年齡層": "Age group", "教育程度": "Education",
            "PC1 四分位": "PC1 quartile", "晶片": "Genotyping array", "收案期": "Recruitment period",
            "晶片×收案期": "Array x period", "父母籍貫": "Parental origin", "收案地區": "Recruitment region",
            "遺傳距離四分位": "Genetic-distance quartile", "性別×年齡層": "Sex x age group"}
FACET_CLASS_EN = {"全體": "Overall", "主要": "Primary", "次要": "Secondary"}
_SUB_TOK = {"全體": "All", "男": "Male", "女": "Female", "國中以下": "Junior high or less",
            "高中職": "Senior high/vocational", "大學專科": "College/university", "研究所以上": "Graduate school",
            "皆閩南": "Both parents Hoklo", "皆客家": "Both parents Hakka", "皆大陸各省": "Both parents Mainlander",
            "其他組合": "Other/mixed", "北": "North", "中": "Central", "南": "South", "東": "East",
            "(缺失)": "(missing)", "(未歸組)": "(unassigned)", "合計": "Total"}
PRIMARY_FACETS = [f[0] for f in P0_FACETS if f[3] == "主要"]
SECONDARY_FACETS = [f[0] for f in P0_FACETS if f[3] == "次要"]
FACET_LEVELS = {"全體": ["全體"], **{f[0]: list(f[2]) for f in P0_FACETS}}
FACET_ORDER = ["全體"] + [f[0] for f in P0_FACETS]

METRIC_EN = {
    "inc_r2": "Incremental R2 (E1)", "beta_prs": "PRS_z coefficient per SD", "partial_r": "Partial correlation of PRS_z",
    "m0_oof_inc_r2": "M0 out-of-fold incremental R2", "cov90": "90% PI coverage (E2)", "cov50": "50% PI coverage",
    "cov95": "95% PI coverage", "width90": "Mean 90% PI width", "width50": "Mean 50% PI width",
    "width95": "Mean 95% PI width", "winkler90": "Winkler interval score (90%)",
    "mean_bias": "Mean bias (observed - predicted)", "prs_cal_slope": "PRS calibration slope",
    "auc": "AUC of PRS_z alone (E3)", "delta_auc": "Delta AUC (M0 - covariate-only model)",
    "auc_m0": "AUC of M0 (out-of-fold)", "auc_m0c": "AUC of covariate-only model (out-of-fold)",
    "log_or": "log OR per SD", "or_per_sd": "OR per SD", "r2_o": "Observed-scale incremental R2",
    "r2_l_kp": "Liability R2 (scenario i: K = subgroup case fraction)",
    "r2_l_kall": "Liability R2 (scenario ii: K = overall case fraction)",
    "log_oe": "log(O/E) (E4)", "oe": "O/E (E4)", "cal_slope": "Calibration slope (E4)",
    "cal_intercept": "Calibration intercept", "brier": "Brier score (M0)",
    "brier_c": "Brier score (covariate-only model)", "scaled_brier": "Scaled Brier score",
}
ACC_METRICS = {"quant": ["inc_r2", "beta_prs", "partial_r", "m0_oof_inc_r2"],
               "binary": ["auc", "delta_auc", "auc_m0", "auc_m0c", "log_or", "or_per_sd", "r2_o", "r2_l_kp", "r2_l_kall"]}
CAL_METRICS = {"quant": ["cov90", "cov50", "cov95", "width90", "width50", "width95", "winkler90", "mean_bias", "prs_cal_slope"],
               "binary": ["oe", "log_oe", "cal_slope", "cal_intercept", "prs_cal_slope", "brier", "brier_c", "scaled_brier"]}
CONFIRM = ["inc_r2", "cov90", "auc", "oe", "log_oe", "cal_slope"]
DEC = {"inc_r2": 4, "beta_prs": 3, "partial_r": 3, "m0_oof_inc_r2": 4, "cov90": 3, "cov50": 3, "cov95": 3,
       "width90": 3, "width50": 3, "width95": 3, "winkler90": 3, "mean_bias": 3, "prs_cal_slope": 3,
       "auc": 3, "delta_auc": 4, "auc_m0": 3, "auc_m0c": 3, "log_or": 3, "or_per_sd": 3, "r2_o": 4,
       "r2_l_kp": 4, "r2_l_kall": 4, "log_oe": 3, "oe": 3, "cal_slope": 3, "cal_intercept": 3,
       "brier": 4, "brier_c": 4, "scaled_brier": 4}
STATUS_EN = {"可分析": "Analyzed", "人數不足,未分析": INSUFF, "已檢定": "Tested", "完成": "Done",
             "位點不足,未分析": "Too few usable variants; not analyzed", "ok": "Analyzed", "不適用": "Not applicable"}
JUDGE_EN = {"有實質差異": "Substantial difference", "等效": "Equivalent", "可接受": "Acceptable",
            "校準不良": "Poorly calibrated", "無法判定": "Indeterminate", "效應過弱": "Effect too weak",
            "結果檔不存在": NYP}
ENDPOINT_EN = {"E1 增量 R²": "E1 incremental R2", "E2 90% 覆蓋率": "E2 90% PI coverage", "E3 AUC": "E3 AUC",
               "E4 O/E": "E4 O/E", "E4 校準斜率": "E4 calibration slope",
               "E4 合併(O/E 與斜率)": "E4 combined (O/E and slope)"}
FAMILY_EN = {"A_獨立": "A: accuracy, independent scores (confirmatory)",
             "B_獨立": "B: calibration, independent scores (confirmatory)",
             "A_TPMI": "A-TPMI: accuracy, TPMI scores (non-confirmatory)",
             "B_TPMI": "B-TPMI: calibration, TPMI scores (non-confirmatory)",
             "C_描述性": "C: secondary facets / secondary metrics (descriptive)",
             "未列入族": "Not in a family (unadjusted p only)"}
STAGE_EN = {"evidence_no_twb": "No TWB (cohort list read)", "stage_absent": "Stage absent",
            "unconfirmed": "Unconfirmed", "contains_twb": "Contains TWB"}
WORDING_EN = {"資料不足以判定": "Data insufficient to determine",
              "未發現具實質意義的子群差異": "No substantial subgroup differences found",
              "依計數報告(規則未指定其他措辭)": "Report counts only (rule specifies no other wording)"}
DIRECTION_EN = {"覆蓋率偏高": "coverage too high", "覆蓋率偏低": "coverage too low", "斜率 > 1": "slope > 1",
                "斜率 < 1": "slope < 1", "O/E > 1(低估風險)": "O/E > 1 (risk underestimated)",
                "O/E < 1(高估風險)": "O/E < 1 (risk overestimated)"}


def sub_en(s):
    """子群名稱(含「男 <40」「TWB1 2008–2014」等複合)轉英文。"""
    if not isinstance(s, str):
        return s
    if s in _SUB_TOK:
        return _SUB_TOK[s]
    return " ".join(_SUB_TOK.get(t, t) for t in s.split(" "))


def facet_en(s):
    return FACET_EN.get(s, s) if isinstance(s, str) else s


def status_en(s):
    if not isinstance(s, str):
        return s
    if s in STATUS_EN:
        return STATUS_EN[s]
    if s.startswith("不適用(M0 殘差變異為常數"):
        return "Not applicable (constant residual variance in M0; test degenerate)"
    if s.startswith("無法檢定"):
        return "Untestable (counted as p = 1): " + s
    if s.startswith("人數不足"):
        return INSUFF + ("" if s == "人數不足,未分析" else f" [{s}]")
    return s


def judge_en(s):
    return JUDGE_EN.get(s, s) if isinstance(s, str) else s


def contrast_en(s):
    """'男 − 女'、'(男 − 女) / 全體增量 R²' 之類的對比名稱轉英文。"""
    if not isinstance(s, str):
        return s
    t = s.replace("全體增量 R²", "overall incremental R2").replace("全體 AUC − 0.5", "(overall AUC - 0.5)")
    t = t.replace("全體", "overall").replace(":偏高", ": high").replace(":偏低", ": low")
    t = t.replace("edu4=", "education=").replace("age_grp=", "age group=").replace("pc1_q=", "PC1 quartile=")
    for zh in sorted(_SUB_TOK, key=len, reverse=True):
        t = t.replace(zh, _SUB_TOK[zh])
    return t.replace("−", "-")


CJK = r"[\u4e00-\u9fff]"


def tag_original_columns(df):
    """英文表中仍含中文原文的欄,欄名加註 [original text](原文照錄,不自行翻譯)。"""
    ren = {}
    for c in df.columns:
        if "Chinese" in c or "original" in c:
            continue
        if df[c].dtype == object and df[c].astype(str).str.contains(CJK).any():
            ren[c] = f"{c} [original text]"
    return df.rename(columns=ren), list(ren.values())


def non_ascii_left(df, cols):
    """回傳 cols 中仍含中文字的欄(供檢查英文表的翻譯是否完整)。"""
    bad = []
    for c in cols:
        if c in df and df[c].astype(str).str.contains(r"[一-鿿]").any():
            bad.append(c)
    return bad


# ---------------------------------------------------------------- 讀檔紀錄
READ_LOG = []


def log_read(path, status, note=""):
    READ_LOG.append(dict(time=now(), file=os.path.relpath(path, C.PROJECT) if path.startswith(C.PROJECT) else path,
                         status=status, note=str(note)[:300]))


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _assert_allowed(path):
    ap = os.path.abspath(path)
    if not ap.startswith(os.path.abspath(C.PROJECT) + os.sep):
        raise PermissionError(f"本工作包只讀專案資料夾內的彙總檔:{path}")
    if ap.startswith(os.path.abspath(C.DERIVED)) or ap.startswith("/mnt/f"):
        raise PermissionError(path)


def read_csv(path, required=True, **kw):
    """讀彙總 CSV;失敗時回傳 None 並記錄(不中斷)。"""
    _assert_allowed(path)
    if not os.path.exists(path):
        log_read(path, "missing" if required else "missing (optional)")
        return None
    try:
        d = pd.read_csv(path, **kw)
        log_read(path, "ok", f"rows={len(d)}")
        return d
    except Exception as e:  # noqa: BLE001
        log_read(path, "read_error", repr(e))
        return None


def read_csv_filtered(path, keep, usecols=None, chunksize=100_000):
    """大檔分塊讀取,只保留 keep(df) 為真的列(記憶體上限考量)。"""
    _assert_allowed(path)
    if not os.path.exists(path):
        log_read(path, "missing")
        return None
    try:
        parts = [keep(ch) for ch in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False)]
        d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        log_read(path, "ok", f"rows kept={len(d)}")
        return d
    except Exception as e:  # noqa: BLE001
        log_read(path, "read_error", repr(e))
        return None


# ---------------------------------------------------------------- 入選分數名單(69 個)
_MASTER = None


def master():
    """69 個入選分數:性狀代碼、中英名、類型、來源類別、稀疏、獨立與否、出處等(prs_selected.csv,in_study = yes)。"""
    global _MASTER
    if _MASTER is not None:
        return _MASTER
    s = read_csv(C.SELECTED)
    s = s[s.in_study == "yes"].copy()
    inv = {v: k for k, v in TRAIT_PRS_NAME.items()}
    s["trait_key"] = s.trait.map(inv)
    if s.trait_key.isna().any():
        raise SystemExit(f"prs_selected.csv 有無法對應的性狀:{sorted(s[s.trait_key.isna()].trait.unique())}")
    s["ttype"] = np.where(s.trait_key.isin(list(QUANT)), "quant", "binary")
    s["category"] = s.selected_category.astype(str)
    s["trait_zh"] = s.trait_key.map(TRAIT_ZH)
    s["trait_en"] = s.trait_key.map(TRAIT_EN)
    s["cat_label"] = s.category.map(CAT_EN)
    s["sparse_flag"] = s["sparse"].astype(str).str.lower().eq("yes")
    s["independent"] = s.category.isin(["b", "c"])
    s["t_order"] = s.trait_key.map({t: i for i, t in enumerate(TRAITS)})
    s = s.sort_values(["t_order", "category"]).reset_index(drop=True)
    _MASTER = s
    return s


def trait_list():
    return list(TRAITS)


def ttype_of(trait):
    return "quant" if trait in QUANT else "binary"


# ---------------------------------------------------------------- 主分析(每個 性狀 × 分數)的結果檔
def analysis_status(trait, pgs):
    """回傳 (狀態, 註記, meta)。完整 = meta.json 可讀,且 4 個 CSV 都在、都不晚於 meta(run_main 最後才寫 meta)。"""
    base = os.path.join(SRC["analysis"], f"{APREFIX}{trait}__{pgs}__")
    mp = base + "meta.json"
    if not os.path.exists(mp):
        return "missing", "meta.json not found", None
    try:
        with open(mp, encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception as e:  # noqa: BLE001
        return "incomplete", f"meta.json unreadable ({e!r})", None
    mt = os.path.getmtime(mp)
    for k in ("estimates", "heterogeneity", "simultaneous", "deciles"):
        p = base + k + ".csv"
        if not os.path.exists(p):
            return "incomplete", f"{k}.csv missing", meta
        if os.path.getmtime(p) > mt + 2:
            return "incomplete", f"{k}.csv newer than meta.json (being rewritten)", meta
    return "complete", "", meta


_ASTAT = {}


def analysis_index():
    """69 個分數的主分析結果狀態(快取)。"""
    if _ASTAT:
        return _ASTAT
    for _, r in master().iterrows():
        st, note, meta = analysis_status(r.trait_key, r.pgs_id)
        tag = (meta or {}).get("score_source", {}).get("tag") if meta else None
        _ASTAT[(r.trait_key, r.pgs_id)] = dict(status=st, note=note, tag=tag, meta=meta)
    return _ASTAT


ALLOW_INCOMPLETE = os.environ.get("TF_ALLOW_INCOMPLETE") == "1" or DEV


def guard_analysis_set():
    """正式主分析結果必須恰好 69 組、與入選分數一一對應;資料夾內不得有診斷(_diag4)或其他非入選的逐分數檔。否則停止。
    (開發模式或 TF_ALLOW_INCOMPLETE=1 時只警告。)"""
    import re
    d = SRC["analysis"]
    pat = re.compile(r"^" + re.escape(APREFIX) + r"([a-z0-9]+)__(PGS\d+)(.*?)__(estimates|heterogeneity|simultaneous|deciles|meta)\.(csv|json)$")
    exp = {(r.trait_key, r.pgs_id) for _, r in master().iterrows()}
    found, odd = set(), []
    for f in os.listdir(d):
        m = pat.match(f)
        if not m:
            if "_diag4__" in f:
                odd.append(f)
            continue
        if m.group(3):
            odd.append(f)            # 例如 height__PGS002803_diag4__estimates.csv
            continue
        found.add((m.group(1), m.group(2)))
    extra = sorted(found - exp)
    complete = {k for k, v in analysis_index().items() if v["status"] == "complete"}
    meta_bad = [k for k, v in analysis_index().items() if v.get("meta") and
                (v["meta"].get("trait") != k[0] or v["meta"].get("score") != k[1])]
    problems = []
    if odd:
        problems.append(f"non-main per-score files in analysis folder (e.g. diagnostics): {odd[:5]} ... ({len(odd)})")
    if extra:
        problems.append(f"per-score result files not among the 69 selected scores: {extra}")
    if meta_bad:
        problems.append(f"meta.json trait/score does not match file name: {meta_bad}")
    if len(complete) != len(exp) or complete != exp:
        problems.append(f"complete main-analysis results = {len(complete)} (expected exactly {len(exp)}); missing: {sorted(exp - complete)[:10]}")
    rec = dict(expected=len(exp), complete=len(complete), extra=len(extra), odd_files=len(odd), meta_mismatch=len(meta_bad))
    if problems:
        msg = "主分析結果集檢查未通過:" + " | ".join(problems)
        if ALLOW_INCOMPLETE:
            print("警告:" + msg)
        else:
            raise SystemExit(msg)
    return rec


def load_analysis(kind, keep=None, usecols=None):
    """把所有「完整」的 性狀 × 分數 的某類結果檔接起來;不完整/缺的略過並記錄。"""
    parts = []
    for (t, p), info in analysis_index().items():
        if info["status"] != "complete":
            continue
        path = os.path.join(SRC["analysis"], f"{APREFIX}{t}__{p}__{kind}.csv")
        d = read_csv_filtered(path, keep or (lambda x: x), usecols=usecols)
        if d is None:
            info["status"], info["note"] = "incomplete", f"{kind}.csv unreadable"
            continue
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def agg_path(name):
    """03_中間結果/analysis/ 下的彙整檔(開發模式加 SYNTH_ 前綴)。"""
    return os.path.join(SRC["analysis"], APREFIX + name)


# ---------------------------------------------------------------- 格式
def fnum(x, d=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)
    if not np.isfinite(x):
        return ""
    if x != 0 and abs(x) < 10 ** (-d):
        return f"{x:.2e}"
    return f"{x:.{d}f}"


def fci(est, lo, hi, d=3):
    e = fnum(est, d)
    if e == "":
        return ""
    lo_, hi_ = fnum(lo, d), fnum(hi, d)
    return f"{e} ({lo_}, {hi_})" if lo_ != "" and hi_ != "" else e


def fp(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(p):
        return ""
    if p >= 0.001:
        return f"{p:.3f}"
    return f"{p:.2e}"


def count_str(v):
    """人數格:保留來源的 '<10';1–9 一律遮蔽成 '<10'。"""
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("<"):
            return s
        try:
            v = float(s)
        except ValueError:
            return s
    try:
        if v is None or not np.isfinite(float(v)):
            return ""
    except (TypeError, ValueError):
        return str(v)
    v = float(v)
    if 1 <= v < MIN_CELL:
        return f"<{MIN_CELL}"
    return str(int(round(v))) if float(v).is_integer() else str(v)


def mask_counts(df, cols):
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = df[c].map(count_str)
    return df


# ---------------------------------------------------------------- 寫檔與登錄
REG_T = os.path.join(TAB, "_registry.json")
REG_F = os.path.join(FIG, "_registry.json")


def _reg_update(path, key, entry):
    reg = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                reg = json.load(fh)
        except Exception:  # noqa: BLE001
            reg = {}
    reg[key] = entry
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=1)


def load_registry(kind="tables"):
    p = REG_T if kind == "tables" else REG_F
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def write_table(tid, fname, df, title, sources, func, note="", count_cols=(), order=None):
    """每張表一個 CSV(UTF-8 with BOM);人數欄 1–9 遮蔽;登錄到 tables/_registry.json。"""
    if df is None or len(df.columns) == 0:
        df = pd.DataFrame([{"Note": NYP}])
    df = mask_counts(df, count_cols)
    df, tagged = tag_original_columns(df)
    path = os.path.join(TAB, fname + ".csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    _reg_update(REG_T, tid, dict(id=tid, title=title, file=os.path.relpath(path, OUT), sources=list(sources),
                                 function=func, generated=now(), n_rows=int(len(df)), note=note,
                                 count_cols=list(count_cols), original_text_columns=tagged,
                                 order=order if order is not None else 0))
    return path


def write_nyp(tid, fname, title, sources, func, order=0, why="source file not available"):
    """來源檔尚未產生:寫一列說明(覆蓋舊檔,避免留下過期結果)。"""
    return write_table(tid, fname, pd.DataFrame([{"Status": f"{NYP} ({why})"}]), title, sources, func, order=order)


def save_figure(fid, fname, fig, data, title, sources, func, caption, count_cols=()):
    """PNG(300 dpi)+ PDF(向量);作圖資料另存 figures/data/<fname>.csv。"""
    import matplotlib.pyplot as plt
    png = os.path.join(FIG, fname + ".png")
    pdf = os.path.join(FIG, fname + ".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    dpath = os.path.join(FIGDATA, fname + ".csv")
    if data is None or len(data.columns) == 0:
        data = pd.DataFrame([{"Note": "No data available (" + NYP + ")"}])
    mask_counts(data, count_cols).to_csv(dpath, index=False, encoding="utf-8-sig")
    _reg_update(REG_F, fid, dict(id=fid, title=title, png=os.path.relpath(png, OUT), pdf=os.path.relpath(pdf, OUT),
                                 data=os.path.relpath(dpath, OUT), sources=list(sources), function=func,
                                 generated=now(), caption=caption, n_data_rows=int(len(data)),
                                 count_cols=list(count_cols)))


def rel(path):
    return os.path.relpath(path, C.PROJECT)


def write_read_log():
    p = os.path.join(OUT, "read_log.csv")
    new = pd.DataFrame(READ_LOG)
    new.to_csv(p, index=False, encoding="utf-8-sig")
    return p


# ---------------------------------------------------------------- POST HOC:純共變項模型對 M0(獨立重算的合併)
FACET_EN2ZH = {"Sex": "性別", "Age group": "年齡層", "Education": "教育程度", "PC1 quartile": "PC1 四分位", "Overall": "全體"}


def posthoc_cells():
    """posthoc_covariates_only_calibration.csv(純共變項模型)與主分析 estimates(M0)在代表分數 × 主要子群上合併。
    數量性狀:cov90;二元性狀:O/E。只取兩邊都可分析的格。回傳 DataFrame(無則空)。"""
    ph = read_csv(agg_path("posthoc_covariates_only_calibration.csv"))
    rp = read_csv(agg_path("inference_judgments_representative.csv"))
    if ph is None or rp is None:
        return pd.DataFrame()
    rep = dict(rp[["trait", "score"]].drop_duplicates().values)
    ph = ph[(ph.status == "ok") & (ph.facet != "Overall")].copy()
    ph["facet_zh"] = ph.facet.map(FACET_EN2ZH)
    ph["m"] = ph.metric.map({"cov90_covariates_only": "cov90", "oe_covariates_only": "oe", "cal_slope_covariates_only": "cal_slope"})
    E = load_analysis("estimates", keep=lambda x: x[x.metric.isin(["cov90", "oe", "cal_slope"]) & (x.facet_class == "主要")])
    E = E[[rep.get(t) == s for t, s in zip(E.trait, E.score)] if len(E) else []]
    E = E[E.status == "可分析"]
    d = ph.merge(E[["trait", "score", "facet", "subgroup", "metric", "estimate", "ci_lo", "ci_hi"]],
                 left_on=["trait", "facet_zh", "subgroup", "m"], right_on=["trait", "facet", "subgroup", "metric"], how="inner",
                 suffixes=("_cov", "_m0"))
    d = d.rename(columns={"estimate_cov": "covariates_only", "estimate_m0": "M0", "facet_cov": "facet_en"})
    return d[["trait", "score", "ttype", "facet_en", "subgroup", "m", "n", "covariates_only", "se", "M0", "ci_lo", "ci_hi"]]


# ---------------------------------------------------------------- 互補(差分)遮蔽
SUPPRESS_LOG = []


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def complement_findings(df, keys, cols):
    """同一 keys × 面向內,若某人數欄恰有一格為 '<10'、全體列有值、其餘子群都有值,則以 全體 − 其餘 反推;
    反推值在 1–9 即為可由相減得出的小格。回傳 list[dict]。"""
    out = []
    if "Facet" not in df.columns or "Subgroup" not in df.columns:
        return out
    for c in cols:
        if c not in df.columns:
            continue
        v = df[c].map(lambda x: _num(count_str(x)) if not (isinstance(x, str) and x.startswith("<")) else np.nan)
        m = df[c].astype(str).str.startswith("<")
        tmp = df[keys + ["Facet", "Subgroup"]].assign(_v=v, _m=m)
        for k, g in tmp.groupby(keys, sort=False):
            tot = g[g.Facet == "Overall"]
            if len(tot) != 1 or np.isnan(tot._v.iloc[0]):
                continue
            for fc, h in g[g.Facet != "Overall"].groupby("Facet", sort=False):
                if int(h._m.sum()) == 1 and h._v.notna().sum() == len(h) - 1:
                    imp = tot._v.iloc[0] - h._v.sum()
                    out.append(dict(column=c, key=" | ".join(map(str, k if isinstance(k, tuple) else (k,))), facet=fc,
                                    masked_subgroup=h[h._m].Subgroup.iloc[0], implied=imp, derivable=bool(1 <= imp <= 9),
                                    index=h[h._m].index[0], others=list(h[~h._m].index)))
    return out


def complement_suppress(df, keys, cols, max_iter=10):
    """次級遮蔽:若某格可由 全體 − 其餘子群 相減得出 1–9 的值,再遮蔽同面向中最小的已公開子群(該列的全部人數欄)。"""
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = df[c].map(count_str)
    for _ in range(max_iter):
        f = [x for x in complement_findings(df, keys, cols) if x["derivable"]]
        if not f:
            break
        for x in f:
            cand = [(i, _num(df.at[i, x["column"]])) for i in x["others"]]
            cand = [(i, v) for i, v in cand if np.isfinite(v)]
            if not cand:
                continue
            i, _ = min(cand, key=lambda t: t[1])
            for c in cols:
                if c in df.columns:
                    df.at[i, c] = f"<{MIN_CELL}"
            SUPPRESS_LOG.append(dict(column=x["column"], key=x["key"], facet=x["facet"], protected=x["masked_subgroup"],
                                     additionally_masked=df.at[i, "Subgroup"]))
    return df
