#!/usr/bin/env python3
"""重新校準與內部泛化模組(分析計畫 v1.2 定案,8.3、8.4、8.5)的共用定義:路徑、讀資料、讀分數、情境向量、遮蔽。

* 個人層級資料只在記憶體中使用;本模組不把逐筆資料印到終端機。
* 讀分數一律經 load_score()。本階段(2026-12-08)只允許合成模式;真實模式需同時設定
  環境變數 RECAL_ALLOW_REAL_SCORES=1 與 RECAL_SCORE_TAG=<計分引擎的 tag>,否則拒絕讀取。
"""
import os
import sys
import hashlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                      # 02_程式
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "04_phenotype"))
import config as C  # noqa: E402
from p0_lib import QUANT, BINARY, TRAIT_PRS_NAME, AGE_LEVELS, EDU_LEVELS, Q_LEVELS, REGION_LEVELS  # noqa: E402,F401

SEED = C.SEED
N_BOOT = C.N_BOOT
MIN_CELL = C.MIN_CELL
LT10 = "<10"
Z90 = 1.645                    # 計畫 8.1:90% 預測區間 = 預測值 ± 1.645 × 殘差標準差(字面值)
ALPHA = 0.10                   # 90% 區間的區間評分(Winkler)用

BASE_PARQUET = os.path.join(C.DERIVED, "analysis_base.parquet")
FROZEN = os.path.join(C.MID, "step0_frozen", "frozen_counts.csv")
REAL_SCORE_DIR = os.path.join(C.DERIVED, "scores")            # 本階段不可讀取


def out_dir(kind, synthetic):
    """彙總輸出資料夾。合成:03_中間結果/recal_dev;真實:recalibration / internal_generalization。"""
    if synthetic:
        d = os.path.join(C.MID, "recal_dev")
    else:
        d = os.path.join(C.MID, "recalibration" if kind == "recal" else "internal_generalization")
    os.makedirs(d, exist_ok=True)
    return d


def der_dir(synthetic):
    """個人層級預測的資料夾(只在 ~/twb_work/derived/prs_calib 之下)。"""
    d = os.path.join(C.DERIVED, "recal_dev" if synthetic else "recalibration")
    os.makedirs(d, exist_ok=True)
    return d


def prefix(synthetic):
    return "SYNTH_" if synthetic else ""


# ------------------------------------------------------------------ 子群與切分
MAIN_FACETS = [("性別", "sex_lab", ["男", "女"]),
               ("年齡層", "age_grp", AGE_LEVELS),
               ("教育程度", "edu4", EDU_LEVELS),
               ("PC1 四分位", "pc1_q", Q_LEVELS)]
N_MAIN_SUB = sum(len(l) for _, _, l in MAIN_FACETS)          # 14

# 8.5 的切分:名稱 → (訓練條件, 評估條件, load_score 的 impute 名稱, 凍結表的資料角色前綴)
SPLITS = ["time", "twb2"] + [f"region_{r}" for r in REGION_LEVELS]


def split_masks(df, split):
    """回傳 (train bool, eval bool)。只在分析母群內;地區切分只含有地區者。"""
    if split == "time":
        return (df.split_time == "train").fillna(False).values, (df.split_time == "eval").fillna(False).values
    if split == "twb2":
        return (df.split_twb2 == "train").fillna(False).values, (df.split_twb2 == "eval").fillna(False).values
    if split.startswith("region_"):
        r = split.split("_", 1)[1]
        has = df.split_region.notna().values
        ev = has & (df.split_region == r).fillna(False).values
        return has & ~ev, ev
    raise ValueError(split)


# ------------------------------------------------------------------ 讀資料
BASE_COLS = (["geno_id", "chip", "age", "female", "edu4", "sex_lab", "age_grp", "pc1_q", "gdist", "sex_age",
              "fold5", "conf_cal", "split_time", "split_twb2", "split_region", "in_analysis_pop"]
             + [f"PC{i}" for i in range(1, 11)])


def trait_kind(trait):
    if trait in QUANT:
        return "quant"
    if trait in BINARY:
        return "binary"
    raise KeyError(f"未知性狀 {trait}")


def load_base(trait):
    """分析母群(101,051 人)的必要欄位 + 該性狀。不印逐筆資料。"""
    df = pd.read_parquet(BASE_PARQUET, columns=BASE_COLS + [trait])
    df = df[df.in_analysis_pop.fillna(False).astype(bool)].drop(columns="in_analysis_pop").reset_index(drop=True)
    for c in ("chip", "edu4", "sex_lab", "age_grp", "pc1_q", "sex_age", "split_time", "split_twb2", "split_region", "geno_id"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    df["fold5"] = df.fold5.astype(int)
    df["conf_cal"] = df.conf_cal.astype(bool)
    df["age"] = df.age.astype(float)
    df = df.rename(columns={trait: "y"})
    return df


_ID_CACHE = {}


def _base_ids():
    if "ids" not in _ID_CACHE:
        b = pd.read_parquet(BASE_PARQUET, columns=["geno_id", "chip"])
        _ID_CACHE["ids"] = (b.geno_id.astype(str).values, b.chip.astype(str).values)
    return _ID_CACHE["ids"]


def _seed_of(*parts):
    h = hashlib.sha256("|".join(str(p) for p in (SEED,) + parts).encode()).hexdigest()
    return int(h[:15], 16)


SCORE_TAGS = ("all", "pilot")          # 先找正式全量檔,沒有該分數欄時退回先導檔
SCORE_FILES_USED = set()               # 實際讀取的「檔名:欄名」,寫入 notes
REAL_IMPUTE = {"main": "all", "time": "time", "twb2": "twb2only",
               "region_北": "loo_N", "region_中": "loo_C", "region_南": "loo_S", "region_東": "loo_E"}


def load_score(pgs_id, variant_set="S", impute="main", synthetic=True):
    """回傳以 geno_id 為索引的未標準化分數(pd.Series)。

    synthetic=True:合成分數(亂數;與任何真實分數或表型無關)。主版本 raw = 1.7 + 0.004 ×(z + 0.15·[TWB1]),
      z ~ N(0,1) 由 (SEED, pgs_id, variant_set) 決定;補值版本另加小擾動(模擬補值平均不同)與常數位移。
    synthetic=False:真實分數(計分引擎的 scores_{chip}_{tag}.parquet,欄名 {pgs}__{set}__{impute})。
      本階段禁止;需 RECAL_ALLOW_REAL_SCORES=1 與 RECAL_SCORE_TAG。
    """
    if impute not in REAL_IMPUTE:
        raise ValueError(f"impute 須為 {list(REAL_IMPUTE)}")
    if synthetic:
        ids, chip = _base_ids()
        z = np.random.default_rng(_seed_of("score", pgs_id, variant_set)).standard_normal(len(ids))
        raw = 1.7 + 0.004 * (z + 0.15 * (chip == "TWB1"))
        if impute != "main":
            e = np.random.default_rng(_seed_of("imp", pgs_id, variant_set, impute)).standard_normal(len(ids))
            raw = raw + 0.004 * (0.05 * e + 0.02)
        return pd.Series(raw, index=pd.Index(ids, name="geno_id"), name=f"{pgs_id}__{variant_set}__{impute}")
    # ---------------- 真實模式(lead 2026-12-08 開放):先找 tag=all,該分數欄不存在時退回 pilot
    if variant_set != "S" and impute != "main":
        raise ValueError("補值版本只有位點集合 S 才有(計分引擎 IMP_SPLITS)")
    col = f"{pgs_id}__{variant_set}__{REAL_IMPUTE[impute]}"
    ids, chips = _base_ids()
    parts = []
    import pyarrow.parquet as pq
    for chip in ("TWB1", "TWB2"):
        p = None
        for tag in SCORE_TAGS:
            cand = os.path.join(REAL_SCORE_DIR, f"scores_{chip}_{tag}.parquet")
            if os.path.exists(cand) and col in pq.ParquetFile(cand).schema_arrow.names:
                p = cand
                break
        if p is None:
            raise FileNotFoundError(f"找不到含 {col} 的 scores_{chip}_{{{'|'.join(SCORE_TAGS)}}}.parquet")
        SCORE_FILES_USED.add(os.path.basename(p) + ":" + col)
        s = pd.read_parquet(p, columns=["IID", col])
        want = set(ids[chips == chip])
        s = s[s.IID.astype(str).isin(want)]
        parts.append(pd.Series(s[col].values, index=s.IID.astype(str).values))
    out = pd.concat(parts)
    if out.index.duplicated().any():
        raise ValueError("分數檔中同一 geno_id 出現兩次")
    out.index.name = "geno_id"
    out.name = col
    return out


def standardize(raw, ref_mask):
    """以 ref_mask 內(且非缺失)的平均與標準差(ddof=1)標準化。回傳 (z, mean, sd)。"""
    r = raw[ref_mask & np.isfinite(raw)]
    mu, sd = float(r.mean()), float(r.std(ddof=1))
    return (raw - mu) / sd, mu, sd


# ------------------------------------------------------------------ 合成結局(驗證用;與真實表型無關)
SIM_TRUTH = {
    "quant": dict(mean=dict(intercept=160.0, age_s=2.0, female=-12.0, age_female=0.5, twb2=1.0, pc1_s=3.0),
                  slope=dict(b0=3.0, age_s=0.15, female=-0.10, pc1_s=0.10),       # 相對倍數:β(x) = b0·(1 + …)
                  logsd=dict(g0=np.log(5.0), age_s=0.125, female=0.10, edu_low=0.15)),
    "binary": dict(lin=dict(intercept=-2.0, age_s=0.6, female=-0.4, edu_low=0.3, pc1_s=0.2),
                   slope=dict(b0=0.45, age_s=0.15, female=-0.10)),
}


def simulate_outcome(df, z, kind, seed_tag):
    """在真實共變項上以已知模型產生合成結局(情境相依的 PRS 效應與異質變異)。z = 分析母群標準化的合成分數。"""
    rng = np.random.default_rng(_seed_of("outcome", seed_tag, kind))
    age_s = (df.age.values - 50.0) / 11.0
    fem = df.female.values
    pc1_s = (df.PC1.values - df.PC1.values.mean()) / df.PC1.values.std()
    edu_low = (df.edu4.values == "國中以下").astype(float)
    twb2 = (df.chip.values == "TWB2").astype(float)
    T = SIM_TRUTH[kind]
    if kind == "quant":
        m = T["mean"]
        mu = (m["intercept"] + m["age_s"] * age_s + m["female"] * fem + m["age_female"] * age_s * fem
              + m["twb2"] * twb2 + m["pc1_s"] * pc1_s)
        s = T["slope"]
        beta = s["b0"] * (1 + s["age_s"] * age_s + s["female"] * fem + s["pc1_s"] * pc1_s)
        g = T["logsd"]
        sd = np.exp(g["g0"] + g["age_s"] * age_s + g["female"] * fem + g["edu_low"] * edu_low)
        return mu + beta * z + sd * rng.standard_normal(len(df))
    m = T["lin"]
    s = T["slope"]
    lin = (m["intercept"] + m["age_s"] * age_s + m["female"] * fem + m["edu_low"] * edu_low + m["pc1_s"] * pc1_s
           + (s["b0"] + s["age_s"] * age_s + s["female"] * fem) * z)
    return (rng.random(len(df)) < 1 / (1 + np.exp(-lin))).astype(float)


# ------------------------------------------------------------------ 共變項組 C(計畫 5.3)與情境向量(8.3)
C_NAMES = ["const", "age", "age2", "female", "age_x_female", "chip_TWB2"] + [f"PC{i}" for i in range(1, 11)]


def design_C(df):
    a = df.age.values
    f = df.female.values
    cols = [np.ones(len(df)), a, a * a, f, a * f, (df.chip.values == "TWB2").astype(float)]
    cols += [df[f"PC{i}"].values for i in range(1, 11)]
    return np.column_stack(cols).astype(float)


def nonconstant(X, rows, keep_first=True):
    """在 rows 上不為常數的欄(第 0 欄截距一律保留)。"""
    sub = X[rows]
    ok = np.ptp(sub, axis=0) > 0
    if keep_first:
        ok[0] = True
    return ok


class ContextSpec:
    """情境向量:年齡、性別、教育(四級虛擬變項;缺失歸訓練部分的眾數組)、PC1、PC2、晶片。
    連續變項(年齡、PC1、PC2)的中心(平均)與尺度(標準差,ddof=1)、教育眾數組,都由訓練列估計;
    在訓練列為常數的變項移除。教育的參考組 = 訓練列中出現的第一個層級(依 國中以下→研究所以上 的順序)。"""

    def __init__(self, df, rows):
        t = df.iloc[np.flatnonzero(rows)] if rows.dtype == bool else df.iloc[rows]
        e = t.edu4.dropna()
        vc = e.value_counts()
        self.edu_mode = max(EDU_LEVELS, key=lambda l: (vc.get(l, 0), -EDU_LEVELS.index(l)))
        self.center = {c: float(t[c].mean()) for c in ("age", "PC1", "PC2")}
        self.scale = {c: float(t[c].std(ddof=1)) for c in ("age", "PC1", "PC2")}
        present = [l for l in EDU_LEVELS if l in set(e.fillna(self.edu_mode)) or l == self.edu_mode]
        self.edu_ref = present[0]
        self.edu_dummies = [l for l in EDU_LEVELS if l != self.edu_ref]
        Xt, names, _ = self._raw(t)
        ok = np.ptp(Xt, axis=0) > 0
        self.names_all = names
        self.keep = ok
        self.names = [n for n, k in zip(names, ok) if k]
        self.dropped = [n for n, k in zip(names, ok) if not k]
        self.n_edu_imputed_train = int(t.edu4.isna().sum())

    def _raw(self, d):
        edu = d.edu4.where(d.edu4.notna(), self.edu_mode).values
        cols = [(d.age.values - self.center["age"]) / self.scale["age"], d.female.values.astype(float)]
        names = ["age_c", "female"]
        for l in self.edu_dummies:
            cols.append((edu == l).astype(float))
            names.append(f"edu_{l}")
        for c in ("PC1", "PC2"):
            cols.append((d[c].values - self.center[c]) / self.scale[c])
            names.append(f"{c}_c")
        cols.append((d.chip.values == "TWB2").astype(float))
        names.append("chip_TWB2")
        return np.column_stack(cols), names, int(d.edu4.isna().sum())

    def apply(self, df, rows):
        d = df.iloc[np.flatnonzero(rows)] if rows.dtype == bool else df.iloc[rows]
        X, _, nimp = self._raw(d)
        return X[:, self.keep], nimp

    def edu_filled(self, df, rows):
        d = df.iloc[np.flatnonzero(rows)] if rows.dtype == bool else df.iloc[rows]
        return d.edu4.where(d.edu4.notna(), self.edu_mode).values


def r2_features(df, rows, spec):
    """R2 的輸入:C(去掉截距)+ PRS_z + 情境向量中 C 沒有的部分(教育虛擬變項)。重複的欄(年齡、性別、晶片、PC1、PC2)只放一次。"""
    d = df.iloc[np.flatnonzero(rows)] if rows.dtype == bool else df.iloc[rows]
    X = design_C(d)[:, 1:]
    edu = spec.edu_filled(df, rows)
    ed = np.column_stack([(edu == l).astype(float) for l in EDU_LEVELS[1:]])
    return np.column_stack([X, d.z.values, ed])


R2_FEATURE_NAMES = C_NAMES[1:] + ["PRS_z"] + [f"edu_{l}" for l in EDU_LEVELS[1:]]


# ------------------------------------------------------------------ 凍結表(4.4 的「可分析」判定)
_FROZEN = {}


def frozen_status(trait, role):
    """回傳 {(面向, 子群): (可分析 bool, 不足原因)};role 如 'all'、'time_eval'、'region_北_eval'。"""
    if "tab" not in _FROZEN:
        _FROZEN["tab"] = pd.read_csv(FROZEN)
    t = _FROZEN["tab"]
    t = t[(t.trait == trait) & (t["資料角色"] == role)]
    return {(r["面向"], r["子群"]): (r["判定"] == "可分析", "" if pd.isna(r["不足原因"]) else r["不足原因"])
            for _, r in t.iterrows()}


def rule_status(kind, n, cases=None, controls=None):
    """依 4.4 的規則判定(用於凍結表沒有對應定義的情形,例如 8.5 以訓練部分切點重算的 PC1 四分位)。"""
    if kind == "quant":
        return (n >= 1000, "" if n >= 1000 else "分析樣本 <1,000")
    why = []
    if cases < 100:
        why.append("病例 <100")
    if controls < 100:
        why.append("對照 <100")
    return (not why, ";".join(why))


def quartile_cuts(ref):
    """PC1 四分位切點(同值歸較低組;與 01_build_analysis_table.quart_low 相同寫法)。"""
    r = np.sort(ref[np.isfinite(ref)])
    n = len(r)
    return [r[int(np.ceil(p * n)) - 1] for p in (0.25, 0.5, 0.75)]


def assign_quartile(x, cuts):
    g = 1 + (x > cuts[0]) + (x > cuts[1]) + (x > cuts[2])
    return np.array(["", "Q1", "Q2", "Q3", "Q4"], dtype=object)[g]


# ------------------------------------------------------------------ 遮蔽
def mask_n(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return LT10 if int(v) < MIN_CELL else int(v)


def write_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path
