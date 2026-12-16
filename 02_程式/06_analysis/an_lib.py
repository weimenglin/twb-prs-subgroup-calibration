#!/usr/bin/env python3
"""主分析引擎的共用定義與工具(分析計畫 v1.2 定案版第 4、5.3、6.3、7、8.1、8.2、9.1–9.3 節)。

本模組可被其他工作包 import(例如 07_recalibration):
  - 路徑、性狀與子群面向的定義(沿用 04_phenotype/p0_lib.py,不另寫一份)
  - load_trait_data():讀分析母群、取某性狀的分析樣本、建立共變項組 C 與子群代碼
  - load_score():讀分數的唯一入口(合成模式已實作;真實模式留接口)
  - standardize_prs():6.3 的標準化(分析母群內)
  - 加權邏輯斯迴歸(IRLS)、分組加權 AUC、加權分位數、bootstrap 權重
  - 遮蔽(<10)與次級遮蔽
本模組不在終端機印出任何個人層級資料。
"""
import os
import sys
import json
import hashlib

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "04_phenotype"))
import config as C  # noqa: E402
from p0_lib import FACETS as _P0_FACETS, QUANT, BINARY, TRAIT_PRS_NAME, TRAIT_ZH, suppress, LT10  # noqa: E402,F401

# ---------------------------------------------------------------- 路徑
BASE_PARQUET = os.path.join(C.DERIVED, "analysis_base.parquet")      # 個人層級(唯讀)
SCORE_DIR_REAL = os.path.join(C.DERIVED, "scores")                    # 真實分數(本階段不讀)
OUT_REAL = os.path.join(C.MID, "analysis")                            # 正式彙總結果
OUT_DEV = os.path.join(C.MID, "analysis_dev")                         # 合成/開發彙總結果
DER_REAL = os.path.join(C.DERIVED, "analysis")                        # 正式個人層級中間檔與 bootstrap 重抽值
DER_DEV = os.path.join(C.DERIVED, "analysis_dev")                     # 合成/開發個人層級中間檔
SYNTH_PREFIX = "SYNTH_"


def out_dirs(synthetic):
    """回傳 (彙總輸出資料夾, 個人層級/重抽值資料夾);只在實際要寫檔時建立。"""
    mid, der = (OUT_DEV, DER_DEV) if synthetic else (OUT_REAL, DER_REAL)
    os.makedirs(mid, exist_ok=True)
    os.makedirs(der, exist_ok=True)
    return mid, der


# ---------------------------------------------------------------- 面向(全體 + 4 主要 + 7 次要)
# (面向, 欄位, 層級, 類別)
FACETS = [("全體", None, ["全體"], "全體")] + [tuple(f) for f in _P0_FACETS]
PRIMARY_FACETS = [f[0] for f in FACETS if f[3] == "主要"]
SECONDARY_FACETS = [f[0] for f in FACETS if f[3] == "次要"]

QUANT_TRAITS = list(QUANT)
BINARY_TRAITS = list(BINARY)


def trait_type(trait):
    if trait in QUANT:
        return "quant"
    if trait in BINARY:
        return "binary"
    raise KeyError(trait)


# ---------------------------------------------------------------- 指標
# role: E1/E2/E3/E4 = 確認性端點;secondary = 計畫列為次要結果的指標;reported = 主要報告但不做確認性檢定;
#       aux = 輔助(組成其他指標的量,照常報告)
# test: 是否做 9.1 的異質性檢定(與同步區間);ideal: 理想值(描述用)
METRICS_Q = {
    "inc_r2":        dict(zh="增量 R²(子群內巢狀迴歸)", role="E1", test=True),
    "beta_prs":      dict(zh="PRS_z 迴歸係數(性狀單位/全體 1 SD)", role="reported", test=True),
    "partial_r":     dict(zh="PRS_z 偏相關", role="reported", test=True),
    "m0_oof_inc_r2": dict(zh="M0 折外增量 R²(1 − RSS_M0/RSS_M0C)", role="reported", test=True),
    "cov90":         dict(zh="90% 預測區間覆蓋率", role="E2", test=True, ideal=0.90),
    "cov50":         dict(zh="50% 預測區間覆蓋率", role="secondary", test=True, ideal=0.50),
    "cov95":         dict(zh="95% 預測區間覆蓋率", role="secondary", test=True, ideal=0.95),
    "width90":       dict(zh="90% 區間平均寬度", role="secondary", test=False, test_na="不適用(M0 殘差變異為常數,寬度只隨折別組成而變,檢定退化)"),
    "width50":       dict(zh="50% 區間平均寬度", role="secondary", test=False, test_na="不適用(M0 殘差變異為常數,寬度只隨折別組成而變,檢定退化)"),
    "width95":       dict(zh="95% 區間平均寬度", role="secondary", test=False, test_na="不適用(M0 殘差變異為常數,寬度只隨折別組成而變,檢定退化)"),
    "winkler90":     dict(zh="90% 區間的 Winkler 區間評分", role="secondary", test=True),
    "mean_bias":     dict(zh="平均偏差(觀察 − 預測)", role="secondary", test=True, ideal=0.0),
    "prs_cal_slope": dict(zh="PRS 校準斜率", role="secondary", test=True, ideal=1.0),
}
METRICS_B = {
    "auc":           dict(zh="AUC(PRS_z 單獨)", role="E3", test=True),
    "delta_auc":     dict(zh="ΔAUC(M0 − 不含 PRS 的共同模型,折外)", role="secondary", test=True),
    "auc_m0":        dict(zh="AUC(M0 折外預期風險)", role="aux", test=False),
    "auc_m0c":       dict(zh="AUC(不含 PRS 的共同模型,折外)", role="aux", test=False),
    "log_or":        dict(zh="每 SD 的 log 勝算比", role="reported", test=True),
    "or_per_sd":     dict(zh="每 SD 的勝算比", role="reported", test=False),
    "r2_o":          dict(zh="觀察尺度增量 R²_o(線性機率模型)", role="reported", test=True),
    "r2_l_kp":       dict(zh="liability R²(情境 i:K = 子群樣本病例比例)", role="reported", test=True),
    "r2_l_kall":     dict(zh="liability R²(情境 ii:K = 全體樣本病例比例)", role="reported", test=True),
    "log_oe":        dict(zh="log(O/E)", role="E4", test=True, ideal=0.0),
    "oe":            dict(zh="O/E", role="E4_display", test=False, ideal=1.0),
    "cal_slope":     dict(zh="校準斜率", role="E4", test=True, ideal=1.0),
    "cal_intercept": dict(zh="校準截距(offset 模型)", role="reported", test=True, ideal=0.0),
    "prs_cal_slope": dict(zh="PRS 校準斜率", role="secondary", test=True, ideal=1.0),
    "brier":         dict(zh="Brier 分數(M0)", role="reported", test=True),
    "brier_c":       dict(zh="Brier 分數(不含 PRS 的共同模型)", role="aux", test=False),
    "scaled_brier":  dict(zh="scaled Brier(1 − Brier_M0/Brier_C)", role="reported", test=True),
}
# 只在隨機四組診斷(9.1 最後一段)中計算的確認性指標
CONFIRM_METRICS = {"quant": ["inc_r2", "cov90"], "binary": ["auc", "log_oe", "cal_slope"]}

Z90 = 1.645                       # 計畫 8.1 字面:預測值 ± 1.645 × 殘差標準差
Z50 = 0.6744897501960817          # Φ⁻¹(0.75)
Z95 = 1.959963984540054           # Φ⁻¹(0.975)
WINKLER_ALPHA = 0.10
MIN_N_QUANT = 1000
MIN_CASE = 100
MIN_CTRL = 100
WEAK_Z = 4.0
FAIL_FRAC_MAX = 0.05

def cov_names(npc=10):
    return ["const", "age", "age2", "female", "age_female", "chip_twb2"] + [f"PC{i}" for i in range(1, npc + 1)]


COV_NAMES = cov_names(10)
N_COV = len(COV_NAMES)            # 主分析 16(含截距)


# ---------------------------------------------------------------- 分數名單
def selected_scores():
    s = pd.read_csv(C.SELECTED)
    s = s[s.in_study == "yes"].copy()
    inv = {v: k for k, v in TRAIT_PRS_NAME.items()}
    s["trait_key"] = s.trait.map(inv)
    if s.trait_key.isna().any():
        raise ValueError("prs_selected.csv 有性狀對不到 p0_lib 的性狀鍵:" + ", ".join(s.trait[s.trait_key.isna()].unique()))
    s["independent"] = s.category.isin(["b", "c"])
    s["sparse_flag"] = s["sparse"].astype(str).str.lower().isin(["yes", "true", "1", "稀疏"])
    return s.reset_index(drop=True)


# ---------------------------------------------------------------- 分數讀取(唯一入口)
_SYNTH_RHO = 0.30
_SYNTH_DELTA = 0.40


def load_score(pgs_id, variant_set="S", impute="main", synthetic=False, synth_spec=None):
    """回傳以 geno_id 為索引的 Series(未標準化的分數)。

    synthetic=True:合成模式。ε ~ N(0,1) 由 (SEED, pgs_id) 決定;數量性狀:分數 = ρ·z(性狀) + √(1−ρ²)·ε
      (z 為性狀在可判定者中的標準化值,ρ = 0.3);二元性狀:分數 = ε + δ·(是否病例)(δ = 0.4);性狀缺失者只有 ε。
      這只是用來跑通管線的假分數(與性狀的關聯是人為加上的),不含任何基因型資訊。
      synth_spec 可覆寫 rho。
    synthetic=False:真實模式。讀 ~/twb_work/derived/prs_calib/scores/scores_{TWB1|TWB2}_{tag}.parquet,
      鍵欄 IID(該晶片的 geno_id),分數欄 {pgs_id}__{set}__{imp};impute="main" 對應 imp = all。
      tag:有 PRS_SCORE_TAG 環境變數時只用它(不退回);否則依序 all → pilot,取第一個兩晶片檔都含該欄者。
      分析母群的人依 analysis_base 的 chip 取對應晶片檔的分數(雙晶片者已在 analysis_base 定為 TWB1)。
      讀取的檔案與修改時間記在 LAST_SCORE_SOURCE(run_main 寫入 meta.json)。
    """
    if not synthetic:
        return _load_score_real(pgs_id, variant_set, impute)
    spec = synth_spec or {}
    sel = selected_scores()
    row = sel[sel.pgs_id == pgs_id]
    if len(row) != 1:
        raise KeyError(f"{pgs_id} 不在 prs_selected.csv(in_study=yes)")
    trait = row.trait_key.iloc[0]
    base = pd.read_parquet(BASE_PARQUET, columns=["geno_id", "in_analysis_pop", trait])
    base = base[base.in_analysis_pop.astype(bool)].sort_values("geno_id", kind="mergesort")
    seed = int(hashlib.sha256(f"{C.SEED}|{pgs_id}|{variant_set}|{impute}".encode()).hexdigest()[:12], 16)
    eps = np.random.default_rng(seed).standard_normal(len(base))
    y = base[trait].astype(float).values
    ok = np.isfinite(y)
    if trait in BINARY:
        delta = spec.get("delta", _SYNTH_DELTA)          # 病例的平均高 delta 個 SD(AUC ≈ Φ(delta/√2))
        val = eps + delta * np.where(ok, y, 0.0)
    else:
        rho = spec.get("rho", _SYNTH_RHO)
        zy = np.zeros(len(y))
        zy[ok] = (y[ok] - y[ok].mean()) / y[ok].std()
        val = np.where(ok, rho * zy + np.sqrt(1 - rho ** 2) * eps, eps)
    return pd.Series(10.0 + 3.0 * val, index=pd.Index(base.geno_id.astype(str).values, name="geno_id"), name=pgs_id)


LAST_SCORE_SOURCE = {}


def resolve_score_file(pgs_id, variant_set="S", impute="main", tag=None):
    """決定要讀哪個分數檔:有 tag 參數或 PRS_SCORE_TAG 環境變數時只用該 tag(找不到即報錯,不退回);
    否則依序嘗試 all → pilot,取第一個兩晶片檔都存在且含該欄者。回傳 (tag, {晶片: 檔案}, 欄名)。"""
    import pyarrow.parquet as pq
    imp = "all" if impute == "main" else impute
    col = f"{pgs_id}__{variant_set}__{imp}"
    env = os.environ.get("PRS_SCORE_TAG")
    tags = [tag] if tag else ([env] if env else ["all", "pilot"])     # 指定 tag 時不退回其他檔
    for t in tags:
        fs = {ch: os.path.join(SCORE_DIR_REAL, f"scores_{ch}_{t}.parquet") for ch in ("TWB1", "TWB2")}
        if all(os.path.exists(f) and col in pq.read_schema(f).names for f in fs.values()):
            return t, fs, col
    raise FileNotFoundError(f"找不到含欄 {col} 的兩晶片分數檔(嘗試 tag:{tags})")


def _load_score_real(pgs_id, variant_set="S", impute="main", tag=None):
    import pyarrow.parquet as pq
    t, fs, col = resolve_score_file(pgs_id, variant_set, impute, tag)
    base = pd.read_parquet(BASE_PARQUET, columns=["geno_id", "chip", "in_analysis_pop"])   # 可連結的全部 145,949 人
    parts = []
    src = {}
    for ch, f in fs.items():
        sc = pd.read_parquet(f, columns=["IID", col])
        sc["IID"] = sc.IID.astype(str)
        if sc.IID.duplicated().any():
            raise ValueError(f"{f} 的 IID 有重複")
        ids = base.geno_id[base.chip.astype(str) == ch].astype(str)
        v = sc.set_index("IID")[col].reindex(ids.values)
        parts.append(v)
        src[ch] = dict(file=f, mtime=os.path.getmtime(f), n_needed=int(len(ids)), n_missing=int(v.isna().sum()))
    out = pd.concat(parts)
    out.index.name = "geno_id"
    out.name = pgs_id
    LAST_SCORE_SOURCE.clear()
    LAST_SCORE_SOURCE.update(tag=t, column=col, chips=src)
    return out


def standardize_prs(score, pop_ids):
    """6.3:在分析母群內減平均、除以標準差(ddof=1),得 PRS_z。score: geno_id 索引的 Series。"""
    s = score.reindex(pop_ids)
    if s.isna().any():
        raise ValueError(f"分析母群中有 {int(s.isna().sum())} 人沒有分數")
    mu, sd = float(s.mean()), float(s.std(ddof=1))
    if not np.isfinite(sd) or sd == 0:
        raise ValueError("分數在分析母群內變異數為零(6.2 第 6 點:無法計分)")
    return (score - mu) / sd, mu, sd


# ---------------------------------------------------------------- 資料
BASE_COLS = ["geno_id", "in_analysis_pop", "age", "female", "chip", "fold5"] + [f"PC{i}" for i in range(1, 21)] + \
            [f[1] for f in FACETS if f[1]]


def read_base(traits=None, pop="in_analysis_pop", extra=()):
    """某個母群旗標(預設分析母群 in_analysis_pop;10.6 用 in_pop_norelate / in_pop_with_wgs)的共變項、子群、
    折別與指定欄;依 geno_id 排序。以 pyarrow 讀取並把字串欄轉為類別型以節省記憶體。"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    cols = list(dict.fromkeys(BASE_COLS + [pop] + list(traits or []) + list(extra)))
    t = pq.read_table(BASE_PARQUET, columns=cols)
    t = t.filter(pc.equal(t[pop], True))
    d = t.to_pandas(strings_to_categorical=True)
    del t
    pa.default_memory_pool().release_unused()
    d["geno_id"] = d.geno_id.astype(str)
    d = d.sort_values("geno_id", kind="mergesort").reset_index(drop=True)
    return d


def build_trait_data(base, y, prs_z, trait="synthetic", ttype="quant", npc=10, fold=None, keep_extra=None):
    """由母群資料表(已依 geno_id 排序)、性狀值與 PRS_z 建立引擎用的資料字典。
    y, prs_z: 與 base 同列序的 1D 陣列。分析樣本 = 性狀可判定、共變項不缺、PRS 不缺、有折別
    (且 keep_extra 為真,供敏感度分析限定樣本)。npc:共變項中的 PC 個數(10.1:0 或 20)。
    fold:與 base 同列序的折別(1–5;預設 base.fold5)。"""
    y = np.asarray(y, dtype=float)
    prs_z = np.asarray(prs_z, dtype=float)
    cov_raw = np.column_stack([base.age.astype(float).values, base.female.astype(float).values,
                               (base.chip.astype(str).values == "TWB2").astype(float)] +
                              [base[f"PC{i}"].astype(float).values for i in range(1, npc + 1)])
    fold = (base.fold5.astype("float").values if fold is None else np.asarray(fold, dtype=float))
    keep = np.isfinite(y) & np.isfinite(prs_z) & np.isfinite(cov_raw).all(axis=1) & np.isfinite(fold)
    if keep_extra is not None:
        keep &= np.asarray(keep_extra, dtype=bool)
    if ttype == "binary":
        if not np.isin(y[keep], [0.0, 1.0]).all():
            raise ValueError("二元性狀的值必須是 0/1")
    d = dict(trait=trait, ttype=ttype, n_pop=len(base), n=int(keep.sum()),
             geno_id=base.geno_id.values[keep], y=y[keep], prs=prs_z[keep],
             age=cov_raw[keep, 0], female=cov_raw[keep, 1], chip2=cov_raw[keep, 2],
             pcs=cov_raw[keep, 3:], fold=fold[keep].astype(np.int64) - 1, facets={})
    for name, col, levels, cls in FACETS:
        if col is None:
            code = np.zeros(d["n"], dtype=np.int16)
        else:
            v = base[col].astype(object).where(base[col].notna(), "").astype(str).values[keep]
            code = np.full(d["n"], -1, dtype=np.int16)
            for j, lv in enumerate(levels):
                code[v == lv] = j
        d["facets"][name] = code
    return d


def subset_data(d, idx):
    """依列索引取子集(可重複;用於「實際重抽」驗證)。"""
    out = dict(d)
    for k in ("geno_id", "y", "prs", "age", "female", "chip2", "pcs", "fold"):
        out[k] = d[k][idx]
    out["facets"] = {k: v[idx] for k, v in d["facets"].items()}
    out["n"] = len(idx)
    return out


def cov_matrix(d, consts):
    """共變項組 C(5.3):截距、年齡、年齡²、女性、年齡×女性、TWB2、PC1–PC10。
    年齡與 PC 以點估計樣本的平均與標準差中心化/縮放(只為數值穩定;與原尺度張成同一空間,預測值相同)。"""
    a = (d["age"] - consts["age_mu"]) / consts["age_sd"]
    pcs = (d["pcs"] - consts["pc_mu"]) / consts["pc_sd"]
    f = d["female"]
    return np.column_stack([np.ones(len(a)), a, a * a, f, a * f, d["chip2"], pcs])


# ---------------------------------------------------------------- bootstrap 權重(9.2)
def boot_weights(n, b, seed=C.SEED):
    """第 b 次重抽(0 起算)的權重 = 以個人為單位、有放回抽 n 次的次數。
    只由 (seed, b, n) 與樣本的排列(依 geno_id 排序)決定,所以同一性狀的所有分數共用同一組重抽。
    回傳 (權重, 抽到的列索引)。"""
    rng = np.random.default_rng([seed, b])
    idx = rng.integers(0, n, size=n)
    return np.bincount(idx, minlength=n).astype(np.float64), idx


# ---------------------------------------------------------------- 統計工具
def log1pexp(x):
    """log(1 + e^x),數值穩定。"""
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def logit_deviance(eta, y, w):
    # −2 Σ w [y log p + (1−y) log(1−p)] = 2 Σ w [log(1+e^η) − yη]
    return 2.0 * np.sum(w * (log1pexp(eta) - y * eta))


def logit_fit(X, y, w, beta0=None, offset=None, max_iter=100, tol=1e-10, sep_eps=1e-10, want_se=False):
    """加權(次數權重)邏輯斯迴歸,Newton–Raphson 加步長減半。
    回傳 dict(beta, converged, status, se, n_iter)。status: ok / nonconv / separation / singular。
    完全分離的判定(實作約定):收斂後若有權重 > 0 的個案其擬合機率 < 1e-10 或 > 1 − 1e-10,或未收斂。"""
    n, p = X.shape
    off = np.zeros(n) if offset is None else offset
    beta = np.zeros(p) if beta0 is None else np.array(beta0, dtype=float)
    eta = off + X @ beta
    dev = logit_deviance(eta, y, w)
    if not np.isfinite(dev):
        beta = np.zeros(p)
        eta = off + X @ beta
        dev = logit_deviance(eta, y, w)
    conv = False
    it = 0
    for it in range(1, max_iter + 1):
        pr = expit(eta)
        v = w * pr * (1 - pr)
        g = X.T @ (w * (y - pr))
        H = (X * v[:, None]).T @ X
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        while True:
            nb = beta + t * step
            neta = off + X @ nb
            ndev = logit_deviance(neta, y, w)
            if np.isfinite(ndev) and ndev <= dev + 1e-12 * abs(dev):
                break
            t *= 0.5
            if t < 1e-6:
                break
        if not (np.isfinite(ndev) and ndev <= dev + 1e-12 * abs(dev)):
            break
        ddev = abs(dev - ndev)
        beta, eta, dev = nb, neta, ndev
        if ddev / (abs(dev) + 0.1) < tol and np.max(np.abs(t * step)) < 1e-6 * (1 + np.max(np.abs(beta))):
            conv = True
            break
    status = "ok" if conv else "nonconv"
    if conv:
        pr = expit(eta)
        m = w > 0
        if np.any((pr[m] < sep_eps) | (pr[m] > 1 - sep_eps)):
            status = "separation"
    se = None
    if status == "ok" and want_se:
        pr = expit(eta)
        H = (X * (w * pr * (1 - pr))[:, None]).T @ X
        try:
            se = np.sqrt(np.diag(np.linalg.inv(H)))
        except np.linalg.LinAlgError:
            status = "singular"
    return dict(beta=beta, converged=conv, status=status, se=se, n_iter=it, eta=eta, dev=dev)


def grouped_logit(gid, G, X, y, w, offset, init, active, max_iter=50, tol=1e-7, cap=5.0):
    """多個子群各自的小型邏輯斯迴歸(每群 K = X.shape[1] 個參數,可含 offset),向量化。
    gid: 每列的群代碼(0..G−1;≥G 表示不屬任何群);active: 長度 G 的布林,只估計這些群。
    Newton–Raphson;單步的最大絕對變化超過 cap 時等比例縮小(防發散)。
    收斂:最後一步所有參數的變化 < tol·(1 + |β|)(Newton 二次收斂,套用該步後誤差約 tol²)。未收斂的群回傳 NaN。回傳 (beta[G, K], ok[G])。"""
    K = X.shape[1]
    beta = np.array(init, dtype=float).reshape(G, K).copy()
    ok = np.zeros(G, bool)
    act = active.copy()
    rows = np.flatnonzero((gid < G) & np.isin(gid, np.flatnonzero(active)))
    gr, Xr, yr, wr, orr = gid[rows], X[rows], y[rows], w[rows], offset[rows]
    one = [np.allclose(Xr[:, a], 1.0) for a in range(K)]
    for _ in range(max_iter):
        eta = orr.copy()
        for a in range(K):
            eta += beta[gr, a] if one[a] else Xr[:, a] * beta[gr, a]
        pr = expit(eta)
        r = wr * (yr - pr)
        v = wr * pr * (1 - pr)
        rx = [r if one[a] else r * Xr[:, a] for a in range(K)]
        vx = [v if one[a] else v * Xr[:, a] for a in range(K)]
        g = np.stack([np.bincount(gr, weights=rx[a], minlength=G) for a in range(K)], 1)
        H = np.empty((G, K, K))
        for a in range(K):
            for c in range(a, K):
                H[:, a, c] = H[:, c, a] = np.bincount(gr, weights=vx[a] if one[c] else vx[a] * Xr[:, c], minlength=G)
        step = np.zeros((G, K))
        ai = np.flatnonzero(act)
        if len(ai) == 0:
            break
        Ha = H[ai]
        if K == 1:
            good = Ha[:, 0, 0] > 0
            step[ai[good], 0] = g[ai[good], 0] / Ha[good, 0, 0]
        else:
            dets = np.linalg.det(Ha)
            good = np.isfinite(dets) & (np.abs(dets) > 1e-300)
            if good.any():
                step[ai[good]] = np.linalg.solve(Ha[good], g[ai[good]][..., None])[..., 0]
        act[ai[~good]] = False
        mx = np.max(np.abs(step), 1)
        sc = np.where(mx > cap, cap / np.maximum(mx, 1e-300), 1.0)
        beta = beta + step * sc[:, None]
        done = act & (mx < tol * (1 + np.max(np.abs(beta), 1)))
        ok |= done
        act &= ~done
        if not act.any():
            break
    beta[~ok] = np.nan
    return beta, ok


def sorted_groups(code, score):
    """依 (群代碼, 分數) 排序,回傳排序索引、平手組的起點、每個平手組的群代碼。code < 0 者不納入。"""
    m = np.flatnonzero(code >= 0)
    o1 = m[np.argsort(score[m], kind="stable")]
    o = o1[np.argsort(code[o1], kind="stable")]
    cs, ss = code[o], score[o]
    newg = np.ones(len(o), bool)
    newg[1:] = (cs[1:] != cs[:-1]) | (ss[1:] != ss[:-1])
    starts = np.flatnonzero(newg)
    return o, starts, cs[starts]


def grouped_auc(order, starts, gcode, y, w, ncode):
    """分組加權 AUC(Mann–Whitney;平手算 1/2)。order/starts/gcode 由 sorted_groups 產生。"""
    if len(order) == 0:
        return np.full(ncode, np.nan)
    wd = (w * y)[order]
    wc = (w * (1.0 - y))[order]
    D = np.add.reduceat(wd, starts)
    Cc = np.add.reduceat(wc, starts)
    cum = np.cumsum(Cc) - Cc
    first = np.full(ncode, -1)
    # 每個群第一個平手組的位置
    chg = np.ones(len(gcode), bool)
    chg[1:] = gcode[1:] != gcode[:-1]
    first[gcode[chg]] = np.flatnonzero(chg)
    less = cum - cum[first[gcode]]
    num = np.bincount(gcode, weights=D * (less + 0.5 * Cc), minlength=ncode)
    W1 = np.bincount(gcode, weights=D, minlength=ncode)
    W0 = np.bincount(gcode, weights=Cc, minlength=ncode)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / (W1 * W0)


def wquantile_cuts(x, w, probs):
    """加權分位數(反累積分布的下側定義):最小的 v 使累積權重 ≥ p·W。
    以整數權重而言,等於把資料依權重展開後取第 ceil(p·N) 個值(1 起算),與 build 程式的四分位定義一致。"""
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o])
    W = cw[-1]
    out = []
    for p in probs:
        thr = np.ceil(p * W - 1e-9)
        k = int(np.searchsorted(cw, thr - 1e-9, side="left"))
        out.append(x[o][min(k, len(o) - 1)])
    return np.array(out)


def liability_r2(r2o, K, P):
    """Lee 2012:R²_l = R²_o × K(1−K)/z² × K(1−K)/[P(1−P)],z = φ(Φ⁻¹(K))。"""
    from scipy.stats import norm
    K = np.asarray(K, float)
    P = np.asarray(P, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = norm.pdf(norm.ppf(K))
        return r2o * K * (1 - K) / z ** 2 * K * (1 - K) / (P * (1 - P))


# ---------------------------------------------------------------- 遮蔽
def mask_count(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return LT10 if int(round(v)) < C.MIN_CELL else int(round(v))


def suppress_facet_counts(total, parts, aux=None):
    """一個面向內的計數遮蔽:total = Σparts + aux(aux 為未公開的「該面向缺失」人數)。
    回傳 (total_masked, parts_masked) 的 bool。使用 p0_lib.suppress 做差分保護。"""
    vals = [total] + list(parts) + ([aux] if aux is not None else [])
    vals = np.array([int(round(v)) for v in vals])
    pub = np.ones(len(vals), bool)
    sens = np.zeros(len(vals), bool)
    if aux is not None:
        pub[-1] = False
        sens[-1] = 0 < vals[-1] < C.MIN_CELL
    hid = suppress(vals, pub, sens, [np.arange(len(vals))])
    return hid[0], hid[1:1 + len(parts)]


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
