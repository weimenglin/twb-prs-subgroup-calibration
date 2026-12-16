#!/usr/bin/env python3
"""PGS Catalog 已調和(hmPOS GRCh38)計分檔的解析(工作包步驟 1;分析計畫 2.4、6.2)。

規則:
- 座標用 hm_chr、hm_pos(不用原始 chr_name/chr_position;不自行 liftOver)。
- effect allele = effect_allele;other allele = other_allele,缺則用 hm_inferOtherAllele(須唯一:不含 "/")。
- 權重 = effect_weight;若檔頭 weight_type 為 OR 或 HR(或權重欄名為 OR/HR),取自然對數並記錄。
- 只接受加性權重:檔中任何一列標為顯性/隱性/單倍型/雙倍型/交互作用,或有 dosage_*_weight 欄
  → 整個分數標示「編碼不支援,未分析」(分析計畫 2.4),不計分。
- 每列給一個前置剔除碼(與晶片無關;依序判定):
    weight_na(權重缺失或無法取對數)→ no_hm(無調和座標)→ nonauto(非體染色體)→ no_oa(缺 other allele 且無唯一的
    hm_inferOtherAllele;依 2026-12-08 更改後的 6.2 第 3 點,這些位點再交給 matching.infer_other_allele 由兩晶片 bim 推得)
"""
import gzip
import hashlib

import numpy as np
import pandas as pd

NONADD_COLS = ("is_dominant", "is_recessive", "is_haplotype", "is_diplotype", "is_interaction")
AUTOSOMES = {str(i): i for i in range(1, 23)}


def file_md5(path):
    m = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            m.update(b)
    return m.hexdigest()


def _truthy(s):
    return s.astype(str).str.strip().str.upper().isin(["TRUE", "T", "1", "YES"])


def parse(path):
    """回傳 (df, meta)。df 每列 = 計分檔一列(保留原順序),欄位:
    chr(int8,0=不可用), pos(int64,-1=不可用), ea, oa(大寫字串;oa 可為 <NA>), w(float64),
    pre(前置剔除碼;"" = 可進入比對), oa_from_infer(bool)。"""
    meta = {}
    nhead = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                nhead += 1
                s = line.lstrip("#").strip()
                if "=" in s:
                    k, v = s.split("=", 1)
                    meta[k.strip()] = v.strip()
            else:
                break
    df = pd.read_csv(path, sep="\t", skiprows=nhead, dtype=str, keep_default_na=False, na_values=[""],
                     compression="gzip", engine="c")
    cols = set(df.columns)
    meta["n_rows"] = len(df)
    meta["columns"] = ";".join(df.columns)
    wt = meta.get("weight_type", "NR")
    wcol = "effect_weight"
    if "effect_weight" not in cols:
        for alt in ("OR", "HR"):
            if alt in cols:
                wcol = alt
                wt = alt
                break
    meta["weight_col"] = wcol
    meta["weight_type_used"] = wt
    # 非加性
    nonadd = []
    for c in NONADD_COLS:
        if c in cols and _truthy(df[c].fillna("")).any():
            nonadd.append(f"{c}:{int(_truthy(df[c].fillna('')).sum())}")
    dcols = [c for c in df.columns if c.startswith("dosage_") and c.endswith("_weight")]
    if dcols:
        nonadd.append("dosage_cols:" + ",".join(dcols))
    meta["nonadditive"] = ";".join(nonadd)
    for need in ("hm_chr", "hm_pos", "effect_allele"):
        if need not in cols:
            raise ValueError(f"{path}: 缺欄位 {need}")
    if wcol not in cols:
        raise ValueError(f"{path}: 缺權重欄")

    out = pd.DataFrame(index=np.arange(len(df)))
    w = pd.to_numeric(df[wcol], errors="coerce").to_numpy(dtype=np.float64)
    ln = wt.strip().upper() in ("OR", "HR")
    meta["log_transformed"] = bool(ln)
    if ln:
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(w > 0, np.log(w), np.nan)
    out["w"] = w
    chr_s = df["hm_chr"].fillna("").str.strip().str.replace(r"^chr", "", regex=True)
    pos = pd.to_numeric(df["hm_pos"], errors="coerce")
    has_hm = (chr_s != "") & pos.notna()
    out["chr"] = chr_s.map(AUTOSOMES).fillna(0).astype(np.int8).to_numpy()
    out["pos"] = pos.fillna(-1).astype(np.int64).to_numpy()
    out["ea"] = df["effect_allele"].fillna("").str.strip().str.upper().astype("string[pyarrow]")
    oa = df["other_allele"].fillna("").str.strip().str.upper() if "other_allele" in cols else pd.Series("", index=df.index)
    inf = (df["hm_inferOtherAllele"].fillna("").str.strip().str.upper()
           if "hm_inferOtherAllele" in cols else pd.Series("", index=df.index))
    use_inf = (oa == "") & (inf != "") & (~inf.str.contains("/", regex=False))
    oa2 = oa.where(oa != "", inf.where(use_inf, ""))
    out["oa"] = oa2.astype("string[pyarrow]")
    out["oa_from_infer"] = use_inf.to_numpy()
    pre = np.full(len(df), "", dtype=object)
    bad_w = ~np.isfinite(w)
    pre[bad_w] = "weight_na"
    m = (pre == "") & ~has_hm.to_numpy()
    pre[m] = "no_hm"
    m = (pre == "") & (out["chr"].to_numpy() == 0)
    pre[m] = "nonauto"
    m = (pre == "") & ((oa2 == "") | (out["ea"] == "")).to_numpy()
    pre[m] = "no_oa"
    out["pre"] = pre
    meta["n_oa_inferred"] = int(use_inf.sum())
    return out, meta
