#!/usr/bin/env python3
"""共用設定與彙總輸出工具(TWB PRS 校準研究,盤點階段)。

- 只輸出彙總:人數小於 10 的格子一律以 "<10" 遮蔽,並做次級遮蔽(邊際可反推時)。
- 個人層級資料只在記憶體中處理;本模組不寫出任何個人層級檔案。
"""
import os, json, time, resource
import numpy as np
import pandas as pd

SEED = 20261207
WORK = os.path.expanduser("~/twb_work")
GENO = os.path.join(WORK, "geno")
PHENO_NEW = os.path.join(WORK, "pheno", "new")
CODEBOOK = os.path.join(WORK, "pheno", "codebook")
RAW = "/mnt/f/TaiwanBioBank 資料集"
ZIPDIR = os.path.join(RAW, "04. chromosome")
OUT = "/mnt/d/aris/twb_prs_calibration/03_中間結果/twb_inventory"
TMP = os.path.join(WORK, "derived", "prs_calib")       # 個人層級暫存(若需要)只能放這裡
os.makedirs(OUT, exist_ok=True)

F = {
    "TWB1_imp": os.path.join(GENO, "TWB1_imp", "TWB1.liftOverTohg38.impu.GP.20251211"),
    "TWB2_imp": os.path.join(GENO, "TWB2_imp", "TWB2.hg38.impu.GP.20251211"),
    "combined": os.path.join(GENO, "combined", "combined.TWB1.TWB2.high.confidence.20251211"),
    "TWB1_GP": os.path.join(GENO, "TWB1_GP", "TWB1.hg19.GP.20251211"),
    "TWB2_GP": os.path.join(GENO, "TWB2_GP", "TWB2.hg38.GP.20251211"),
}
ZIPS = {
    "TWB1_imp": ("TWB1_imputed_GP_v20251211_n27585.zip", "imputed_GP_v20251211_n27585/TWB1.liftOverTohg38.impu.GP.20251211.bed"),
    "TWB2_imp": ("TWB2_imputed_GP_v20251211_n119823.zip", "imputed_GP_v20251211_n119823/TWB2.hg38.impu.GP.20251211.bed"),
    "combined": ("combined_v20251211_n147408.zip", "combined_v20251211_n147408/combined.TWB1.TWB2.high.confidence.20251211.bed"),
}

LT10 = "<10"


def mask_n(x):
    """單一人數:<10 遮蔽。"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return LT10 if int(x) < 10 else int(x)


def mask_table(ct, total_row=True, total_col=True):
    """交叉表(DataFrame,整數人數)→ 加總後遮蔽 <10,並做次級遮蔽:
    任一列/欄(含合計)若恰有一格被遮蔽,再遮蔽同列/欄中最小的未遮蔽內部格,直到穩定。"""
    ct = ct.astype(int).copy()
    if total_col:
        ct["合計"] = ct.sum(axis=1)
    if total_row:
        ct.loc["合計"] = ct.sum(axis=0)
    v = ct.values.astype(float)
    m = v < 10
    R, C = v.shape
    inner_r = R - 1 if total_row else R
    inner_c = C - 1 if total_col else C
    changed = True
    while changed:
        changed = False
        lines = [("r", i) for i in range(R)] + [("c", j) for j in range(C)]
        for kind, k in lines:
            idx = [(k, j) for j in range(C)] if kind == "r" else [(i, k) for i in range(R)]
            nm = sum(m[i, j] for i, j in idx)
            if nm == 1:
                cand = [(v[i, j], i, j) for i, j in idx if not m[i, j] and i < inner_r and j < inner_c]
                if cand:
                    _, i, j = min(cand)
                    m[i, j] = True; changed = True
    out = pd.DataFrame(index=ct.index, columns=ct.columns, dtype=object)
    for i in range(R):
        for j in range(C):
            out.iat[i, j] = LT10 if m[i, j] else int(v[i, j])
    return out


def freq_table(s, name, order=None, labels=None, dropna=False):
    """單向次數表,<10 類別合併為「其他(<10 的類別合併)」;合併後仍 <10 則再併入次小類別。"""
    vc = s.value_counts(dropna=dropna)
    idx = ["(缺失)" if (isinstance(k, float) and np.isnan(k)) or k is None else k for k in vc.index]
    vc.index = idx
    if order is not None:
        vc = vc.reindex([o for o in order if o in vc.index] + [k for k in vc.index if k not in order])
    small = vc[vc < 10]
    big = vc[vc >= 10]
    rows = []
    if len(small) > 0:
        tot_small = int(small.sum())
        merged_keys = list(small.index)
        while tot_small < 10 and len(big) > 0 and tot_small > 0:
            k = big.idxmin(); tot_small += int(big[k]); merged_keys.append(k); big = big.drop(k)
    for k, n in big.items():
        lab = labels.get(str(k), "") if labels else ""
        rows.append({name: k, "說明": lab, "人數": int(n)})
    if len(small) > 0 and tot_small > 0:
        rows.append({name: "其他(<10 的類別合併)", "說明": f"合併 {len(merged_keys)} 類", "人數": mask_n(tot_small)})
    df = pd.DataFrame(rows)
    tot = int(vc.sum())
    df = pd.concat([df, pd.DataFrame([{name: "合計", "說明": "", "人數": mask_n(tot)}])], ignore_index=True)
    return df


def num_summary(x, name):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    n_all = len(x); nn = int(x.notna().sum())
    d = {"變項": name, "總人數": mask_n(n_all), "非缺失": mask_n(nn), "缺失率": round(1 - nn / n_all, 4) if n_all else np.nan}
    if nn >= 10:
        q = x.quantile([.01, .05, .25, .5, .75, .95, .99])
        d.update({"平均": round(float(x.mean()), 4), "標準差": round(float(x.std()), 4),
                  **{k: round(float(v), 4) for k, v in zip(["P1", "P5", "P25", "P50", "P75", "P95", "P99"], q.values)},
                  # 極值對應單一個人的數值,不輸出(2026-12-10 移除)
                  "<=0 個數": mask_n(int((x <= 0).sum()))})
    return d


def write_csv(df, fname, index=False):
    p = os.path.join(OUT, fname)
    df.to_csv(p, index=index, encoding="utf-8")
    print(f"  wrote {fname} ({len(df)} rows)", flush=True)
    return p


def peak_mem_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Log:
    def __init__(self, name):
        self.t0 = time.time(); self.name = name
        self.facts = []

    def __call__(self, key, val, note=""):
        self.facts.append({"項目": key, "值": val, "備註": note})
        print(f"[{self.name}] {key}: {val} {note}", flush=True)

    def save(self, fname):
        write_csv(pd.DataFrame(self.facts), fname)
