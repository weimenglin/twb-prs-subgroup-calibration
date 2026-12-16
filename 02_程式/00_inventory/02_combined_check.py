#!/usr/bin/env python3
"""A3/A4 補充:combined(官方合併「高信度」插補檔)與兩個分晶片插補檔的關係(只讀位點清單)。

  - combined 的 A1 是 ALT 還是 REF(對照 TWB2_imp infoscore 的 REF/ALT);
  - TWB1_imp ∩ TWB2_imp(同位置)中有多少進入 combined,依 min(INFO) 分組、依定型/插補狀態(GG/GI/IG/II)、SNV/indel 分組;
  - combined 與 TWB2_imp 以「位置+等位基因」對不到的 6,924 個位點是什麼。
輸出:A4_combined_retention.csv、A4_combined_allele_order.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

CH = {str(i): i for i in range(1, 23)}


def h(s):
    return pd.util.hash_pandas_object(pd.Series(s), index=False).values


def read_info(key):
    ks, inf, imp, href, halt, indel = [], [], [], [], [], []
    for ch in pd.read_csv(F[key] + ".infoscore.txt", sep="\t", header=None, skiprows=1, dtype=str, na_filter=False,
                          names=["chrom", "pos", "id", "ref", "alt", "info", "imp"], chunksize=2_000_000):
        c = ch.chrom.str.replace("chr", "", regex=False).map(CH).astype(np.int64).values
        ks.append((c << 32) | ch.pos.astype(np.int64).values)
        inf.append(pd.to_numeric(ch["info"], errors="coerce").astype(np.float32).values)
        imp.append((ch["imp"] == "1").values)
        href.append(h(ch.ref.values)); halt.append(h(ch.alt.values))
        indel.append(((ch.ref.str.len() != 1) | (ch.alt.str.len() != 1)).values)
    k = np.concatenate(ks)
    assert np.all(np.diff(k) > 0), f"{key} infoscore 非嚴格遞增(有重複位置)"
    return k, np.concatenate(inf), np.concatenate(imp), np.concatenate(href), np.concatenate(halt), np.concatenate(indel)


k1, i1, m1, r1, a1_, d1 = read_info("TWB1_imp")
k2, i2, m2, r2, a2_, d2 = read_info("TWB2_imp")
print("info read", flush=True)
ks, ha1, ha2 = [], [], []
for ch in pd.read_csv(F["combined"] + ".bim", sep="\t", header=None, usecols=[0, 3, 4, 5], names=["chr", "pos", "a1", "a2"],
                      dtype={"chr": str, "pos": np.int64, "a1": str, "a2": str}, chunksize=2_000_000, na_filter=False):
    ks.append((ch.chr.map(CH).astype(np.int64).values << 32) | ch.pos.values)
    ha1.append(h(ch.a1.values)); ha2.append(h(ch.a2.values))
kc = np.concatenate(ks); hc1 = np.concatenate(ha1); hc2 = np.concatenate(ha2)
assert np.all(np.diff(kc) > 0)

# combined 的 A1 對 TWB2 / TWB1 的 REF/ALT
rows = []
for name, k, r, a in (("TWB2_imp", k2, r2, a2_), ("TWB1_imp", k1, r1, a1_)):
    j = np.searchsorted(k, kc); j[j >= len(k)] = len(k) - 1; hit = k[j] == kc
    alt = hit & (hc1 == a[j]) & (hc2 == r[j]); ref = hit & (hc1 == r[j]) & (hc2 == a[j])
    rows.append({"對照": name, "combined 位點": len(kc), "同位置可對到": int(hit.sum()), "A1=ALT": int(alt.sum()), "A1=REF": int(ref.sum()),
                 "同位置但等位基因不同": int((hit & ~alt & ~ref).sum()), "對不到位置": int((~hit).sum())})
write_csv(pd.DataFrame(rows), "A4_combined_allele_order.csv")

# 保留率:以 TWB1∩TWB2 同位置且等位基因相同(不分次序)為母體
j = np.searchsorted(k2, k1); j[j >= len(k2)] = len(k2) - 1; hit = k2[j] == k1
same = hit & (((r1 == r2[j]) & (a1_ == a2_[j])) | ((r1 == a2_[j]) & (a1_ == r2[j])))
idx1 = np.flatnonzero(same); idx2 = j[same]
inC = np.isin(k1[idx1], kc)
mi = np.minimum(i1[idx1], i2[idx2])
st = m1[idx1].astype(np.int8) * 2 + m2[idx2].astype(np.int8)       # 0=GG 1=GI 2=IG 3=II(G=定型、I=插補;TWB1 在前)
STN = {0: "GG(兩者皆定型)", 1: "GI(TWB1 定型/TWB2 插補)", 2: "IG(TWB1 插補/TWB2 定型)", 3: "II(兩者皆插補)"}
ind = d1[idx1]
ret = []
def add(g, lab, sel):
    ret.append({"分組": g, "類別": lab, "TWB1∩TWB2 位點": int(sel.sum()), "進入 combined": int((sel & inC).sum()),
                "保留率": round(float((sel & inC).sum() / max(sel.sum(), 1)), 4)})
add("全部", "全部", np.ones(len(idx1), bool))
for lo, hi in ((0.3, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.01)):
    add("min(INFO_TWB1, INFO_TWB2)", f"[{lo}, {min(hi, 1)}{']' if hi > 1 else ')'}", (mi >= lo) & (mi < hi))
for c_ in range(4):
    add("定型/插補狀態", STN[c_], st == c_)
add("型態", "SNV", ~ind); add("型態", "indel/其他", ind)
write_csv(pd.DataFrame(ret), "A4_combined_retention.csv")
print("done; peak MB", round(peak_mem_mb()), flush=True)
