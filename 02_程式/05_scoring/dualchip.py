#!/usr/bin/env python3
"""計畫 10.8「同人雙晶片比較」的計分部分(探索性)。不讀表型、不算 PRS 與表型的關聯。

對象:lab_info Baseline(Release_No 去重)同時有 TWB1_ID、TWB2_ID,且兩份都在晶片原始基因型檔
(TWB1_GP、TWB2_GP;未壓縮 PLINK bed,以 memory-map 讀)的人。

步驟:
1. 共同位點:TWB1_GP(hg19)的 rsID 經 TWB1_imp bim 換成 hg38 位置,與 TWB2_GP(hg38)的位置取交集;
   要求兩晶片的等位基因對相同(次序不拘;非股向不明 SNV 可取互補並計數;股向不明剔除;
   含 "."/"0" 的不完整等位基因對剔除)。每一步報告位點數。
2. 每個分數:先依主引擎同樣規則(scorefile.parse → matching.infer_other_allele 以兩種插補檔 bim 推得缺的
   other allele → matching.match_chip)分別對兩種晶片原始檔的共同位點比對;兩晶片都比對到者可用。
   該批人在某晶片全缺失的位點無法補值,剔除並計數。
3. 計分:effect allele 個數 × 權重之和;缺失以「該晶片這批人」在該位點的平均代入。
4. 彙總(只寫 03_中間結果/dualchip/);個人層級(只寫 DERIVED/dualchip/)。
用法:dualchip.py [--scores all|pilot|PGS..]
"""
import argparse
import datetime as dt
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import independent  # noqa: E402
import matching  # noqa: E402
import scorefile  # noqa: E402
from sc_paths import MIN_CELL, PILOT_TRAITS, SEED, Ctx  # noqa: E402
import config  # noqa: E402

CHIPS = ("TWB1", "TWB2")
LT10 = "<10"
GP_REAL = {
    "TWB1": os.path.join(config.GENO, "TWB1_GP", "TWB1.hg19.GP.20251211"),
    "TWB2": os.path.join(config.GENO, "TWB2_GP", "TWB2.hg38.GP.20251211"),
}
LUT_I8 = np.array([2, -1, 1, 0], dtype=np.int8)
COMP = str.maketrans("ACGT", "TGCA")
BAD_ALLELE = {".", "0", "", "N"}


def mask_n(x):
    x = int(x)
    return LT10 if x < MIN_CELL else x


class Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def read_bim(prefix):
    return pd.read_csv(prefix + ".bim", sep="\t", header=None, usecols=[0, 1, 3, 4, 5],
                       names=["chr", "id", "pos", "a1", "a2"],
                       dtype={"chr": str, "id": str, "pos": np.int64, "a1": str, "a2": str},
                       keep_default_na=False)


def read_fam(prefix):
    return pd.read_csv(prefix + ".fam", sep=r"\s+", header=None, usecols=[1], names=["IID"], dtype=str)["IID"].to_numpy()


# ======================================================================
# 1. 共同位點
# ======================================================================
def common_sites(ctx, gp, log):
    steps = []

    def step(name, n, note=""):
        steps.append(dict(步驟=name, 位點數=int(n), 說明=note))
        log(f"  {name}: {int(n):,} {note}")

    b1 = read_bim(gp["TWB1"])
    b1["row1"] = np.arange(len(b1))
    step("TWB1_GP bim 全部列", len(b1))
    b1["chrn"] = pd.to_numeric(b1["chr"], errors="coerce")
    b1 = b1[b1["chrn"].between(1, 22)]
    step("TWB1_GP 體染色體", len(b1))
    b1 = b1[b1["id"].str.startswith("rs")]
    step("TWB1_GP 體染色體且 ID 為 rsID", len(b1))
    dup = b1["id"].duplicated(keep=False)
    b1 = b1[~dup]
    step("  其中 rsID 在 TWB1_GP 內唯一", len(b1), f"(剔除重複 rsID 的列 {int(dup.sum())})")
    want = set(b1["id"])
    # TWB1_imp bim:逐塊讀,只保留這些 rsID
    hits = []
    for ch in pd.read_csv(ctx.chips["TWB1"]["prefix"] + ".bim", sep="\t", header=None, usecols=[0, 1, 3],
                          names=["chr", "id", "pos"], dtype={"chr": str, "id": str, "pos": np.int64},
                          chunksize=2_000_000, keep_default_na=False):
        h = ch[ch["id"].isin(want)]
        if len(h):
            hits.append(h)
    imp = pd.concat(hits, ignore_index=True)
    nd = imp["id"].duplicated(keep=False)
    step("  rsID 在 TWB1_imp bim 找得到", b1["id"].isin(imp["id"]).sum())
    imp = imp[~nd]
    b1 = b1.merge(imp.rename(columns={"chr": "chr38", "pos": "pos38"}), on="id", how="inner")
    step("  且在 TWB1_imp bim 中唯一", len(b1), f"(TWB1_imp 中重複出現的 rsID {int(nd.sum())} 列)")
    same_chr = pd.to_numeric(b1["chr38"], errors="coerce").values == b1["chrn"].values
    b1 = b1[same_chr]
    step("  且 hg19 與 hg38 的染色體相同", len(b1))
    b1["key"] = matching.keys(b1["chrn"].astype(np.int64).values, b1["pos38"].values)
    dk = b1["key"].duplicated(keep=False)
    b1 = b1[~dk]
    step("  且換算後的 hg38 位置在 TWB1_GP 中唯一", len(b1))
    b2 = read_bim(gp["TWB2"])
    b2["row2"] = np.arange(len(b2))
    step("TWB2_GP bim 全部列", len(b2))
    b2["chrn"] = pd.to_numeric(b2["chr"], errors="coerce")
    b2 = b2[b2["chrn"].between(1, 22)]
    step("TWB2_GP 體染色體", len(b2))
    b2["key"] = matching.keys(b2["chrn"].astype(np.int64).values, b2["pos"].values)
    dk2 = b2["key"].duplicated(keep=False)
    b2 = b2[~dk2]
    step("  且位置在 TWB2_GP 中唯一", len(b2), f"(剔除同位置多列 {int(dk2.sum())})")
    m = b1[["key", "row1", "chrn", "pos38", "a1", "a2", "id"]].merge(
        b2[["key", "row2", "a1", "a2", "id"]], on="key", suffixes=("_1", "_2"))
    step("兩晶片 hg38 位置交集", len(m))
    for c in ("a1_1", "a2_1", "a1_2", "a2_2"):
        m[c] = m[c].str.upper()
    bad = m[["a1_1", "a2_1", "a1_2", "a2_2"]].isin(BAD_ALLELE).any(axis=1)
    m = m[~bad]
    step("  且兩晶片的等位基因對都完整(無 '.'/'0')", len(m))
    p1 = m["a1_1"] + m["a2_1"]
    p2 = m["a1_2"] + m["a2_2"]
    amb = p2.isin(["AT", "TA", "CG", "GC"]) | p1.isin(["AT", "TA", "CG", "GC"])
    snv = (m[["a1_1", "a2_1", "a1_2", "a2_2"]].apply(lambda s: s.str.fullmatch("[ACGT]")).all(axis=1))
    m = m.assign(amb=amb.values, snv=snv.values)
    n_amb = int(m["amb"].sum())
    same = (m["a1_1"] == m["a1_2"]) & (m["a2_1"] == m["a2_2"])
    swap = (m["a1_1"] == m["a2_2"]) & (m["a2_1"] == m["a1_2"])
    c1 = m["a1_1"].str.translate(COMP)
    c2 = m["a2_1"].str.translate(COMP)
    can = m["snv"] & ~m["amb"]
    fsame = can & ~(same | swap) & (c1 == m["a1_2"]) & (c2 == m["a2_2"])
    fswap = can & ~(same | swap) & (c1 == m["a2_2"]) & (c2 == m["a1_2"])
    ok_lit = (same | swap) & ~m["amb"]
    ok_flip = fsame | fswap
    m = m.assign(same_a1=(same | fsame).values, flip=ok_flip.values)
    step("  其中股向不明(A/T、C/G)→ 剔除", n_amb)
    step("  其中非股向不明、字面相符(含 A1/A2 次序不同)", int(ok_lit.sum()),
         f"(其中 A1/A2 次序不同 {int((swap & ~m['amb']).sum())})")
    step("  其中非股向不明、取互補後相符", int(ok_flip.sum()),
         f"(占可用的 {ok_flip.sum() / max(1, (ok_lit | ok_flip).sum()):.4%})")
    step("  其中非股向不明、等位基因不符 → 剔除", int((~m["amb"] & ~ok_lit & ~ok_flip).sum()))
    m = m[(ok_lit | ok_flip).values].sort_values("row1").reset_index(drop=True)
    step("共同位點(最終)", len(m), f"(SNV {int(m['snv'].sum())},非 SNV {int((~m['snv']).sum())})")
    return m, pd.DataFrame(steps)


# ======================================================================
# 2. 基因型(memory-map)
# ======================================================================
def read_genotypes(prefix, N, rows, cols, chunk=2000):
    """回傳 int8 (len(rows) × len(cols)) 的 A1 個數(−1 = 缺失)。rows 須遞增。"""
    NB = (N + 3) // 4
    size = os.path.getsize(prefix + ".bed")
    assert size == 3 + NB * ((size - 3) // NB), "bed 大小與樣本數不符"
    with open(prefix + ".bed", "rb") as f:
        assert f.read(3) == b"\x6c\x1b\x01"
    M = (size - 3) // NB
    mm = np.memmap(prefix + ".bed", dtype=np.uint8, mode="r", offset=3, shape=(M, NB))
    cols = np.asarray(cols, np.int64)
    bi, sh = cols // 4, (2 * (cols % 4)).astype(np.uint8)
    out = np.empty((len(rows), len(cols)), dtype=np.int8)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        blk = np.asarray(mm[r][:, bi])
        out[s:s + len(r)] = LUT_I8[(blk >> sh) & 3]
    del mm
    return out


def dual_people(ctx, fam1, fam2):
    li = pd.read_csv(ctx.lab_info, dtype=str, encoding="utf-8-sig", usecols=["Release_No", "FOLLOW", "TWB1_ID", "TWB2_ID"])
    base = li[li["FOLLOW"] == "Baseline"].drop_duplicates("Release_No")
    both = base[base["TWB1_ID"].notna() & base["TWB2_ID"].notna()]
    p1 = pd.Series(np.arange(len(fam1)), index=fam1)
    p2 = pd.Series(np.arange(len(fam2)), index=fam2)
    ok = both["TWB1_ID"].isin(p1.index) & both["TWB2_ID"].isin(p2.index)
    d = both[ok]
    counts = [dict(項目="lab_info Baseline 兩個晶片 ID 都有(人數)", 值=mask_n(len(both))),
              dict(項目="  兩份都在晶片原始檔 fam(分析對象,人數)", 值=mask_n(len(d)))]
    return d["TWB1_ID"].values, d["TWB2_ID"].values, p1[d["TWB1_ID"].values].values, p2[d["TWB2_ID"].values].values, counts


# ======================================================================
# 3. 每個分數的比對
# ======================================================================
def match_scores(ctx, sel, sites, log):
    keys = sites["key"].values
    cv_imp = {}
    for c in CHIPS:
        cv_imp[c], _ = matching.load_chip_variants(ctx.chips[c]["prefix"], keys, log=log)
    cv_gp = {
        "TWB1": pd.DataFrame({"key": keys, "row": np.arange(len(sites)), "a1": sites["a1_1"].astype("string[pyarrow]"),
                              "a2": sites["a2_1"].astype("string[pyarrow]"), "info": 1.0}),
        "TWB2": pd.DataFrame({"key": keys, "row": np.arange(len(sites)), "a1": sites["a1_2"].astype("string[pyarrow]"),
                              "a2": sites["a2_2"].astype("string[pyarrow]"), "info": 1.0}),
    }
    recs, rep = {}, []
    for _, r in sel.iterrows():
        pgs = r.pgs_id
        path = ctx.score_file(pgs)
        d = dict(pgs_id=pgs, trait=r.trait, category=r.category)
        if not os.path.exists(path):
            d["status"] = "計分檔不存在"
            rep.append(d)
            continue
        off = open(path + ".md5").read().split()[0].strip().lower() if os.path.exists(path + ".md5") else ""
        if not ctx.is_test and (not off or off != scorefile.file_md5(path)):
            d["status"] = "MD5 無法核對或不符,未使用"
            rep.append(d)
            continue
        df, meta = scorefile.parse(path)
        if meta["nonadditive"]:
            d["status"] = "編碼不支援,未分析"
            rep.append(d)
            continue
        w = df["w"].values
        aw = np.where(np.isfinite(w), np.abs(w), 0.0)
        d.update(n_file=len(df), sum_abs_w=float(aw.sum()))
        # 只保留落在共同位點位置的列(其他列不可能用到;推得 other allele 是逐列判定,不受影響)
        ok_pos = np.isin(matching.keys(df["chr"].values, df["pos"].values), keys) & (df["chr"].values > 0)
        sub = df[ok_pos].reset_index(drop=True)
        sub_idx = np.nonzero(ok_pos)[0]
        snv, amb = matching.snv_flags(sub["ea"], sub["oa"])
        sub["snv"], sub["amb"] = snv, amb
        sub = matching.infer_other_allele(sub, cv_imp, CHIPS)
        view = sub[["chr", "pos", "ea", "pre", "oa", "snv", "amb"]]
        mm = {c: matching.match_chip(view, cv_gp[c]) for c in CHIPS}
        use = (mm["TWB1"]["reason"] == "matched") & (mm["TWB2"]["reason"] == "matched")
        assert (mm["TWB1"]["row"][use] == mm["TWB2"]["row"][use]).all()
        d["n_rows_at_common_positions"] = int(len(sub))
        d["n_oa_inferred_used"] = int((sub["oa_inferred"].values & use).sum())
        for c in CHIPS:
            d[f"n_flip_{c}"] = int((mm[c]["flip"] & use).sum())
        why = np.where(use, "usable", np.where(mm["TWB1"]["reason"] != "matched", mm["TWB1"]["reason"],
                                               mm["TWB2"]["reason"]))
        for k, v in pd.Series(why).value_counts().items():
            if k != "usable":
                d[f"excl_{k}"] = int(v)
        recs[pgs] = dict(site=mm["TWB1"]["row"][use], w=sub["w"].values[use],
                         effA1_TWB1=mm["TWB1"]["effA1"][use], effA1_TWB2=mm["TWB2"]["effA1"][use],
                         sidx=sub_idx[use], ea=sub["ea"].astype(str).values[use], oa=sub["oa"].astype(str).values[use],
                         oa_inferred=sub["oa_inferred"].values[use])
        d["status"] = "ok"
        rep.append(d)
        log(f"  {pgs}: 共同位點上可用 {int(use.sum()):,}")
    return recs, rep


# ======================================================================
# 4. 計分
# ======================================================================
def score_chip(G, recs, scores, eff_key, drop_sites):
    """G:位點 × 人(A1 個數,−1 缺失)。回傳 (人 × 分數) 分數矩陣。缺失以本晶片這批人的平均代入。"""
    S, P = G.shape
    W = np.zeros((S, len(scores)))
    const = np.zeros(len(scores))
    for k, pgs in enumerate(scores):
        r = recs[pgs]
        keep = ~np.isin(r["site"], drop_sites)
        e = r[eff_key][keep]
        w = r["w"][keep]
        W[r["site"][keep], k] = np.where(e, w, -w)
        const[k] = np.sum(np.where(e, 0.0, 2.0 * w))
    out = np.tile(const, (P, 1))
    for s0 in range(0, S, 5000):
        g = G[s0:s0 + 5000].astype(np.float64)
        miss = g < 0
        nobs = (~miss).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.where(miss, 0, g).sum(1) / nobs
        g = np.where(miss, mu[:, None], g)
        g[nobs == 0] = 0.0          # 全缺失位點已自權重剔除(W 該列為 0)
        out += g.T @ W[s0:s0 + 5000]
    return out


def summarize(scores, sc1, sc2, recs, rep, rng):
    rows, dens = [], []
    edges = np.arange(-4.0, 4.0001, 0.5)
    for k, pgs in enumerate(scores):
        d = next(x for x in rep if x["pgs_id"] == pgs)
        r = recs[pgs]
        n_use = d["n_usable"]
        wprop = d["wprop_usable"]
        out = dict(pgs_id=pgs, trait=d["trait"], category=d["category"], n_usable=n_use, wprop_usable=wprop)
        if n_use < 100 or not (wprop >= 0.05):
            out["status"] = "位點不足,未分析"
            rows.append(out)
            continue
        x, y = sc1[:, k], sc2[:, k]
        out["status"] = "ok"
        out["n_people"] = mask_n(len(x))
        out["corr"] = float(np.corrcoef(x, y)[0, 1])
        out["mean_TWB1"], out["mean_TWB2"] = float(x.mean()), float(y.mean())
        out["mean_diff_TWB2_minus_TWB1"] = float((y - x).mean())
        out["sd_TWB1"], out["sd_TWB2"] = float(x.std(ddof=1)), float(y.std(ddof=1))
        out["sd_ratio_TWB2_over_TWB1"] = out["sd_TWB2"] / out["sd_TWB1"] if out["sd_TWB1"] > 0 else np.nan
        # 同一標準化(兩晶片分數合併後這批人的平均、標準差)
        allv = np.concatenate([x, y])
        mu, sd = allv.mean(), allv.std(ddof=1)
        zx, zy = (x - mu) / sd, (y - mu) / sd
        q = [5, 10, 25, 50, 75, 90, 95]
        dz = zy - zx
        out.update({f"zdiff_common_P{p}": float(v) for p, v in zip(q, np.percentile(dz, q))})
        out["zdiff_common_mean_abs"] = float(np.abs(dz).mean())
        # 各晶片各自標準化(只反映排序與形狀差異)
        wx, wy = (x - x.mean()) / x.std(ddof=1), (y - y.mean()) / y.std(ddof=1)
        dw = wy - wx
        out.update({f"zdiff_within_P{p}": float(v) for p, v in zip(q, np.percentile(dw, q))})
        # 前 10% 一致比例(以各晶片內的第 90 百分位為界)
        t1 = x >= np.quantile(x, 0.9)
        t2 = y >= np.quantile(y, 0.9)
        out["n_top10_TWB1"] = mask_n(int(t1.sum()))
        out["top10_agree_prop"] = float((t1 & t2).sum() / t1.sum())
        out["spearman"] = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
        rows.append(out)
        # 二維分箱(同一標準化;超出 ±4 的值歸入最外側的格)
        h, _, _ = np.histogram2d(np.clip(zx, -3.999, 3.999), np.clip(zy, -3.999, 3.999), bins=[edges, edges])
        for i in range(len(edges) - 1):
            for j in range(len(edges) - 1):
                if h[i, j] > 0:
                    dens.append(dict(pgs_id=pgs, z_TWB1_lo=edges[i], z_TWB1_hi=edges[i + 1], z_TWB2_lo=edges[j],
                                     z_TWB2_hi=edges[j + 1], count=mask_n(h[i, j])))
    return pd.DataFrame(rows), pd.DataFrame(dens)


# ======================================================================
# 5. 獨立寫法檢核
# ======================================================================
def independent_check(ctx, gp, sites, ids, N, G, recs, scores, sc, rng, log, n_sites=60):
    """抽一批共同位點:純 Python 讀 bed 位元組逐人解碼、讀 bim 文字列、讀計分檔原始列,算 effect allele 個數,
    與引擎的基因型矩陣及分數逐人比對;另以這批位點(權重 1)的虛擬分數比對引擎計分函式。"""
    cats = {"A1 次序相同": sites["same_a1"].values & ~sites["flip"].values,
            "A1 次序不同": ~sites["same_a1"].values & ~sites["flip"].values,
            "需取互補": sites["flip"].values,
            "TWB1 有缺失": (G["TWB1"] < 0).any(1), "TWB2 有缺失": (G["TWB2"] < 0).any(1),
            "非 SNV": ~sites["snv"].values}
    pick = []
    for nm, msk in cats.items():
        idx = np.nonzero(msk)[0]
        if len(idx):
            pick += [(nm, int(i)) for i in rng.choice(idx, min(10, len(idx)), replace=False)]
    out = []
    raw = {}
    for c, rowcol in (("TWB1", "row1"), ("TWB2", "row2")):
        NB = (N[c] + 3) // 4
        need = {int(sites[rowcol].values[i]) for _, i in pick}
        bimline = {}
        with open(gp[c] + ".bim") as f:
            for ln, line in enumerate(f):
                if ln in need:
                    p = line.rstrip("\n").split("\t")
                    bimline[ln] = (p[4].upper(), p[5].upper())
        with open(gp[c] + ".bed", "rb") as f:
            for r in need:
                f.seek(3 + r * NB)
                raw[(c, r)] = (f.read(NB), bimline[r])
    tot_agree = tot_dis = 0
    for nm, i in pick:
        for c, rowcol in (("TWB1", "row1"), ("TWB2", "row2")):
            r = int(sites[rowcol].values[i])
            byts, (a1, a2) = raw[(c, r)]
            full = independent.decode_row(byts, N[c])
            ind = [full[j] for j in ids[c]]
            eng = G[c][i]
            ag = sum(1 for j, v in enumerate(ind) if (v is None and eng[j] == -1) or (v is not None and v == eng[j]))
            tot_agree += ag
            tot_dis += len(ind) - ag
            out.append(dict(類別=nm, 晶片=c, a1=a1, a2=a2, 一致人數=mask_n(ag), 不一致人數=len(ind) - ag,
                            缺失人數=mask_n(sum(1 for v in ind if v is None)) if any(v is None for v in ind) else 0))
    # effect allele 個數:對抽中位點上的每個分數列,以獨立規則判斷方向
    n_e_agree = n_e_dis = 0
    picked_sites = {i for _, i in pick}
    for pgs in scores:
        r = recs[pgs]
        hit = np.nonzero(np.isin(r["site"], list(picked_sites)))[0][:5]
        if not len(hit):
            continue
        lines = independent_score_rows(ctx.score_file(pgs), set(int(r["sidx"][h]) for h in hit))
        for h in hit:
            s = int(r["site"][h])
            ea, oa = lines[int(r["sidx"][h])]
            for c, rowcol in (("TWB1", "row1"), ("TWB2", "row2")):
                byts, (a1, a2) = raw[(c, int(sites[rowcol].values[s]))]
                # 計分檔沒有 other allele 時,用主規則(由插補檔推得)的 other allele;對齊判斷本身為獨立寫法
                rule = independent.effect_count_rule(ea, oa if oa else str(r["oa"][h]), a1, a2)
                if rule is None:
                    n_e_dis += len(ids[c])
                    continue
                full = independent.decode_row(byts, N[c])
                ind = independent.effect_counts([full[j] for j in ids[c]], rule[0])
                g = G[c][s]
                e = r[f"effA1_{c}"][h]
                eng = np.where(g < 0, -1, g if e else 2 - g)
                for j, v in enumerate(ind):
                    if (v is None and eng[j] == -1) or (v is not None and v == eng[j]):
                        n_e_agree += 1
                    else:
                        n_e_dis += 1
    # 虛擬分數:抽中位點權重 1(以 TWB2 的 A1 為 effect allele),引擎計分函式 vs 純 Python
    sites_list = sorted(picked_sites)
    pseudo = {"_CHECK_": dict(site=np.array(sites_list), w=np.ones(len(sites_list)),
                              effA1_TWB1=sites["same_a1"].values[sites_list], effA1_TWB2=np.ones(len(sites_list), bool))}
    maxdiff = 0.0
    for c in CHIPS:
        eng = score_chip(G[c], pseudo, ["_CHECK_"], f"effA1_{c}", np.array([], np.int64))[:, 0]
        tot = [0.0] * len(ids[c])
        for s in sites_list:
            col = [int(x) for x in G[c][s]]
            obs = [x for x in col if x >= 0]
            e1 = pseudo["_CHECK_"][f"effA1_{c}"][sites_list.index(s)]
            vals = [None if x < 0 else (x if e1 else 2 - x) for x in col]
            ob = [v for v in vals if v is not None]
            mu = sum(ob) / len(ob) if ob else 0.0
            for j, v in enumerate(vals):
                tot[j] += v if v is not None else mu
        maxdiff = max(maxdiff, float(np.max(np.abs(np.asarray(tot) - eng))))
    summary = [dict(項目="檢核位點數(固定種子,分類抽樣)", 值=len(picked_sites)),
               dict(項目="基因型逐人比對:一致", 值=tot_agree), dict(項目="基因型逐人比對:不一致", 值=tot_dis),
               dict(項目="effect allele 個數逐人比對:一致", 值=n_e_agree),
               dict(項目="effect allele 個數逐人比對:不一致", 值=n_e_dis),
               dict(項目="虛擬分數(引擎計分函式 vs 純 Python)是否全部在容差 1e-9 內", 值=("是" if maxdiff <= 1e-9 else "否"))]  # 不輸出逐人差值的最大值
    log(f"  獨立檢核:基因型不一致 {tot_dis},effect 個數不一致 {n_e_dis},虛擬分數最大差 {maxdiff:.2e}")
    return pd.DataFrame(out), pd.DataFrame(summary), tot_dis + n_e_dis, maxdiff


def independent_score_rows(path, idxs):
    import gzip
    got, cols, k = {}, None, -1
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if cols is None:
                cols = {c: i for i, c in enumerate(p)}
                continue
            k += 1
            if k in idxs:
                ea = p[cols["effect_allele"]].strip().upper()
                oa = p[cols["other_allele"]].strip().upper() if "other_allele" in cols else ""
                if not oa and "hm_inferOtherAllele" in cols:
                    t = p[cols["hm_inferOtherAllele"]].strip().upper()
                    oa = t if "/" not in t else ""
                got[k] = (ea, oa)
                if len(got) == len(idxs):
                    break
    return got


# ======================================================================
def main(argv=None, ctx=None, gp=None, out_mid=None, out_der=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="all")
    args = ap.parse_args(argv)
    ctx = ctx or Ctx()
    gp = gp or GP_REAL
    out_mid = out_mid or os.path.join(config.MID, "dualchip")
    out_der = out_der or os.path.join(config.DERIVED, "dualchip")
    os.makedirs(out_mid, exist_ok=True)
    os.makedirs(out_der, exist_ok=True)
    log = Log(os.path.join(ctx.logdir, f"dualchip_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"))
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    sel = pd.read_csv(ctx.selected, dtype=str)
    sel = sel[sel["in_study"] == "yes"]
    if args.scores == "pilot":
        sel = sel[sel["trait"].isin(PILOT_TRAITS)]
    elif args.scores != "all":
        sel = sel[sel["pgs_id"].isin(args.scores.split(","))]
    log(f"[dualchip] 分數 {len(sel)} 個")
    sites, steps = common_sites(ctx, gp, log)
    steps.to_csv(os.path.join(out_mid, "site_mapping_steps.csv"), index=False, encoding="utf-8")
    fam = {c: read_fam(gp[c]) for c in CHIPS}
    id1, id2, ix1, ix2, pcount = dual_people(ctx, fam["TWB1"], fam["TWB2"])
    log(f"  分析對象 {mask_n(len(ix1))} 人")
    G = {"TWB1": read_genotypes(gp["TWB1"], len(fam["TWB1"]), sites["row1"].values, ix1),
         "TWB2": read_genotypes(gp["TWB2"], len(fam["TWB2"]), sites["row2"].values, ix2)}
    np.savez_compressed(os.path.join(out_der, "dualchip_genotypes.npz"), G1=G["TWB1"], G2=G["TWB2"],
                        row1=sites["row1"].values, row2=sites["row2"].values)
    # 共同位點上的基因型一致率(以 TWB2 的 A1 個數表示)
    g1 = G["TWB1"].astype(np.int16)
    g1o = np.where(g1 < 0, -1, np.where(sites["same_a1"].values[:, None], g1, 2 - g1))
    g2 = G["TWB2"].astype(np.int16)
    anym = (g1o < 0) | (g2 < 0)
    agree = (g1o == g2) & ~anym
    dis = (g1o != g2) & ~anym
    per_site = dis.sum(1)
    per_person = dis.sum(0) / np.maximum(1, (~anym).sum(0))
    allmiss = {c: np.nonzero((G[c] < 0).all(1))[0] for c in CHIPS}
    drop_sites = np.union1d(allmiss["TWB1"], allmiss["TWB2"])
    conc = [dict(項目="分析對象人數", 值=mask_n(g2.shape[1])), dict(項目="共同位點數", 值=int(g2.shape[0])),
            dict(項目="基因型對數", 值=int(g2.size)), dict(項目="一致(兩邊皆非缺失且相同)", 值=int(agree.sum())),
            dict(項目="不一致", 值=int(dis.sum())), dict(項目="任一邊缺失", 值=int(anym.sum())),
            dict(項目="一致率(兩邊皆非缺失者中)", 值=float(agree.sum() / max(1, (~anym).sum()))),
            dict(項目="TWB1 缺失率", 值=float((g1 < 0).mean())), dict(項目="TWB2 缺失率", 值=float((g2 < 0).mean())),
            dict(項目="至少一個不一致的位點數", 值=int((per_site > 0).sum())),
            dict(項目="不一致人數 > 5% 的位點數", 值=int((per_site > 0.05 * g2.shape[1]).sum())),
            dict(項目="這批人在 TWB1 全缺失的位點數(剔除)", 值=int(len(allmiss["TWB1"]))),
            dict(項目="這批人在 TWB2 全缺失的位點數(剔除)", 值=int(len(allmiss["TWB2"])))]
    for p in (5, 25, 50, 75, 95):
        conc.append(dict(項目=f"每人不一致率 P{p}", 值=float(np.percentile(per_person, p))))
    pd.DataFrame(pcount + conc).to_csv(os.path.join(out_mid, "genotype_concordance.csv"), index=False, encoding="utf-8")
    recs, rep = match_scores(ctx, sel, sites, log)
    scores = [d["pgs_id"] for d in rep if d.get("status") == "ok"]
    for d in rep:
        if d.get("status") != "ok":
            continue
        r = recs[d["pgs_id"]]
        keep = ~np.isin(r["site"], drop_sites)
        d["n_dropped_all_missing"] = int((~keep).sum())
        d["n_usable"] = int(keep.sum())
        d["wprop_usable"] = float(np.abs(r["w"][keep]).sum() / d["sum_abs_w"]) if d["sum_abs_w"] > 0 else np.nan
    sc = {c: score_chip(G[c], recs, scores, f"effA1_{c}", drop_sites) for c in CHIPS}
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = {"TWB1_ID": pa.array(id1.astype(str)), "TWB2_ID": pa.array(id2.astype(str))}
    for k, pgs in enumerate(scores):
        for c in CHIPS:
            cols[f"{pgs}__{c}"] = pa.array(sc[c][:, k])
    pq.write_table(pa.table(cols), os.path.join(out_der, "dualchip_scores.parquet"))
    summ, dens = summarize(scores, sc["TWB1"], sc["TWB2"], recs, rep, rng)
    repdf = pd.DataFrame(rep)
    summ = repdf.merge(summ.drop(columns=["trait", "category", "n_usable", "wprop_usable"], errors="ignore"),
                       on="pgs_id", how="left")
    summ.loc[summ["status_x"] != "ok", "status_y"] = summ.loc[summ["status_x"] != "ok", "status_x"]
    summ = summ.drop(columns=["status_x"]).rename(columns={"status_y": "status"})
    summ.to_csv(os.path.join(out_mid, "score_summary.csv"), index=False, encoding="utf-8")
    dens.to_csv(os.path.join(out_mid, "score_pair_density.csv"), index=False, encoding="utf-8")
    det, chk_sum, nbad, maxdiff = independent_check(
        ctx, gp, sites, {"TWB1": ix1, "TWB2": ix2}, {c: len(fam[c]) for c in CHIPS}, G, recs, scores, sc, rng, log)
    det.to_csv(os.path.join(out_mid, "check_detail.csv"), index=False, encoding="utf-8")
    chk_sum.to_csv(os.path.join(out_mid, "check_summary.csv"), index=False, encoding="utf-8")
    L = [f"# 同人雙晶片比較(10.8)計分執行紀錄", "",
         f"- 時間 {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')};耗時 {(time.time() - t0) / 60:.1f} 分;指令 `{' '.join(sys.argv)}`",
         f"- Python {platform.python_version()};numpy {np.__version__};pandas {pd.__version__};種子 {SEED}",
         f"- 分數 {len(sel)} 個,可計分 {len(scores)} 個;共同位點 {len(sites):,};對象 {mask_n(len(ix1))} 人",
         f"- 獨立檢核不一致合計 {nbad};虛擬分數最大差 {maxdiff:.2e}", "", "## 輸入檔", ""]
    for c in CHIPS:
        for ext in (".bed", ".bim", ".fam"):
            st = os.stat(gp[c] + ext)
            L.append(f"- {os.path.basename(gp[c] + ext)}:{st.st_size} bytes;修改 "
                     f"{dt.datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M')}")
    L.append("- 官方 md5 檔:" + "; ".join(open(gp[c] + ".md5").read().replace("\n", " ") for c in CHIPS
                                         if os.path.exists(gp[c] + ".md5")))
    with open(os.path.join(out_mid, "dualchip_run_log.md"), "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n\n")
    log(f"[dualchip] 完成,{(time.time() - t0) / 60:.1f} 分")
    return dict(sites=sites, scores=scores, sc=sc, G=G, ids=(ix1, ix2), recs=recs, nbad=nbad, maxdiff=maxdiff,
                drop_sites=drop_sites)


if __name__ == "__main__":
    main()
