#!/usr/bin/env python3
"""位點比對與等位基因對齊(工作包步驟 2–3;分析計畫 6.2、6.3、10.2 iv、10.3)。

比對(對每個晶片的 bim 各做一次):
1. 以 (hm_chr, hm_pos) 找出插補檔同位置的所有列(候選)。
2. 候選列的 {A1, A2} 與計分檔的 {effect, other} 比對,不論次序:
   - 直接相符 → 依 effect allele 是 A1 或 A2 決定方向;
   - 否則,若為非股向不明的 SNV(兩個等位基因都是單一 A/C/G/T),取互補後相符 → 計為「取互補」;
   - 股向不明 SNV(A/T、C/G)只做字面比對,不取互補;indel 不取互補。
   bim 的 A1 意義(次要等位基因或 ALT)完全不用,方向只由等位基因字面決定。
3. 剔除原因(逐列,依序判定,一列只記一個原因):
   前置(scorefile.py):weight_na → no_hm → nonauto → no_oa;
   本晶片:pos_absent(位置不存在)→ allele_mismatch(等位基因不符)→ dup_multi(同位置多個候選都相符,
   或計分檔多列對到插補檔同一列,即重複/多等位,只保留能唯一比對者);
   進入集合的條件:ambiguous(股向不明,主分析剔除)→ other_unmatched(另一晶片未比對到)→ info_low(INFO < 0.8)。
4. 原子(互斥;位點集合 = 原子的聯集,見 sc_paths.SETS)。
"""
import os

import numpy as np
import pandas as pd

from sc_paths import INFO_HI, INFO_LO, INFO_MAIN

COMP = str.maketrans("ACGT", "TGCA")
KEYMUL = 1_000_000_000

REASONS_PRE = ["weight_na", "no_hm", "nonauto", "no_oa", "oa_inf_pos_absent", "oa_inf_ea_not_in_bim",
               "oa_inf_multi", "oa_inf_disagree"]
REASONS_CHIP = ["pos_absent", "allele_mismatch", "dup_multi"]
REASONS_SET = ["ambiguous", "other_unmatched", "info_low"]
REASON_ZH = {
    "weight_na": "權重缺失或無法取對數", "no_hm": "無調和座標(hm_chr/hm_pos 缺)", "nonauto": "非體染色體",
    "no_oa": "缺 effect allele(無法比對)",
    "oa_inf_pos_absent": "缺 other allele,且位置不在兩晶片 bim(至少一晶片不存在)",
    "oa_inf_ea_not_in_bim": "缺 other allele,且 effect allele 不在 bim 的兩個等位基因中",
    "oa_inf_multi": "缺 other allele,且 bim 同位置有多列含 effect allele(無法唯一推得)",
    "oa_inf_disagree": "缺 other allele,且兩晶片推得的 other allele 不同", "pos_absent": "位置不存在", "allele_mismatch": "等位基因不符",
    "dup_multi": "重複/多等位(無法唯一比對)", "ambiguous": "股向不明", "other_unmatched": "另一晶片未比對到",
    "info_low": "INFO 不足(<0.8)",
}


def keys(chr_, pos):
    return np.asarray(chr_, dtype=np.int64) * KEYMUL + np.asarray(pos, dtype=np.int64)


def load_chip_variants(prefix, want_keys, log=print, chunk=2_000_000):
    """逐塊讀 bim 與 infoscore(兩檔逐列對齊並核對),只保留 (chr,pos) 在 want_keys 中的列。
    回傳 (DataFrame[row, chr, pos, a1, a2, info, key], 統計 dict)。"""
    want = np.unique(np.asarray(want_keys, dtype=np.int64))
    bim_it = pd.read_csv(prefix + ".bim", sep="\t", header=None, usecols=[0, 1, 3, 4, 5],
                         names=["chr", "id", "pos", "a1", "a2"],
                         dtype={"chr": str, "id": str, "pos": np.int64, "a1": str, "a2": str},
                         chunksize=chunk, engine="c", keep_default_na=False)
    info_it = pd.read_csv(prefix + ".infoscore.txt", sep="\t", header=None, skiprows=1, usecols=[0, 1, 2, 3, 4, 5],
                          names=["chr", "pos", "id", "ref", "alt", "info"],
                          dtype={"chr": str, "pos": np.int64, "id": str, "ref": str, "alt": str, "info": np.float64},
                          chunksize=chunk, engine="c", keep_default_na=False)
    parts = []
    st = dict(n_bim=0, n_info=0, mis_chr_pos=0, mis_id=0, mis_alleles=0, a1_is_alt=0, a1_is_ref=0, n_keep=0,
              nonauto=0, dup_pos_rows=0)
    row0 = 0
    prev_key_tail = None
    allk = []
    for b in bim_it:
        try:
            inf = next(info_it)
        except StopIteration:
            raise RuntimeError("infoscore 列數少於 bim")
        if len(inf) != len(b):
            raise RuntimeError("bim 與 infoscore 分塊列數不同(列數不一致)")
        st["n_bim"] += len(b)
        st["n_info"] += len(inf)
        ichr = inf["chr"].str.replace("chr", "", regex=False)
        st["mis_chr_pos"] += int(((ichr.values != b["chr"].values) | (inf["pos"].values != b["pos"].values)).sum())
        st["mis_id"] += int((inf["id"].values != b["id"].values).sum())
        alt_a1 = (inf["alt"].values == b["a1"].values) & (inf["ref"].values == b["a2"].values)
        ref_a1 = (inf["ref"].values == b["a1"].values) & (inf["alt"].values == b["a2"].values)
        st["a1_is_alt"] += int(alt_a1.sum())
        st["a1_is_ref"] += int((ref_a1 & ~alt_a1).sum())
        st["mis_alleles"] += int((~(alt_a1 | ref_a1)).sum())
        chrn = pd.to_numeric(b["chr"], errors="coerce")
        st["nonauto"] += int((~chrn.between(1, 22)).sum())
        k = keys(chrn.fillna(0).astype(np.int64).values, b["pos"].values)
        allk.append(k)
        sel = np.isin(k, want)
        if sel.any():
            p = pd.DataFrame({"row": np.arange(row0, row0 + len(b), dtype=np.int64)[sel],
                              "chr": chrn.values[sel].astype(np.int8), "pos": b["pos"].values[sel],
                              "a1": b["a1"].values[sel], "a2": b["a2"].values[sel],
                              "info": inf["info"].values[sel], "key": k[sel]})
            parts.append(p)
        row0 += len(b)
    try:
        next(info_it)
        raise RuntimeError("infoscore 列數多於 bim")
    except StopIteration:
        pass
    allk = np.concatenate(allk)
    st["dup_pos_rows"] = int(len(allk) - len(np.unique(allk)))
    del allk
    if st["mis_chr_pos"] or st["mis_id"] or st["mis_alleles"]:
        raise RuntimeError(f"bim 與 infoscore 未逐列對齊:{st}")
    cv = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["row", "chr", "pos", "a1", "a2", "info", "key"])
    cv["a1"] = cv["a1"].astype(str).str.upper().astype("string[pyarrow]")
    cv["a2"] = cv["a2"].astype(str).str.upper().astype("string[pyarrow]")
    st["n_keep"] = len(cv)
    log(f"  {os.path.basename(prefix)}: bim {st['n_bim']:,} 列(與 infoscore 逐列一致);保留 {len(cv):,} 列")
    return cv, st


def _comp(s):
    return s.astype(str).str.translate(COMP)


def snv_flags(ea, oa):
    ea = ea.astype(str)
    oa = oa.astype(str)
    acgt = ea.str.fullmatch("[ACGT]") & oa.str.fullmatch("[ACGT]")
    pair = ea + oa
    amb = acgt & pair.isin(["AT", "TA", "CG", "GC"])
    return acgt.to_numpy(), amb.to_numpy()


def match_chip(sdf, cv):
    """sdf:scorefile.parse 的輸出(加上 snv、amb 欄);cv:load_chip_variants 的輸出。
    回傳 dict of arrays(長度 = 計分檔列數):reason, row, effA1, flip, info。"""
    n = len(sdf)
    reason = sdf["pre"].to_numpy().astype(object).copy()
    row = np.full(n, -1, dtype=np.int64)
    effA1 = np.zeros(n, dtype=bool)
    flip = np.zeros(n, dtype=bool)
    info = np.full(n, np.nan)
    ok = reason == ""
    idx = np.nonzero(ok)[0]
    q = pd.DataFrame({"sidx": idx, "key": keys(sdf["chr"].values[idx], sdf["pos"].values[idx])})
    pairs = q.merge(cv[["key", "row", "a1", "a2", "info"]], on="key", how="inner")
    has_pos = np.zeros(n, dtype=bool)
    has_pos[pairs["sidx"].values] = True
    reason[ok & ~has_pos] = "pos_absent"
    if len(pairs):
        ea = sdf["ea"].astype(str).values[pairs["sidx"].values]
        oa = sdf["oa"].astype(str).values[pairs["sidx"].values]
        snv = sdf["snv"].values[pairs["sidx"].values]
        amb = sdf["amb"].values[pairs["sidx"].values]
        a1 = pairs["a1"].astype(str).values
        a2 = pairs["a2"].astype(str).values
        cea = pd.Series(ea).str.translate(COMP).values
        coa = pd.Series(oa).str.translate(COMP).values
        can_flip = snv & ~amb
        d1 = (ea == a1) & (oa == a2)
        d2 = (ea == a2) & (oa == a1)
        f1 = can_flip & (cea == a1) & (coa == a2) & ~(d1 | d2)
        f2 = can_flip & (cea == a2) & (coa == a1) & ~(d1 | d2)
        ntype = d1.astype(int) + d2 + f1 + f2
        pairs = pairs.assign(ntype=ntype, effA1=(d1 | f1), flip=(f1 | f2))
        # 每列的相符候選數(ntype>1 視為無法唯一)
        nm = pairs.groupby("sidx")["ntype"].sum()
        nm_arr = np.zeros(n, dtype=np.int64)
        nm_arr[nm.index.values] = nm.values
        reason[ok & has_pos & (nm_arr == 0)] = "allele_mismatch"
        reason[ok & has_pos & (nm_arr > 1)] = "dup_multi"
        uniq = ok & has_pos & (nm_arr == 1)
        good = pairs[(pairs["ntype"] == 1) & uniq[pairs["sidx"].values]]
        # 計分檔多列對到同一插補列 → 都不唯一
        dup_rows = good["row"].duplicated(keep=False).values
        bad = good["sidx"].values[dup_rows]
        reason[bad] = "dup_multi"
        good = good[~dup_rows]
        si = good["sidx"].values
        row[si] = good["row"].values
        effA1[si] = good["effA1"].values
        flip[si] = good["flip"].values
        info[si] = good["info"].values
        reason[si] = "matched"
    return dict(reason=reason, row=row, effA1=effA1, flip=flip, info=info)


def infer_other_allele(sdf, cvs, chips):
    """計畫 6.2 第 3 點(2026-12-08 更改後):other allele 缺失且無可用 hm_inferOtherAllele 的位點
    (scorefile 給 pre == "no_oa" 且 effect allele 非空)——
      對每個晶片:同位置 bim 列中,恰有一列的 A1 或 A2 與 effect allele 字面相同(不取互補,且 A1≠A2)
      → 該列的另一個等位基因為此晶片推得的 other allele;
      兩晶片都推得且相同 → 作為 other allele(進入所有位點集合的判定);
      否則剔除,原因依序:oa_inf_pos_absent(任一晶片無此位置)→ oa_inf_ea_not_in_bim → oa_inf_multi → oa_inf_disagree。
      S_chipmax 只要求本晶片自己的 bim 可推得(oa_{chip})。
    就地修改 sdf:pre、oa、snv、amb、oa_inferred;另加每晶片的 pre_{c}、oa_{c}、snv_{c}、amb_{c}。"""
    n = len(sdf)
    cand = (sdf["pre"].values == "no_oa") & (sdf["ea"].astype(str).values != "")
    idx = np.nonzero(cand)[0]
    ea = sdf["ea"].astype(str).values[idx]
    k = keys(sdf["chr"].values[idx], sdf["pos"].values[idx])
    per = {}
    for c in chips:
        q = pd.DataFrame({"i": np.arange(len(idx)), "key": k, "ea": ea}).merge(
            cvs[c][["key", "a1", "a2"]], on="key", how="left")
        has = q["a1"].notna().values
        a1 = q["a1"].astype(str).values
        a2 = q["a2"].astype(str).values
        h1 = has & (q["ea"].values == a1) & (a1 != a2)
        h2 = has & (q["ea"].values == a2) & (a1 != a2)
        hit = h1 | h2
        other = np.where(h1, a2, np.where(h2, a1, ""))
        npos = pd.Series(has).groupby(q["i"].values).sum().reindex(range(len(idx)), fill_value=0).values
        nhit = pd.Series(hit).groupby(q["i"].values).sum().reindex(range(len(idx)), fill_value=0).values
        oa_c = np.full(len(idx), "", dtype=object)
        sel = hit & (nhit[q["i"].values] == 1)
        oa_c[q["i"].values[sel]] = other[sel]
        st = np.where(npos == 0, "pos_absent", np.where(nhit == 0, "ea_not_in_bim", np.where(nhit > 1, "multi", "ok")))
        per[c] = (oa_c, st)
    s1, s2 = per[chips[0]][1], per[chips[1]][1]
    o1, o2 = per[chips[0]][0], per[chips[1]][0]
    g = np.where((s1 == "pos_absent") | (s2 == "pos_absent"), "oa_inf_pos_absent",
                 np.where((s1 == "ea_not_in_bim") | (s2 == "ea_not_in_bim"), "oa_inf_ea_not_in_bim",
                          np.where((s1 == "multi") | (s2 == "multi"), "oa_inf_multi",
                                   np.where(o1 != o2, "oa_inf_disagree", ""))))
    pre = sdf["pre"].values.astype(object).copy()
    oa = sdf["oa"].astype(str).values.astype(object).copy()
    oa = np.where(oa == "<NA>", "", oa)
    inferred = np.zeros(n, dtype=bool)
    pre[idx] = g
    okg = g == ""
    oa[idx[okg]] = o1[okg]
    inferred[idx[okg]] = True
    sdf["pre"] = pre
    sdf["oa"] = pd.Series(oa).astype("string[pyarrow]").values
    sdf["oa_inferred"] = inferred
    snv, amb = snv_flags(sdf["ea"], sdf["oa"])
    sdf["snv"], sdf["amb"] = snv, amb
    for c in chips:
        oa_c_full = oa.copy()
        pre_c = pre.copy()
        inf_c = np.zeros(n, dtype=bool)
        oc, st = per[c]
        chip_only = (g != "") & (st == "ok")
        oa_c_full[idx[chip_only]] = oc[chip_only]
        pre_c[idx[chip_only]] = ""
        inf_c[idx[chip_only]] = True
        sdf[f"pre_{c}"] = pre_c
        sdf[f"oa_{c}"] = pd.Series(oa_c_full).astype("string[pyarrow]").values
        sdf[f"oa_chiponly_{c}"] = inf_c
        sn, am = snv_flags(sdf["ea"], sdf[f"oa_{c}"])
        sdf[f"snv_{c}"], sdf[f"amb_{c}"] = sn, am
    return sdf


def chip_view(sdf, c):
    """match_chip 用的單晶片視圖:pre/oa/snv/amb 換成該晶片的版本(含只在本晶片推得的 other allele)。"""
    v = sdf[["chr", "pos", "ea"]].copy()
    v["pre"] = sdf[f"pre_{c}"].values
    v["oa"] = sdf[f"oa_{c}"].values
    v["snv"] = sdf[f"snv_{c}"].values
    v["amb"] = sdf[f"amb_{c}"].values
    return v


def assign_atoms(sdf, m, chips):
    """m[chip] = match_chip 的輸出。回傳 DataFrame(每列一個計分檔位點)含各晶片的原子與未進入 S 的原因。"""
    c1, c2 = chips
    out = pd.DataFrame({"chr": sdf["chr"].values, "pos": sdf["pos"].values, "ea": sdf["ea"].values,
                        "oa": sdf["oa"].values, "w": sdf["w"].values, "amb": sdf["amb"].values,
                        "snv": sdf["snv"].values, "pre": sdf["pre"].values,
                        "oa_inferred": sdf["oa_inferred"].values})
    for c in chips:
        out[f"oa_chiponly_{c}"] = sdf[f"oa_chiponly_{c}"].values
        out[f"amb_{c}"] = sdf[f"amb_{c}"].values
    for c in chips:
        for k in ("reason", "row", "effA1", "flip", "info"):
            out[f"{k}_{c}"] = m[c][k]
    gok = out["pre"].values == ""          # other allele 兩晶片共同成立(或原本就有)
    both = (out[f"reason_{c1}"] == "matched") & (out[f"reason_{c2}"] == "matched") & gok
    minfo = np.fmin(out[f"info_{c1}"].values, out[f"info_{c2}"].values)
    minfo = np.where(both, minfo, np.nan)
    amb = out["amb"].values
    for c, o in ((c1, c2), (c2, c1)):
        mc = (out[f"reason_{c}"] == "matched").values
        ic = out[f"info_{c}"].values
        atom = np.full(len(out), "", dtype=object)
        A = both.values & ~amb & (minfo >= INFO_HI)
        B = both.values & ~amb & (minfo >= INFO_MAIN) & (minfo < INFO_HI)
        C = both.values & ~amb & (minfo >= INFO_LO) & (minfo < INFO_MAIN)
        C1 = C & (ic >= INFO_MAIN)
        C2 = C & ~(ic >= INFO_MAIN)
        D = both.values & amb & (minfo >= INFO_MAIN)
        amb_c = sdf[f"amb_{c}"].values
        E = mc & ~amb_c & (ic >= INFO_MAIN) & ~(A | B | C1)
        for name, msk in (("A", A), ("B", B), ("C1", C1), ("C2", C2), ("D", D), ("E", E)):
            assert not (atom[msk] != "").any(), "原子重疊"
            atom[msk] = name
        out[f"atom_{c}"] = atom
        # 未進入 S 的原因(依序)
        r = out[f"reason_{c}"].values.astype(object).copy()
        r[~gok] = out["pre"].values[~gok]        # 全域前置原因(含推不出共同 other allele)優先
        mo = (out[f"reason_{o}"] == "matched").values
        sub = (r == "matched")
        r[sub & amb] = "ambiguous"
        r[sub & ~amb & ~mo] = "other_unmatched"
        r[sub & ~amb & mo & ~(minfo >= INFO_MAIN)] = "info_low"
        r[sub & ~amb & mo & (minfo >= INFO_MAIN)] = "inS"
        out[f"whyS_{c}"] = r
        assert ((r == "inS") == np.isin(atom, ["A", "B"])).all()
    out["minfo"] = minfo
    return out
