#!/usr/bin/env python3
"""第 10 節敏感度分析的變體定義與資料建立(10.1–10.4、10.6、10.7)。

每個變體只改「一件事」,其餘與主分析相同,並重用 engine.Engine:
  10.1  nopc(共變項不含 PC)、pc20(PC1–PC20)
  10.2  (i) twb1 / twb2;(ii) early_twb1 / early_twb2(2008–2017 收案者);(iii) twb2_early / twb2_late;
        (iv) chipmax(位點集合 S_chipmax);(v) chipstd(PRS 在晶片內標準化)
        (i)–(iii) 是限定樣本後的全體與子群結果;兩組之間的差由 sensitivity_summary.py 以成對重抽計算
  10.3  info03 / info09(位點集合 S_info03 / S_info09)、amb(S_amb;前提:prop_flip_nonamb < 0.1%)
  10.4  rint(數量性狀性別內秩轉常態)、excl_sr(數量性狀排除自述有對應疾病者)、
        labdef(二元性狀只用檢驗值定義:t2d_lab / htn_lab / hchol_lab)、obesity30(肥胖改 BMI ≥ 30)
  10.6  norelate(不去親緣母群;依親屬群集分折、依群集重抽)、with_wgs(定序者加回;折別以 SEED+2 另抽)
  10.7  fold_alt(fold5_alt 重做交叉擬合;比較 E2、E4)、boot2000(先導性狀:1,000 對 2,000 次重抽)
  main  主設定(一致性檢查:點估計須與主分析相同)
PRS 標準化一律用分析母群的平均與標準差(chipstd 例外:分析母群內各晶片各自);PC1 四分位等切點沿用分析母群。
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

import an_lib as L

EXCL_SR = {"tc": "sr_hl", "tg": "sr_hl", "hdl": "sr_hl", "ldl": "sr_hl", "sbp": "sr_ht", "dbp": "sr_ht",
           "hba1c": "sr_dm", "ua": "sr_gout"}
LABDEF = {"t2d": "t2d_lab", "htn": "htn_lab", "hchol": "hchol_lab"}
AMB_MAX_FLIP = 0.001
KIN_MIN_COVERAGE = 0.95      # 10.6(i) 群集分折/重抽的涵蓋率門檻(事後明訂;見 build 內註解)
PILOT = ("height", "bmi", "ldl")

VARIANTS = {
    "main":       dict(sec="主設定(一致性檢查)"),
    "nopc":       dict(sec="10.1", npc=0, desc="共變項不含 PC"),
    "pc20":       dict(sec="10.1", npc=20, desc="共變項含 PC1–PC20"),
    "twb1":       dict(sec="10.2(i)", restrict=("chip", "TWB1", None), pair="twb1-twb2", desc="只含 TWB1 樣本"),
    "twb2":       dict(sec="10.2(i)", restrict=("chip", "TWB2", None), pair="twb1-twb2", desc="只含 TWB2 樣本"),
    "early_twb1": dict(sec="10.2(ii)", restrict=("chip", "TWB1", "early"), pair="early_twb1-early_twb2", desc="2008–2017 收案的 TWB1"),
    "early_twb2": dict(sec="10.2(ii)", restrict=("chip", "TWB2", "early"), pair="early_twb1-early_twb2", desc="2008–2017 收案的 TWB2"),
    "twb2_early": dict(sec="10.2(iii)", restrict=("chip", "TWB2", "early"), pair="twb2_early-twb2_late", desc="TWB2,2008–2017 收案"),
    "twb2_late":  dict(sec="10.2(iii)", restrict=("chip", "TWB2", "late"), pair="twb2_early-twb2_late", desc="TWB2,2018–2021 收案"),
    "chipmax":    dict(sec="10.2(iv)", variant_set="S_chipmax", desc="位點集合 S_chipmax(各晶片自己的最大集合)"),
    "chipstd":    dict(sec="10.2(v)", std="chip", desc="PRS 在晶片內標準化"),
    "info03":     dict(sec="10.3", variant_set="S_info03", desc="INFO 門檻 0.3"),
    "info09":     dict(sec="10.3", variant_set="S_info09", desc="INFO 門檻 0.9"),
    "amb":        dict(sec="10.3", variant_set="S_amb", desc="保留股向不明位點(前提:需取互補者 < 0.1%)"),
    "rint":       dict(sec="10.4", pheno="rint", only="quant", desc="數量性狀改性別內秩轉常態"),
    "excl_sr":    dict(sec="10.4", pheno="excl_sr", desc="數量性狀排除自述有對應疾病者"),
    "labdef":     dict(sec="10.4", pheno="labdef", desc="二元性狀只用檢驗值定義"),
    "obesity30":  dict(sec="10.4", pheno="obesity30", desc="肥胖改 BMI ≥ 30"),
    "norelate":   dict(sec="10.6(i)", pop="in_pop_norelate", cluster=True, desc="不去親緣;依親屬群集分折與重抽"),
    "with_wgs":   dict(sec="10.6(ii)", pop="in_pop_with_wgs", refold=L.C.SEED + 2, desc="定序者加回;折別以 SEED+2 另抽"),
    "fold_alt":   dict(sec="10.7", fold="fold5_alt", desc="另一組 5 折(種子 20261208)"),
    "boot2000":   dict(sec="10.7", nboot=2000, only_traits=PILOT, desc="主設定,重抽 2,000 次(先導性狀)"),
}


def applicable(variant, trait, score=None):
    """回傳 (是否適用, 不適用的原因)。"""
    v = VARIANTS[variant]
    tt = L.trait_type(trait)
    if v.get("only") and v["only"] != tt:
        return False, f"只適用於{'數量' if v['only'] == 'quant' else '二元'}性狀"
    if v.get("only_traits") and trait not in v["only_traits"]:
        return False, "只對先導性狀執行"
    ph = v.get("pheno")
    if ph == "excl_sr" and trait not in EXCL_SR:
        return False, "此性狀沒有對應的自述疾病(計畫 10.4 未列)"
    if ph == "labdef" and trait not in LABDEF:
        return False, "痛風只有自述定義;低 eGFR 與肥胖本來就只用檢驗值" if tt == "binary" else "只適用於二元性狀"
    if ph == "obesity30" and trait != "obesity":
        return False, "只適用於肥胖"
    if variant == "amb" and score is not None:
        ok, why = amb_ok(score)
        if not ok:
            return False, why
    return True, ""


def match_report():
    for tag in ("all", "pilot"):
        p = os.path.join(L.C.MID, "scoring", tag, "match_report.csv")
        if os.path.exists(p):
            m = pd.read_csv(p)
            if len(m):
                yield tag, m


def amb_ok(score):
    """10.3 前提:非股向不明位點中需取互補者的比例 < 0.1%(兩晶片皆須成立)。"""
    for tag, m in match_report():
        r = m[m.pgs_id == score]
        if len(r):
            mx = float(r.prop_flip_nonamb.max())
            if mx < AMB_MAX_FLIP:
                return True, f"prop_flip_nonamb 最大 {mx:.5f}({tag})"
            return False, f"前提不成立:prop_flip_nonamb 最大 {mx:.5f} ≥ 0.001({tag}),不執行"
    return False, "找不到比對報告,無法判斷前提"


# ------------------------------------------------------------------ 折別
def strat_folds(keys, order_ids, rng, k=5):
    """與 04_phenotype/01_build_analysis_table.py 相同的分層抽法:依 ID 排序後,在每層內隨機排列、循環指派。
    keys: 每個單位的分層鍵;order_ids: 排序用 ID。回傳 1..k。"""
    o = np.argsort(order_ids, kind="mergesort")
    keys = np.asarray(keys)[o]
    out_sorted = np.full(len(keys), -1)
    off = 0
    for key in sorted(set(keys)):
        idx = np.flatnonzero(keys == key)
        perm = rng.permutation(len(idx))
        out_sorted[idx[perm]] = (np.arange(len(idx)) + off) % k + 1
        off = (off + len(idx)) % k
    out = np.empty(len(keys), dtype=int)
    out[o] = out_sorted
    return out


def relative_clusters(base, return_steps=False):
    """10.6(i):以先前專案的親屬配對檔把親屬連成群集(連通分量)。回傳 (每列的群集代碼, 彙總資訊)。
    配對檔的 (arr, row) 對應到該晶片插補檔 fam 的第 row 列;雙晶片者的 TWB2 編號換成其 TWB1 編號(與 geno_id 一致)。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    import sys
    sys.path.insert(0, os.path.join(L.CODE, "04_phenotype"))
    from p0_lib import GENO_FILES
    rp = pd.read_parquet(L.C.PRIOR_REL_PAIRS)
    fam = {k: pd.read_csv(GENO_FILES[f"{k}_fam"], sep=r"\s+", header=None, usecols=[1], dtype=str)[1].values
           for k in ("TWB1", "TWB2")}
    li = pd.read_csv(os.path.join(L.C.PHENO_NEW, "lab_info.csv"), dtype=str, encoding="utf-8-sig",
                     usecols=["FOLLOW", "TWB1_ID", "TWB2_ID"])
    li = li[li.FOLLOW == "Baseline"].dropna(subset=["TWB1_ID", "TWB2_ID"])
    t2_to_t1 = dict(zip(li.TWB2_ID.str.strip(), li.TWB1_ID.str.strip()))

    def ids(arr, row):
        out = np.empty(len(arr), dtype=object)
        for k in ("TWB1", "TWB2"):
            m = (arr == k).values
            v = fam[k][row.values[m]]
            if k == "TWB2":
                v = np.array([t2_to_t1.get(x, x) for x in v], dtype=object)
            out[m] = v
        return out
    a = ids(rp.arr_i, rp.row_i)
    b = ids(rp.arr_j, rp.row_j)
    n_t2 = int((rp.arr_i == "TWB2").sum() + (rp.arr_j == "TWB2").sum())
    raw2 = np.concatenate([fam["TWB2"][rp.row_i.values[(rp.arr_i == "TWB2").values]],
                           fam["TWB2"][rp.row_j.values[(rp.arr_j == "TWB2").values]]])
    n_t2_trans = int(sum(x in t2_to_t1 for x in raw2))
    gid = base.geno_id.values
    pos = pd.Series(np.arange(len(gid)), index=gid)
    ia = pos.reindex(a).values
    ib = pos.reindex(b).values
    ok = np.isfinite(ia) & np.isfinite(ib) & (ia != ib)
    n = len(gid)
    g = coo_matrix((np.ones(ok.sum()), (ia[ok].astype(int), ib[ok].astype(int))), shape=(n, n))
    ncomp, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab)
    unrelated_flag = base.in_unrelated.astype(bool).values if "in_unrelated" in base else None
    info = dict(n_pairs_file=int(len(rp)), n_pairs_both_in_pop=int(ok.sum()),
                n_self_pairs_dropped=int((np.isfinite(ia) & (ia == ib)).sum()),
                n_pop=int(n), n_clusters=int(ncomp), n_in_multi_clusters=int((sizes[lab] > 1).sum()),
                max_cluster_size=int(sizes.max()))
    if unrelated_flag is not None:
        rel = ~unrelated_flag
        info["n_official_related"] = int(rel.sum())
        info["n_official_related_in_pairs"] = int((rel & (sizes[lab] > 1)).sum())
        info["coverage_official_related"] = float(info["n_official_related_in_pairs"] / max(1, rel.sum()))
    if return_steps:
        ends = np.concatenate([a, b])
        steps = [("1 配對檔列數(每列兩端)", int(len(rp))),
                 ("2 兩端以 (晶片, fam 列號) 對到插補檔 IID 的端點數", int(len(ends))),
                 ("3 其中屬 TWB2 晶片的端點數", n_t2),
                 ("4 TWB2 端點中屬雙晶片者、換成其 TWB1 編號的端點數", n_t2_trans),
                 ("5 兩端都在不去親緣母群的配對數", int((np.isfinite(ia) & np.isfinite(ib)).sum())),
                 ("6 其中同一人(換編號後)的配對,剔除", info["n_self_pairs_dropped"]),
                 ("7 用來連群集的配對數", int(ok.sum())),
                 ("8 只有一端在母群的配對數(另一端已被其他步驟排除)", int((np.isfinite(ia) ^ np.isfinite(ib)).sum())),
                 ("9 兩端都不在母群的配對數", int((~np.isfinite(ia) & ~np.isfinite(ib)).sum()))]
        return lab, info, steps
    return lab, info


# ------------------------------------------------------------------ 資料
def build(variant, trait, score, synthetic=False):
    """回傳 (d, info, wfun):引擎資料、說明、bootstrap 權重函式(None = 個人層級重抽)。"""
    v = VARIANTS[variant]
    tt = L.trait_type(trait)
    pop = v.get("pop", "in_analysis_pop")
    ycol = trait
    ph = v.get("pheno")
    if ph == "labdef":
        ycol = LABDEF[trait]
    if ph == "obesity30":
        ycol = "obesity30"
    extra = ["enroll_year", "in_analysis_pop", "fold5_alt", "in_unrelated", "sex"]
    if ph == "excl_sr":
        extra.append(EXCL_SR[trait])
    base = L.read_base([ycol], pop=pop, extra=extra)
    info = dict(variant=variant, sec=v["sec"], desc=v.get("desc", ""), pop=pop, y_column=ycol)
    # ---- 分數與標準化(一律以分析母群為準)
    vs = v.get("variant_set", "S")
    score_s = L.load_score(score, variant_set=vs, synthetic=synthetic)
    info["score_source"] = dict(L.LAST_SCORE_SOURCE) if not synthetic else "合成"
    info["variant_set"] = vs
    ap = base.in_analysis_pop.astype(bool).values
    raw = score_s.reindex(base.geno_id.values).values.astype(float)
    if v.get("std") == "chip":
        z = np.full(len(raw), np.nan)
        for ch in ("TWB1", "TWB2"):
            m = base.chip.astype(str).values == ch
            ref = raw[m & ap]
            z[m] = (raw[m] - ref.mean()) / ref.std(ddof=1)
            info[f"std_{ch}"] = "分析母群內該晶片的平均與標準差"
    else:
        ref = raw[ap]
        if not np.isfinite(ref).all():
            raise ValueError("分析母群中有人沒有分數")
        z = (raw - ref.mean()) / ref.std(ddof=1)
    # ---- 性狀
    y = base[ycol].astype(float).values.copy()
    keep_extra = np.ones(len(base), bool)
    if ph == "rint":
        sx = base.sex.astype(float).values
        for s_ in (1.0, 2.0):
            m = (sx == s_) & np.isfinite(y) & ap
            r = rankdata(y[m], method="average")
            y[m] = norm.ppf((r - 0.5) / m.sum())
        y[~ap] = np.nan
        info["rint"] = "分析母群中性狀可判定者,性別內平均秩 r → Φ⁻¹((r − 0.5)/n_性別)"
    if ph == "excl_sr":
        sr = base[EXCL_SR[trait]].astype(float).values
        keep_extra &= ~(sr == 1)
        info["excluded_selfreport"] = EXCL_SR[trait]
    # ---- 樣本限定(10.2)
    rs = v.get("restrict")
    if rs:
        col, val, per = rs
        keep_extra &= base[col].astype(str).values == val
        yr = base.enroll_year.astype(float).values
        if per == "early":
            keep_extra &= yr <= 2017
        elif per == "late":
            keep_extra &= yr >= 2018
    # ---- 折別
    fold = None
    wfun = None
    if v.get("fold"):
        fold = base[v["fold"]].astype(float).values
    if v.get("refold"):
        strat = (base.chip.astype(str) + "|" + base.sex_lab.astype(str) + "|" + base.age_grp.astype(str)).values
        fold = strat_folds(strat, base.geno_id.values, np.random.default_rng(v["refold"])).astype(float)
        info["fold"] = f"晶片 × 性別 × 年齡層分層、種子 {v['refold']},對整個母群重新抽 5 折"
    kin_fallback = False
    if v.get("cluster"):
        lab, cinfo = relative_clusters(base)
        info["clusters"] = cinfo
        # 備援規則(事後明訂的實作約定,Codex 第二次審查 5b):官方 kinship 列為親屬者中出現在配對檔的比例
        # ≥ KIN_MIN_COVERAGE 才用群集分折與群集重抽;否則依計畫 10.6(i) 只報 E1、E3,並標示 CI 未處理親緣
        cov = cinfo.get("coverage_official_related", 0.0)
        info["kin_rule"] = f"涵蓋率 {cov:.4f};門檻 {KIN_MIN_COVERAGE}"
        if cov < KIN_MIN_COVERAGE:
            kin_fallback = True
            info["kin_fallback"] = True
            strat_i = (base.chip.astype(str) + "|" + base.sex_lab.astype(str) + "|" + base.age_grp.astype(str)).values
            fold = strat_folds(strat_i, base.geno_id.values, np.random.default_rng(L.C.SEED + 3)).astype(float)
            info["fold"] = "備援:個人層級分層 5 折(種子 SEED+3);只報 E1、E3;CI 未處理親緣"
    if v.get("cluster") and not kin_fallback:
        # 群集的分層鍵 = 群集內 geno_id 最小者的 晶片 × 性別 × 年齡層
        strat = (base.chip.astype(str) + "|" + base.sex_lab.astype(str) + "|" + base.age_grp.astype(str)).values
        gid = base.geno_id.values
        o = np.lexsort((gid, lab))
        first = o[np.r_[True, lab[o][1:] != lab[o][:-1]]]
        ckey = np.empty(lab.max() + 1, dtype=object)
        cfirst = np.empty(lab.max() + 1, dtype=object)
        ckey[lab[first]] = strat[first]
        cfirst[lab[first]] = gid[first]
        cf = strat_folds(ckey, cfirst.astype(str), np.random.default_rng(L.C.SEED + 3))
        fold = cf[lab].astype(float)
        info["fold"] = f"以親屬群集為單位分 5 折(群集內第一人的 晶片 × 性別 × 年齡層分層,種子 {L.C.SEED + 3})"
    d = L.build_trait_data(base, y, z, trait=trait, ttype=tt, npc=v.get("npc", 10), fold=fold, keep_extra=keep_extra)
    if v.get("cluster") and not kin_fallback:
        pos = pd.Series(np.arange(len(base)), index=base.geno_id.values)
        cl = lab[pos.reindex(d["geno_id"]).values]
        _, cl = np.unique(cl, return_inverse=True)
        K = int(cl.max()) + 1
        info["n_clusters_in_sample"] = K

        def wfun(b, n=d["n"], cl=cl, K=K):
            rng = np.random.default_rng([L.C.SEED, b])
            cnt = np.bincount(rng.integers(0, K, size=K), minlength=K).astype(float)
            return cnt[cl]
        info["bootstrap"] = "以親屬群集為單位重抽(default_rng([SEED, b]).integers(0, 群集數, 群集數))"
    info["n"] = d["n"]
    info["npc"] = v.get("npc", 10)
    del base
    return d, info, wfun
