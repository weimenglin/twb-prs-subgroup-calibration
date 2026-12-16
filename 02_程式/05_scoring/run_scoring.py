#!/usr/bin/env python3
"""PRS 計分入口(工作包步驟 1–9;分析計畫 6、8.5、10.2 iv、10.3)。

用法:
  run_scoring.py --scores pilot|all|PGSxxxx,PGSyyyy --chip TWB1|TWB2|both [--stage all|prepare|stream|post]

階段:
  prepare:解析計分檔 → 讀兩晶片 bim/infoscore(只留計分位點的位置)→ 逐分數比對、分原子 → match_report.csv;
           以固定種子挑檢核位點(check_variants.csv)與雙晶片一致率用的位點。
  stream :對指定晶片依序串流 zip 內的 bed 一次,算出全部分數 × 位點集合 × 補值版本;
           寫出個人層級分數(只到 DERIVED)、位點層級統計、檢核位點的獨立寫法比對。
  post   :兩晶片都完成後:score_distribution.csv、頻率一致性、雙晶片者一致率、位點統計彙總、執行紀錄。

本程式不讀任何表型;不計算 PRS 與表型的關聯。終端機與彙總檔只輸出彙總數字(人數 <10 遮蔽)。
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine  # noqa: E402
import independent  # noqa: E402
import matching  # noqa: E402
import scorefile  # noqa: E402
from sc_paths import ATOMS, IMP_SPLITS, MIN_CELL, PILOT_TRAITS, S_ATOMS, SEED, SETS, Ctx  # noqa: E402

CHIPS = ("TWB1", "TWB2")
LT10 = "<10"


def mask_n(x):
    x = int(x)
    return LT10 if x < MIN_CELL else x


class Log:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def file_stamp(path, md5=False):
    if not os.path.exists(path):
        return dict(path=path, exists=False)
    st = os.stat(path)
    d = dict(path=path, exists=True, bytes=st.st_size,
             mtime=dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"))
    if md5:
        d["md5"] = scorefile.file_md5(path)
    return d


# ======================================================================
# 分數清單
# ======================================================================
def select_scores(ctx, which):
    sel = pd.read_csv(ctx.selected, dtype=str)
    sel = sel[sel["in_study"] == "yes"]
    if which == "pilot":
        sel = sel[sel["trait"].isin(PILOT_TRAITS)]
    elif which != "all":
        ids = [x.strip() for x in which.split(",") if x.strip()]
        sel = sel[sel["pgs_id"].isin(ids)]
    return sel[["trait", "category", "pgs_id"]].reset_index(drop=True)


def prep_dir(ctx, tag):
    d = os.path.join(ctx.der_match, tag)
    os.makedirs(d, exist_ok=True)
    return d


def out_dir(ctx, tag):
    d = os.path.join(ctx.out_mid, tag)
    os.makedirs(d, exist_ok=True)
    return d


# ======================================================================
# prepare
# ======================================================================
def prepare(ctx, sel, tag, log):
    pd_ = prep_dir(ctx, tag)
    od = out_dir(ctx, tag)
    metas = []
    allkeys = np.zeros(0, np.int64)
    log(f"[prepare] {len(sel)} 個分數")
    for _, r in sel.iterrows():
        pgs = r.pgs_id
        path = ctx.score_file(pgs)
        m = dict(pgs_id=pgs, trait=r.trait, category=r.category, file=os.path.basename(path))
        if not os.path.exists(path):
            m["status"] = "計分檔不存在"
            metas.append(m)
            log(f"  {pgs}: 計分檔不存在")
            continue
        md5_now = scorefile.file_md5(path)
        md5_off = ""
        if os.path.exists(path + ".md5"):
            md5_off = open(path + ".md5").read().split()[0].strip().lower()
        m["md5_official"] = md5_off
        m["md5_match"] = (md5_off == md5_now) if md5_off else "無 .md5 檔"
        if not md5_off and not ctx.is_test:
            m["status"] = "無官方 .md5 檔,未核對,未使用"
            metas.append(m)
            log(f"  {pgs}: 同目錄無 .md5 檔,未使用")
            continue
        if md5_off and md5_off != md5_now:
            m["status"] = "MD5 與官方不符,未使用"
            metas.append(m)
            log(f"  {pgs}: MD5 與官方不符,未使用")
            continue
        df, meta = scorefile.parse(path)
        m.update({k: meta.get(k, "") for k in ("pgs_id", "weight_type_used", "weight_col", "log_transformed",
                                                "nonadditive", "n_rows", "variants_number", "HmPOS_build",
                                                "genome_build", "n_oa_inferred")})
        m["pgs_id_header"] = meta.get("pgs_id", "")
        m["pgs_id"] = pgs
        m.update({f"file_{k}": v for k, v in file_stamp(path, md5=True).items() if k != "path"})
        if meta["nonadditive"]:
            m["status"] = "編碼不支援,未分析"
            metas.append(m)
            log(f"  {pgs}: 非加性({meta['nonadditive']}),編碼不支援,未分析")
            continue
        snv, amb = matching.snv_flags(df["ea"], df["oa"])
        df["snv"], df["amb"] = snv, amb
        df.to_parquet(os.path.join(pd_, f"{pgs}.parsed.parquet"))
        ok = df["pre"].values == ""
        allkeys = np.union1d(allkeys, matching.keys(df["chr"].values[ok], df["pos"].values[ok]))
        noa = df["pre"].values == "no_oa"   # 只為描述性診斷載入(不計分)
        if noa.any():
            allkeys = np.union1d(allkeys, matching.keys(df["chr"].values[noa], df["pos"].values[noa]))
        m["status"] = "ok"
        metas.append(m)
        log(f"  {pgs}: {len(df):,} 列;前置剔除 {int((~ok).sum()):,};weight_type={meta['weight_type_used']}"
            f"{'(取 ln)' if meta['log_transformed'] else ''}")
        del df
    log(f"  計分位置聯集 {len(allkeys):,}")
    cvs, cvst = {}, {}
    for c in CHIPS:
        cv, st = matching.load_chip_variants(ctx.chips[c]["prefix"], allkeys, log=log)
        cv.to_parquet(os.path.join(pd_, f"chipvars_{c}.parquet"))
        cvs[c], cvst[c] = cv, st
    del allkeys
    rep = []
    chk_pool, dual_pool, diag = [], [], []
    rng = np.random.default_rng(SEED)
    for m in metas:
        if m["status"] != "ok":
            continue
        pgs = m["pgs_id"]
        df = pd.read_parquet(os.path.join(pd_, f"{pgs}.parsed.parquet"))
        if (df["pre"].values == "no_oa").any():
            diag.append(no_oa_diagnostic(pgs, df, cvs))
        df = matching.infer_other_allele(df, cvs, CHIPS)
        mm = {c: matching.match_chip(matching.chip_view(df, c), cvs[c]) for c in CHIPS}
        at = matching.assign_atoms(df, mm, CHIPS)
        at.insert(0, "sidx", np.arange(len(at)))
        at.to_parquet(os.path.join(pd_, f"{pgs}.match.parquet"))
        for c in CHIPS:
            rep.append(report_row(m, at, c))
        chk_pool.append(check_candidates(pgs, at, rng))
        s = at[at["atom_TWB1"].isin(S_ATOMS)]
        if len(s):
            take = s.sample(n=min(len(s), 5000), random_state=int(rng.integers(1 << 31)))
            dual_pool.append(take[["sidx", "row_TWB1", "row_TWB2", "effA1_TWB1", "effA1_TWB2"]].assign(pgs_id=pgs))
        log(f"  {pgs}: S={int(at['atom_TWB1'].isin(S_ATOMS).sum()):,} 位點")
        del df, at, mm
    # 未計分的分數也列入報告
    for m in metas:
        if m["status"] != "ok":
            for c in CHIPS:
                rep.append(dict(pgs_id=m["pgs_id"], trait=m["trait"], category=m["category"], chip=c,
                                status=m["status"]))
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(od, "match_report.csv"), index=False, encoding="utf-8")
    if diag:
        pd.DataFrame([r for d in diag for r in d]).to_csv(os.path.join(od, "no_other_allele_diagnostic.csv"),
                                                          index=False, encoding="utf-8")
    pd.DataFrame(metas).to_csv(os.path.join(od, "score_file_parse.csv"), index=False, encoding="utf-8")
    pd.DataFrame([dict(chip=c, **st) for c, st in cvst.items()]).to_csv(
        os.path.join(od, "chip_variant_files_check.csv"), index=False, encoding="utf-8")
    # 檢核位點
    chk = pick_checks(chk_pool, rng)
    chk.to_csv(os.path.join(od, "check_variants.csv"), index=False, encoding="utf-8")
    log(f"  檢核位點 {len(chk)} 個;類別:{chk['category'].value_counts().to_dict()}")
    # 雙晶片一致率用位點:先導 S 內隨機 5,000(以插補列去重)
    if dual_pool:
        dp = pd.concat(dual_pool, ignore_index=True).drop_duplicates(["row_TWB1", "row_TWB2"])
        dp = dp.drop_duplicates("row_TWB1").drop_duplicates("row_TWB2")
        dp = dp.sample(n=min(5000, len(dp)), random_state=int(rng.integers(1 << 31))).sort_values("row_TWB1")
    else:
        dp = pd.DataFrame(columns=["sidx", "row_TWB1", "row_TWB2", "effA1_TWB1", "effA1_TWB2", "pgs_id"])
    dp.to_parquet(os.path.join(pd_, "dual_variants.parquet"))
    json.dump(dict(tag=tag, scores=[m["pgs_id"] for m in metas], metas=metas, chipvars=cvst,
                   time=dt.datetime.now().isoformat()),
              open(os.path.join(pd_, "prep.json"), "w"), ensure_ascii=False, indent=1, default=str)
    log("[prepare] 完成")


def report_row(m, at, c):
    w = at["w"].values
    aw = np.where(np.isfinite(w), np.abs(w), 0.0)
    tot_w = aw.sum()
    n = len(at)
    d = dict(pgs_id=m["pgs_id"], trait=m["trait"], category=m["category"], chip=c, status="ok",
             weight_type=m.get("weight_type_used", ""), log_transformed=m.get("log_transformed", ""),
             n_file=n, sum_abs_w=tot_w)
    matched = (at[f"reason_{c}"] == "matched").values
    d["n_matched"] = int(matched.sum())
    d["prop_matched"] = matched.mean() if n else np.nan
    d["wprop_matched"] = aw[matched].sum() / tot_w if tot_w else np.nan
    atom = at[f"atom_{c}"].values
    for s, atoms in SETS.items():
        ins = np.isin(atom, atoms)
        d[f"n_{s}"] = int(ins.sum())
        d[f"prop_{s}"] = ins.mean() if n else np.nan
        d[f"wprop_{s}"] = aw[ins].sum() / tot_w if tot_w else np.nan
    why = at[f"whyS_{c}"].values
    for r in matching.REASONS_PRE + matching.REASONS_CHIP + matching.REASONS_SET:
        d[f"excl_{r}"] = int((why == r).sum())
    assert sum(d[f"excl_{r}"] for r in matching.REASONS_PRE + matching.REASONS_CHIP + matching.REASONS_SET) + d["n_S"] == n
    flip = at[f"flip_{c}"].values & matched
    namb = matched & ~at["amb"].values
    d["n_flip_matched"] = int(flip.sum())
    d["n_nonamb_matched"] = int(namb.sum())
    d["prop_flip_nonamb"] = flip.sum() / namb.sum() if namb.sum() else np.nan
    d["n_flip_in_S"] = int((flip & np.isin(atom, S_ATOMS)).sum())
    d["n_ambiguous_matched"] = int((matched & at["amb"].values).sum())
    d["n_indel_in_S"] = int((np.isin(atom, S_ATOMS) & ~at["snv"].values).sum())
    d["n_oa_inferred_both_chips"] = int(at["oa_inferred"].values.sum())
    d["n_oa_inferred_both_chips_in_S"] = int((at["oa_inferred"].values & np.isin(atom, S_ATOMS)).sum())
    d["n_oa_inferred_this_chip_only"] = int(at[f"oa_chiponly_{c}"].values.sum())
    d["n_oa_inferred_this_chip_only_in_chipmax"] = int((at[f"oa_chiponly_{c}"].values & (atom == "E")).sum())
    d["low_match_flag"] = "低比對率" if (d["wprop_S"] < 0.5) else ""
    if d["n_S"] == 0:
        d["status"] = "無法計分(S 為空)"
    return d


def no_oa_diagnostic(pgs, df, cvs):
    """描述性診斷(不影響計分):計分檔缺 other allele(且 hm_inferOtherAllele 無法唯一推得)的位點,
    在插補檔同位置的情形。依計畫 6.2 第 3 點,這些位點一律剔除;本表只供決策參考。"""
    idx = np.nonzero(df["pre"].values == "no_oa")[0]
    k = matching.keys(df["chr"].values[idx], df["pos"].values[idx])
    ea = df["ea"].astype(str).values[idx]
    out = []
    for c in CHIPS:
        cv = cvs[c]
        q = pd.DataFrame({"i": np.arange(len(idx)), "key": k, "ea": ea}).merge(
            cv[["key", "a1", "a2"]], on="key", how="left")
        has = q["a1"].notna()
        a1 = q["a1"].astype(str).values
        a2 = q["a2"].astype(str).values
        hit = has.values & ((q["ea"].values == a1) | (q["ea"].values == a2))
        ncand = q.groupby("i")["a1"].count()
        nhit = pd.Series(hit).groupby(q["i"].values).sum()
        amb_pair = has.values & pd.Series(a1 + a2).isin(["AT", "TA", "CG", "GC"]).values
        snv_pair = has.values & (pd.Series(a1).str.len().values == 1) & (pd.Series(a2).str.len().values == 1)
        u = (ncand == 1) & (nhit == 1)
        uq = q[u.reindex(q["i"]).values & hit]
        out.append(dict(pgs_id=pgs, chip=c, n_rows_no_other_allele=len(idx),
                        n_position_in_chip=int((ncand > 0).sum()),
                        n_ea_equals_one_chip_allele_unique_position=int(u.sum()),
                        n_of_those_chip_pair_ambiguous=int(amb_pair[uq.index].sum()),
                        n_of_those_chip_pair_snv=int(snv_pair[uq.index].sum()),
                        n_ea_not_in_chip_alleles=int(((ncand > 0) & (nhit == 0)).sum())))
    return out


CHECK_CATS = ["effA1_TWB1", "effA2_TWB1", "effA1_TWB2", "effA2_TWB2", "flip", "A1_differs",
              "S_lowINFO", "C_atom", "amb_D", "chip_only_E", "oa_inferred"]


def check_candidates(pgs, at, rng, per=50):
    has1 = at["atom_TWB1"].values != ""
    has2 = at["atom_TWB2"].values != ""
    m1 = (at["reason_TWB1"] == "matched").values
    m2 = (at["reason_TWB2"] == "matched").values
    e1, e2 = at["effA1_TWB1"].values, at["effA1_TWB2"].values
    f1, f2 = at["flip_TWB1"].values, at["flip_TWB2"].values
    cats = {
        "effA1_TWB1": has1 & m1 & e1 & ~f1, "effA2_TWB1": has1 & m1 & ~e1 & ~f1,
        "effA1_TWB2": has2 & m2 & e2 & ~f2, "effA2_TWB2": has2 & m2 & ~e2 & ~f2,
        "flip": (has1 & f1) | (has2 & f2),
        "A1_differs": has1 & has2 & m1 & m2 & (e1 != e2),
        "S_lowINFO": np.isin(at["atom_TWB1"].values, S_ATOMS) & (at["minfo"].values < 0.85),
        "C_atom": np.isin(at["atom_TWB1"].values, ["C1", "C2"]) | np.isin(at["atom_TWB2"].values, ["C1", "C2"]),
        "amb_D": at["atom_TWB1"].values == "D",
        "chip_only_E": (at["atom_TWB1"].values == "E") | (at["atom_TWB2"].values == "E"),
        "oa_inferred": (has1 | has2) & (at["oa_inferred"].values | at["oa_chiponly_TWB1"].values
                                        | at["oa_chiponly_TWB2"].values),
    }
    out = []
    for k in CHECK_CATS:
        idx = np.nonzero(cats[k])[0]
        if len(idx) > per:
            idx = np.sort(rng.choice(idx, per, replace=False))
        sub = at.iloc[idx][["sidx", "chr", "pos", "ea", "oa", "amb", "row_TWB1", "row_TWB2", "effA1_TWB1",
                            "effA1_TWB2", "flip_TWB1", "flip_TWB2", "atom_TWB1", "atom_TWB2", "minfo"]].copy()
        sub["category"] = k
        sub["pgs_id"] = pgs
        out.append(sub)
    return pd.concat(out, ignore_index=True)


CHK_COLS = ["sidx", "chr", "pos", "ea", "oa", "amb", "row_TWB1", "row_TWB2", "effA1_TWB1", "effA1_TWB2", "flip_TWB1",
            "flip_TWB2", "atom_TWB1", "atom_TWB2", "minfo", "category", "pgs_id"]


def pick_checks(pool, rng, per_cat=6):
    p = pd.concat(pool, ignore_index=True) if pool else pd.DataFrame(columns=CHK_COLS)
    if not len(p):
        return pd.DataFrame(columns=CHK_COLS)
    p["ea"] = p["ea"].astype(str)
    p["oa"] = p["oa"].astype(str)
    chosen = []
    used1, used2 = set(), set()
    for k in CHECK_CATS:
        c = p[p["category"] == k]
        if not len(c):
            continue
        order = rng.permutation(len(c))
        n = 0
        for i in order:
            r = c.iloc[i]
            r1, r2 = int(r.row_TWB1), int(r.row_TWB2)
            if (r1 >= 0 and r1 in used1) or (r2 >= 0 and r2 in used2):
                continue
            chosen.append(r)
            if r1 >= 0:
                used1.add(r1)
            if r2 >= 0:
                used2.add(r2)
            n += 1
            if n >= per_cat:
                break
    return pd.DataFrame(chosen, columns=CHK_COLS).reset_index(drop=True)


# ======================================================================
# 樣本:fam、遮罩(8.5 訓練部分)、雙晶片者
# ======================================================================
def read_fam_iids(prefix):
    fam = pd.read_csv(prefix + ".fam", sep=r"\s+", header=None, usecols=[1], names=["IID"], dtype=str)
    return fam["IID"].to_numpy()


# analysis_base.parquet 的欄位對應(2026-12-08 依實際欄名填入)。本程式只讀這幾欄,不讀任何表型欄。
AB = dict(id="geno_id", chip="chip", in_pop="in_analysis_pop",
          role_time="split_time", role_twb2only="split_twb2", region="split_region",
          train_value="train", regions=(("N", "北"), ("C", "中"), ("S", "南"), ("E", "東")))
AB_COLS = ["geno_id", "chip", "in_analysis_pop", "split_time", "split_twb2", "split_region"]


def build_masks(ctx, chip, iids, log):
    """回傳 (masks N×7 0/1, names, inpop bool[N], notes)。第 0 欄 = 全部樣本;1–6 = IMP_SPLITS 的訓練部分。"""
    N = len(iids)
    names = ["all"] + list(IMP_SPLITS)
    masks = np.zeros((N, len(names)))
    masks[:, 0] = 1.0
    notes = {}
    if not os.path.exists(ctx.analysis_base):
        raise FileNotFoundError(f"analysis_base 不存在:{ctx.analysis_base}")
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(ctx.analysis_base).schema_arrow.names)
    miss = [c for c in AB_COLS if c not in have]
    if miss:
        raise KeyError(f"analysis_base 缺欄位 {miss}")
    ab = pd.read_parquet(ctx.analysis_base, columns=AB_COLS)
    n_ab_chip = int((ab[AB["chip"]] == chip).sum())
    ab = ab[ab[AB["chip"]] == chip]
    pos = pd.Series(np.arange(N), index=iids)
    ab = ab[ab[AB["id"]].isin(pos.index)]
    notes["analysis_base 本晶片列數"] = n_ab_chip
    notes["其中 geno_id 在 fam"] = int(len(ab))
    idx = pos[ab[AB["id"]].values].values
    inpop = np.zeros(N, dtype=bool)
    inpop[idx[ab[AB["in_pop"]].fillna(False).astype(bool).values]] = True
    pop = ab[AB["in_pop"]].fillna(False).astype(bool).values
    tv = AB["train_value"]
    defs = {
        "time": pop & (ab[AB["role_time"]].fillna("").astype(str).values == tv),
        "twb2only": pop & (ab[AB["role_twb2only"]].fillna("").astype(str).values == tv),
    }
    rv = ab[AB["region"]].fillna("").astype(str).values
    has_rg = rv != ""
    for code, rg in AB["regions"]:
        defs[f"loo_{code}"] = pop & has_rg & (rv != rg)
    for j, nm in enumerate(names[1:], start=1):
        sel = idx[defs[nm]]
        masks[sel, j] = 1.0
        notes[nm] = int(len(sel))
    log(f"  {chip} 遮罩:全部 {N:,};分析母群 {int(inpop.sum()):,};" +
        ";".join(f"{k} {mask_n(v)}" for k, v in notes.items()))
    return masks, names, inpop, notes


def dual_pairs(ctx, iids1, iids2):
    """lab_info Baseline(Release_No 去重)兩個晶片 ID 都在插補 fam 的人 → (TWB1 序號, TWB2 序號)。"""
    li = pd.read_csv(ctx.lab_info, dtype=str, encoding="utf-8-sig",
                     usecols=["Release_No", "FOLLOW", "TWB1_ID", "TWB2_ID"])
    li = li[li["FOLLOW"] == "Baseline"].drop_duplicates("Release_No")
    p1 = pd.Series(np.arange(len(iids1)), index=iids1)
    p2 = pd.Series(np.arange(len(iids2)), index=iids2)
    li = li[li["TWB1_ID"].isin(p1.index) & li["TWB2_ID"].isin(p2.index)]
    return p1[li["TWB1_ID"].values].values, p2[li["TWB2_ID"].values].values


# ======================================================================
# stream
# ======================================================================
def build_plan(ctx, tag, chip, scores, N, masks, mask_names, chk, dual_rows, dual_idx):
    pd_ = prep_dir(ctx, tag)
    valid_split = [j for j, nm in enumerate(mask_names) if j > 0 and masks[:, j].sum() > 0]
    nsplit = len(valid_split)
    gcols, recs_row, recs_g, recs_coef = [], [], [], []
    const = {}
    absw = {}
    g2m_main, g2m_split, g2m_miss = [], [], []
    Cm = 0
    split_base = {}
    for pgs in scores:
        at = pd.read_parquet(os.path.join(pd_, f"{pgs}.match.parquet"),
                             columns=[f"row_{chip}", f"atom_{chip}", f"effA1_{chip}", "w"])
        for atom in ATOMS:
            sub = at[at[f"atom_{chip}"] == atom]
            if not len(sub):
                continue
            g = len(gcols)
            gcols.append((pgs, atom))
            e = sub[f"effA1_{chip}"].values
            w = sub["w"].values
            recs_row.append(sub[f"row_{chip}"].values.astype(np.int64))
            recs_g.append(np.full(len(sub), g, np.int64))
            recs_coef.append(np.where(e, w, -w))
            const[(pgs, atom)] = float(np.sum(np.where(e, 0.0, 2.0 * w)))
            absw[(pgs, atom)] = float(np.abs(w).sum())
            g2m_main.append(Cm)
            Cm += 1
            g2m_miss.append(Cm)
            Cm += 1
            if atom in S_ATOMS and nsplit:
                if pgs not in split_base:
                    split_base[pgs] = Cm
                    Cm += nsplit
                g2m_split.append(split_base[pgs])
            else:
                g2m_split.append(-1)
    # 檢核用的虛擬分數(所有檢核位點權重 1,主補值)
    if chk is not None and len(chk):
        rr = chk[f"row_{chip}"].values.astype(np.int64)
        has = chk[f"atom_{chip}"].values != ""
        if has.any():
            g = len(gcols)
            gcols.append(("_CHECK_", "A"))
            e = chk[f"effA1_{chip}"].values[has].astype(bool)
            recs_row.append(rr[has])
            recs_g.append(np.full(int(has.sum()), g, np.int64))
            recs_coef.append(np.where(e, 1.0, -1.0))
            const[("_CHECK_", "A")] = float(np.sum(np.where(e, 0.0, 2.0)))
            absw[("_CHECK_", "A")] = float(has.sum())
            g2m_main.append(Cm)
            Cm += 1
            g2m_miss.append(Cm)
            Cm += 1
            g2m_split.append(-1)
    rec_row = np.concatenate(recs_row) if recs_row else np.zeros(0, np.int64)
    rec_g = np.concatenate(recs_g) if recs_g else np.zeros(0, np.int64)
    rec_coef = np.concatenate(recs_coef) if recs_coef else np.zeros(0)
    union = np.unique(rec_row)
    check_rows = []
    if chk is not None and len(chk):
        check_rows = chk[f"row_{chip}"].values[chk[f"atom_{chip}"].values != ""].astype(np.int64)
    plan = engine.Plan(N, union, rec_row, rec_g, rec_coef, len(gcols), Cm, g2m_main, g2m_split, g2m_miss,
                       masks, valid_split, check_rows=check_rows, dual_idx=dual_idx, dual_rows=dual_rows)
    layout = dict(gcols=gcols, const=const, absw=absw, g2m_main=g2m_main, g2m_split=g2m_split, g2m_miss=g2m_miss,
                  valid_split=valid_split, mask_names=mask_names, split_base=split_base)
    return plan, layout


def assemble(res, layout, scores):
    """由累加器組出每個分數 × 位點集合 × 補值版本的個人分數(未標準化)與加權缺失比例。"""
    acc_g, acc_m = res["acc_g"], res["acc_m"]
    N = acc_g.shape[0]
    gidx = {k: i for i, k in enumerate(layout["gcols"])}
    cols = {}
    wmiss = {}
    status = {}
    split_names = [layout["mask_names"][j] for j in layout["valid_split"]]
    for pgs in scores:
        for s, atoms in SETS.items():
            present = [a for a in atoms if (pgs, a) in gidx]
            if not present:
                cols[f"{pgs}__{s}__all"] = np.full(N, np.nan)
                status[(pgs, s)] = "無法計分(位點集合為空)"
                wmiss[(pgs, s)] = None
            else:
                v = np.zeros(N)
                mw = np.zeros(N)
                den = 0.0
                for a in present:
                    g = gidx[(pgs, a)]
                    v += layout["const"][(pgs, a)] + acc_g[:, g] + acc_m[:, layout["g2m_main"][g]]
                    mw += acc_m[:, layout["g2m_miss"][g]]
                    den += layout["absw"][(pgs, a)]
                cols[f"{pgs}__{s}__all"] = v
                wmiss[(pgs, s)] = mw / den if den > 0 else np.full(N, np.nan)
                status[(pgs, s)] = ""
            if s == "S":
                for imp in IMP_SPLITS:
                    key = f"{pgs}__S__{imp}"
                    if not present or imp not in split_names:
                        cols[key] = np.full(N, np.nan)
                        continue
                    t = split_names.index(imp)
                    v = np.zeros(N)
                    for a in present:
                        g = gidx[(pgs, a)]
                        v += layout["const"][(pgs, a)] + acc_g[:, g]
                    base = layout["split_base"][pgs]
                    v += acc_m[:, base + t]
                    cols[key] = v
                cols[f"{pgs}__S__wmiss"] = wmiss[(pgs, "S")] if wmiss[(pgs, "S")] is not None else np.full(N, np.nan)
    chk = None
    if ("_CHECK_", "A") in gidx:
        g = gidx[("_CHECK_", "A")]
        chk = layout["const"][("_CHECK_", "A")] + acc_g[:, g] + acc_m[:, layout["g2m_main"][g]]
    return cols, wmiss, status, chk


def stream_chip(ctx, tag, chip, sel, log):
    pd_ = prep_dir(ctx, tag)
    od = out_dir(ctx, tag)
    prep = json.load(open(os.path.join(pd_, "prep.json")))
    scores = [m["pgs_id"] for m in prep["metas"] if m["status"] == "ok"]
    spec = ctx.chips[chip]
    iids = read_fam_iids(spec["prefix"])
    N = len(iids)
    masks, mask_names, inpop, notes = build_masks(ctx, chip, iids, log)
    chk = pd.read_csv(os.path.join(od, "check_variants.csv"), dtype={"ea": str, "oa": str})
    if not len(chk):
        chk = None
    if chk is not None:
        chk[f"atom_{chip}"] = chk[f"atom_{chip}"].fillna("")
    dv = pd.read_parquet(os.path.join(pd_, "dual_variants.parquet"))
    other = [c for c in CHIPS if c != chip][0]
    iids_o = read_fam_iids(ctx.chips[other]["prefix"])
    d1, d2 = dual_pairs(ctx, iids if chip == "TWB1" else iids_o, iids_o if chip == "TWB1" else iids)
    dual_idx = d1 if chip == "TWB1" else d2
    log(f"[stream {chip}] 樣本 {N:,};雙晶片者(兩份插補都在){mask_n(len(dual_idx))}")
    plan, layout = build_plan(ctx, tag, chip, scores, N, masks, mask_names, chk,
                              dv[f"row_{chip}"].values.astype(np.int64), dual_idx)
    plan_Cg, plan_Cm, plan_nrec = plan.Cg, plan.Cm, int(len(plan.rec_row))
    log(f"  計分位點聯集 {len(plan.union_rows):,};紀錄 {len(plan.rec_row):,};G 欄 {plan.Cg};M 欄 {plan.Cm};"
        f"有效切分補值 {[mask_names[j] for j in plan.split_mask_ids]}")
    res = engine.stream(spec["zip"], spec["member"], plan, log=log, block=ctx.block, read_rows=ctx.read_rows,
                        threads=ctx.threads)
    union_rows, dual_rows_used = plan.union_rows, plan.dual_rows
    del plan
    cols, wmiss, status, chkscore = assemble(res, layout, scores)
    del res["acc_g"], res["acc_m"]
    # 個人層級:只寫 DERIVED
    import pyarrow as pa
    import pyarrow.parquet as pq
    p_scores = os.path.join(ctx.der_scores, f"scores_{chip}_{tag}.parquet")
    tbl = pa.table({"IID": pa.array(iids.astype(str)), **{k: pa.array(v) for k, v in cols.items()}})
    pq.write_table(tbl, p_scores)
    del tbl
    # 位點層級統計
    cv = pd.read_parquet(os.path.join(pd_, f"chipvars_{chip}.parquet"))
    cv = cv.set_index("row").loc[union_rows].reset_index()
    vs = pd.DataFrame({"row": union_rows, "chr": cv["chr"].values, "pos": cv["pos"].values,
                       "a1": cv["a1"].astype(str).values, "a2": cv["a2"].astype(str).values, "info": cv["info"].values,
                       "n_obs": res["vs_obs"][:, 0], "a1_freq": res["vs_sum"][:, 0] / (2 * res["vs_obs"][:, 0]),
                       "miss_rate": 1 - res["vs_obs"][:, 0] / N})
    vs.to_parquet(os.path.join(ctx.der_scores, f"variant_stats_{chip}_{tag}.parquet"), index=False)
    # 檢核位點(獨立寫法)
    chk_res = check_variants_independent(ctx, chip, chk, res, N, chkscore, log) if chk is not None else []
    pd.DataFrame(chk_res).to_csv(os.path.join(od, f"check_result_{chip}.csv"), index=False, encoding="utf-8")
    # 雙晶片者:個人層級暫存到 DERIVED
    np.savez(os.path.join(ctx.der_check, f"dual_{tag}_{chip}.npz"), dual=res["dual"], rows=dual_rows_used,
             idx=dual_idx)
    # 分數分布(彙總)
    dist = distribution(chip, cols, wmiss, status, scores, sel, inpop, N)
    dist.to_csv(os.path.join(od, f"score_distribution_{chip}.csv"), index=False, encoding="utf-8")
    info = dict(res["info"])
    info.update(chip=chip, N=N, n_inpop=int(inpop.sum()), masks=notes, n_scores=len(scores), Cg=plan_Cg, Cm=plan_Cm,
                n_records=plan_nrec, scores_file=p_scores,
                time_end=dt.datetime.now().isoformat())
    json.dump(info, open(os.path.join(pd_, f"stream_{chip}.json"), "w"), ensure_ascii=False, indent=1, default=str)
    log(f"[stream {chip}] 完成;bed md5 {info.get('md5', '')}")
    return info


def distribution(chip, cols, wmiss, status, scores, sel, inpop, N):
    trait = dict(zip(sel["pgs_id"], sel["trait"]))
    rows = []
    for pop_name, pm in (("晶片檔全部樣本", np.ones(N, bool)), ("分析母群", inpop)):
        n_pop = int(pm.sum())
        for pgs in scores:
            for s in SETS:
                imps = ["all"] + (list(IMP_SPLITS) if s == "S" else [])
                for imp in imps:
                    v = cols[f"{pgs}__{s}__{imp}"][pm]
                    d = dict(chip=chip, pgs_id=pgs, trait=trait.get(pgs, ""), set=s, imp=imp, population=pop_name)
                    ok = np.isfinite(v)
                    n = int(ok.sum())
                    d["n"] = mask_n(n)
                    if n >= MIN_CELL:
                        x = v[ok]
                        d["mean"] = float(x.mean())
                        d["sd"] = float(x.std(ddof=1))
                        d["skew"] = float(pd.Series(x).skew())
                    d["n_nonfinite"] = mask_n(n_pop - n)
                    st = status[(pgs, s)]
                    if not st and n >= MIN_CELL and not (d["sd"] > 0):
                        st = "無法計分(變異數為零)"
                    if not st and imp != "all" and n == 0:
                        st = "不適用(該切分訓練部分無本晶片樣本)"
                    d["status"] = st
                    if imp == "all" and wmiss[(pgs, s)] is not None and n >= MIN_CELL:
                        q = np.quantile(wmiss[(pgs, s)][pm], [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
                        d.update({f"wmiss_P{p}": float(x) for p, x in zip((1, 5, 25, 50, 75, 95, 99), q)})
                        d["wmiss_mean"] = float(wmiss[(pgs, s)][pm].mean())
                    rows.append(d)
    return pd.DataFrame(rows)


def check_variants_independent(ctx, chip, chk, res, N, chkscore, log):
    """以獨立寫法(independent.py:純 Python 逐人解碼、字面比對等位基因)核對檢核位點,只輸出彙總。"""
    sub = chk[chk[f"atom_{chip}"] != ""].copy()
    rows_needed = set(int(r) for r in sub[f"row_{chip}"])
    # 獨立讀 bim 的那幾列(逐行讀文字檔)
    bimrow = {}
    with open(ctx.chips[chip]["prefix"] + ".bim") as f:
        for i, line in enumerate(f):
            if i in rows_needed:
                p = line.rstrip("\n").split("\t")
                bimrow[i] = (p[0], int(p[3]), p[4].upper(), p[5].upper())
                if len(bimrow) == len(rows_needed):
                    break
    # 獨立讀計分檔的那幾列
    need = {}
    for _, r in sub.iterrows():
        need.setdefault(r.pgs_id, set()).add(int(r.sidx))
    srow = {}
    for pgs, idxs in need.items():
        srow.update({(pgs, k): v for k, v in independent_score_lines(ctx.score_file(pgs), idxs).items()})
    out = []
    indep_sum = [0.0] * N
    for _, r in sub.iterrows():
        row = int(r[f"row_{chip}"])
        raw = res["check_raw"][row]
        a1c = independent.decode_row(raw, N)
        ea, oa, chr_, pos = srow[(r.pgs_id, int(r.sidx))]
        bc, bp, a1, a2 = bimrow[row]
        assert (str(chr_), int(pos)) == (bc, bp), "檢核位點座標不符"
        rule = independent.effect_count_rule(ea, oa, a1, a2) if oa else independent.effect_only_rule(ea, a1, a2)
        if rule is None:
            out.append(dict(chip=chip, category=r.category, pgs_id=r.pgs_id, chr=bc, pos=bp, ea=ea, oa=oa,
                            a1=a1, a2=a2, note="獨立寫法判定不相符"))
            continue
        ind = independent.effect_counts(a1c, rule[0])
        eng_a1 = res["check_eng"][row]
        e_is_a1 = bool(r[f"effA1_{chip}"])
        eng = np.where(eng_a1 < 0, -1, eng_a1 if e_is_a1 else 2 - eng_a1)
        agree = sum(1 for j in range(N) if (ind[j] is None and eng[j] == -1) or (ind[j] is not None and ind[j] == eng[j]))
        nmiss = sum(1 for x in ind if x is None)
        obs = [x for x in ind if x is not None]
        mu = sum(obs) / len(obs)
        for j in range(N):
            indep_sum[j] += ind[j] if ind[j] is not None else mu
        out.append(dict(chip=chip, category=r.category, pgs_id=r.pgs_id, chr=bc, pos=bp, ea=ea, oa=oa, a1=a1, a2=a2,
                        effect_is=rule[0], complement=rule[1], engine_effect_is="A1" if e_is_a1 else "A2",
                        engine_flip=bool(r[f"flip_{chip}"]), atom=r[f"atom_{chip}"],
                        n_agree=(agree if not 0 < N - agree < 10 else ">=N-9"), n_disagree=("<10" if 0 < N - agree < 10 else N - agree),
                        # 特定位點的缺失人數屬人數格:1–9 遮蔽為 "<10"(Codex 第二次審查第 3 點)
                        n_missing_genotypes=("<10" if 0 < nmiss < 10 else nmiss),
                        has_missing=nmiss > 0))
    if chkscore is not None and len(out):
        diff = np.abs(np.asarray(indep_sum) - chkscore)
        out.append(dict(chip=chip, category="_CHECK_ 虛擬分數(引擎全路徑 vs 獨立逐人加總)",
                        n_agree=int((diff <= 1e-9 * (1 + np.abs(chkscore))).sum()),
                        n_disagree=int((diff > 1e-9 * (1 + np.abs(chkscore))).sum()),
                        note="全部在預定容差內(相對 1e-9)" if (diff <= 1e-9 * (1 + np.abs(chkscore))).all() else "有超出預定容差者"))  # 不輸出逐人差值的最大值
    nd = sum(o.get("n_disagree", 0) or 0 for o in out)
    log(f"  檢核位點({chip}):{len(out)} 列,不一致人次合計 {nd}")
    return out


def independent_score_lines(path, idxs):
    """純 Python 讀計分檔指定資料列(0 起算)的 (ea, oa, hm_chr, hm_pos);oa 缺則用唯一的 hm_inferOtherAllele。"""
    import gzip
    got = {}
    cols = None
    k = -1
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
                ch = p[cols["hm_chr"]].strip().replace("chr", "")
                got[k] = (ea, oa, ch, int(float(p[cols["hm_pos"]])))
                if len(got) == len(idxs):
                    break
    return got


# ======================================================================
# post
# ======================================================================
def post(ctx, tag, sel, log):
    pd_ = prep_dir(ctx, tag)
    od = out_dir(ctx, tag)
    prep = json.load(open(os.path.join(pd_, "prep.json")))
    scores = [m["pgs_id"] for m in prep["metas"] if m["status"] == "ok"]
    have = [c for c in CHIPS if os.path.exists(os.path.join(pd_, f"stream_{c}.json"))]
    dists = [pd.read_csv(os.path.join(od, f"score_distribution_{c}.csv")) for c in have]
    if dists:
        pd.concat(dists, ignore_index=True).to_csv(os.path.join(od, "score_distribution.csv"), index=False,
                                                   encoding="utf-8")
    vstats = {c: pd.read_parquet(os.path.join(ctx.der_scores, f"variant_stats_{c}_{tag}.parquet")).set_index("row")
              for c in have}
    # 位點層級彙總(每分數 × 晶片,S 內位點)
    vrows, frows = [], []
    allpairs = []
    for pgs in scores:
        at = pd.read_parquet(os.path.join(pd_, f"{pgs}.match.parquet"))
        for c in have:
            s = at[at[f"atom_{c}"].isin(S_ATOMS)]
            if not len(s):
                continue
            v = vstats[c].loc[s[f"row_{c}"].values]
            ef = np.where(s[f"effA1_{c}"].values, v["a1_freq"].values, 1 - v["a1_freq"].values)
            q = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
            d = dict(chip=c, pgs_id=pgs, n_variants_S=len(s))
            d.update({f"missrate_P{int(p * 100)}": float(x) for p, x in zip(q, np.quantile(v["miss_rate"].values, q))})
            d["missrate_mean"] = float(v["miss_rate"].mean())
            d.update({f"eaf_P{int(p * 100)}": float(x) for p, x in zip(q, np.quantile(ef, q))})
            d["n_monomorphic"] = int(((ef == 0) | (ef == 1)).sum())
            vrows.append(d)
        if len(have) == 2:
            both = at[(at["atom_TWB1"] != "") & (at["atom_TWB2"] != "")]
            if len(both):
                f = {}
                for c in CHIPS:
                    v = vstats[c].loc[both[f"row_{c}"].values]
                    f[c] = np.where(both[f"effA1_{c}"].values, v["a1_freq"].values, 1 - v["a1_freq"].values)
                diff = np.abs(f["TWB1"] - f["TWB2"])
                big = diff > 0.2
                inS = both["atom_TWB1"].isin(S_ATOMS).values
                frows.append(dict(pgs_id=pgs, scope="兩晶片皆在某位點集合的位點", n=len(both),
                                  corr=float(np.corrcoef(f["TWB1"], f["TWB2"])[0, 1]), max_abs_diff=float(diff.max()),
                                  mean_abs_diff=float(diff.mean()), n_diff_gt_0_2=int(big.sum()),
                                  n_diff_gt_0_2_ambiguous=int((big & both["amb"].values).sum()),
                                  n_diff_gt_0_2_in_S=int((big & inS).sum()),
                                  n_diff_gt_0_1=int((diff > 0.1).sum())))
                if inS.any():
                    frows.append(dict(pgs_id=pgs, scope="S", n=int(inS.sum()),
                                      corr=float(np.corrcoef(f["TWB1"][inS], f["TWB2"][inS])[0, 1]),
                                      max_abs_diff=float(diff[inS].max()), mean_abs_diff=float(diff[inS].mean()),
                                      n_diff_gt_0_2=int(big[inS].sum()), n_diff_gt_0_2_ambiguous=0,
                                      n_diff_gt_0_2_in_S=int(big[inS].sum()), n_diff_gt_0_1=int((diff[inS] > 0.1).sum())))
                allpairs.append(pd.DataFrame({"r1": both["row_TWB1"].values, "r2": both["row_TWB2"].values,
                                              "f1": f["TWB1"], "f2": f["TWB2"], "amb": both["amb"].values,
                                              "e1": both["effA1_TWB1"].values}))
    if vrows:
        pd.DataFrame(vrows).to_csv(os.path.join(od, "variant_stats_summary.csv"), index=False, encoding="utf-8")
    if allpairs:
        ap = pd.concat(allpairs).drop_duplicates(["r1", "r2"])
        # 以 TWB1 A1 為共同方向,去除不同分數 effect allele 方向不同造成的重複
        ap["g1"] = np.where(ap["e1"], ap["f1"], 1 - ap["f1"])
        ap["g2"] = np.where(ap["e1"], ap["f2"], 1 - ap["f2"])
        diff = np.abs(ap["g1"] - ap["g2"]).values
        big = diff > 0.2
        frows.append(dict(pgs_id="(全部分數的位點聯集)", scope="兩晶片皆在某位點集合的位點", n=len(ap),
                          corr=float(np.corrcoef(ap["g1"], ap["g2"])[0, 1]), max_abs_diff=float(diff.max()),
                          mean_abs_diff=float(diff.mean()), n_diff_gt_0_2=int(big.sum()),
                          n_diff_gt_0_2_ambiguous=int((big & ap["amb"].values).sum()),
                          n_diff_gt_0_1=int((diff > 0.1).sum())))
    if frows:
        pd.DataFrame(frows).to_csv(os.path.join(od, "freq_concordance.csv"), index=False, encoding="utf-8")
    # 雙晶片者一致率
    if len(have) == 2:
        dv = pd.read_parquet(os.path.join(pd_, "dual_variants.parquet"))
        z1 = np.load(os.path.join(ctx.der_check, f"dual_{tag}_TWB1.npz"))
        z2 = np.load(os.path.join(ctx.der_check, f"dual_{tag}_TWB2.npz"))
        # 兩檔的雙晶片者依 lab_info 同一順序排列(dual_pairs 的輸出順序相同)
        assert z1["dual"].shape[1] == z2["dual"].shape[1]
        r1 = pd.Series(np.arange(len(z1["rows"])), index=z1["rows"])
        r2 = pd.Series(np.arange(len(z2["rows"])), index=z2["rows"])
        G1 = z1["dual"][r1[dv["row_TWB1"].values].values].astype(np.int16)
        G2 = z2["dual"][r2[dv["row_TWB2"].values].values].astype(np.int16)
        # 轉成同一個等位基因(該位點計分檔 effect allele)的個數
        e1 = dv["effA1_TWB1"].values[:, None].astype(bool)
        e2 = dv["effA1_TWB2"].values[:, None].astype(bool)
        m1, m2 = G1 < 0, G2 < 0
        E1 = np.where(e1, G1, 2 - G1)
        E2 = np.where(e2, G2, 2 - G2)
        anym = m1 | m2
        same = (E1 == E2) & ~anym
        diffm = (E1 != E2) & ~anym
        per_person_disc = diffm.sum(0)
        per_var_disc = diffm.sum(1)
        drow = [dict(項目="雙晶片者人數(兩份插補都在)", 值=mask_n(G1.shape[1])),
                dict(項目="檢查位點數(先導分數 S 內固定種子隨機)", 值=int(G1.shape[0])),
                dict(項目="基因型對數", 值=int(G1.size)),
                dict(項目="一致的基因型對數(兩邊皆非缺失且相同)", 值=int(same.sum())),
                dict(項目="不一致的基因型對數", 值=int(diffm.sum())),
                dict(項目="任一邊缺失的對數", 值=int(anym.sum())),
                dict(項目="兩邊皆缺失的對數", 值=int((m1 & m2).sum())),
                dict(項目="一致率(兩邊皆非缺失者中)", 值=float(same.sum() / max(1, (~anym).sum()))),
                dict(項目="至少一個不一致基因型的人數", 值=mask_n(int((per_person_disc > 0).sum()))),
                dict(項目="至少一個不一致的位點數", 值=int((per_var_disc > 0).sum())),
                dict(項目="缺失型態相同的對數(兩邊同為缺失或同為非缺失)", 值=int((m1 == m2).sum()))]
        pd.DataFrame(drow).to_csv(os.path.join(od, "dual_chip_concordance.csv"), index=False, encoding="utf-8")
        log(f"  雙晶片一致:一致 {int(same.sum()):,},不一致 {int(diffm.sum()):,},任一缺失 {int(anym.sum()):,}")
    # 位點層級彙總:TWB1 的 A1 應是次要等位基因(驗證 2-bit 編碼方向)
    for c in have:
        v = vstats[c]
        log(f"  {c}:計分位點中 A1 頻率 ≤0.5 的比例 {float((v['a1_freq'] <= 0.5).mean()):.4f}")
    log("[post] 完成")


# ======================================================================
def md_table(df):
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(x) else (f"{x:.4f}" if isinstance(x, float) else str(x)) for x in r) + " |")
    return "\n".join(out)


def write_run_log(ctx, tag, sel, args, log, t_start):
    pd_ = prep_dir(ctx, tag)
    od = out_dir(ctx, tag)
    prep = json.load(open(os.path.join(pd_, "prep.json"))) if os.path.exists(os.path.join(pd_, "prep.json")) else {}
    L = [f"# 計分執行紀錄({tag})", "",
         f"- 產生時間:{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')};指令:`{' '.join(sys.argv)}`",
         f"- 本次執行耗時:{(time.time() - t_start) / 60:.1f} 分",
         f"- Python {platform.python_version()};numpy {np.__version__};pandas {pd.__version__};"
         f"scipy {__import__('scipy').__version__};pyarrow {__import__('pyarrow').__version__};"
         f"BLAS 執行緒(環境變數 OPENBLAS_NUM_THREADS)={os.environ.get('OPENBLAS_NUM_THREADS', '未設')}",
         f"- 主機:{platform.node()};{os.cpu_count()} 核", f"- 亂數種子:{SEED}", "",
         "## 輸入檔", "", "| 檔案 | 位元組 | 修改時間 | MD5 |", "|---|---|---|---|"]
    for c in CHIPS:
        sp = ctx.chips[c]
        for ext in (".bim", ".fam", ".infoscore.txt"):
            s = file_stamp(sp["prefix"] + ext)
            L.append(f"| {os.path.basename(sp['prefix'] + ext)} | {s.get('bytes', '')} | {s.get('mtime', '')} | (官方 md5 檔見下) |")
        s = file_stamp(sp["zip"])
        L.append(f"| {os.path.basename(sp['zip'])}(zip) | {s.get('bytes', '')} | {s.get('mtime', '')} | — |")
    for m in prep.get("metas", []):
        L.append(f"| {m.get('file', '')} | {m.get('file_bytes', '')} | {m.get('file_mtime', '')} | {m.get('file_md5', '')} |")
    for extra in (ctx.selected, ctx.analysis_base, ctx.lab_info, ctx.score_check):
        s = file_stamp(extra)
        L.append(f"| {os.path.basename(extra)} | {s.get('bytes', '不存在')} | {s.get('mtime', '')} | — |")
    L += ["", "## 串流", ""]
    for c in CHIPS:
        p = os.path.join(pd_, f"stream_{c}.json")
        if os.path.exists(p):
            s = json.load(open(p))
            off = ""
            md5f = ctx.chips[c]["prefix"] + ".md5"
            if os.path.exists(md5f):
                for line in open(md5f):
                    if line.strip().endswith(".bed"):
                        off = line.split()[0]
            L.append(f"- {c}:樣本 {s['N']:,};bed 位點 {s.get('M', '')};計分位點聯集 {s['n_union']:,};紀錄 {s['n_records']:,};"
                     f"G 欄 {s['Cg']}、M 欄 {s['Cm']};區塊 {s['block']} 位點;串流 {s['seconds'] / 60:.1f} 分"
                     f"(其中計算 {s['compute_seconds'] / 60:.1f} 分);記憶體峰值 {s['peak_mb']:.0f} MB;"
                     f"解壓後 bed MD5 {s.get('md5', '')}(官方 {off};{'相符' if off and off == s.get('md5') else '不符或未核'});"
                     f"zip CRC 由 zipfile 於讀到檔尾時檢查(通過才會完成);完成時間 {s['time_end']}")
        else:
            L.append(f"- {c}:尚未串流")
    L += ["", "## 位點數(每分數 × 晶片;詳見 match_report.csv)", ""]
    rp = os.path.join(od, "match_report.csv")
    if os.path.exists(rp):
        r = pd.read_csv(rp)
        cols = [c for c in ("pgs_id", "chip", "status", "n_file", "n_matched", "n_S", "wprop_S", "low_match_flag")
                if c in r.columns]
        L.append(md_table(r[cols]))
    with open(os.path.join(ctx.out_mid, "scoring_run_log.md") if not ctx.is_test else os.path.join(od, "scoring_run_log.md"),
              "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n\n")


def main(argv=None, ctx=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="pilot")
    ap.add_argument("--chip", default="both", choices=["TWB1", "TWB2", "both"])
    ap.add_argument("--stage", default="all", choices=["all", "prepare", "stream", "post"])
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    ctx = ctx or Ctx()
    tag = args.tag or (args.scores if args.scores in ("pilot", "all") else "custom")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log = Log(os.path.join(ctx.logdir, f"scoring_{tag}_{args.chip}_{args.stage}_{stamp}.log"))
    t0 = time.time()
    sel = select_scores(ctx, args.scores)
    log(f"分數 {len(sel)} 個:{', '.join(sel['pgs_id'])};晶片 {args.chip};階段 {args.stage}")
    if args.stage in ("all", "prepare"):
        prepare(ctx, sel, tag, log)
    if args.stage in ("all", "stream"):
        for c in (CHIPS if args.chip == "both" else (args.chip,)):
            stream_chip(ctx, tag, c, sel, log)
    if args.stage in ("all", "post", "stream"):
        post(ctx, tag, sel, log)
    write_run_log(ctx, tag, sel, args, log, t0)
    log(f"全部完成,{(time.time() - t0) / 60:.1f} 分")


if __name__ == "__main__":
    main()
