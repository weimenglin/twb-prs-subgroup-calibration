#!/usr/bin/env python3
"""步驟 0-2:由 analysis_base.parquet 產生彙總輸出與凍結表(計畫 4.4、表 S6、S20、表 2)。

輸出(全部只含彙總;人數 <10 遮蔽並做次級遮蔽)到 03_中間結果/step0_frozen/:
sample_flow.csv、retention_by_subgroup.csv、trait_availability.csv、frozen_counts.csv、frozen_analyzable_summary.csv、
frozen_test_counts.csv、table2_descriptives.csv、pc1_meaning.csv、phenotype_definitions.csv、unit_check.csv、
binary_truth_tables.csv、station_region_map.csv、fold_balance.csv、checks.md、frozen_manifest.csv。
"""
import os, sys, re, glob
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p0_lib import *  # noqa

def say(*a):
    print("[02]", *a, flush=True)

D = pd.read_parquet(BASE_PARQUET)
for c in D.columns:
    if str(D[c].dtype) == "string":
        D[c] = D[c].astype(object).where(D[c].notna(), None)
N_LINK = len(D)
A = D.in_analysis_pop.values.astype(bool)
DA = D[A].reset_index(drop=True)
checks = []          # checks.md 的段落
def md(s=""):
    checks.append(s)

fmt_p = lambda x: f"{x:.4f}"

# ================================================================ 1. 樣本流程
flow_steps = [
    ("1 可連結", np.ones(N_LINK, bool)),
    ("2 每人一筆(雙晶片者保留 TWB1)", np.ones(N_LINK, bool)),
    ("3 去親緣", D.in_unrelated.values),
    ("4 年齡性別不缺", D.in_unrelated.values & D.age_sex_ok.values),
    ("5 排除有定序樣本名稱者", D.in_unrelated.values & D.age_sex_ok.values & ~D.has_wgs_name.values),
    ("6 在官方 PCA 檔(分析母群)", A),
]
rows = []
all_ok = True
for (name, m), (kname, kval) in zip(flow_steps, KNOWN_FLOW):
    n = int(m.sum()); ok = (n == kval); all_ok &= ok
    rows.append({"步驟": name, "人數": n, "已知人數": kval, "一致": "是" if ok else "否"})
extra = [("(附)其中雙晶片者(可連結)", int(D.dual_chip.sum())),
         ("(附)可連結者中保留 TWB1 / TWB2:TWB1", int((D.chip == "TWB1").sum())),
         ("(附)可連結者中保留 TWB1 / TWB2:TWB2", int((D.chip == "TWB2").sum())),
         ("(附)10.6(i) 不去親緣母群(可連結、每人一筆、年齡性別不缺、排除定序者、在 PCA 檔)", int(D.in_pop_norelate.sum())),
         ("(附)10.6(ii) 定序者加回(去親緣、年齡性別不缺、在 PCA 檔)", int(D.in_pop_with_wgs.sum())),
         ("(附)分析母群中基本共變項(年齡、性別、晶片、PC1–PC10)不缺", int(DA[BASIC_COV].notna().all(axis=1).sum()))]
for name, n in extra:
    rows.append({"步驟": name, "人數": mask_val(n), "已知人數": "", "一致": ""})
flow = pd.DataFrame(rows)
write_csv(flow, "sample_flow.csv")
say("樣本流程一致:", all_ok)

# 子群人數與已知數字
sub_rows = []
sub_ok = True
fac_col = {"性別": "sex_lab", "年齡層": "age_grp", "教育程度": "edu4", "晶片": "chip", "收案期": "period", "晶片×收案期": "chip_period", "父母籍貫": "origin"}
for (fac, lev), kval in KNOWN_SUB.items():
    n = int((DA[fac_col[fac]] == lev).sum()); ok = n == kval; sub_ok &= ok
    sub_rows.append((fac, lev, n, kval, ok))
n_edu_miss = int(DA.edu4.isna().sum())
sub_ok &= (n_edu_miss == KNOWN_EDU_MISSING)
sub_rows.append(("教育程度", "(缺失)", n_edu_miss, KNOWN_EDU_MISSING, n_edu_miss == KNOWN_EDU_MISSING))
say("子群人數一致:", sub_ok)

# ================================================================ 2. 保留率(表 S20)
ret = []
for fac, col, levels in (("性別", "sex_lab", ["男", "女"]), ("年齡層", "age_grp", AGE_LEVELS),
                         ("教育程度", "edu4", EDU_LEVELS + [None]), ("晶片", "chip", ["TWB1", "TWB2"])):
    for lev in levels:
        ml = D[col].isna() if lev is None else (D[col] == lev)
        nl = int(ml.sum()); na = int((ml & A).sum())
        ret.append({"面向": fac, "子群": "(缺失)" if lev is None else lev, "可連結人數": nl, "分析母群人數": na,
                    "保留率": fmt_p(na / nl) if nl >= 10 and na >= 10 and nl - na >= 10 else ""})
ret.append({"面向": "全體", "子群": "全體", "可連結人數": N_LINK, "分析母群人數": int(A.sum()), "保留率": fmt_p(A.sum() / N_LINK)})
ret = pd.DataFrame(ret)
for c in ("可連結人數", "分析母群人數"):
    ret[c] = ret[c].map(mask_val)
write_csv(ret, "retention_by_subgroup.csv")

# ================================================================ 3. 可用率(最終定義;可連結 145,949 人)
av = []
for t in TRAITS:
    nl = int(D[t].notna().sum()); na = int(DA[t].notna().sum())
    ns = int((DA[t].notna() & DA[BASIC_COV].notna().all(axis=1)).sum())
    av.append({"trait": t, "性狀": TRAIT_ZH[t], "類型": "數量" if t in QUANT else "二元",
               "可連結樣本可判定人數": mask_val(nl), "可連結樣本人數": N_LINK, "可用率(可連結)": fmt_p(nl / N_LINK),
               "≥90%": "是" if nl / N_LINK >= 0.90 else "否(標示;未剔除,交 lead)",
               "分析母群可判定人數": mask_val(na), "可用率(分析母群)": fmt_p(na / A.sum()), "分析樣本人數(另需基本共變項不缺)": mask_val(ns)})
av = pd.DataFrame(av)
write_csv(av, "trait_availability.csv")
low_av = av[av["≥90%"] != "是"]

# ================================================================ 4. 凍結表(計畫 4.4;表 S6)
# ---- 列(子群)
row_def = [("全體", "全體", "全體", np.ones(len(DA), bool), False)]
facet_rows = {}
for fac, col, levels, kind in FACETS:
    idxs = []
    for lev in levels:
        idxs.append(len(row_def)); row_def.append((kind, fac, lev, (DA[col] == lev).values, False))
    un = DA[col].isna().values
    if un.any():
        idxs.append(len(row_def)); row_def.append((kind, fac, "(未歸組)", un, True))
    facet_rows[fac] = idxs
row_of = {(r[1], r[2]): i for i, r in enumerate(row_def)}
# ---- 角色
F = DA.fold5.astype(int).values
cc = DA.conf_cal.astype(bool).values
role_def = [("all", "全體分析樣本", np.ones(len(DA), bool), False)]
for k in range(1, 6):
    role_def.append((f"f{k}_eval", f"外層第 {k} 折:評估部分", F == k, False))
    role_def.append((f"f{k}_train", f"外層第 {k} 折:訓練部分(其餘 4 折)", F != k, False))
    role_def.append((f"f{k}_train_cal", f"外層第 {k} 折訓練部分內:conformal 校正集(conf_cal)", (F != k) & cc, False))
    role_def.append((f"f{k}_train_rest", f"外層第 {k} 折訓練部分內:conformal 以外(R2 訓練)", (F != k) & ~cc, False))
    for j in range(1, 6):
        if j != k:
            role_def.append((f"f{k}_inner{j}_train", f"外層第 {k} 折的內層交叉擬合:內層評估折 {j} 時的內層訓練部分(其餘 3 折;內層評估部分 = 外層第 {j} 折)",
                             (F != k) & (F != j), False))
st, s2, sr = DA.split_time.values, DA.split_twb2.values, DA.split_region.values
role_def += [("time_train", "8.5 時間切分:訓練(2008–2017)", st == "train", False), ("time_eval", "8.5 時間切分:評估(2018–2021)", st == "eval", False),
             ("twb2_train", "8.5 只用 TWB2 訓練:訓練(TWB2 且 2008–2017)", s2 == "train", False), ("twb2_eval", "8.5 只用 TWB2 訓練:評估(2018–2021)", s2 == "eval", False),
             ("twb2_unused", "(輔助)只用 TWB2 切分未使用者", pd.isna(s2), True)]
for r in REGION_LEVELS:
    role_def.append((f"region_{r}_eval", f"8.5 留一區(評估區={r}):評估", sr == r, False))
    role_def.append((f"region_{r}_train", f"8.5 留一區(評估區={r}):訓練(其餘三區)", pd.notna(sr) & (sr != r), False))
role_def.append(("region_none", "(輔助)無地區者", pd.isna(sr), True))
assert not pd.isna(st).any(), "時間切分有未歸類者"
role_ix = {r[0]: i for i, r in enumerate(role_def)}
NR, NC = len(row_def), len(role_def)
Smat = np.stack([r[3] for r in row_def], axis=1).astype(np.float64)
Rmat = np.stack([r[2] for r in role_def], axis=1).astype(np.float64)
base = (Smat.T @ Rmat).round().astype(np.int64)
structural = base == 0
row_aux = np.array([r[4] for r in row_def]); role_aux = np.array([r[3] for r in role_def])

# ---- 關係式(與性狀無關,只依列與角色)
def rel_templates():
    rr = []   # list of list of (row, role)
    for i in range(NR):
        a = role_ix["all"]
        rr.append([(i, a)] + [(i, role_ix[f"f{k}_eval"]) for k in range(1, 6)])
        for k in range(1, 6):
            rr.append([(i, a), (i, role_ix[f"f{k}_eval"]), (i, role_ix[f"f{k}_train"])])
            rr.append([(i, role_ix[f"f{k}_train"]), (i, role_ix[f"f{k}_train_cal"]), (i, role_ix[f"f{k}_train_rest"])])
            for j in range(1, 6):
                if j != k:
                    rr.append([(i, role_ix[f"f{k}_train"]), (i, role_ix[f"f{j}_eval"]), (i, role_ix[f"f{k}_inner{j}_train"])])
        rr.append([(i, a), (i, role_ix["time_train"]), (i, role_ix["time_eval"])])
        rr.append([(i, a), (i, role_ix["twb2_train"]), (i, role_ix["twb2_eval"]), (i, role_ix["twb2_unused"])])
        rr.append([(i, a)] + [(i, role_ix[f"region_{r}_eval"]) for r in REGION_LEVELS] + [(i, role_ix["region_none"])])
        for r in REGION_LEVELS:
            rr.append([(i, a), (i, role_ix[f"region_{r}_train"]), (i, role_ix[f"region_{r}_eval"]), (i, role_ix["region_none"])])
    for c in range(NC):
        for fac, idxs in facet_rows.items():
            rr.append([(0, c)] + [(i, c) for i in idxs])
        for s in ("男", "女"):
            rr.append([(row_of[("性別", s)], c)] + [(row_of[("性別×年齡層", f"{s} {a}")], c) for a in AGE_LEVELS])
        for a in AGE_LEVELS:
            rr.append([(row_of[("年齡層", a)], c)] + [(row_of[("性別×年齡層", f"{s} {a}")], c) for s in ("男", "女")])
        for ch in ("TWB1", "TWB2"):
            rr.append([(row_of[("晶片", ch)], c)] + [(row_of[("晶片×收案期", f"{ch} {p}")], c) for p in PERIOD_LEVELS if ("晶片×收案期", f"{ch} {p}") in row_of])
        for p in PERIOD_LEVELS:
            rr.append([(row_of[("收案期", p)], c)] + [(row_of[("晶片×收案期", f"{ch} {p}")], c) for ch in ("TWB1", "TWB2") if ("晶片×收案期", f"{ch} {p}") in row_of])
    return rr
REL = rel_templates()
cov_ok = DA[BASIC_COV].notna().all(axis=1).values

out_rows = []
hidden_all = {}          # (trait, row, role) -> (hide_n, hide_case, hide_ctrl)
true_counts = {}
for t in TRAITS:
    binary = t in BINARY
    v = DA[t].notna().values & cov_ok
    meas = [v]
    if binary:
        y = DA[t].values
        meas += [v & (y == 1), v & (y == 0)]
    nm = len(meas)
    vals = np.stack([((Smat * m[:, None]).T @ Rmat).round().astype(np.int64) for m in meas], axis=2)   # NR×NC×nm
    flat = vals.ravel()
    cid = lambda i, c, m: (i * NC + c) * nm + m
    known0 = np.repeat(structural[:, :, None], nm, axis=2).ravel()
    aux = np.repeat((row_aux[:, None] | role_aux[None, :])[:, :, None], nm, axis=2).ravel()
    published = ~aux & ~known0
    sens_aux = aux & ~known0 & (flat < 10)
    rels = []
    for tpl in REL:
        for m in range(nm):
            r = [cid(i, c, m) for (i, c) in tpl if not structural[i, c]]
            if len(r) > 1:
                rels.append(r)
    if binary:
        for i in range(NR):
            for c in range(NC):
                if not structural[i, c]:
                    rels.append([cid(i, c, 0), cid(i, c, 1), cid(i, c, 2)])
    # 結構性為 0 的格視為已知 → 在 suppress 中當作「公開且不需保護」;為避免被當成 <10 主遮蔽,暫給大值
    vv = flat.copy(); vv[known0] = 10 ** 9
    hid = suppress(vv, published | known0, sens_aux, rels).reshape(NR, NC, nm)
    for i in range(NR):
        if row_aux[i]:
            continue
        kind, fac, lev, _, _ = row_def[i]
        for c in range(NC):
            if role_aux[c] or structural[i, c]:
                continue
            n = int(vals[i, c, 0])
            if binary:
                ca, co = int(vals[i, c, 1]), int(vals[i, c, 2])
                ok = (ca >= 100) and (co >= 100)
                why = "" if ok else ";".join(x for x in (["病例 <100"] if ca < 100 else []) + (["對照 <100"] if co < 100 else []))
            else:
                ca = co = None
                ok = n >= 1000
                why = "" if ok else "分析樣本 <1,000"
            h = hid[i, c]
            out_rows.append({"trait": t, "性狀": TRAIT_ZH[t], "類型": "二元" if binary else "數量", "面向類別": kind, "面向": fac, "子群": lev,
                             "資料角色": role_def[c][0], "資料角色說明": role_def[c][1],
                             "可判定人數": LT10 if h[0] else n,
                             "病例數": (LT10 if h[1] else ca) if binary else "", "對照數": (LT10 if h[2] else co) if binary else "",
                             "判定": "可分析" if ok else "人數不足,未分析", "不足原因": why})
            true_counts[(t, i, c)] = (n, ca, co, ok)
            hidden_all[(t, i, c)] = tuple(bool(x) for x in h)
    say("凍結表", t, "完成")
FZ = pd.DataFrame(out_rows)
write_csv(FZ, "frozen_counts.csv")

# ---- 可分析子群摘要(主要面向,全體分析樣本)
summ = []
for t in TRAITS:
    for fac, col, levels, kind in FACETS:
        sub = FZ[(FZ.trait == t) & (FZ.面向 == fac) & (FZ.資料角色 == "all")]
        okl = sub[sub.判定 == "可分析"].子群.tolist(); bad = sub[sub.判定 != "可分析"].子群.tolist()
        # 所有角色都可分析的子群(供參考)
        sub_all = FZ[(FZ.trait == t) & (FZ.面向 == fac) & FZ.子群.isin(okl)]
        bad_any = sorted(set(sub_all[sub_all.判定 != "可分析"].子群), key=lambda x: levels.index(x))
        summ.append({"trait": t, "性狀": TRAIT_ZH[t], "類型": "二元" if t in BINARY else "數量", "面向": fac, "面向類別": kind,
                     "規定子群數": len(levels), "可分析子群數": len(okl), "可分析子群": "、".join(okl), "人數不足子群": "、".join(bad),
                     "可檢定(可分析子群≥2)": "是" if len(okl) >= 2 else "否", "全部子群可分析": "是" if not bad else "否",
                     "可分析但在某些資料角色人數不足的子群": "、".join(bad_any)})
SUMM = pd.DataFrame(summ)
write_csv(SUMM, "frozen_analyzable_summary.csv")

# ---- 確認性檢定族的檢定數(計畫 9.3):由凍結表與 prs_selected.csv 確定
sel = pd.read_csv(C.SELECTED)
sel = sel[sel.in_study == "yes"]
tc_rows = []
famA = famB = famA_t = famB_t = 0
for t in TRAITS:
    s = sel[sel.trait == TRAIT_PRS_NAME[t]]
    n_ind = int(s.category.isin(["b", "c"]).sum()); n_tpmi = int((s.category == "a").sum())
    prim = SUMM[(SUMM.trait == t) & (SUMM.面向類別 == "主要")]
    n_fac = int((prim["可檢定(可分析子群≥2)"] == "是").sum())
    a_ = n_ind * n_fac; b_ = n_ind * n_fac * (2 if t in BINARY else 1)
    at = n_tpmi * n_fac; bt = n_tpmi * n_fac * (2 if t in BINARY else 1)
    famA += a_; famB += b_; famA_t += at; famB_t += bt
    tc_rows.append({"trait": t, "性狀": TRAIT_ZH[t], "類型": "二元" if t in BINARY else "數量", "獨立分數數": n_ind, "TPMI 分數數": n_tpmi,
                    "可檢定主要面向數": n_fac, "族A檢定數(獨立;E1或E3)": a_, "族B檢定數(獨立;E2或E4斜率+log(O/E))": b_,
                    "TPMI族A檢定數": at, "TPMI族B檢定數": bt,
                    "不可檢定的主要面向": "、".join(prim[prim["可檢定(可分析子群≥2)"] == "否"].面向)})
tc_rows.append({"trait": "合計", "性狀": "", "類型": "", "獨立分數數": int(sum(r["獨立分數數"] for r in tc_rows)), "TPMI 分數數": int(sum(r["TPMI 分數數"] for r in tc_rows)),
                "可檢定主要面向數": "", "族A檢定數(獨立;E1或E3)": famA, "族B檢定數(獨立;E2或E4斜率+log(O/E))": famB, "TPMI族A檢定數": famA_t, "TPMI族B檢定數": famB_t,
                "不可檢定的主要面向": ""})
write_csv(pd.DataFrame(tc_rows), "frozen_test_counts.csv")

# ================================================================ 5. 表 2 描述
t2 = []
for i, (kind, fac, lev, m, aux) in enumerate(row_def):
    if aux:
        continue
    X = DA[m]
    n = len(X); nf = int((X.sex == 2).sum()); nmale = n - nf
    rec = {"面向類別": kind, "面向": fac, "子群": lev, "人數": mask_val(n),
           "年齡平均": round(float(X.age.mean()), 2), "年齡標準差": round(float(X.age.std()), 2),
           "女性比例": fmt_p(nf / n) if (nf >= 10 and nmale >= 10) or nf == 0 or nmale == 0 else ""}
    for t in QUANT:
        col = f"{t}_raw" if QUANT[t][2] else t
        x = X[col][X[t].notna() & X[BASIC_COV].notna().all(axis=1)]
        ok = len(x) >= 10
        rec[f"{TRAIT_ZH[t]} 平均"] = round(float(x.mean()), 3) if ok else ""
        rec[f"{TRAIT_ZH[t]} 標準差"] = round(float(x.std()), 3) if ok else ""
    for t in BINARY:
        n_, ca, co, _ = true_counts[(t, i, role_ix["all"])]
        h = hidden_all[(t, i, role_ix["all"])]
        rec[f"{TRAIT_ZH[t]} 病例比例"] = fmt_p(ca / n_) if not (h[1] or h[2] or h[0]) else ""
    t2.append(rec)
T2 = pd.DataFrame(t2)
write_csv(T2, "table2_descriptives.csv")

# ================================================================ 6. PC1 代表什麼(4.2)
pm = []
ct = pd.crosstab(DA.pc1_q, DA.origin).reindex(index=Q_LEVELS, columns=ORIGIN_LEVELS).fillna(0)
t_ = mask_table(ct).reset_index().rename(columns={"index": "PC1 四分位", "pc1_q": "PC1 四分位"}); t_.insert(0, "交叉", "PC1 四分位 × 父母籍貫(人數)")
pm.append(t_)
reg = DA.region.fillna("(未歸組)")
ct = pd.crosstab(DA.pc1_q, reg).reindex(index=Q_LEVELS, columns=REGION_LEVELS + ["(未歸組)"]).fillna(0)
t_ = mask_table(ct).reset_index().rename(columns={"index": "PC1 四分位", "pc1_q": "PC1 四分位"}); t_.insert(0, "交叉", "PC1 四分位 × 收案地區(人數)")
pm.append(t_)
PM = pd.concat(pm, ignore_index=True)
PM.columns = [str(c) for c in PM.columns]
# 平均 PC1(依籍貫、地區)
mrows = []
for lab, col, levels in (("父母籍貫", "origin", ORIGIN_LEVELS), ("收案地區", "region", REGION_LEVELS)):
    for lev in levels:
        x = DA.PC1[DA[col] == lev]
        mrows.append({"交叉": f"PC1 平均與標準差(依{lab})", "PC1 四分位": lev, "PC1 平均": f"{x.mean():.3g}" if len(x) >= 10 else "",
                      "PC1 標準差": f"{x.std():.3g}" if len(x) >= 10 else "", "人數": str(mask_val(len(x)))})
PM = pd.concat([PM, pd.DataFrame(mrows)], ignore_index=True)
write_csv(PM, "pc1_meaning.csv")

# ================================================================ 7. 駐站 → 縣市 → 地區對應
stn = pd.read_excel(STATION_CODEBOOK, sheet_name="駐站代碼", dtype=str).iloc[:, :2]
stn.columns = ["代碼", "站名"]
codes = sorted(set(stn.代碼) | set(D.station.dropna()))
sm = []
for c in codes:
    cty, b, note = STATION_COUNTY.get(c, (None, "X", "代碼表無此代碼"))
    name = stn.set_index("代碼").站名.get(c, "(代碼表無此代碼)")
    reg_ = REGION_OF_COUNTY.get(cty) if (b in INCLUDE_BASIS and cty) else None
    nl = int((D.station == c).sum()); na = int((DA.station == c).sum())
    sm.append({"駐站代碼": c, "站名": name, "縣市": cty or "(無法判定)", "地區": reg_ or "(不納入)",
               "判定依據": {"A": "站名含縣市名", "B": "站名含鄉鎮市區名或地方簡稱", "K": "站名不含地名;依所指醫院/單位所在地(一般知識)",
                         "X": "無法由站名或代碼表判定縣市", "Z": "縣市可判定但不在計畫 4.3 的北中南東對應表"}[b],
               "說明": note, "可連結人數": nl, "分析母群人數": na})
SM = pd.DataFrame(sm)
nmiss_l = int(D.station.isna().sum()); nmiss_a = int(DA.station.isna().sum())
SM = pd.concat([SM, pd.DataFrame([{"駐站代碼": "(缺失)", "站名": "", "縣市": "", "地區": "(不納入)", "判定依據": "", "說明": "駐站欄缺失",
                                   "可連結人數": nmiss_l, "分析母群人數": nmiss_a}])], ignore_index=True)
SM = SM[(SM.可連結人數 > 0) | (SM.駐站代碼.isin(stn.代碼))]
for lev in REGION_LEVELS + ["(不納入)"]:
    s_ = SM[SM.地區 == lev]
    SM = pd.concat([SM, pd.DataFrame([{"駐站代碼": f"小計:{lev}", "站名": "", "縣市": "", "地區": lev, "判定依據": "", "說明": "",
                                       "可連結人數": int(s_.可連結人數.sum()), "分析母群人數": int(s_.分析母群人數.sum())}])], ignore_index=True)
# 遮蔽:站別 <10 遮蔽;同一地區內若恰一站被遮蔽,再遮蔽次小站(小計可反推)
for col in ("可連結人數", "分析母群人數"):
    vals = SM[col].astype(int).values
    rels = []
    for lev in REGION_LEVELS + ["(不納入)"]:
        tot = SM.index[(SM.駐站代碼 == f"小計:{lev}")].tolist()
        parts = SM.index[(SM.地區 == lev) & ~SM.駐站代碼.str.startswith("小計")].tolist()
        rels.append(tot + parts)
    tot_all = SM.index[SM.駐站代碼.str.startswith("小計")].tolist()
    hid = suppress(vals, np.ones(len(vals), bool), np.zeros(len(vals), bool), rels)
    SM[col] = [LT10 if h else int(x) for h, x in zip(hid, vals)]
write_csv(SM, "station_region_map.csv")

# ================================================================ 8. 表型定義與處理計數
pc = pd.read_csv(os.path.join(C.DERIVED, "_phenotype_processing_counts.csv"), dtype=str).fillna("")
defs = []
DEF_TXT = {
    "egfr": "CKD-EPI 2021(不含種族係數):142 × min(Scr/κ,1)^α × max(Scr/κ,1)^−1.200 × 0.9938^年齡 × 1.012[女];κ=0.7/0.9、α=−0.241/−0.302(女/男)",
    "sbp": "同次訪視可得讀數(最多 3 回)的平均;每回讀數先做合理範圍檢查", "dbp": "同次訪視可得讀數(最多 3 回)的平均;每回讀數先做合理範圍檢查",
    "tscore": "跟骨超音波 T-score(體檢檔 T_SCORE)", "bodyfat": "體檢檔 release_list_measure.csv 的 BODY_FAT_RATE(非 Tanita 體脂檔)",
}
for t, (zh, col, logt, ucol, uok, _) in QUANT.items():
    r = pc[pc.trait == t]
    d = {"trait": t, "性狀": zh, "類型": "數量", "來源欄位": col, "單位欄": ucol or "", "接受的單位寫法(皆為同一單位)": " | ".join(uok) if uok else "",
         "轉換": ("自然對數(另存原始尺度 " + t + "_raw)" if logt else "無"), "定義說明": DEF_TXT.get(t, "偵測下限字串以下限一半代入 → 合理範圍外設缺失 → " + ("取對數" if logt else "不轉換"))}
    if len(r):
        d.update({k: v for k, v in r.iloc[0].items() if k not in ("trait", "來源欄位", "單位欄")})
    defs.append(d)
r = pc[pc.trait.str.startswith("fpg")]
defs.append({"trait": "fpg", "性狀": "空腹血糖(僅用於第二型糖尿病判定)", "類型": "輔助", "來源欄位": "FASTING_GLUCOSE", "單位欄": "FASTING_GLUCOSE_UNIT",
             "接受的單位寫法(皆為同一單位)": "mg/dL", "轉換": "無", "定義說明": "空腹 ≥ 8 小時者才使用", **{k: v for k, v in r.iloc[0].items() if k not in ("trait", "來源欄位", "單位欄")}})
r = pc[pc.trait == "fast_hours"]
defs.append({"trait": "fast_hours", "性狀": "空腹時數", "類型": "輔助", "來源欄位": "FAST_TIME", "定義說明": "解析「X 小時 Y 分」;無法解析或缺失 → 視同未空腹",
             **{k: v for k, v in r.iloc[0].items() if k not in ("trait", "來源欄位", "單位欄")}})
BDEF = {
    "t2d": ("HbA1c ≥ 6.5%;空腹(≥8 小時)血糖 ≥ 126;自述糖尿病(兩層題)", "HbA1c < 6.5 且自述無;有空腹血糖者另須 < 126(未空腹/空腹未知/血糖缺 → 略過)",
            "DIABETES_SELF_KIND 恰為「第一型」或「妊娠型」者設為未定(同時填「第二型」者不排除,見回報)"),
    "htn": ("平均收縮壓 ≥ 140 或平均舒張壓 ≥ 90;自述高血壓", "收縮壓與舒張壓平均皆有值且未達標準,且自述無", "第一層 = HYPERTENSION(自己或家人);上層 HEART_BLOOD_TUBE 不參與判定"),
    "gout": ("自述痛風", "自述無痛風", "第一層 = GOUT;上層 ORTHOPEDICS_ARTICULUS 不參與判定"),
    "hchol": ("LDL-C ≥ 160 或總膽固醇 ≥ 240;自述高血脂", "LDL-C 與總膽固醇皆有值且未達標準,且自述無", "第一層 = HYPERLIPIDEMIA;上層 HEART_BLOOD_TUBE 不參與判定"),
    "lowegfr": ("eGFR < 60", "eGFR ≥ 60", "單次量測"),
    "obesity": ("BMI ≥ 27", "BMI < 27", "敏感度 obesity30:BMI ≥ 30"),
}
for t, (case, ctrl, note) in BDEF.items():
    defs.append({"trait": t, "性狀": TRAIT_ZH[t], "類型": "二元", "來源欄位": case, "定義說明": f"病例:{case}。對照:{ctrl}。{note}。自述兩層題:第二層(自己)=1 且第一層非 0 → 有;第一層=0(第二層非 1)或第一層=1 且第二層=0 → 無;其餘(第一層有而第二層缺、兩層皆缺、第一層 0 而第二層 1)→ 缺失",
                 "最終非缺失": mask_val(int(D[t].notna().sum()))})
for t, txt in (("t2d_lab", "10.4 只含檢驗值:HbA1c、空腹血糖(第一型/妊娠型仍排除)"), ("htn_lab", "10.4 只含檢驗值:血壓"),
               ("hchol_lab", "10.4 只含檢驗值:LDL-C、總膽固醇"), ("obesity30", "10.4 肥胖改 BMI ≥ 30")):
    defs.append({"trait": t, "性狀": txt, "類型": "二元(敏感度)", "最終非缺失": mask_val(int(D[t].notna().sum()))})
DEFS = pd.DataFrame(defs)
write_csv(DEFS, "phenotype_definitions.csv")

# 單位核對(重新讀單位欄,只做次數)
ucols = sorted({v[3] for v in QUANT.values() if v[3]} | {"FASTING_GLUCOSE_UNIT"})
ms = pd.read_csv(os.path.join(C.PHENO_NEW, "release_list_measure.csv"), dtype=str, encoding="utf-8-sig", usecols=["Release_No", "FOLLOW"] + ucols)
ms = ms[(ms.FOLLOW == "Baseline") & ms.Release_No.isin(set(D.Release_No))].drop_duplicates("Release_No")
ur = []
for t, (zh, col, logt, ucol, uok, _) in list(QUANT.items()) + [("fpg", ("空腹血糖", "FASTING_GLUCOSE", False, "FASTING_GLUCOSE_UNIT", ["mg/dL"], ""))]:
    if not ucol:
        continue
    vc = ms[ucol].fillna("(缺失)").str.strip().value_counts()
    for u, n in vc.items():
        ur.append({"trait": t, "性狀": zh, "單位欄": ucol, "單位值": u, "可連結人數": int(n), "接受": "是" if u in uok else ("(缺失)" if u == "(缺失)" else "否")})
UR = pd.DataFrame(ur)
vals = UR.可連結人數.values
rels = [UR.index[UR.trait == t].tolist() for t in UR.trait.unique()]   # 每個性狀合計 = 145,949(已知),等同一個關係式
tot_idx = []
UR2 = []
for t in UR.trait.unique():
    sub = UR[UR.trait == t]
    UR2.append(sub)
    UR2.append(pd.DataFrame([{"trait": t, "性狀": sub.性狀.iloc[0], "單位欄": sub.單位欄.iloc[0], "單位值": "合計", "可連結人數": int(sub.可連結人數.sum()), "接受": ""}]))
UR = pd.concat(UR2, ignore_index=True)
vals = UR.可連結人數.astype(int).values
rels = [[UR.index[(UR.trait == t) & (UR.單位值 == "合計")][0]] + UR.index[(UR.trait == t) & (UR.單位值 != "合計")].tolist() for t in UR.trait.unique()]
hid = suppress(vals, np.ones(len(vals), bool), np.zeros(len(vals), bool), rels)
UR["可連結人數"] = [LT10 if h else int(x) for h, x in zip(hid, vals)]
write_csv(UR, "unit_check.csv")
creat_units = UR[(UR.trait == "creat") & (UR.單位值 != "合計")]

# ================================================================ 9. 二元性狀真值表(可連結 145,949 人)
def st3(x, thr_pos):
    return np.where(pd.isna(x), "缺", np.where(thr_pos(x), "陽", "陰"))

def lab(v, d):
    return pd.Series(v, index=D.index).map(lambda z: d.get(z, z) if not (isinstance(z, float) and np.isnan(z)) else "缺")

def strv(s):
    return s.fillna("缺").astype(str)

out01 = lambda s: s.map({1.0: "病例", 0.0: "對照"}).fillna("未定")
TT = []
def truth(name, comps, outcome):
    df = pd.DataFrame({k: v.values for k, v in comps.items()})
    df["判定"] = outcome.values
    g = df.groupby(list(comps) + ["判定"], dropna=False).size().reset_index(name="人數")
    g["組合"] = g[list(comps)].apply(lambda r: ";".join(f"{k}={r[k]}" for k in comps), axis=1)
    g = g[["組合", "判定", "人數"]]
    subs = g.groupby("判定").人數.sum()
    rows_ = [{"性狀/邏輯": name, "組合": r.組合, "判定": r.判定, "人數": int(r.人數)} for r in g.itertuples()]
    rows_ += [{"性狀/邏輯": name, "組合": "(小計)", "判定": k, "人數": int(v)} for k, v in subs.items()]
    rows_ += [{"性狀/邏輯": name, "組合": "(合計)", "判定": "全部", "人數": int(g.人數.sum())}]
    T = pd.DataFrame(rows_)
    vals = T.人數.values
    rels = [[T.index[(T.組合 == "(合計)")][0]] + T.index[T.組合 == "(小計)"].tolist()]
    for k in subs.index:
        rels.append([T.index[(T.組合 == "(小計)") & (T.判定 == k)][0]] + T.index[(T.組合 != "(小計)") & (T.組合 != "(合計)") & (T.判定 == k)].tolist())
    hid = suppress(vals, np.ones(len(vals), bool), np.zeros(len(vals), bool), rels)
    T["人數"] = [LT10 if h else int(x) for h, x in zip(hid, vals)]
    TT.append(T)

for k, gate0 in (("dm", None), ("ht", "HEART_BLOOD_TUBE"), ("hl", "HEART_BLOOD_TUBE"), ("gout", "ORTHOPEDICS_ARTICULUS")):
    comps = {}
    if gate0:
        comps[f"上層({gate0})"] = strv(D[f"sr_{k}_l0"])
    comps["第一層(自己或家人)"] = strv(D[f"sr_{k}_l1"]); comps["第二層(自己)"] = strv(D[f"sr_{k}_l2"])
    truth(f"自述 {k.upper()}(兩層題)", comps, out01(D[f"sr_{k}"]).map({"病例": "自述有", "對照": "自述無", "未定": "缺失"}))
fast_state = np.where(D.fast_hours.isna(), "空腹時間未知", np.where(D.fasting8, "空腹≥8h", "空腹<8h"))
truth("T2D 空腹血糖條件", {"空腹": pd.Series(fast_state, index=D.index), "血糖≥126": pd.Series(st3(D.fpg, lambda x: x >= 126), index=D.index)},
      D.c_fpg.map({1.0: "陽", 0.0: "陰"}).fillna("略過"))
kind = np.where(D.dm_kind_excl, "第一型或妊娠型(排除)", np.where(D.dm_kind.isna(), "未填", "第二型或含第二型"))
truth("第二型糖尿病", {"HbA1c≥6.5": D.c_hba1c.map({1.0: "陽", 0.0: "陰"}).fillna("缺"), "空腹血糖≥126": D.c_fpg.map({1.0: "陽", 0.0: "陰"}).fillna("略過"),
                  "自述糖尿病": D.sr_dm.map({1.0: "有", 0.0: "無"}).fillna("缺"), "自述類型": pd.Series(kind, index=D.index)}, out01(D.t2d))
truth("第二型糖尿病(只含檢驗值)", {"HbA1c≥6.5": D.c_hba1c.map({1.0: "陽", 0.0: "陰"}).fillna("缺"), "空腹血糖≥126": D.c_fpg.map({1.0: "陽", 0.0: "陰"}).fillna("略過"),
                  "自述類型": pd.Series(kind, index=D.index)}, out01(D.t2d_lab))
truth("高血壓 血壓條件", {"平均收縮壓≥140": pd.Series(st3(D.sbp, lambda x: x >= 140), index=D.index), "平均舒張壓≥90": pd.Series(st3(D.dbp, lambda x: x >= 90), index=D.index)},
      D.c_bp.map({1.0: "陽", 0.0: "陰"}).fillna("缺"))
truth("高血壓", {"血壓條件": D.c_bp.map({1.0: "陽", 0.0: "陰"}).fillna("缺"), "自述高血壓": D.sr_ht.map({1.0: "有", 0.0: "無"}).fillna("缺")}, out01(D.htn))
truth("高血壓(只含檢驗值)", {"血壓條件": D.c_bp.map({1.0: "陽", 0.0: "陰"}).fillna("缺")}, out01(D.htn_lab))
truth("痛風", {"自述痛風": D.sr_gout.map({1.0: "有", 0.0: "無"}).fillna("缺")}, out01(D.gout))
truth("高膽固醇血症 檢驗條件", {"LDL≥160": pd.Series(st3(D.ldl, lambda x: x >= 160), index=D.index), "總膽固醇≥240": pd.Series(st3(D.tc, lambda x: x >= 240), index=D.index)},
      D.c_lipid.map({1.0: "陽", 0.0: "陰"}).fillna("缺"))
truth("高膽固醇血症", {"檢驗條件": D.c_lipid.map({1.0: "陽", 0.0: "陰"}).fillna("缺"), "自述高血脂": D.sr_hl.map({1.0: "有", 0.0: "無"}).fillna("缺")}, out01(D.hchol))
truth("高膽固醇血症(只含檢驗值)", {"檢驗條件": D.c_lipid.map({1.0: "陽", 0.0: "陰"}).fillna("缺")}, out01(D.hchol_lab))
truth("低 eGFR", {"eGFR<60": pd.Series(st3(D.egfr, lambda x: x < 60), index=D.index)}, out01(D.lowegfr))
truth("肥胖(BMI≥27)", {"BMI≥27": pd.Series(st3(D.bmi, lambda x: x >= 27), index=D.index)}, out01(D.obesity))
truth("肥胖(BMI≥30,敏感度)", {"BMI≥30": pd.Series(st3(D.bmi, lambda x: x >= 30), index=D.index)}, out01(D.obesity30))
TTD = pd.concat(TT, ignore_index=True)
write_csv(TTD, "binary_truth_tables.csv")

# ================================================================ 10. 折別平衡
fb = []
strat = DA.chip + " " + DA.sex_lab + " " + DA.age_grp
ct = pd.crosstab(strat, DA.fold5.astype(int))
ct.columns = [f"fold{c}" for c in ct.columns]
t_ = mask_table(ct).reset_index().rename(columns={"index": "層(晶片 性別 年齡層)", "row_0": "層(晶片 性別 年齡層)"}); t_.insert(0, "表", "fold5:層 × 折 人數")
t_.columns = ["表", "層"] + list(t_.columns[2:]); fb.append(t_)
ct = pd.crosstab(strat, DA.fold5_alt.astype(int)); ct.columns = [f"fold{c}" for c in ct.columns]
t_ = mask_table(ct).reset_index(); t_.insert(0, "表", "fold5_alt(種子+1):層 × 折 人數"); t_.columns = ["表", "層"] + list(t_.columns[2:]); fb.append(t_)
ct = pd.crosstab(strat[DA.conf_cal.astype(bool)], DA.fold5[DA.conf_cal.astype(bool)].astype(int)); ct.columns = [f"fold{c}" for c in ct.columns]
t_ = mask_table(ct).reset_index(); t_.insert(0, "表", "conf_cal==True:層 × 折 人數"); t_.columns = ["表", "層"] + list(t_.columns[2:]); fb.append(t_)
FB = pd.concat(fb, ignore_index=True)
write_csv(FB, "fold_balance.csv")
# 平衡摘要(比例,不含人數)
ctf = pd.crosstab(strat, DA.fold5.astype(int))
prop = ctf.div(ctf.sum(axis=1), axis=0)
fold_sizes = DA.fold5.astype(int).value_counts().sort_index()
cal_rate = DA.groupby(DA.fold5.astype(int)).conf_cal.mean()
ctc = pd.crosstab([DA.fold5.astype(int), strat], DA.conf_cal.astype(bool))
cal_dev = float((ctc[True] / ctc.sum(axis=1) - 0.2).abs().max())
ov = pd.crosstab(DA.fold5.astype(int), DA.fold5_alt.astype(int))

# ================================================================ 11. 遮蔽檢查
WHITELIST = {("frozen_analyzable_summary.csv", c) for c in ("規定子群數", "可分析子群數")} | \
            {("frozen_test_counts.csv", c) for c in ("獨立分數數", "TPMI 分數數", "可檢定主要面向數", "族A檢定數(獨立;E1或E3)", "族B檢定數(獨立;E2或E4斜率+log(O/E))", "TPMI族A檢定數", "TPMI族B檢定數")}
def mask_scan():
    bad = []; scanned = 0; wl_hits = []
    for p in sorted(glob.glob(os.path.join(OUT, "*.csv"))):
        fn = os.path.basename(p)
        if fn == "frozen_manifest.csv":
            continue
        T = pd.read_csv(p, dtype=str, keep_default_na=False)
        for c in T.columns:
            s = T[c].astype(str).str.strip()
            hit = s.str.fullmatch(r"[1-9]")
            if re.search(r"人數|病例數|對照數|計數|筆數|缺失|代入|次數", c):      # 人數欄另查浮點寫法(如 5.0)
                hit = hit | s.str.fullmatch(r"[1-9]\.0+")
            scanned += len(s)
            if hit.any():
                if (fn, c) in WHITELIST:
                    wl_hits.append((fn, c, int(hit.sum())))
                else:
                    bad.append((fn, c, int(hit.sum())))
    return bad, scanned, wl_hits

# ================================================================ 12. checks.md
md("# 步驟 0 檢核紀錄(自動產生;只含彙總)")
md()
md("程式:`02_程式/04_phenotype/01_build_analysis_table.py`、`02_frozen_table.py`(共用 `p0_lib.py`)。種子 config.SEED = %d;fold5_alt 用 SEED+1。" % C.SEED)
md()
md("## 1. 與已知數字對帳")
md()
md("| 步驟 | 本次 | 已知 | 一致 |"); md("|---|---|---|---|")
for r in rows[:6]:
    md(f"| {r['步驟']} | {r['人數']:,} | {r['已知人數']:,} | {r['一致']} |")
md()
md(f"樣本流程全部一致:**{'是' if all_ok else '否'}**")
md()
md("| 面向 | 子群 | 本次 | 已知 | 一致 |"); md("|---|---|---|---|---|")
for fac, lev, n, k, ok in sub_rows:
    md(f"| {fac} | {lev} | {n:,} | {k:,} | {'是' if ok else '否'} |")
md()
md(f"主要/次要子群人數全部一致:**{'是' if sub_ok else '否'}**")
md()
n_t = int((DA.split_time == 'train').sum()); n_e = int((DA.split_time == 'eval').sum()); n_2 = int((DA.split_twb2 == 'train').sum()); n_2e = int((DA.split_twb2 == 'eval').sum())
md(f"8.5 切分人數(分析母群):時間切分 訓練 {n_t:,}(計畫 58,144)、評估 {n_e:,}(計畫 42,907);只用 TWB2 訓練 {n_2:,}(計畫 35,804)、評估 {n_2e:,}。"
   f"一致:{'是' if (n_t, n_e, n_2) == (58144, 42907, 35804) else '否'}")
md()
md("## 2. 單位核對")
md()
bad_units = UR[(UR.接受 == "否")]
md(f"- 所有有單位欄的檢驗項目,不在接受清單內的單位值:{'無' if bad_units.empty else '; '.join(f'{r.trait}:{r.單位值}' for r in bad_units.itertuples())}(見 unit_check.csv)。")
md(f"- 肌酸酐單位(CREATININE_UNIT)在可連結樣本的分布:{'; '.join(f'{r.單位值}={r.可連結人數}' for r in creat_units.itertuples())}。eGFR 以 mg/dL 計算;單位不符者會設為缺失(本次為 0)。")
md("- 血球的多種寫法(MILON/uL、million/uL、10^6/uL、x10⁶/mm³ 等)皆為 10⁶/µL;WBC、血小板皆為 10³/µL;mu/mL = U/L;gm/dL = g/dL。未做任何數值換算。")
md()
md("## 3. eGFR(CKD-EPI 2021)公式驗證")
md()
md("手算(獨立的逐項寫法 egfr_scalar)對照向量化函式 egfr_ckdepi2021:")
md()
md("| 肌酸酐 mg/dL | 年齡 | 性別 | 手算步驟 | 手算值 | 程式值 |"); md("|---|---|---|---|---|---|")
cases_ = [(1.0, 50, False), (0.8, 60, True), (0.6, 30, True), (1.5, 70, False), (0.7, 45, True), (0.9, 40, False)]
max_diff = 0
for scr, age, fem in cases_:
    k_, a_ = (0.7, -0.241) if fem else (0.9, -0.302)
    r_ = scr / k_
    term = r_ ** a_ if r_ <= 1 else r_ ** -1.2
    hand = egfr_scalar(scr, age, fem)
    prog = float(egfr_ckdepi2021([scr], [age], [fem])[0])
    max_diff = max(max_diff, abs(hand - prog))
    md(f"| {scr} | {age} | {'女' if fem else '男'} | 142 × ({scr}/{k_})^{a_ if r_ <= 1 else -1.2} = {142 * term:.3f};× 0.9938^{age} = {0.9938 ** age:.4f}{';× 1.012' if fem else ''} | {hand:.3f} | {prog:.3f} |")
md()
md(f"最大差異 {max_diff:.2e}。參考:CKD-EPI 2021 在 Scr = κ 時 eGFR = 142 × 0.9938^年齡(× 1.012 女),例如女 45 歲 Scr 0.7 → {142 * 0.9938 ** 45 * 1.012:.2f};男 40 歲 Scr 0.9 → {142 * 0.9938 ** 40:.2f}。")
# 全資料以逐項寫法重算比對(彙總)
sub = D[D.egfr.notna()]
re_ = np.array([egfr_scalar(s, a, f == 2) for s, a, f in zip(sub.creat_raw.values[:20000], sub.age.values[:20000], sub.sex.values[:20000])])
md(f"資料中前 20,000 筆可計算者以逐項寫法重算,與表中 eGFR 的最大絕對差 {np.nanmax(np.abs(re_ - sub.egfr.values[:20000])):.2e}。")
md(f"eGFR 分布(可連結):P1 {D.egfr.quantile(.01):.1f}、P50 {D.egfr.median():.1f}、P99 {D.egfr.quantile(.99):.1f}。")
md()
md("## 4. 數量性狀處理")
md()
pcq = pc.set_index("trait")
for t in ("alt", "ggt"):
    md(f"- {TRAIT_ZH[t]}:偵測下限字串以一半代入 {pcq.loc[t, '偵測下限字串以一半代入']} 筆(計畫:ALT 215、GGT 19)。")
md("- 其餘各性狀的「原始缺失 / 非數值字串 / 合理範圍外 / 單位不符」計數見 phenotype_definitions.csv。")
md()
md("## 5. 折別與切分的分層平衡")
md()
md(f"- fold5 各折人數:{', '.join(f'第{k}折 {v:,}' for k, v in fold_sizes.items())}。")
md(f"- 16 個層(晶片 × 性別 × 年齡層)在各折的比例,與 0.2 的最大偏差:{float((prop - 0.2).abs().max().max()):.4f}(各層人數見 fold_balance.csv)。")
md(f"- conf_cal 比例:全體 {DA.conf_cal.astype(bool).mean():.4f};各折 {', '.join(f'{k}:{v:.4f}' for k, v in cal_rate.items())};80 個 折 × 層 內與 0.2 的最大偏差 {cal_dev:.4f}。")
md(f"- fold5 與 fold5_alt 的一致:同折比例 {np.trace(ov.values) / ov.values.sum():.4f}(隨機預期約 0.2)。")
md("- 內層交叉擬合(8.4)約定:評估外層第 k 折時,其餘 4 個外層折即為內層 4 折,不另抽;frozen_counts 的 f{k}_inner{j}_train 為內層訓練部分,內層評估部分即外層第 j 折(f{j}_eval)。")
md("- 10.6(i) 不去親緣母群的折別(需親屬群集)未在此建立。8.5 各切分訓練部分內部的交叉擬合折別亦未另列(沿用 fold5 時人數可由 frozen_counts 推得近似值,本步未凍結)。")
md()
md("## 5b. 分析母群內的切點(凍結)")
md()
for r in pd.read_csv(os.path.join(C.DERIVED, "_build_meta.csv")).itertuples():
    md(f"- {r.項目}:{r.值}")
md("- 四分位規則:切點取分析母群排序後第 ⌈p·n⌉ 個值(p = 0.25、0.5、0.75),值 ≤ 切點者歸較低組(同值歸較低組)。")
md()
md("## 6. 收案地區對應")
md()
for lev in REGION_LEVELS + ["(不納入)"]:
    n_ = int((DA.region == lev).sum()) if lev != "(不納入)" else int(DA.region.isna().sum())
    md(f"- {lev}:分析母群 {mask_val(n_)} 人")
kk = SM[(SM.判定依據 == "站名不含地名;依所指醫院/單位所在地(一般知識)")]
md(f"- 依一般知識判定縣市(K 類,預設納入,交 lead 確認)的駐站:{'、'.join(f'{r.站名}({r.縣市};分析母群 {r.分析母群人數})' for r in kk.itertuples())}。")
xx = SM[SM.地區 == "(不納入)"]
xx = xx[~xx.駐站代碼.str.startswith("小計")]
md(f"- 不納入地區面向的駐站:{'、'.join(f'{r.站名 or r.駐站代碼}({r.判定依據};分析母群 {r.分析母群人數})' for r in xx.itertuples())}。")
md()
md("## 7. 遮蔽檢查")
md()
bad, scanned, wl = mask_scan()
md(f"- 掃描 {OUT} 下所有 CSV 的每一格({scanned:,} 格),尋找值為 1–9 的整數。")
md(f"- 人數欄位中出現 1–9:**{'無(通過)' if not bad else '有(未通過):' + str(bad)}**")
md(f"- 非人數欄位(白名單:可分析子群數、規定子群數、分數數、面向數、檢定數)中的 1–9:{'; '.join(f'{a}/{b}:{c} 格' for a, b, c in wl) if wl else '無'}。")
md("- 次級遮蔽:frozen_counts 對每個性狀以所有加總關係式(子群合計 = 全體、性別×年齡層 = 性別或年齡層、晶片×收案期 = 晶片或收案期、各折評估之和 = 全體、評估 + 訓練 = 全體、"
   "訓練 = conformal 校正 + 其餘、訓練 = 內層評估 + 內層訓練、時間/TWB2/地區切分各部分之和 = 全體、可判定 = 病例 + 對照)做單一關係式的差分保護;"
   "未歸組(教育缺失、無地區)與未使用部分(TWB2 切分中的 TWB1 早期收案者)當作不公開的輔助格一起保護。結構性為空的組合(如 北 × 南區評估)不列出。")
md("- 未處理的情形:跨多個關係式聯立求解的推算(此為常見的單一關係式啟發式,非完整的格子遮蔽最佳化)。")
md("- 後果:教育程度缺失者(分析母群 22 人)不屬任何教育子群;其病例數 <10 時可由「全體 − 四個教育子群」反推,因此每個二元性狀在教育程度面向中病例數最小的一組"
   "(多為研究所以上;痛風為國中以下)其病例數與對照數被次級遮蔽(可判定人數與判定結果仍列出)。真值表中「未定」<10 時,同理會遮蔽另一個小計。")
md("- 未遮蔽的跨表推算:可用率與分析樣本人數(如 HbA1c 101,047 / 101,051)可反推出該性狀缺失者人數(<10);此為缺失人數而非健康屬性,沿用盤點階段的做法未遮蔽,交 lead 判斷。")
md()
md("## 8. 可用率")
md()
md(f"- 低於 90% 的性狀:{'無' if low_av.empty else '、'.join(low_av.性狀)}(trait_availability.csv)。")
open(os.path.join(OUT, "checks.md"), "w", encoding="utf-8").write("\n".join(checks) + "\n")
say("checks.md 完成;遮蔽檢查", "通過" if not bad else bad)

# ================================================================ 13. manifest
man = []
for p in sorted(glob.glob(os.path.join(OUT, "*"))):
    if os.path.basename(p) == "frozen_manifest.csv":
        continue
    man.append({"檔案": p, "類別": "彙總輸出", "SHA256": sha256(p)})
man.append({"檔案": BASE_PARQUET, "類別": "個人層級分析資料表(僅本機 DERIVED)", "SHA256": sha256(BASE_PARQUET)})
for p in sorted(glob.glob(os.path.join(HERE, "*.py"))):
    man.append({"檔案": p, "類別": "程式", "SHA256": sha256(p)})
man.append({"檔案": os.path.join(C.CODE, "config.py"), "類別": "程式(設定)", "SHA256": sha256(os.path.join(C.CODE, "config.py"))})
pd.DataFrame(man).to_csv(os.path.join(OUT, "frozen_manifest.csv"), index=False, encoding="utf-8", lineterminator="\n")
say("完成")
