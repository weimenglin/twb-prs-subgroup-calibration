#!/usr/bin/env python3
"""B1–B3、D(樣本部分):樣本表、連結、kinship / PC 檔、樣本流程。

只輸出彙總(人數 <10 遮蔽)。分析母群的個人層級清單存到 ~/twb_work/derived/prs_calib/population.parquet
(本機、供 04_pheno.py 使用;不放到 /mnt/d)。
輸出:B1_lab_info_columns.csv、B1_lab_info_freq.csv、B1_id_patterns.csv、B1_linkage.csv、B1_fam_columns.csv、
     B1_batches.csv、B2_kinship.csv、B2_pca.csv、B2_derived_files.csv、B3_sample_flow.csv、D_dual_chip.csv、B_facts.csv
"""
import os, sys, re
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(__file__))
from common import *

log = Log("03_samples")

li = pd.read_csv(os.path.join(PHENO_NEW, "lab_info.csv"), dtype=str, encoding="utf-8-sig")
# ---- B1 欄位 ----
rows = []
for c in li.columns:
    s = li[c]
    rows.append({"欄位": c, "型態(讀入)": "字串", "列數": len(s), "非缺失": mask_n(int(s.notna().sum())),
                 "缺失率": round(float(s.isna().mean()), 4), "不同值數": int(s.nunique())})
write_csv(pd.DataFrame(rows), "B1_lab_info_columns.csv")
fr = []
for c in ["FOLLOW", "PROJECT", "Platform", "MTBB_PLATFORM"]:
    if c in li.columns:
        t = freq_table(li[c], "值", dropna=False); t.insert(0, "欄位", c); fr.append(t)
# 每列是否有晶片 ID(依 FOLLOW)
li["has1"] = li.TWB1_ID.notna(); li["has2"] = li.TWB2_ID.notna()
li["chips"] = np.select([li.has1 & li.has2, li.has1, li.has2], ["TWB1+TWB2", "TWB1", "TWB2"], "無")
ct = pd.crosstab(li.FOLLOW.fillna("(缺失)"), li.chips)
t = mask_table(ct).reset_index(); t.insert(0, "欄位", "FOLLOW × 晶片 ID")
write_csv(pd.concat(fr, ignore_index=True), "B1_lab_info_freq.csv")
write_csv(t, "B1_follow_by_chip.csv")

# ID 格式(只報字元型態,不報 ID)
def shape(x):
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", x))
pr = []
for c in ["Release_No", "TWB1_ID", "TWB2_ID", "Sample_Name"]:
    t = freq_table(li[c].dropna().map(shape), "字元型態(9=數字,A=字母)")
    t.insert(0, "欄位", c); pr.append(t)

# ---- fam ----
def read_fam(key):
    f = pd.read_csv(F[key] + ".fam", sep=r"\s+", header=None, names=["FID", "IID", "PAT", "MAT", "SEX", "PHE"], dtype=str)
    return f
fam = {k: read_fam(k) for k in ("TWB1_imp", "TWB2_imp", "combined", "TWB1_GP", "TWB2_GP")}
fc = []
for k, f in fam.items():
    fc.append({"檔案": k, "列數": len(f), "IID 不重複": int(f.IID.nunique()), "FID==IID": int((f.FID == f.IID).sum()),
               "PAT/MAT 非 0": mask_n(int(((f.PAT != "0") | (f.MAT != "0")).sum())),
               "SEX=1": mask_n(int((f.SEX == "1").sum())), "SEX=2": mask_n(int((f.SEX == "2").sum())), "SEX 其他(0 等)": mask_n(int((~f.SEX.isin(["1", "2"])).sum())),
               "PHE 值": ";".join(sorted(f.PHE.unique()))[:40]})
    t = freq_table(f.IID.map(shape), "字元型態(9=數字,A=字母)"); t.insert(0, "欄位", f"fam:{k}"); pr.append(t)
write_csv(pd.DataFrame(fc), "B1_fam_columns.csv")
write_csv(pd.concat(pr, ignore_index=True), "B1_id_patterns.csv")

s1, s2, sc = set(fam["TWB1_imp"].IID), set(fam["TWB2_imp"].IID), set(fam["combined"].IID)
g1, g2 = set(fam["TWB1_GP"].IID), set(fam["TWB2_GP"].IID)
log("combined fam = TWB1_imp fam ∪ TWB2_imp fam", sc == (s1 | s2), f"|∩|={len(s1 & s2)}")
log("TWB1_imp 樣本 ⊂ TWB1_GP 樣本", s1 <= g1, f"TWB1_GP 有而插補無: {mask_n(len(g1 - s1))}")
log("TWB2_imp 樣本 ⊂ TWB2_GP 樣本", s2 <= g2, f"TWB2_GP 有而插補無: {mask_n(len(g2 - s2))}")

# ---- 連結 ----
base = li[li.FOLLOW == "Baseline"].copy()
log("lab_info 列數", len(li)); log("lab_info Baseline 列數", len(base))
log("Baseline Release_No 不重複", base.Release_No.nunique(), f"重複列 {mask_n(int(base.Release_No.duplicated().sum()))}")
nf = li[li.FOLLOW != "Baseline"]
log("非 Baseline 列帶晶片 ID 的列數", mask_n(int((nf.has1 | nf.has2).sum())))
base = base.drop_duplicates("Release_No")
lk = []
for k, s, col in (("TWB1_imp", s1, "TWB1_ID"), ("TWB2_imp", s2, "TWB2_ID")):
    ids = base[col].dropna()
    lk.append({"檔案": k, "fam 樣本": len(s), "fam 中可對到 Baseline lab_info 的樣本": int(len(s & set(ids))),
               "fam 中對不到的樣本": mask_n(len(s - set(ids))), "lab_info Baseline 有此晶片 ID": int(ids.notna().sum()),
               "lab_info 有 ID 但不在插補 fam": mask_n(int((~ids.isin(s)).sum())),
               "同一 ID 對到多個 Release_No": mask_n(int(ids.duplicated().sum()))})
for k, s, col in (("TWB1_GP", g1, "TWB1_ID"), ("TWB2_GP", g2, "TWB2_ID")):
    ids = base[col].dropna()
    lk.append({"檔案": k, "fam 樣本": len(s), "fam 中可對到 Baseline lab_info 的樣本": int(len(s & set(ids))),
               "fam 中對不到的樣本": mask_n(len(s - set(ids))), "lab_info Baseline 有此晶片 ID": int(ids.notna().sum()),
               "lab_info 有 ID 但不在插補 fam": "", "同一 ID 對到多個 Release_No": ""})
write_csv(pd.DataFrame(lk), "B1_linkage.csv")

base["in1"] = base.TWB1_ID.isin(s1); base["in2"] = base.TWB2_ID.isin(s2)
pop = base[base.in1 | base.in2].copy()
n_link = len(pop); n_both = int((pop.in1 & pop.in2).sum())
log("插補可連結人數(Baseline)", n_link, f"TWB1 {int(pop.in1.sum())}、TWB2 {int(pop.in2.sum())}、兩者皆有 {n_both}")

# ---- 批次 ----
bt = []
for col, flag in (("TWB1_Batch", "in1"), ("TWB2_Batch", "in2")):
    b = pop.loc[pop[flag], col]
    vc = b.value_counts()
    bt.append({"晶片": col, "插補可連結者人數": int(pop[flag].sum()), "批次欄缺失": mask_n(int(b.isna().sum())), "批次數": int(vc.size),
               "每批人數 最小": mask_n(int(vc.min())), "P25": float(vc.quantile(.25)), "中位數": float(vc.median()), "P75": float(vc.quantile(.75)),
               "最大": int(vc.max()), "人數<10 的批次數": int((vc < 10).sum()), "人數<100 的批次數": int((vc < 100).sum()),
               "批次標籤型態": ";".join(sorted(b.dropna().map(lambda x: re.sub(r"\d+", "#", x)).unique()))})
write_csv(pd.DataFrame(bt), "B1_batches.csv")

# ---- 性別一致性(fam SEX vs 問卷 SEX,只報計數) ----
sv = pd.read_csv(os.path.join(PHENO_NEW, "release_list_survey.csv"), dtype=str, encoding="utf-8-sig",
                 usecols=["Release_No", "FOLLOW", "AGE", "SEX", "SURVEY_DATE"])
svb = sv[sv.FOLLOW == "Baseline"].drop_duplicates("Release_No")
log("問卷 Baseline 人數", len(svb), f"問卷總列數 {len(sv)}")
pop = pop.merge(svb[["Release_No", "AGE", "SEX", "SURVEY_DATE"]], on="Release_No", how="left")
log("插補可連結者中有問卷 Baseline 列", int(pop.Release_No.isin(svb.Release_No).sum()))
fs1 = fam["TWB1_imp"].set_index("IID").SEX; fs2 = fam["TWB2_imp"].set_index("IID").SEX
gsex = pd.Series(np.where(pop.in2, pop.TWB2_ID.map(fs2), pop.TWB1_ID.map(fs1)), index=pop.index)
sx = pd.crosstab(pop.SEX.fillna("(缺失)").rename("問卷 SEX"), gsex.fillna("(缺失)").rename("fam SEX"))
t = mask_table(sx).reset_index()
write_csv(t, "B1_sex_survey_vs_fam.csv")

# ---- kinship ----
kin = pd.read_csv(F["combined"] + ".kinship.txt", sep=r"\s+", dtype={"FID": str, "IID": str})
kq = [{"項目": "欄位", "值": ";".join(kin.columns)}, {"項目": "列數", "值": len(kin)},
      {"項目": "IID 不重複數", "值": int(kin.IID.nunique())}, {"項目": "FID==IID", "值": int((kin.FID == kin.IID).sum())},
      {"項目": "IID 在 TWB1_imp fam", "值": int(kin.IID.isin(s1).sum())}, {"項目": "IID 在 TWB2_imp fam", "值": int(kin.IID.isin(s2).sum())},
      {"項目": "IID 不在 combined fam", "值": mask_n(int((~kin.IID.isin(sc)).sum()))}]
k = pd.to_numeric(kin.Kinship, errors="coerce")
for p in [0, .01, .05, .25, .5, .75, .95, .99, 1]:
    kq.append({"項目": f"Kinship 分位數 {p}", "值": round(float(k.quantile(p)), 4)})
cat = pd.cut(k, [-np.inf, 0.0442, 0.0884, 0.177, 0.354, np.inf], labels=["<0.0442", "三等親 0.0442–0.0884", "二等親 0.0884–0.177", "一等親 0.177–0.354", "重複/同卵 >0.354"])
for c, n in cat.value_counts(sort=False).items():
    kq.append({"項目": f"Kinship 類別:{c}", "值": mask_n(int(n))})
ib = pd.to_numeric(kin.IBS0, errors="coerce")
for p in [0, .5, 1]:
    kq.append({"項目": f"IBS0 分位數 {p}", "值": round(float(ib.quantile(p)), 4)})
# 同一 IID 多列時取最大 kinship
kmax = kin.assign(K=k).groupby("IID").K.max()
dual_ids1 = set(pop.loc[pop.in1 & pop.in2, "TWB1_ID"]); dual_ids2 = set(pop.loc[pop.in1 & pop.in2, "TWB2_ID"])
kd1 = kmax[kmax.index.isin(dual_ids1)]; kd2 = kmax[kmax.index.isin(dual_ids2)]
kq += [{"項目": "雙晶片者的 TWB1 ID 在 kinship 清單", "值": mask_n(len(kd1))},
       {"項目": "  其中 Kinship>0.354", "值": mask_n(int((kd1 > 0.354).sum()))},
       {"項目": "雙晶片者的 TWB2 ID 在 kinship 清單", "值": mask_n(len(kd2))},
       {"項目": "  其中 Kinship>0.354", "值": mask_n(int((kd2 > 0.354).sum()))}]
write_csv(pd.DataFrame(kq), "B2_kinship.csv")
kin_ids = set(kin.IID)

# ---- PCA ----
pca = pd.read_csv(F["combined"] + ".PCA.txt", sep=r"\s+", dtype={"FID": str, "IID": str})
pcs = [c for c in pca.columns if c.upper().startswith("PC")]
pq_rows = [{"項目": "欄位", "值": ";".join(pca.columns[:4]) + f";…(共 {len(pca.columns)} 欄)"}, {"項目": "列數", "值": len(pca)},
           {"項目": "PC 個數", "值": len(pcs)}, {"項目": "IID 不重複", "值": int(pca.IID.nunique())},
           {"項目": "IID 在 TWB1_imp fam", "值": int(pca.IID.isin(s1).sum())}, {"項目": "IID 在 TWB2_imp fam", "值": int(pca.IID.isin(s2).sum())},
           {"項目": "combined fam 中不在 PCA 檔的樣本", "值": int(len(sc - set(pca.IID)))},
           {"項目": "雙晶片者兩份都在 PCA 檔", "值": mask_n(int(sum(1 for a, b in zip(pop.loc[pop.in1 & pop.in2, "TWB1_ID"], pop.loc[pop.in1 & pop.in2, "TWB2_ID"]) if a in set(pca.IID) and b in set(pca.IID))))},
           {"項目": "插補可連結者(至少一份 ID)在 PCA 檔", "值": int((pop.TWB1_ID.isin(set(pca.IID)) | pop.TWB2_ID.isin(set(pca.IID))).sum())},
           {"項目": "PCA 檔與 kinship 清單重疊的 IID", "值": mask_n(int(pca.IID.isin(kin_ids).sum()))}]
for c in pcs[:20]:
    x = pd.to_numeric(pca[c], errors="coerce")
    pq_rows.append({"項目": f"{c} 平均 / 標準差 / 缺失", "值": f"{x.mean():.3g} / {x.std():.3g} / {int(x.isna().sum())}"})
write_csv(pd.DataFrame(pq_rows), "B2_pca.csv")
pca_ids = set(pca.IID)
del pca

# ---- 先前專案衍生檔(只報存在與形狀) ----
dr = []
for sub in ("shared", "imputed", "imputed_II"):
    d = os.path.join(WORK, "derived", sub)
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        info = ""
        if f.endswith(".parquet"):
            m = pq.ParquetFile(p).metadata; info = f"rows={m.num_rows}; cols={m.num_columns}; 欄名={';'.join(pq.ParquetFile(p).schema_arrow.names[:25])}"
        elif f.endswith(".npy"):
            a = np.load(p, mmap_mode="r"); info = f"shape={a.shape}; dtype={a.dtype}"
        if any(x in f.lower() for x in ("pc", "grm", "rel", "kin")) or sub == "shared":
            dr.append({"資料夾": f"derived/{sub}", "檔案": f, "大小_MB": round(os.path.getsize(p) / 1e6, 1), "形狀": info})
write_csv(pd.DataFrame(dr), "B2_derived_files.csv")

# ---- B3 樣本流程 ----
pop["AGE_n"] = pd.to_numeric(pop.AGE, errors="coerce")
pop["sex_ok"] = pop.SEX.isin(["1", "2"])
flow = [{"步驟": "combined fam 樣本(晶片樣本,非人)", "TWB2 優先": len(sc), "TWB1 優先": len(sc)},
        {"步驟": "其中可對到 Baseline lab_info 的晶片樣本", "TWB2 優先": int(len(sc & (set(base.TWB1_ID.dropna()) | set(base.TWB2_ID.dropna())))), "TWB1 優先": ""},
        {"步驟": "插補可連結的人(Release_No 不重複)", "TWB2 優先": n_link, "TWB1 優先": n_link},
        {"步驟": "  其中雙晶片(兩份插補資料)", "TWB2 優先": n_both, "TWB1 優先": n_both}]
out_pop = {}
for rule in ("TWB2 優先", "TWB1 優先"):
    p = pop.copy()
    if rule == "TWB2 優先":
        p["chip"] = np.where(p.in2, "TWB2", "TWB1")
    else:
        p["chip"] = np.where(p.in1, "TWB1", "TWB2")
    p["gid"] = np.where(p.chip == "TWB2", p.TWB2_ID, p.TWB1_ID)
    flow_r = {"去重複後(每人一筆)": len(p), "  保留 TWB1": int((p.chip == "TWB1").sum()), "  保留 TWB2": int((p.chip == "TWB2").sum())}
    p["kin_drop"] = p.gid.isin(kin_ids)
    flow_r["kinship 清單剔除(保留之晶片 ID 在清單)"] = int(p.kin_drop.sum())
    q = p[~p.kin_drop]
    flow_r["去親緣後"] = len(q)
    flow_r["  再去除年齡或性別缺失"] = int((q.AGE_n.isna() | ~q.sex_ok).sum())
    flow_r["去親緣 + 年齡性別不缺"] = int((q.AGE_n.notna() & q.sex_ok).sum())
    flow_r["  (參考)去親緣 + 年齡性別不缺 + 在官方 PCA 檔"] = int((q.AGE_n.notna() & q.sex_ok & q.gid.isin(pca_ids)).sum())
    flow_r["(參考)不去親緣、年齡性別不缺"] = int((p.AGE_n.notna() & p.sex_ok).sum())
    wgs = p.Sample_Name.notna()
    flow_r["(參考)可連結者中有定序 Sample_Name(插補參考面板候選)"] = int(wgs.sum())
    flow_r["(參考)其中為雙晶片者"] = int((wgs & p.in1 & p.in2).sum())
    flow_r["(參考)去親緣 + 年齡性別不缺 + 排除有 Sample_Name 者"] = int((~p.kin_drop & p.AGE_n.notna() & p.sex_ok & ~wgs).sum())
    flow_r["(參考)雙晶片者被 kinship 清單剔除"] = int((p.kin_drop & p.in1 & p.in2).sum())
    for kk, v in flow_r.items():
        r = next((x for x in flow if x["步驟"] == kk), None)
        if r is None:
            r = {"步驟": kk, "TWB2 優先": "", "TWB1 優先": ""}; flow.append(r)
        r[rule] = v
    out_pop[rule] = p
for r in flow:
    for c in ("TWB2 優先", "TWB1 優先"):
        if isinstance(r[c], (int, np.integer)):
            r[c] = mask_n(r[c])
write_csv(pd.DataFrame(flow), "B3_sample_flow.csv")

# 個人層級母群(只存本機 ~/twb_work/derived/prs_calib)
os.makedirs(TMP, exist_ok=True)
p = out_pop["TWB2 優先"][["Release_No", "chip", "gid", "in1", "in2", "kin_drop", "TWB1_Batch", "TWB2_Batch", "Sample_Name"]].copy()
p["gid_rule_TWB1"] = p.Release_No.map(out_pop["TWB1 優先"].set_index("Release_No").gid)
p["kin_drop_rule_TWB1"] = p.Release_No.map(out_pop["TWB1 優先"].set_index("Release_No").kin_drop)
p["in_pca"] = p.gid.isin(pca_ids)
p.to_parquet(os.path.join(TMP, "population.parquet"))
print("saved individual-level population to", TMP, flush=True)

# ---- D 雙晶片者 ----
both_li = base[base.TWB1_ID.notna() & base.TWB2_ID.notna()]
dd = [{"項目": "lab_info Baseline 兩個晶片 ID 都有的人", "值": mask_n(len(both_li))},
      {"項目": "  兩份都在 TWB1_GP 與 TWB2_GP fam", "值": mask_n(int((both_li.TWB1_ID.isin(g1) & both_li.TWB2_ID.isin(g2)).sum()))},
      {"項目": "  兩份都在插補檔(TWB1_imp 與 TWB2_imp)", "值": mask_n(n_both)},
      {"項目": "  只在 TWB1_imp", "值": mask_n(int((both_li.TWB1_ID.isin(s1) & ~both_li.TWB2_ID.isin(s2)).sum()))},
      {"項目": "  只在 TWB2_imp", "值": mask_n(int((~both_li.TWB1_ID.isin(s1) & both_li.TWB2_ID.isin(s2)).sum()))},
      {"項目": "  兩者皆不在插補檔", "值": mask_n(int((~both_li.TWB1_ID.isin(s1) & ~both_li.TWB2_ID.isin(s2)).sum()))},
      {"項目": "  Sample_Name 非缺失(定序名單)", "值": mask_n(int(both_li.Sample_Name.notna().sum()))}]
write_csv(pd.DataFrame(dd), "D_dual_chip.csv")
write_csv(freq_table(both_li.Platform, "Platform(雙晶片者)"), "D_dual_chip_platform.csv")
log.save("B_facts.csv")
print("done; peak MB", round(peak_mem_mb()), flush=True)
