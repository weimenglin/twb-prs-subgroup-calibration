#!/usr/bin/env python3
"""A1–A4、D(位點部分):基因型檔盤點(只讀位點清單 bim / infoscore 與檔案大小;不讀任何個人基因型)。

輸出(03_中間結果/twb_inventory/):
  A1_files.csv              各資料夾/壓縮檔中的檔案、格式、大小
  A1_samples_variants.csv   各檔樣本數(fam 行數)與位點數
  A1_variants_by_chr.csv    各檔分染色體位點數
  A3_variant_types.csv      ID 格式、等位基因型態(SNV/indel/其他)、同位置多筆(多等位拆分)
  A3_allele_order.csv       bim A1/A2 與 infoscore REF/ALT 的對應
  A3_info_quantiles.csv     INFO 分數分位數與門檻位點數(全部/插補/定型)
  A3_info_by_chr.csv        各染色體 INFO>=0.3/0.8/0.9 位點數
  A2_known_rsid_positions.csv  已知 rsID 的座標(判定基因組版本)
  A4_overlap.csv            TWB1_imp、TWB2_imp、combined 位點交集
  D_chip_overlap.csv        TWB1_GP、TWB2_GP 晶片原始位點數與交集
  A_geno_facts.csv          其他事實
樣本數只由 fam 行數計算,不讀出任何樣本編號。
"""
import os, sys, zipfile, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

log = Log("01_geno")
CHR_CODE = {str(i): i for i in range(1, 23)}
CHR_CODE.update({"X": 23, "23": 23, "Y": 24, "24": 24, "XY": 25, "25": 25, "MT": 26, "M": 26, "26": 26, "0": 0})

# 已知 rsID 的座標(dbSNP;hg19 與 hg38 各一)
KNOWN = {  # rsid: (chr, hg19, hg38, gene)
    "rs3094315": ("1", 752566, 817186, "chr1 p-ter"),
    "rs1229984": ("4", 100239319, 99318162, "ADH1B"),
    "rs7903146": ("10", 114758349, 112998590, "TCF7L2"),
    "rs671": ("12", 112241766, 111803962, "ALDH2"),
    "rs429358": ("19", 45411941, 44908684, "APOE"),
    "rs7412": ("19", 45412079, 44908822, "APOE"),
    "rs4988235": ("2", 136608646, 135851076, "MCM6/LCT"),
}

# ---------- A1 檔案清單 ----------
rows = []
for d in sorted(glob.glob(os.path.join(GENO, "*"))):
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        rows.append({"位置": "~/twb_work/geno/" + os.path.basename(d), "檔案": f, "副檔名": f.rsplit(".", 1)[-1],
                     "大小_bytes": os.path.getsize(p), "大小_GB": round(os.path.getsize(p) / 1e9, 3)})
for zf in sorted(os.listdir(ZIPDIR)):
    if zf.startswith("WGS"):
        continue
    with zipfile.ZipFile(os.path.join(ZIPDIR, zf)) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            rows.append({"位置": "04. chromosome/" + zf, "檔案": i.filename.split("/")[-1], "副檔名": i.filename.rsplit(".", 1)[-1],
                         "大小_bytes": i.file_size, "大小_GB": round(i.file_size / 1e9, 3),
                         "壓縮後_GB": round(i.compress_size / 1e9, 3), "壓縮方式": {0: "stored", 8: "deflate"}.get(i.compress_type, i.compress_type)})
files = pd.DataFrame(rows)
write_csv(files, "A1_files.csv")
nwgs = len([z for z in os.listdir(ZIPDIR) if z.startswith("WGS")])
log("WGS joint-call zip 數(未盤點內容)", nwgs)
for k in ("TWB1_imp", "TWB2_imp"):
    has_bed = os.path.exists(F[k] + ".bed")
    log(f"{k} 本機是否有已解壓 .bed", has_bed, "否 = 只有 bim/fam/infoscore;bed 只在 F: 的 zip(deflate)內")
for k in ("combined",):
    log(f"{k} 本機是否有已解壓 .bed", os.path.exists(F[k] + ".bed"))
anypgen = [r for r in rows if r["副檔名"] in ("pgen", "bgen", "vcf", "gz", "dosage", "pvar", "psam")]
log("是否存在 pgen/bgen/vcf/dosage 檔", len(anypgen) > 0, ";".join(sorted({r['檔案'] for r in anypgen})))


def count_lines(p):
    n = 0
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            n += b.count(b"\n")
    return n


# ---------- 掃描 bim ----------
def scan_bim(key, collect_ids=None, collect_pos_for=None):
    p = F[key] + ".bim"
    per_chr = {}; idfmt = {}; atype = {}
    kpos, kall, info_rows = [], [], 0
    known_hits = []; ids_out = set(); pos_for = {}
    for ch in pd.read_csv(p, sep="\t", header=None, names=["chr", "id", "cm", "pos", "a1", "a2"],
                          dtype={"chr": str, "id": str, "cm": str, "pos": np.int64, "a1": str, "a2": str},
                          chunksize=2_000_000, na_filter=False):
        for c, n in ch.chr.value_counts().items():
            per_chr[c] = per_chr.get(c, 0) + int(n)
        fmt = np.select([ch.id.str.match(r"^rs\d+$"), ch.id.str.match(r"^(chr)?[0-9XYMT]+:\d+"),
                         ch.id.str.startswith("Affx-"), ch.id.isin([".", ""])],
                        ["rsID", "chr:pos[:ref:alt]", "Affx-", "缺(. 或空)"], "其他")
        for c, n in pd.Series(fmt).value_counts().items():
            idfmt[c] = idfmt.get(c, 0) + int(n)
        l1 = ch.a1.str.len(); l2 = ch.a2.str.len()
        acgt1 = ch.a1.str.fullmatch(r"[ACGT]+"); acgt2 = ch.a2.str.fullmatch(r"[ACGT]+")
        t = np.select([(l1 == 1) & (l2 == 1) & acgt1 & acgt2,
                       acgt1 & acgt2 & (l1 != l2), acgt1 & acgt2 & (l1 == l2) & (l1 > 1),
                       ch.a1.isin(["-", "0", "."]) | ch.a2.isin(["-", "0", "."])],
                      ["SNV", "indel", "MNV(等長多鹼基)", "含 -/0/. 的等位基因"], "其他")
        tt = pd.Series(t)
        for c, n in tt.value_counts().items():
            atype[c] = atype.get(c, 0) + int(n)
        snv = (t == "SNV")
        amb = snv & (((ch.a1 == "A") & (ch.a2 == "T")) | ((ch.a1 == "T") & (ch.a2 == "A")) |
                     ((ch.a1 == "C") & (ch.a2 == "G")) | ((ch.a1 == "G") & (ch.a2 == "C"))).values
        atype["SNV 其中 A/T 或 C/G(股向不明)"] = atype.get("SNV 其中 A/T 或 C/G(股向不明)", 0) + int(amb.sum())
        cc = ch.chr.map(CHR_CODE).fillna(-1).astype(np.int64).values
        kp = (cc << 32) | ch.pos.values
        kpos.append(kp)
        lo = np.where(ch.a1.values < ch.a2.values, ch.a1.values, ch.a2.values)
        hi = np.where(ch.a1.values < ch.a2.values, ch.a2.values, ch.a1.values)
        ka = pd.util.hash_pandas_object(pd.Series(ch.chr.values + ":" + ch.pos.astype(str).values + ":" + lo + ":" + hi), index=False).values
        kall.append(ka)
        kh = ch[ch.id.isin(KNOWN.keys())]
        for r in kh.itertuples():
            known_hits.append({"檔案": key, "rsID": r.id, "chr": r.chr, "bim 位置": r.pos, "A1": r.a1, "A2": r.a2})
        if collect_ids is not None:
            ids_out.update(ch.id[ch.id.str.match(r"^rs\d+$")].tolist())
        if collect_pos_for is not None:
            s = ch[ch.id.isin(collect_pos_for)]
            for r in s.itertuples():
                pos_for[r.id] = (CHR_CODE.get(r.chr, -1) << 32) | int(r.pos)
    kpos = np.concatenate(kpos); kall = np.concatenate(kall)
    return dict(per_chr=per_chr, idfmt=idfmt, atype=atype, kpos=kpos, kall=kall, known=known_hits, ids=ids_out, pos_for=pos_for)


res = {}
sv_rows = []
for key in ("TWB1_GP", "TWB2_GP", "TWB1_imp", "TWB2_imp", "combined"):
    print("scanning", key, flush=True)
    res[key] = scan_bim(key, collect_ids=(key in ("TWB1_GP", "TWB2_GP")) or None,
                        collect_pos_for=res["TWB1_GP"]["ids"] if key == "TWB1_imp" and "TWB1_GP" in res else None)
    nfam = count_lines(F[key] + ".fam")
    kp = res[key]["kpos"]
    u, c = np.unique(kp, return_counts=True)
    sv_rows.append({"檔案": key, "樣本數(fam 行數)": nfam, "位點數(bim 行數)": len(kp),
                    "不同位置數": len(u), "同位置多筆的位置數": int((c > 1).sum()), "同位置多筆涉及位點數": int(c[c > 1].sum()),
                    "不同(位置+等位基因)數": len(np.unique(res[key]["kall"]))})
# TWB1_GP 需在 TWB1_imp 之前取得 rsID:重掃 TWB1_imp 取得 hg38 位置
if not res["TWB1_imp"]["pos_for"]:
    print("re-scanning TWB1_imp for TWB1_GP rsID positions", flush=True)
    res["TWB1_imp"]["pos_for"] = scan_bim("TWB1_imp", collect_pos_for=res["TWB1_GP"]["ids"])["pos_for"]
write_csv(pd.DataFrame(sv_rows), "A1_samples_variants.csv")

# 分染色體
chrs = sorted({c for k in res for c in res[k]["per_chr"]}, key=lambda c: CHR_CODE.get(c, 99))
bc = pd.DataFrame({k: [res[k]["per_chr"].get(c, 0) for c in chrs] for k in res}, index=chrs)
bc.index.name = "chr"
bc.loc["合計"] = bc.sum()
write_csv(bc.reset_index(), "A1_variants_by_chr.csv")
for k in res:
    xs = [c for c in res[k]["per_chr"] if CHR_CODE.get(c, 0) >= 23]
    log(f"{k} 非體染色體代碼", ";".join(f"{c}={res[k]['per_chr'][c]}" for c in xs) or "無(只有 1–22)")

vt = []
for k in res:
    for c, n in res[k]["idfmt"].items():
        vt.append({"檔案": k, "類別": "ID 格式", "值": c, "位點數": n})
    for c, n in res[k]["atype"].items():
        vt.append({"檔案": k, "類別": "等位基因型態", "值": c, "位點數": n})
write_csv(pd.DataFrame(vt), "A3_variant_types.csv")

# ---------- 已知 rsID ----------
kr = []
for h in [x for k in res for x in res[k]["known"]]:
    c, g19, g38, gene = KNOWN[h["rsID"]]
    h.update({"基因": gene, "dbSNP hg19": g19, "dbSNP hg38": g38,
              "符合": "hg38" if h["bim 位置"] == g38 else ("hg19" if h["bim 位置"] == g19 else "都不符")})
    kr.append(h)
write_csv(pd.DataFrame(kr), "A2_known_rsid_positions.csv")

# ---------- infoscore 與 A1/A2 次序 ----------
ao_rows, iq_rows, ichr_rows = [], [], []
for key in ("TWB1_imp", "TWB2_imp"):
    pb = F[key] + ".bim"; pi = F[key] + ".infoscore.txt"
    infos, imps = [], []
    cnt = dict(rows_bim=0, rows_info=0, same_pos=0, a1_is_alt=0, a1_is_ref=0, other=0)
    by_chr = {}
    itb = pd.read_csv(pb, sep="\t", header=None, names=["chr", "id", "cm", "pos", "a1", "a2"], usecols=[0, 1, 3, 4, 5],
                      dtype=str, chunksize=2_000_000, na_filter=False)
    iti = pd.read_csv(pi, sep="\t", header=None, skiprows=1, names=["chrom", "pos", "id", "ref", "alt", "info", "imp"],
                      dtype=str, chunksize=2_000_000, na_filter=False)
    for b, i in zip(itb, iti):
        n = min(len(b), len(i)); b = b.iloc[:n].reset_index(drop=True); i = i.iloc[:n].reset_index(drop=True)
        cnt["rows_bim"] += len(b); cnt["rows_info"] += len(i)
        same = (b.chr.values == i.chrom.str.replace("chr", "", regex=False).values) & (b.pos.values == i.pos.values)
        cnt["same_pos"] += int(same.sum())
        alt = (b.a1.values == i.alt.values) & (b.a2.values == i.ref.values)
        ref = (b.a1.values == i.ref.values) & (b.a2.values == i.alt.values)
        cnt["a1_is_alt"] += int(alt.sum()); cnt["a1_is_ref"] += int((ref & ~alt).sum()); cnt["other"] += int((~alt & ~ref).sum())
        inf = pd.to_numeric(i["info"], errors="coerce").astype(np.float32).values
        im = (i["imp"].values == "1")
        infos.append(inf); imps.append(im)
        for c in np.unique(b.chr.values):
            s = b.chr.values == c
            d = by_chr.setdefault(c, [0, 0, 0, 0])
            d[0] += int(s.sum()); d[1] += int((inf[s] >= 0.3).sum()); d[2] += int((inf[s] >= 0.8).sum()); d[3] += int((inf[s] >= 0.9).sum())
    # 行數是否一致(zip 迭代在短的一方停止)
    nb = count_lines(pb); ni = count_lines(pi) - 1
    ao_rows.append({"檔案": key, "bim 行數": nb, "infoscore 行數(不含表頭)": ni, "逐行同 chr:pos": cnt["same_pos"],
                    "A1=ALT 且 A2=REF": cnt["a1_is_alt"], "A1=REF 且 A2=ALT": cnt["a1_is_ref"], "其他": cnt["other"]})
    inf = np.concatenate(infos); im = np.concatenate(imps)
    for lab, sel in (("全部", np.ones(len(inf), bool)), ("插補(Imputed=1)", im), ("定型(Imputed=0)", ~im)):
        x = inf[sel]; x = x[~np.isnan(x)]
        q = np.quantile(x, [0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1]) if len(x) else [np.nan] * 11
        iq_rows.append({"檔案": key, "子集": lab, "位點數": int(sel.sum()), "INFO 缺失": int(np.isnan(inf[sel]).sum()),
                        **{f"Q{p}": round(float(v), 4) for p, v in zip([0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100], q)},
                        "INFO>=0.3": int((x >= 0.3).sum()), "INFO>=0.8": int((x >= 0.8).sum()), "INFO>=0.9": int((x >= 0.9).sum())})
    for c, d in sorted(by_chr.items(), key=lambda kv: CHR_CODE.get(kv[0], 99)):
        ichr_rows.append({"檔案": key, "chr": c, "位點數": d[0], "INFO>=0.3": d[1], "INFO>=0.8": d[2], "INFO>=0.9": d[3]})
    del infos, imps, inf, im
write_csv(pd.DataFrame(ao_rows), "A3_allele_order.csv")
write_csv(pd.DataFrame(iq_rows), "A3_info_quantiles.csv")
write_csv(pd.DataFrame(ichr_rows), "A3_info_by_chr.csv")
log("combined 是否有自己的 INFO 檔", os.path.exists(F["combined"] + ".infoscore.txt"), "combined 資料夾無 infoscore;INFO 只有兩個分晶片插補檔")

# ---------- A4 交集 ----------
def inter(a, b):
    return int(np.intersect1d(np.unique(a), np.unique(b), assume_unique=True).size)

ka1, ka2, kac = res["TWB1_imp"]["kall"], res["TWB2_imp"]["kall"], res["combined"]["kall"]
kp1, kp2, kpc = res["TWB1_imp"]["kpos"], res["TWB2_imp"]["kpos"], res["combined"]["kpos"]
i12 = np.intersect1d(np.unique(ka1), np.unique(ka2), assume_unique=True)
ov = [
    {"比較": "TWB1_imp ∩ TWB2_imp(chr:pos:等位基因,不分次序)", "位點數": int(i12.size)},
    {"比較": "TWB1_imp ∩ TWB2_imp(只比 chr:pos)", "位點數": inter(kp1, kp2)},
    {"比較": "combined 不同(位置+等位基因)數", "位點數": int(np.unique(kac).size)},
    {"比較": "combined ∩ TWB1_imp(位置+等位基因)", "位點數": inter(kac, ka1)},
    {"比較": "combined ∩ TWB2_imp(位置+等位基因)", "位點數": inter(kac, ka2)},
    {"比較": "combined ∩ (TWB1_imp ∩ TWB2_imp)", "位點數": int(np.intersect1d(np.unique(kac), i12, assume_unique=True).size)},
    {"比較": "combined 中不在 TWB1_imp∩TWB2_imp 的位點", "位點數": int(np.setdiff1d(np.unique(kac), i12, assume_unique=True).size)},
]
write_csv(pd.DataFrame(ov), "A4_overlap.csv")

# ---------- D 晶片原始位點 ----------
id1, id2 = res["TWB1_GP"]["ids"], res["TWB2_GP"]["ids"]
pf = res["TWB1_imp"]["pos_for"]
p1_38 = np.array(sorted(set(pf.values())), dtype=np.int64)
dch = [
    {"項目": "TWB1_GP 位點數(bim, hg19)", "值": len(res["TWB1_GP"]["kpos"])},
    {"項目": "TWB2_GP 位點數(bim, hg38)", "值": len(res["TWB2_GP"]["kpos"])},
    {"項目": "TWB1_GP 中 rsID 格式的不同 ID 數", "值": len(id1)},
    {"項目": "TWB2_GP 中 rsID 格式的不同 ID 數", "值": len(id2)},
    {"項目": "兩晶片共同 rsID 數", "值": len(id1 & id2)},
    {"項目": "TWB1_GP rsID 能在 TWB1_imp(hg38 liftOver)找到 hg38 位置的數目", "值": len(pf)},
    {"項目": "上述 hg38 位置與 TWB2_GP 位置交集(只比 chr:pos)", "值": inter(p1_38, res["TWB2_GP"]["kpos"])},
]
write_csv(pd.DataFrame(dch), "D_chip_overlap.csv")
log.save("A_geno_facts.csv")
print("done; peak MB", round(peak_mem_mb()), flush=True)
