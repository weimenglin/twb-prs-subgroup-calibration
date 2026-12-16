#!/usr/bin/env python3
"""產生小型合成資料(兩種晶片的 bim/fam/infoscore、zip 內的 bed、計分檔、樣本表、lab_info),
格式與真實 TWB 檔完全相同,用來走與真實資料相同的程式路徑(工作包步驟 7)。

涵蓋:TWB1 的 A1 = 次要等位基因、TWB2 的 A1 = ALT(兩種 A1 次序);effect allele = A1 / = A2;
需取互補(反股向);股向不明(A/T、C/G);缺失基因型;indel;計分檔同一位置多筆(完全重複、多等位);
bim 同位置多列(多等位拆列);缺 other allele(可唯一推得 / 不唯一);非體染色體;無調和座標;權重缺失;
只在單一晶片的位點;INFO 跨過 0.3/0.8/0.9 門檻;OR 權重;非加性分數;S 為空的分數;小寫等位基因;
樣本數非 4 的倍數(補位);雙晶片者(大部分基因型相同,另放一個刻意不一致)。
全部是亂數產生的假資料,不含任何真實個人資料。
"""
import gzip
import os
import zipfile

import numpy as np
import pandas as pd

COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def make(root, seed=7):
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    gdir = os.path.join(root, "geno")
    sdir = os.path.join(root, "scores")
    os.makedirs(gdir, exist_ok=True)
    os.makedirs(sdir, exist_ok=True)
    N1, N2 = 37, 53
    dual = list(zip(range(0, 6), range(10, 16)))   # (TWB1 序號, TWB2 序號) 同一人
    # ---- 位點 ----
    sites = []
    bases = "ACGT"
    for i in range(90):
        c = 1 + i % 3
        pos = 10_000 + 137 * i
        kind = rng.choice(["snv"] * 6 + ["amb", "indel"])
        if kind == "snv":
            while True:
                ref, alt = rng.choice(list(bases), 2, replace=False)
                if COMP[ref] != alt:
                    break
        elif kind == "amb":
            ref = rng.choice(list(bases))
            alt = COMP[ref]
        else:
            ref = rng.choice(list(bases))
            alt = ref + "".join(rng.choice(list(bases), int(rng.integers(1, 4))))
            if rng.random() < 0.5:
                ref, alt = alt, ref
        p = float(rng.uniform(0.05, 0.95))
        in1 = rng.random() < 0.85
        in2 = rng.random() < 0.85
        if i < 60:
            in1 = in2 = True
        info_choices = [0.35, 0.5, 0.79, 0.8, 0.85, 0.9, 0.95, 1.0, 1.0, 1.0]
        sites.append(dict(chr=c, pos=pos, ref=str(ref), alt=str(alt), kind=kind, p=p, in1=in1, in2=in2,
                          info1=float(rng.choice(info_choices)), info2=float(rng.choice(info_choices))))
    S = pd.DataFrame(sites)
    # 真實基因型(ALT 個數):TWB2 人 0..N2-1;TWB1 人中 dual 的對到 TWB2
    alt2 = rng.binomial(2, S["p"].values[:, None], size=(len(S), N2))
    alt1 = rng.binomial(2, S["p"].values[:, None], size=(len(S), N1))
    for a, b in dual:
        alt1[:, a] = alt2[:, b]
    for i in range(0, 10):                                   # 刻意製造不一致(雙晶片者 0 號,位點 0–9)
        alt1[i, dual[0][0]] = (alt2[i, dual[0][1]] + 1) % 3
    miss1 = rng.random(alt1.shape) < 0.06
    miss2 = rng.random(alt2.shape) < 0.06
    miss1[7, :] = False                                      # 一個沒有缺失的位點

    def write_chip(name, prefix, N, alt, miss, inkey, infokey, a1_minor, extra_rows=()):
        rows = []
        for i, s in S.iterrows():
            if not s[inkey]:
                continue
            g = alt[i]
            m = miss[i]
            freq_alt = g[~m].mean() / 2 if (~m).any() else 0
            if a1_minor:
                a1_is_alt = freq_alt < 0.5
            else:
                a1_is_alt = True
            a1, a2 = (s.alt, s.ref) if a1_is_alt else (s.ref, s.alt)
            cnt = g if a1_is_alt else 2 - g
            rows.append(dict(chr=s.chr, pos=s.pos, id=f"rs{900000 + i}", a1=a1, a2=a2, ref=s.ref, alt=s.alt,
                             info=s[infokey], cnt=cnt, miss=m))
        for er in extra_rows:
            rows.append(er)
        rows.sort(key=lambda r: (r["chr"], r["pos"], r["id"]))
        with open(prefix + ".bim", "w") as f:
            for r in rows:
                f.write(f"{r['chr']}\t{r['id']}\t0\t{r['pos']}\t{r['a1']}\t{r['a2']}\n")
        with open(prefix + ".infoscore.txt", "w") as f:
            f.write("# [1]CHROM\t[2]POS\t[3]ID\t[4]REF\t[5]ALT\t[6]InfoScore\t[7]Imputed\n")
            for r in rows:
                f.write(f"chr{r['chr']}\t{r['pos']}\t{r['id']}\t{r['ref']}\t{r['alt']}\t{r['info']}\t1\n")
        with open(prefix + ".fam", "w") as f:
            for j in range(N):
                f.write(f"{name}S{j:04d} {name}S{j:04d} 0 0 {1 + j % 2} -9\n")
        NB = (N + 3) // 4
        out = bytearray(b"\x6c\x1b\x01")
        code = {2: 0b00, 1: 0b10, 0: 0b11}
        for r in rows:
            b = bytearray(NB)
            for j in range(N):
                cd = 0b01 if r["miss"][j] else code[int(r["cnt"][j])]
                b[j // 4] |= cd << (2 * (j % 4))
            out += b
        zp = os.path.join(gdir, f"{name}.zip")
        member = f"inner_{name}/{os.path.basename(prefix)}.bed"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr(member, bytes(out))
        return dict(prefix=prefix, zip=zp, member=member), rows

    # TWB2 多等位拆列:在第 3 個位點同位置加一列不同 ALT
    s3 = S.iloc[3]
    other_alt = [b for b in "ACGT" if b not in (s3.ref, s3.alt)][0]
    extra2 = [dict(chr=s3.chr, pos=s3.pos, id="rsMULTI", a1=other_alt, a2=s3.ref, ref=s3.ref, alt=other_alt, info=0.95,
                   cnt=rng.integers(0, 3, N2), miss=rng.random(N2) < 0.05)]
    # 兩晶片推得的 other allele 不同:同一位置,TWB1 為 C/T、TWB2 為 C/G
    DIS_POS = (2, 999_999)
    extra1 = [dict(chr=DIS_POS[0], pos=DIS_POS[1], id="rsDIS", a1="T", a2="C", ref="C", alt="T", info=0.97,
                   cnt=rng.integers(0, 3, N1), miss=rng.random(N1) < 0.05)]
    extra2 = extra2 + [dict(chr=DIS_POS[0], pos=DIS_POS[1], id="rsDIS", a1="G", a2="C", ref="C", alt="G", info=0.97,
                            cnt=rng.integers(0, 3, N2), miss=rng.random(N2) < 0.05)]
    chips = {}
    chips["TWB1"], rows1 = write_chip("TWB1", os.path.join(gdir, "TWB1syn"), N1, alt1, miss1, "in1", "info1", True,
                                      extra1)
    chips["TWB2"], rows2 = write_chip("TWB2", os.path.join(gdir, "TWB2syn"), N2, alt2, miss2, "in2", "info2", False,
                                      extra2)

    # ---- 計分檔 ----
    hdr_cols = ["rsID", "chr_name", "chr_position", "effect_allele", "other_allele", "effect_weight", "hm_source",
                "hm_rsID", "hm_chr", "hm_pos", "hm_inferOtherAllele"]

    def write_score(pgs, rows, weight_type="NR", extra_cols=()):
        cols = hdr_cols + list(extra_cols)
        p = os.path.join(sdir, f"{pgs}_hmPOS_GRCh38.txt.gz")
        with gzip.open(p, "wt") as f:
            f.write("###PGS CATALOG SCORING FILE - see https://www.pgscatalog.org/downloads/#dl_ftp_scoring for additional information\n")
            f.write(f"#format_version=2.0\n#pgs_id={pgs}\n#weight_type={weight_type}\n#genome_build=GRCh38\n"
                    f"#variants_number={len(rows)}\n#HmPOS_build=GRCh38\n")
            f.write("\t".join(cols) + "\n")
            for r in rows:
                f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
        return p

    def srow(i, ea, oa, w, **kw):
        s = S.iloc[i]
        d = dict(rsID=f"rs{900000 + i}", chr_name=s.chr, chr_position=s.pos - 5, effect_allele=ea, other_allele=oa,
                 effect_weight=w, hm_source="ENSEMBL", hm_rsID=f"rs{900000 + i}", hm_chr=s.chr, hm_pos=s.pos,
                 hm_inferOtherAllele="")
        d.update(kw)
        return d

    rows = []
    for i in range(0, 80):
        s = S.iloc[i]
        w = round(float(rng.normal(0, 0.05)), 6)
        if rng.random() < 0.5:
            ea, oa = s.ref, s.alt
        else:
            ea, oa = s.alt, s.ref
        if s.kind == "snv" and rng.random() < 0.25:
            ea, oa = COMP[ea], COMP[oa]                       # 反股向
        if i == 11:
            ea, oa = ea.lower(), oa.lower()                   # 小寫
        if i == 12:
            rows.append(srow(i, ea, "", w, hm_inferOtherAllele=oa))           # 缺 OA,可唯一推得
            continue
        if i == 13:
            rows.append(srow(i, ea, "", w, hm_inferOtherAllele="G/T"))        # 缺 OA,推得不唯一
            continue
        if i == 14:
            rows.append(srow(i, ea, oa, w, hm_chr="X"))                       # 非體染色體
            continue
        if i == 15:
            rows.append(srow(i, ea, oa, w, hm_chr="", hm_pos=""))            # 無調和座標
            continue
        if i == 16:
            rows.append(srow(i, ea, oa, "NA"))                                 # 權重缺失
            continue
        rows.append(srow(i, ea, oa, w))
    rows.append(dict(rows[20]))                                              # 完全重複的一列
    rows.append(srow(25, "", "", 0.01, hm_pos=S.iloc[25].pos + 2))           # effect allele 空白
    s = S.iloc[22]
    bad = [b for b in "ACGT" if b not in (s.ref, s.alt, COMP.get(s.ref, ""), COMP.get(s.alt, ""))]
    if bad and len(s.ref) == 1 and len(s.alt) == 1:
        rows.append(srow(22, bad[0], s.ref, 0.01))                           # 同位置多等位(不符)
    rows.append(srow(30, "A", "C", 0.02, hm_pos=S.iloc[30].pos + 1))         # 位置不存在
    for i in range(23, 60):                                                   # 兩晶片都有的 SNV:等位基因不符
        s = S.iloc[i]
        if s.kind == "snv":
            bad = [b for b in "ACGT" if b not in (s.ref, s.alt, COMP[s.ref], COMP[s.alt])]
            third = [b for b in "ACGT" if b not in (s.ref, s.alt)]
            rows.append(srow(i, third[0], s.ref, 0.015) if not bad else srow(i, bad[0], s.ref, 0.015))
            break
    rows.append(srow(3, other_alt, s3.ref, 0.03))                            # 對到 TWB2 多等位拆列的那一列
    for i in range(80, 90):
        s = S.iloc[i]
        rows.append(srow(i, s.alt, s.ref, round(float(rng.normal(0, 0.05)), 6)))
    p1 = write_score("PGS900001", rows)
    # OR 權重
    rows2 = [srow(i, S.iloc[i].alt, S.iloc[i].ref, round(float(np.exp(rng.normal(0, 0.1))), 6)) for i in range(40, 70)]
    p2 = write_score("PGS900002", rows2, weight_type="OR")
    # 非加性
    rows3 = [srow(i, S.iloc[i].alt, S.iloc[i].ref, 0.1, is_dominant="TRUE" if i == 5 else "FALSE") for i in range(0, 10)]
    p3 = write_score("PGS900003", rows3, extra_cols=("is_dominant", "is_recessive"))
    # S 為空
    rows4 = [srow(i, "A", "C", 0.1, hm_pos=S.iloc[i].pos + 3) for i in range(0, 5)]
    p4 = write_score("PGS900004", rows4)
    # 仿 TPMI:沒有 other_allele 欄、hm_inferOtherAllele 全空(由插補檔推得 other allele)
    tp_cols = ["chr_name", "chr_position", "effect_allele", "effect_weight", "hm_source", "hm_rsID", "hm_chr", "hm_pos",
               "hm_inferOtherAllele", "hm_match_chr", "hm_match_pos"]

    def tp(i=None, ea=None, w=None, chr_=None, pos=None):
        s_ = S.iloc[i] if i is not None else None
        return dict(chr_name=chr_ if chr_ else s_.chr, chr_position=pos if pos else s_.pos, effect_allele=ea,
                    effect_weight=w if w is not None else round(float(rng.normal(0, 0.05)), 6),
                    hm_source="Author-reported", hm_rsID="", hm_chr=chr_ if chr_ else s_.chr,
                    hm_pos=pos if pos else s_.pos, hm_inferOtherAllele="", hm_match_chr="True", hm_match_pos="True")
    rows5 = []
    for i in range(0, 60):
        if i == 3:
            continue
        s_ = S.iloc[i]
        rows5.append(tp(i, s_.alt if rng.random() < 0.5 else s_.ref))         # 兩晶片都可推得(含股向不明、indel)
    rows5.append(tp(3, s3.ref))                                                 # TWB2 同位置兩列都含 effect allele → 不唯一
    one_chip = [i for i in range(60, 90) if S.iloc[i].in1 != S.iloc[i].in2]
    for i in one_chip:
        rows5.append(tp(i, S.iloc[i].alt))                                      # 只在單一晶片:兩晶片集合剔除,S_chipmax 可用
    s7 = S.iloc[7]
    notin = [b for b in "ACGT" if b not in (s7.ref, s7.alt)][0]
    rows5.append(tp(None, notin, chr_=s7.chr, pos=s7.pos + 1))                 # 位置不存在
    rows5.append(tp(None, "C", chr_=DIS_POS[0], pos=DIS_POS[1]))               # 兩晶片推得不同
    rows5.append(tp(None, notin, chr_=s7.chr, pos=s7.pos))                     # effect allele 不在 bim(位點 7 兩晶片都有)
    p5 = os.path.join(sdir, "PGS900005_hmPOS_GRCh38.txt.gz")
    with gzip.open(p5, "wt") as f:
        f.write("###PGS CATALOG SCORING FILE\n#format_version=2.0\n#pgs_id=PGS900005\n#weight_type=beta\n"
                "#genome_build=GRCh38\n#HmPOS_build=GRCh38\n")
        f.write("\t".join(tp_cols) + "\n")
        for r in rows5:
            f.write("\t".join(str(r[c]) for c in tp_cols) + "\n")
    sel = pd.DataFrame(dict(trait=["身高", "BMI", "LDL-C", "LDL-C", "身高"], category=["a", "b", "c", "c", "a"],
                            pgs_id=["PGS900001", "PGS900002", "PGS900003", "PGS900004", "PGS900005"], in_study="yes"))
    sel_p = os.path.join(root, "prs_selected.csv")
    sel.to_csv(sel_p, index=False)

    # ---- 樣本表 ----
    ab = []
    dual2 = {b for _, b in dual}
    dual1 = {a for a, _ in dual}
    regions = ["北", "中", "南", "東", None]
    for j in range(N2):
        ab.append(dict(geno_id=f"TWB2S{j:04d}", chip="TWB2", in_analysis_pop=(j % 9 != 0),
                       split_time="train" if j % 3 else "eval", split_twb2="train" if j % 3 else "eval",
                       split_region=regions[j % 5], height=170.0))
    for j in range(N1):
        if j in dual1:
            continue  # 雙晶片者在分析中用 TWB2
        ab.append(dict(geno_id=f"TWB1S{j:04d}", chip="TWB1", in_analysis_pop=(j % 7 != 0),
                       split_time="train", split_twb2=None, split_region=regions[(j + 2) % 5], height=160.0))
    ab = pd.DataFrame(ab)
    ab_p = os.path.join(root, "analysis_base.parquet")
    ab.to_parquet(ab_p, index=False)
    li = [dict(Release_No=f"R{k}", FOLLOW="Baseline", TWB1_ID=f"TWB1S{a:04d}", TWB2_ID=f"TWB2S{b:04d}")
          for k, (a, b) in enumerate(dual)]
    li.append(dict(Release_No="R99", FOLLOW="Baseline", TWB1_ID="TWB1S0030", TWB2_ID="NOTINFAM"))
    li_p = os.path.join(root, "lab_info.csv")
    pd.DataFrame(li).to_csv(li_p, index=False, encoding="utf-8-sig")
    return dict(chips=chips, score_dir=sdir, selected=sel_p, analysis_base=ab_p, lab_info=li_p,
                scores={"PGS900001": p1, "PGS900002": p2, "PGS900003": p3, "PGS900004": p4, "PGS900005": p5},
                dual=dual, N={"TWB1": N1, "TWB2": N2})
