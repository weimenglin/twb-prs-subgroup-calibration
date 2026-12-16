#!/usr/bin/env python3
"""10.8 雙晶片計分的合成測試:~/twb_work/venv/bin/python 02_程式/05_scoring/tests/test_dualchip.py

以 make_synth 的插補檔 bim(rsID ↔ hg38 位置、供推得 other allele)與計分檔為基礎,另造兩個「晶片原始檔」
(未壓縮 bed;TWB1 為 hg19 位置 + rsID、TWB2 為 hg38 位置):含 A1/A2 次序不同、股向互補、股向不明、
'-' 與 '.' 代碼、重複 rsID、TWB1_imp 找不到的 rsID、TWB2 同位置多列、非 rsID、X 染色體、全缺失位點、缺失基因型。
以純 Python 參考實作(本檔,不用引擎模組)逐人比對全部分數,並比對位點對應各步驟數與基因型一致率。
"""
import gzip
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_synth  # noqa: E402
import sc_paths  # noqa: E402,F401  (把 02_程式 加進 sys.path)
import config  # noqa: E402
from sc_paths import Ctx  # noqa: E402
import dualchip  # noqa: E402

ROOT = os.path.join(config.DERIVED, "_synthetic_test_dualchip")
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}
fails = []


def check(c, msg):
    if not c:
        fails.append(msg)
        print("  FAIL", msg, flush=True)


def write_bed(path, G):
    """G: 位點 × 人 的 A1 個數(−1 缺失)。"""
    M, N = G.shape
    NB = (N + 3) // 4
    code = {2: 0, -1: 1, 1: 2, 0: 3}
    out = bytearray(b"\x6c\x1b\x01")
    for i in range(M):
        b = bytearray(NB)
        for j in range(N):
            b[j // 4] |= code[int(G[i, j])] << (2 * (j % 4))
        out += b
    open(path, "wb").write(bytes(out))


def make_gp(syn, root, rng):
    gdir = os.path.join(root, "gp")
    os.makedirs(gdir, exist_ok=True)
    b1 = pd.read_csv(syn["chips"]["TWB1"]["prefix"] + ".bim", sep="\t", header=None, names=["chr", "id", "cm", "pos", "a1", "a2"], dtype=str)
    b2 = pd.read_csv(syn["chips"]["TWB2"]["prefix"] + ".bim", sep="\t", header=None, names=["chr", "id", "cm", "pos", "a1", "a2"], dtype=str)
    N1, N2, ND = 45, 61, 30
    dual = [(j, j + 7) for j in range(ND)]
    rows1, rows2 = [], []
    k = 0
    for _, r in b1.iterrows():
        if not r.id.startswith("rs9"):
            continue
        a1, a2 = r.a1, r.a2
        snv = len(a1) == 1 and len(a2) == 1
        if snv and COMP[a1] != a2 and k % 4 == 1:
            a1, a2 = COMP[a1], COMP[a2]          # 反股向
        if k % 3 == 2:
            a1, a2 = a2, a1                       # A1/A2 次序不同
        if not snv and k % 5 == 0:
            a1, a2 = "-", "-"                     # 晶片檔的 indel 寫法(與插補檔不同)
        rows1.append(dict(chr=r.chr, id=r.id, pos=int(r.pos) - 1000, a1=a1, a2=a2, key=(r.chr, int(r.pos))))
        k += 1
    rows1[3]["a1"] = "."                          # 單型
    rows1.append(dict(chr="1", id="rs123456789", pos=5, a1="A", a2="G", key=None))      # TWB1_imp 無此 rsID
    rows1.append(dict(chr="2", id="Affx-99", pos=7, a1="A", a2="G", key=None))          # 非 rsID
    rows1.append(dict(chr="X", id="rs900001", pos=9, a1="A", a2="G", key=None))         # X
    rows1.append(dict(rows1[10], pos=rows1[10]["pos"] + 3))                             # 重複 rsID
    for _, r in b2.iterrows():
        a1, a2 = (r.a1, r.a2) if k % 2 else (r.a2, r.a1)
        rows2.append(dict(chr=r.chr, id=r.id, pos=int(r.pos), a1=a1, a2=a2))
        k += 1
    rows2.append(dict(chr=rows2[20]["chr"], id="dupPos", pos=rows2[20]["pos"], a1="A", a2="C"))  # 同位置多列
    G1 = rng.integers(0, 3, (len(rows1), N1)).astype(np.int8)
    G2 = rng.integers(0, 3, (len(rows2), N2)).astype(np.int8)
    # 雙晶片者:共同位點上真實基因型相同(依等位基因對應),少數不一致
    pos2 = {(r["chr"], r["pos"]): i for i, r in enumerate(rows2)}
    for i, r in enumerate(rows1):
        if r["key"] is None or r["key"] not in pos2:
            continue
        i2 = pos2[r["key"]]
        x1, y1 = r["a1"], r["a2"]
        x2 = rows2[i2]["a1"]
        same = (x1 == x2) or (x1 in COMP and COMP[x1] == x2)
        for a, b in dual:
            g = G2[i2, b]
            G1[i, a] = g if same else 2 - g
        G1[i, dual[0][0]] = (G1[i, dual[0][0]] + 1) % 3 if i % 7 == 0 else G1[i, dual[0][0]]
    G1[rng.random(G1.shape) < 0.05] = -1
    G2[rng.random(G2.shape) < 0.05] = -1
    G2[5, :] = -1                                  # 全缺失位點
    p1 = os.path.join(gdir, "TWB1gp")
    p2 = os.path.join(gdir, "TWB2gp")
    for p, rows, G, N, nm in ((p1, rows1, G1, N1, "TWB1S"), (p2, rows2, G2, N2, "TWB2S")):
        with open(p + ".bim", "w") as f:
            for r in rows:
                f.write(f"{r['chr']}\t{r['id']}\t0\t{r['pos']}\t{r['a1']}\t{r['a2']}\n")
        with open(p + ".fam", "w") as f:
            for j in range(N):
                f.write(f"{nm}{j:04d} {nm}{j:04d} 0 0 1 -9\n")
        write_bed(p + ".bed", G)
    li = [dict(Release_No=f"R{q}", FOLLOW="Baseline", TWB1_ID=f"TWB1S{a:04d}", TWB2_ID=f"TWB2S{b:04d}") for q, (a, b) in enumerate(dual)]
    li.append(dict(Release_No="RX", FOLLOW="Baseline", TWB1_ID="TWB1S0040", TWB2_ID="NOPE"))
    li.append(dict(Release_No="RY", FOLLOW="Follow", TWB1_ID="TWB1S0041", TWB2_ID="TWB2S0050"))
    lp = os.path.join(root, "lab_info_dc.csv")
    pd.DataFrame(li).to_csv(lp, index=False, encoding="utf-8-sig")
    return {"TWB1": p1, "TWB2": p2}, lp


# ---------------- 純 Python 參考實作 ----------------
def lines(path):
    with open(path) as f:
        return [l.rstrip("\n").split("\t") for l in f]


def ref_all(syn, gp, lp, score_ids):
    imp1 = lines(syn["chips"]["TWB1"]["prefix"] + ".bim")
    imp2 = lines(syn["chips"]["TWB2"]["prefix"] + ".bim")
    rs_count = {}
    for p in imp1:
        rs_count[p[1]] = rs_count.get(p[1], 0) + 1
    rs_pos = {p[1]: (p[0], int(p[3])) for p in imp1 if rs_count[p[1]] == 1}
    g1 = lines(gp["TWB1"] + ".bim")
    g2 = lines(gp["TWB2"] + ".bim")
    auto = {str(i) for i in range(1, 23)}
    c1 = [i for i, p in enumerate(g1) if p[0] in auto and p[1].startswith("rs")]
    idc = {}
    for i in c1:
        idc[g1[i][1]] = idc.get(g1[i][1], 0) + 1
    c1 = [i for i in c1 if idc[g1[i][1]] == 1 and g1[i][1] in rs_pos and rs_pos[g1[i][1]][0] == g1[i][0]]
    kc = {}
    for i in c1:
        kc[rs_pos[g1[i][1]]] = kc.get(rs_pos[g1[i][1]], 0) + 1
    m1 = {rs_pos[g1[i][1]]: i for i in c1 if kc[rs_pos[g1[i][1]]] == 1}
    k2 = {}
    for i, p in enumerate(g2):
        if p[0] in auto:
            k2.setdefault((p[0], int(p[3])), []).append(i)
    sites = []
    for key, lst in k2.items():
        if len(lst) != 1 or key not in m1:
            continue
        i1, i2 = m1[key], lst[0]
        a = (g1[i1][4].upper(), g1[i1][5].upper())
        b = (g2[i2][4].upper(), g2[i2][5].upper())
        if any(x in (".", "0", "") for x in a + b):
            continue
        amb = lambda x: len(x[0]) == 1 and len(x[1]) == 1 and x[0] in COMP and COMP[x[0]] == x[1]
        if amb(a) or amb(b):
            continue
        if a == b or a == (b[1], b[0]):
            sites.append((i1, i2, key, a, b, a[0] == b[0], False))
        elif all(x in COMP for x in a + b) and ((COMP[a[0]], COMP[a[1]]) == b or (COMP[a[0]], COMP[a[1]]) == (b[1], b[0])):
            sites.append((i1, i2, key, a, b, COMP[a[0]] == b[0], True))
    sites.sort()
    # 人
    fam1 = [l.split()[1] for l in open(gp["TWB1"] + ".fam")]
    fam2 = [l.split()[1] for l in open(gp["TWB2"] + ".fam")]
    li = pd.read_csv(lp, dtype=str, encoding="utf-8-sig")
    li = li[li.FOLLOW == "Baseline"].drop_duplicates("Release_No")
    pairs = [(fam1.index(a), fam2.index(b)) for a, b in zip(li.TWB1_ID, li.TWB2_ID) if a in fam1 and b in fam2]
    from independent import decode_row, effect_count_rule, read_score_file
    def geno(prefix, N, row):
        NB = (N + 3) // 4
        with open(prefix + ".bed", "rb") as f:
            f.seek(3 + row * NB)
            return decode_row(f.read(NB), N)
    G = {"TWB1": {}, "TWB2": {}}
    for s in sites:
        d1 = geno(gp["TWB1"], len(fam1), s[0])
        d2 = geno(gp["TWB2"], len(fam2), s[1])
        G["TWB1"][s[2]] = [d1[a] for a, _ in pairs]
        G["TWB2"][s[2]] = [d2[b] for _, b in pairs]
    allmiss = {s[2] for s in sites if all(x is None for x in G["TWB1"][s[2]]) or all(x is None for x in G["TWB2"][s[2]])}
    # 共同位點基因型一致(以 TWB2 A1 個數)
    agree = dis = anym = 0
    for s in sites:
        for x1, x2 in zip(G["TWB1"][s[2]], G["TWB2"][s[2]]):
            if x1 is None or x2 is None:
                anym += 1
                continue
            o = x1 if s[5] else 2 - x1
            agree += o == x2
            dis += o != x2
    # 推得 other allele 用的插補檔 bim
    ib = {}
    for c, b in (("TWB1", imp1), ("TWB2", imp2)):
        d = {}
        for p in b:
            d.setdefault((p[0], int(p[3])), []).append((p[4].upper(), p[5].upper()))
        ib[c] = d
    sitekey = {s[2]: s for s in sites}
    scores = {}
    usable_n = {}
    for pgs in score_ids:
        rows, nonadd, ln = read_score_file(syn["scores"][pgs] if pgs in syn["scores"] else None)
        tot_w = sum(abs(r["w"]) for r in rows if math.isfinite(r["w"]))
        # 推得 other allele
        for r in rows:
            if r["pre"] == "no_oa" and r["ea"]:
                outs = []
                for c in ("TWB1", "TWB2"):
                    cands = ib[c].get((r["chr"], r["pos"]), [])
                    oth = [b if r["ea"] == a else a for a, b in cands if a != b and r["ea"] in (a, b)]
                    outs.append(oth[0] if len(oth) == 1 else None)
                if outs[0] is not None and outs[0] == outs[1]:
                    r["oa"], r["pre"] = outs[0], ""
        # 逐晶片比對(同主規則:位置 + 等位基因,唯一)
        per = {}
        for ci, c in enumerate(("TWB1", "TWB2")):
            res = []
            for r in rows:
                if r["pre"] or (r["chr"], r["pos"]) not in sitekey:
                    res.append(None)
                    continue
                s = sitekey[(r["chr"], r["pos"])]
                a1, a2 = s[3] if c == "TWB1" else s[4]
                e = effect_count_rule(r["ea"], r["oa"], a1, a2)
                res.append(None if e is None else (s[2], e[0]))
            # 多列對到同一位點 → 都不用
            cnt = {}
            for x in res:
                if x:
                    cnt[x[0]] = cnt.get(x[0], 0) + 1
            per[c] = [x if (x and cnt[x[0]] == 1) else None for x in res]
        use = [k for k in range(len(rows)) if per["TWB1"][k] and per["TWB2"][k] and per["TWB1"][k][0] not in allmiss]
        usable_n[pgs] = (len(use), sum(abs(rows[k]["w"]) for k in use) / tot_w)
        for c in ("TWB1", "TWB2"):
            tot = [0.0] * len(pairs)
            for k in use:
                key, side = per[c][k]
                g = G[c][key]
                e = [None if x is None else (x if side == "A1" else 2 - x) for x in g]
                ob = [x for x in e if x is not None]
                mu = sum(ob) / len(ob)
                for j in range(len(pairs)):
                    tot[j] += rows[k]["w"] * (e[j] if e[j] is not None else mu)
            scores[(pgs, c)] = tot
    return dict(n_sites=len(sites), n_flip=sum(1 for s in sites if s[6]), pairs=len(pairs), scores=scores,
                usable=usable_n, agree=agree, dis=dis, anym=anym, allmiss=len(allmiss))


def main():
    if os.path.exists(ROOT):
        shutil.rmtree(ROOT)
    rng = np.random.default_rng(11)
    syn = make_synth.make(os.path.join(ROOT, "data"))
    gp, lp = make_gp(syn, ROOT, rng)
    work = os.path.join(ROOT, "run")
    ctx = Ctx(chips=syn["chips"], score_dir=syn["score_dir"], selected=syn["selected"], analysis_base=syn["analysis_base"],
              lab_info=lp, out_mid=os.path.join(work, "mid"), der=os.path.join(work, "der"), logdir=os.path.join(work, "logs"),
              is_test=True)
    res = dualchip.main(["--scores", "all"], ctx=ctx, gp=gp, out_mid=os.path.join(work, "dc_mid"), out_der=os.path.join(work, "dc_der"))
    ref = ref_all(syn, gp, lp, [p for p in res["scores"]])
    check(len(res["sites"]) == ref["n_sites"], f"共同位點數 {len(res['sites'])} ≠ {ref['n_sites']}")
    check(int(res["sites"]["flip"].sum()) == ref["n_flip"] and ref["n_flip"] > 0, f"取互補數 {int(res['sites']['flip'].sum())} vs {ref['n_flip']}")
    check(len(res["ids"][0]) == ref["pairs"], "對象人數")
    check(ref["allmiss"] > 0, "合成資料未涵蓋全缺失位點")
    conc = pd.read_csv(os.path.join(work, "dc_mid", "genotype_concordance.csv"))
    g = dict(zip(conc["項目"], conc["值"]))
    check(int(g["一致(兩邊皆非缺失且相同)"]) == ref["agree"] and int(g["不一致"]) == ref["dis"] and int(g["任一邊缺失"]) == ref["anym"],
          f"基因型一致率 {g['一致(兩邊皆非缺失且相同)']},{g['不一致']},{g['任一邊缺失']} vs {ref['agree']},{ref['dis']},{ref['anym']}")
    check(ref["dis"] > 0, "合成資料未涵蓋基因型不一致")
    summ = pd.read_csv(os.path.join(work, "dc_mid", "score_summary.csv"))
    ncmp = 0
    for k, pgs in enumerate(res["scores"]):
        row = summ[summ.pgs_id == pgs].iloc[0]
        check(int(row.n_usable) == ref["usable"][pgs][0], f"{pgs} 可用位點數 {row.n_usable} vs {ref['usable'][pgs][0]}")
        check(abs(row.wprop_usable - ref["usable"][pgs][1]) < 1e-12, f"{pgs} 加權比例")
        for ci, c in enumerate(("TWB1", "TWB2")):
            e = res["sc"][c][:, k]
            r = np.asarray(ref["scores"][(pgs, c)])
            ok = np.abs(e - r) <= 1e-9 * (1 + np.abs(r))
            check(ok.all(), f"{pgs} {c} 分數不一致,最大差 {np.max(np.abs(e - r)):.3e}")
            ncmp += 1
    check(res["nbad"] == 0 and res["maxdiff"] < 1e-9, f"獨立檢核 nbad={res['nbad']} maxdiff={res['maxdiff']}")
    steps = pd.read_csv(os.path.join(work, "dc_mid", "site_mapping_steps.csv"))
    print(steps.to_string(index=False))
    print(f"分數比對 {ncmp} 組(逐人);可用位點 {ref['usable']}")
    print("全部通過" if not fails else f"失敗 {len(fails)} 項")
    with open(os.path.join(HERE, "last_test_dualchip_result.txt"), "w", encoding="utf-8") as f:
        f.write(steps.to_string(index=False) + "\n" + f"分數比對 {ncmp} 組;可用位點 {ref['usable']}\n" +
                ("全部通過\n" if not fails else "\n".join(fails) + "\n"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
