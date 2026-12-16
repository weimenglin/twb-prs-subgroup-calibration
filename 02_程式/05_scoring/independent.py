#!/usr/bin/env python3
"""獨立寫法(工作包步驟 7;分析計畫 6.5)。刻意不 import 引擎的任何模組(scorefile/matching/engine),
只用標準函式庫,逐位點、逐人以純 Python 迴圈直接解碼與計分,用來對照引擎。

- decode_row(raw, N):把一個位點的 bed 位元組解成 A1 個數清單(None = 缺失)。
- effect_count_rule(ea, oa, a1, a2):依計畫 6.2 判斷 effect allele 對應 A1 或 A2(必要時取互補)。
- full_reference(...):合成測試用,從原始檔(計分檔 gz、bim、infoscore、zip 內 bed、樣本表)
  重算所有分數 × 位點集合 × 補值版本,以及比對計數。
"""
import gzip
import math
import zipfile

COMPL = {"A": "T", "T": "A", "C": "G", "G": "C"}


def decode_row(raw, N):
    out = []
    for j in range(N):
        byte = raw[j // 4]
        code = (byte >> (2 * (j % 4))) & 3
        if code == 0:
            out.append(2)
        elif code == 1:
            out.append(None)
        elif code == 2:
            out.append(1)
        else:
            out.append(0)
    return out


def is_snv(a, b):
    return len(a) == 1 and len(b) == 1 and a in COMPL and b in COMPL


def is_ambiguous(a, b):
    return is_snv(a, b) and COMPL[a] == b


def effect_count_rule(ea, oa, a1, a2):
    """回傳 ('A1'|'A2', 是否取互補) 或 None(不相符)。字面相符優先;取互補只限非股向不明 SNV。"""
    if ea == a1 and oa == a2 and not (ea == a2 and oa == a1):
        return ("A1", False)
    if ea == a2 and oa == a1 and not (ea == a1 and oa == a2):
        return ("A2", False)
    if ea == a1 and oa == a2:  # a1 == a2 == ea == oa:無法唯一
        return None
    if is_snv(ea, oa) and not is_ambiguous(ea, oa):
        cea, coa = COMPL[ea], COMPL[oa]
        if cea == a1 and coa == a2:
            return ("A1", True)
        if cea == a2 and coa == a1:
            return ("A2", True)
    return None


def effect_only_rule(ea, a1, a2):
    """計分檔沒有 other allele(由插補檔推得)時:effect allele 與 A1 或 A2 字面相同(不取互補)。"""
    if a1 == a2:
        return None
    if ea == a1:
        return ("A1", False)
    if ea == a2:
        return ("A2", False)
    return None


def effect_counts(a1counts, side):
    if side == "A1":
        return list(a1counts)
    return [None if x is None else 2 - x for x in a1counts]


# ---------------- 以下為合成測試用的完整參考實作 ----------------

def read_score_file(path):
    """純 Python 讀已調和計分檔。回傳 (rows, nonadditive, ln)。rows 每列 dict。"""
    header = {}
    rows = []
    cols = None
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
                t = line.lstrip("#")
                if "=" in t:
                    k, v = t.split("=", 1)
                    header[k.strip()] = v.strip()
                continue
            parts = line.split("\t")
            if cols is None:
                cols = parts
                continue
            rows.append(dict(zip(cols, parts)))
    wt = header.get("weight_type", "NR").upper()
    wcol = "effect_weight"
    if "effect_weight" not in cols:
        for c in ("OR", "HR"):
            if c in cols:
                wcol = c
                wt = c
    nonadd = False
    for r in rows:
        for c in ("is_dominant", "is_recessive", "is_haplotype", "is_diplotype", "is_interaction"):
            if r.get(c, "").strip().upper() in ("TRUE", "T", "1", "YES"):
                nonadd = True
    if any(c.startswith("dosage_") and c.endswith("_weight") for c in cols):
        nonadd = True
    ln = wt in ("OR", "HR")
    out = []
    for r in rows:
        try:
            w = float(r.get(wcol, ""))
        except ValueError:
            w = float("nan")
        if ln:
            w = math.log(w) if w > 0 else float("nan")
        ch = r.get("hm_chr", "").strip()
        if ch.startswith("chr"):
            ch = ch[3:]
        ps = r.get("hm_pos", "").strip()
        ea = r.get("effect_allele", "").strip().upper()
        oa = r.get("other_allele", "").strip().upper()
        if oa == "":
            inf = r.get("hm_inferOtherAllele", "").strip().upper()
            if inf and "/" not in inf:
                oa = inf
        if not math.isfinite(w):
            pre = "weight_na"
        elif ch == "" or ps == "":
            pre = "no_hm"
        elif ch not in [str(i) for i in range(1, 23)]:
            pre = "nonauto"
        elif oa == "" or ea == "":
            pre = "no_oa"
        else:
            pre = ""
        out.append(dict(chr=ch, pos=int(float(ps)) if ps else None, ea=ea, oa=oa, w=w, pre=pre))
    return out, nonadd, ln


def read_bim_info(prefix):
    bim = []
    with open(prefix + ".bim") as f:
        for line in f:
            p = line.split("\t")
            bim.append((p[0], int(p[3]), p[4].strip().upper(), p[5].strip().upper()))
    info = []
    with open(prefix + ".infoscore.txt") as f:
        next(f)
        for line in f:
            info.append(float(line.split("\t")[5]))
    assert len(bim) == len(info)
    return bim, info


def read_fam(prefix):
    with open(prefix + ".fam") as f:
        return [line.split()[1] for line in f]


def read_bed_rows(zip_path, member, N, M):
    NB = (N + 3) // 4
    with zipfile.ZipFile(zip_path) as z:
        data = z.read(member)
    assert data[:3] == bytes([0x6C, 0x1B, 0x01])
    return [data[3 + i * NB: 3 + (i + 1) * NB] for i in range(M)]


def match_one_chip(srows, bim):
    """回傳每列 (reason, row, side, flip, )。"""
    bypos = {}
    for i, (c, p, a1, a2) in enumerate(bim):
        bypos.setdefault((c, p), []).append(i)
    res = []
    for r in srows:
        if r["pre"]:
            res.append([r["pre"], None, None, False])
            continue
        cands = bypos.get((r["chr"], r["pos"]), [])
        if not cands:
            res.append(["pos_absent", None, None, False])
            continue
        hits = []
        for i in cands:
            a1, a2 = bim[i][2], bim[i][3]
            # 計算相符「方式」數:a1==a2==ea==oa 時兩種方式都成立 → 不唯一
            nways = 0
            if r["ea"] == a1 and r["oa"] == a2:
                nways += 1
            if r["ea"] == a2 and r["oa"] == a1:
                nways += 1
            if nways == 0:
                e = effect_count_rule(r["ea"], r["oa"], a1, a2)
                if e is not None:
                    nways = 1
            if nways == 1:
                e = effect_count_rule(r["ea"], r["oa"], a1, a2)
                hits.append((i, e[0], e[1]))
            elif nways > 1:
                hits.append((i, None, None))
                hits.append((i, None, None))
        if not hits:
            res.append(["allele_mismatch", None, None, False])
        elif len(hits) > 1:
            res.append(["dup_multi", None, None, False])
        else:
            res.append(["matched", hits[0][0], hits[0][1], hits[0][2]])
    # 多列對到同一插補列 → 都不唯一
    cnt = {}
    for x in res:
        if x[0] == "matched":
            cnt[x[1]] = cnt.get(x[1], 0) + 1
    for x in res:
        if x[0] == "matched" and cnt[x[1]] > 1:
            x[0], x[1], x[2], x[3] = "dup_multi", None, None, False
    return res


def sets_for(r, m1, m2, info1, info2, chip_is_first, rc):
    """回傳此位點(對指定晶片)屬於哪些位點集合。r = 共同版本(other allele 兩晶片共同成立才可進入兩晶片集合);
    rc = 本晶片版本(S_chipmax 用,可含只在本晶片推得的 other allele)。"""
    me, other = (m1, m2) if chip_is_first else (m2, m1)
    ime = info1[m1[1]] if (chip_is_first and m1[0] == "matched") else (info2[m2[1]] if (not chip_is_first and m2[0] == "matched") else None)
    amb = is_ambiguous(r["ea"], r["oa"])
    out = set()
    both = m1[0] == "matched" and m2[0] == "matched" and r["pre"] == ""
    if both:
        lo = min(info1[m1[1]], info2[m2[1]])
        if not amb:
            if lo >= 0.8:
                out.add("S")
            if lo >= 0.3:
                out.add("S_info03")
            if lo >= 0.9:
                out.add("S_info09")
        if lo >= 0.8:
            out.add("S_amb")
    if me[0] == "matched" and not rc["amb"] and ime >= 0.8:
        out.add("S_chipmax")
    return out


def full_reference(score_paths, chips, masks_by_chip):
    """score_paths: {pgs: path};chips: {name: dict(prefix, zip, member)}(恰兩個,依序);
    masks_by_chip: {chip: {imp_name: set(樣本序號) 或 None(該切分無本晶片訓練樣本)}};imp_name 含 'all'。
    回傳 (scores, counts):scores[(chip, pgs, set, imp)] = list(每人分數或 None),
    scores[(chip, pgs, 'S', 'wmiss')] = 每人以 |w| 加權缺失比例;counts[(chip, pgs)] = dict。"""
    names = list(chips)
    data = {}
    for c in names:
        bim, info = read_bim_info(chips[c]["prefix"])
        fam = read_fam(chips[c]["prefix"])
        N = len(fam)
        rows = read_bed_rows(chips[c]["zip"], chips[c]["member"], N, len(bim))
        data[c] = dict(bim=bim, info=info, N=N, rows=rows, dec={})
    scores, counts = {}, {}
    for pgs, path in score_paths.items():
        srows, nonadd, ln = read_score_file(path)
        if nonadd:
            counts[pgs] = "nonadditive"
            continue
        # 計畫 6.2 第 3 點(2026-12-08 更改):缺 other allele 者由兩晶片 bim 推得
        inf = {}
        for c in names:
            bypos = {}
            for i, (ch, p, a1, a2) in enumerate(data[c]["bim"]):
                bypos.setdefault((ch, p), []).append((a1, a2))
            res = []
            for r in srows:
                if r["pre"] != "no_oa" or r["ea"] == "":
                    res.append(None)
                    continue
                cands = bypos.get((r["chr"], r["pos"]), [])
                others = [a2 if r["ea"] == a1 else a1 for a1, a2 in cands if a1 != a2 and r["ea"] in (a1, a2)]
                if not cands:
                    res.append(("pos_absent", None))
                elif not others:
                    res.append(("ea_not_in_bim", None))
                elif len(others) > 1:
                    res.append(("multi", None))
                else:
                    res.append(("ok", others[0]))
            inf[c] = res
        chip_rows = {c: [] for c in names}
        for k, r in enumerate(srows):
            r["inferred"] = False
            i1, i2 = inf[names[0]][k], inf[names[1]][k]
            if i1 is not None:
                st = [i1[0], i2[0]]
                if "pos_absent" in st:
                    r["pre"] = "oa_inf_pos_absent"
                elif "ea_not_in_bim" in st:
                    r["pre"] = "oa_inf_ea_not_in_bim"
                elif "multi" in st:
                    r["pre"] = "oa_inf_multi"
                elif i1[1] != i2[1]:
                    r["pre"] = "oa_inf_disagree"
                else:
                    r["pre"] = ""
                    r["oa"] = i1[1]
                    r["inferred"] = True
            r["amb"] = is_ambiguous(r["ea"], r["oa"])
            for c in names:
                rc = dict(r)
                ic = inf[c][k]
                if r["pre"].startswith("oa_inf_") and ic is not None and ic[0] == "ok":
                    rc["pre"] = ""
                    rc["oa"] = ic[1]
                    rc["chiponly"] = True
                rc["amb"] = is_ambiguous(rc["ea"], rc["oa"])
                chip_rows[c].append(rc)
        m = {c: match_one_chip(chip_rows[c], data[c]["bim"]) for c in names}
        for ci, c in enumerate(names):
            d = data[c]
            N = d["N"]
            memb = {s: [] for s in ("S", "S_info03", "S_info09", "S_amb", "S_chipmax")}
            for k, r in enumerate(srows):
                for s in sets_for(r, m[names[0]][k], m[names[1]][k], data[names[0]]["info"], data[names[1]]["info"], ci == 0,
                                  chip_rows[c][k]):
                    memb[s].append(k)
            cnt = {f"n_{s}": len(v) for s, v in memb.items()}
            cnt["n_matched"] = sum(1 for x in m[c] if x[0] == "matched")
            cnt["n_flip"] = sum(1 for x in m[c] if x[0] == "matched" and x[3])
            for reason in ("pos_absent", "allele_mismatch", "dup_multi", "weight_na", "no_hm", "nonauto", "no_oa"):
                cnt[reason] = sum(1 for k2, x in enumerate(m[c]) if x[0] == reason and srows[k2]["pre"] == "" or
                                  (x[0] == reason and reason == srows[k2]["pre"]))
            for reason in ("oa_inf_pos_absent", "oa_inf_ea_not_in_bim", "oa_inf_multi", "oa_inf_disagree"):
                cnt[reason] = sum(1 for r in srows if r["pre"] == reason)
            cnt["n_inferred"] = sum(1 for r in srows if r["inferred"])
            cnt["n_chiponly"] = sum(1 for r in chip_rows[c] if r.get("chiponly"))
            counts[(c, pgs)] = cnt

            def eff(k):
                row = m[c][k][1]
                if row not in d["dec"]:
                    d["dec"][row] = decode_row(d["rows"][row], N)
                return effect_counts(d["dec"][row], m[c][k][2])

            for s, ks in memb.items():
                imps = ["all"] + ([x for x in masks_by_chip[c] if x != "all"] if s == "S" else [])
                for imp in imps:
                    msk = masks_by_chip[c][imp]
                    if not ks:
                        scores[(c, pgs, s, imp)] = None
                        continue
                    if msk is None:
                        scores[(c, pgs, s, imp)] = None
                        continue
                    tot = [0.0] * N
                    for k in ks:
                        e = eff(k)
                        num, den = 0, 0
                        for j in msk:
                            if e[j] is not None:
                                num += e[j]
                                den += 1
                        mu = num / den if den else float("nan")
                        w = srows[k]["w"]
                        for j in range(N):
                            tot[j] += w * (e[j] if e[j] is not None else mu)
                    scores[(c, pgs, s, imp)] = tot
                if s == "S":
                    if not ks:
                        scores[(c, pgs, "S", "wmiss")] = None
                    else:
                        wm = [0.0] * N
                        den = sum(abs(srows[k]["w"]) for k in ks)
                        for k in ks:
                            e = eff(k)
                            for j in range(N):
                                if e[j] is None:
                                    wm[j] += abs(srows[k]["w"])
                        scores[(c, pgs, "S", "wmiss")] = [x / den for x in wm]
    return scores, counts
