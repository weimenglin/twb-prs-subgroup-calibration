#!/usr/bin/env python3
"""9.5 來源類別與遺傳距離的比較(次要,描述性)。只讀主分析已存的 bootstrap 重抽值(boot.npz)。

同一性狀的各分數用同一組重抽(樣本雜湊相同才比較),所以第 b 次重抽可直接配對:
  source_comparison_9_5.csv:同一性狀 (a)(b)(c) 分數兩兩之間——
      全體準確度之差(數量:增量 R²;二元:AUC),以及每個主要面向 RR 之差(RR 依第 12 節:
      E1 = 全距/全體增量 R²,E3 = 全距/(全體 AUC − 0.5)),子群取兩分數都可分析者;稀疏分數不納入。
  h1b_genetic_distance_vs_context.csv:每個分數,RR(遺傳距離四分位)− RR(年齡層 / 性別 / 教育程度),同一 bootstrap 內的差。
百分位 95% CI。用法:compare_sources.py [--synthetic]
"""
import os
import sys
import json
import argparse
import itertools

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_lib as L  # noqa: E402
import infer as I  # noqa: E402

ACC = {"quant": "inc_r2", "binary": "auc"}
CONTEXT = ["年齡層", "性別", "教育程度"]


def load(trait, score, pre, mid, der):
    f = os.path.join(der, f"{pre}{trait}__{score}__boot.npz")
    e = os.path.join(mid, f"{pre}{trait}__{score}__estimates.csv")
    m = os.path.join(mid, f"{pre}{trait}__{score}__meta.json")
    if not (os.path.exists(f) and os.path.exists(e)):
        return None
    z = np.load(f)
    return dict(theta=z["theta"], point=z["point"], metrics=list(z["metrics"]), facets=z["facets"],
                subgroups=z["subgroups"], est=pd.read_csv(e), meta=json.load(open(m, encoding="utf-8")))


def rr_series(o, metric, facet, levels):
    """回傳 (點估計 RR, 每次重抽的 RR)。levels:要納入的子群。"""
    j = o["metrics"].index(metric)
    gi = [i for i, (f, s) in enumerate(zip(o["facets"], o["subgroups"])) if f == facet and s in levels]
    off = 0.5 if metric == "auc" else 0.0
    th = o["point"][gi, j]
    R = o["theta"][:, gi, j]
    return I.rel_range(th, o["point"][0, j] - off), I.rel_range(R, o["theta"][:, 0, j] - off)


def analyzable(o, metric, facet):
    e = o["est"]
    e = e[(e.facet == facet) & (e.metric == metric)]
    return set(e.subgroup[e.status == "可分析"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    pre = L.SYNTH_PREFIX if a.synthetic else ""
    mid, der = (L.OUT_DEV, L.DER_DEV) if a.synthetic else (L.OUT_REAL, L.DER_REAL)
    sel = L.selected_scores()
    rows, h1 = [], []
    for trait, g in sel.groupby("trait_key"):
        tt = L.trait_type(trait)
        met = ACC[tt]
        objs = {r.pgs_id: (r, load(trait, r.pgs_id, pre, mid, der)) for _, r in g.iterrows()}
        objs = {k: v for k, v in objs.items() if v[1] is not None}
        # H1b(每個分數)
        for sc, (r, o) in objs.items():
            gd = analyzable(o, met, "遺傳距離四分位")
            if len(gd) < 2:
                continue
            p0, r0 = rr_series(o, met, "遺傳距離四分位", gd)
            for fac in CONTEXT:
                lv = analyzable(o, met, fac)
                if len(lv) < 2:
                    continue
                p1, r1 = rr_series(o, met, fac, lv)
                lo, hi, nok = I.pct_ci(r0 - r1)
                h1.append(dict(trait=trait, score=sc, category=r.category, sparse=r.sparse_flag, metric=met,
                               comparison=f"RR(遺傳距離四分位) − RR({fac})", rr_gdist=p0, rr_context=p1, diff=p0 - p1,
                               lo=lo, hi=hi, n_boot_ok=nok))
        # 來源類別的成對比較(稀疏分數不納入)
        ok = {k: v for k, v in objs.items() if not v[0].sparse_flag}
        for (s1, (r1, o1)), (s2, (r2, o2)) in itertools.combinations(sorted(ok.items(), key=lambda kv: kv[1][0].category), 2):
            if o1["meta"].get("sample_sha256") != o2["meta"].get("sample_sha256"):
                rows.append(dict(trait=trait, score_1=s1, score_2=s2, quantity="(未比較)", note="兩分數的分析樣本不同"))
                continue
            nb = min(o1["theta"].shape[0], o2["theta"].shape[0])
            j1, j2 = o1["metrics"].index(met), o2["metrics"].index(met)
            d = o1["point"][0, j1] - o2["point"][0, j2]
            lo, hi, nok = I.pct_ci(o1["theta"][:nb, 0, j1] - o2["theta"][:nb, 0, j2])
            rows.append(dict(trait=trait, score_1=s1, cat_1=r1.category, score_2=s2, cat_2=r2.category,
                             quantity=f"全體 {met} 之差(1 − 2)", facet="全體", est_1=o1["point"][0, j1], est_2=o2["point"][0, j2],
                             diff=d, lo=lo, hi=hi, n_boot_ok=nok))
            for fac in L.PRIMARY_FACETS:
                lv = analyzable(o1, met, fac) & analyzable(o2, met, fac)
                if len(lv) < 2:
                    rows.append(dict(trait=trait, score_1=s1, score_2=s2, quantity=f"RR({met}) 之差", facet=fac,
                                     note="兩分數共同可分析的子群 <2"))
                    continue
                pa, ra = rr_series(o1, met, fac, lv)
                pb, rb = rr_series(o2, met, fac, lv)
                lo, hi, nok = I.pct_ci(ra[:nb] - rb[:nb])
                rows.append(dict(trait=trait, score_1=s1, cat_1=r1.category, score_2=s2, cat_2=r2.category,
                                 quantity=f"RR({met}) 之差(1 − 2)", facet=fac, est_1=pa, est_2=pb, diff=pa - pb,
                                 lo=lo, hi=hi, n_boot_ok=nok, subgroups="、".join(sorted(lv))))
    pd.DataFrame(rows).to_csv(os.path.join(mid, pre + "source_comparison_9_5.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.DataFrame(h1).to_csv(os.path.join(mid, pre + "h1b_genetic_distance_vs_context.csv"), index=False, encoding="utf-8", lineterminator="\n")
    print(f"9.5 來源比較 {len(rows)} 列;H1b {len(h1)} 列")


if __name__ == "__main__":
    main()
