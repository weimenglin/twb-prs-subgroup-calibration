#!/usr/bin/env python3
"""9.6 末點(表 S16):以凍結表的實際子群人數與病例數,重算主要面向成對比較的最小可偵測差異(80% 檢定力)。
只用來說明精度,不改變任何分析。公式沿用 02_power/power_table.py:
  R² 的 SE ≈ sqrt(4R²(1−R²)²/n);AUC 的 SE 用 Hanley & McNeil(1982);覆蓋率的 SE = sqrt(p(1−p)/n)。
  最小可偵測差異 = (臨界值 + z_0.8) × sqrt(SE₁² + SE₂²)(兩個不等大的獨立子群)。
臨界值兩種:(1) 未校正的 z_0.975 = 1.96;(2) 面向內成對差值的同步臨界值——取先導性狀主分析的
  bootstrap max-|t| 臨界值(simultaneous.csv,group = pair_diff;每個面向取各先導分數 E1 臨界值的中位數)。
  先導性狀都是數量性狀;二元性狀的 E3 沿用同一面向的臨界值(註明)。
假設的真值:E1 增量 R² ∈ {0.01, 0.05, 0.10, 0.20};E2 覆蓋率 0.90;E3 AUC ∈ {0.55, 0.60, 0.65}。
輸出 03_中間結果/analysis/table_S16_power.csv(彙總;人數來自凍結表,<10 已遮蔽者不計算)。
"""
import os
import sys
import glob
import itertools

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

import an_lib as L  # noqa: E402

Z80 = norm.ppf(0.8)


def se_r2(r2, n):
    return np.sqrt(4 * r2 * (1 - r2) ** 2 / n)


def se_auc(a, n1, n0):
    q1 = a / (2 - a)
    q2 = 2 * a * a / (1 + a)
    return np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))


def pilot_crit():
    import re
    pat = re.compile(r"^[a-z0-9]+__PGS\d+__simultaneous\.csv$")      # 只取正式檔名(排除 _diag4 等標記檔)
    fs = [f for f in glob.glob(os.path.join(L.OUT_REAL, "*__simultaneous.csv")) if pat.match(os.path.basename(f))]
    if not fs:
        return {}, 0
    s = pd.concat([pd.read_csv(f) for f in fs])
    s = s[(s.group == "pair_diff") & (s.metric.isin(["inc_r2", "cov90"])) & (s.facet_class == "主要")]
    c = s.drop_duplicates(["trait", "score", "facet", "metric"]).groupby(["facet", "metric"]).crit.median()
    return c.to_dict(), s.score.nunique()


def main():
    fz = pd.read_csv(os.path.join(L.C.MID, "step0_frozen", "frozen_counts.csv"), dtype=str)
    fz = fz[(fz["資料角色"] == "all") & (fz["面向類別"] == "主要") & (fz["判定"] == "可分析")]
    crit, nsc = pilot_crit()
    rows = []
    for (trait, facet), g in fz.groupby(["trait", "面向"]):
        tt = L.trait_type(trait)
        for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
            try:
                na, nb = int(a["可判定人數"]), int(b["可判定人數"])
            except ValueError:
                continue
            for crit_lab, cv in (("z_0.975 = 1.96(未校正)", norm.ppf(0.975)),
                                 ("面向內同步臨界值(先導中位數)", crit.get((facet, "inc_r2")))):
                if cv is None or not np.isfinite(cv):
                    continue
                k = cv + Z80
                base = dict(trait=trait, ttype=tt, facet=facet, pair=f"{a['子群']} vs {b['子群']}", n_1=na, n_2=nb,
                            critical_value=crit_lab, crit=cv)
                if tt == "quant":
                    for r2 in (0.01, 0.05, 0.10, 0.20):
                        d = k * np.sqrt(se_r2(r2, na) ** 2 + se_r2(r2, nb) ** 2)
                        rows.append(dict(**base, endpoint="E1 增量 R²", assumed=r2, mdd=d, mdd_relative=d / r2))
                    p = 0.90
                    cvc = crit.get((facet, "cov90"), cv) if "同步" in crit_lab else cv
                    d = (cvc + Z80) * np.sqrt(p * (1 - p) / na + p * (1 - p) / nb)
                    rows.append(dict(**{**base, "crit": cvc}, endpoint="E2 90% 覆蓋率", assumed=p, mdd=d, mdd_relative=np.nan))
                else:
                    try:
                        ca, cb = int(a["病例數"]), int(b["病例數"])
                    except ValueError:
                        continue
                    for auc in (0.55, 0.60, 0.65):
                        d = k * np.sqrt(se_auc(auc, ca, na - ca) ** 2 + se_auc(auc, cb, nb - cb) ** 2)
                        rows.append(dict(**base, cases_1=ca, cases_2=cb, endpoint="E3 AUC", assumed=auc, mdd=d,
                                         mdd_relative=d / (auc - 0.5),
                                         note="同步臨界值取自數量先導性狀" if "同步" in crit_lab else ""))
    out = pd.DataFrame(rows)
    out["crit_source"] = f"先導 {nsc} 個分數主分析的 bootstrap max-|t|(pair_diff)中位數"
    out.to_csv(os.path.join(L.OUT_REAL, "table_S16_power.csv"), index=False, encoding="utf-8", lineterminator="\n")
    print(f"{len(out)} 列;同步臨界值:{ {k: round(v, 3) for k, v in crit.items()} }")


if __name__ == "__main__":
    main()
