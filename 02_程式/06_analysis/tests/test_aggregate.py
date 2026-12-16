#!/usr/bin/env python3
"""Holm 與 BH 對照 statsmodels.multipletests;判讀規則的邊界情形(人造彙總值)。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
import an_lib as L
import aggregate_inference as A

res = []
rng = np.random.default_rng(3)
for m in (1, 5, 40, 184):
    p = np.concatenate([rng.uniform(size=m - m // 4), rng.uniform(0, 1e-3, size=m // 4)])
    p[:2] = 1.0 if m > 2 else p[:2]          # 含「無法檢定」的 p = 1
    res.append((f"Holm m={m}", np.allclose(A.holm(p), multipletests(p, method="holm")[1])))
    res.append((f"BH m={m}", np.allclose(A.bh(p), multipletests(p, method="fdr_bh")[1])))
mk = lambda lo, hi, g="rel_pair_diff", m="inc_r2": pd.DataFrame(dict(group=g, metric=m, contrast=[f"c{i}" for i in range(len(lo))], lo=lo, hi=hi))
res.append(("相對差值區間完全在 ±10% 外 → 有實質差異", A.judge_rel(mk([0.12, -0.05], [0.3, 0.05]), True)[0] == "有實質差異"))
res.append(("全部在 ±10% 內且子群齊全 → 等效", A.judge_rel(mk([-0.1, -0.05], [0.1, 0.05]), True)[0] == "等效"))
res.append(("全部在內但子群不齊 → 無法判定", A.judge_rel(mk([-0.05], [0.05]), False)[0] == "無法判定"))
res.append(("跨越邊界 → 無法判定", A.judge_rel(mk([-0.15], [0.05]), True)[0] == "無法判定"))
v = lambda lo, hi, m="cov90": pd.DataFrame(dict(group="value", metric=m, contrast=[f"s{i}" for i in range(len(lo))], lo=lo, hi=hi))
j = A.judge_range(v([0.85, 0.89], [0.87, 0.91]), "cov90", True)
res.append(("覆蓋率區間完全低於 88% → 校準不良(偏低)", j[0] == "校準不良" and "偏低" in j[1]))
res.append(("覆蓋率區間都在 88–92% → 可接受", A.judge_range(v([0.885, 0.89], [0.915, 0.91]), "cov90", True)[0] == "可接受"))
res.append(("O/E 區間完全高於 1.10 → 校準不良(偏高)", "偏高" in A.judge_range(v([1.12], [1.3], "oe"), "oe", True)[1]))
df = pd.DataFrame(res, columns=["check", "passed"])
df.to_csv(os.path.join(L.OUT_DEV, "SYNTH_test_aggregate.csv"), index=False)
print(df.to_string()); assert df.passed.all()
