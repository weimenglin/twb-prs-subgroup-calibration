#!/usr/bin/env python3
"""第 10 節變體、9.4、9.5、10.9 的單元與一致性檢查(先導分數與合成資料)。
輸出 03_中間結果/analysis_dev/SYNTH_test_extensions.csv。"""
import os, sys, glob
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import an_lib as L, variants as V, interaction_94 as I94, batch_icc as B

res = []
def chk(name, ok, val=""):
    res.append(dict(check=name, passed=bool(ok), value=str(val))); print(("OK  " if ok else "FAIL"), name, val, flush=True)

# 1. 折別抽法:以同一程式重抽應還原 analysis_base 的 fold5(SEED)與 fold5_alt(SEED+1)
base = L.read_base(extra=["fold5_alt"])
strat = (base.chip.astype(str) + "|" + base.sex_lab.astype(str) + "|" + base.age_grp.astype(str)).values
f1 = V.strat_folds(strat, base.geno_id.values, np.random.default_rng(L.C.SEED))
chk("分層抽折程式以 SEED 還原 fold5", np.array_equal(f1, base.fold5.astype(int).values))
f2 = V.strat_folds(strat, base.geno_id.values, np.random.default_rng(L.C.SEED + 1))
chk("同程式以 SEED+1 還原 fold5_alt", np.array_equal(f2, base.fold5_alt.astype(int).values))
del base
# 2. chipstd:各晶片內 PRS_z 平均 0、SD 1(分析樣本≈分析母群)
d, info, _ = V.build("chipstd", "height", "PGS002803")
m = [abs(d["prs"][d["chip2"] == c].mean()) for c in (0, 1)] + [abs(d["prs"][d["chip2"] == c].std() - 1) for c in (0, 1)]
chk("晶片內標準化:各晶片平均≈0、SD≈1", max(m) < 0.01, np.round(m, 4))
# 3. rint:性別內近似標準常態、與原值秩一致
d0, _, _ = V.build("main", "ldl", "PGS003872")
d1, _, _ = V.build("rint", "ldl", "PGS003872")
from scipy.stats import spearmanr
ok = []
for f in (0.0, 1.0):
    a, b = d0["y"][d0["female"] == f], d1["y"][d1["female"] == f]
    ok += [abs(b.mean()) < 0.01, abs(b.std() - 1) < 0.02, spearmanr(a, b)[0] > 0.9999]
chk("秩轉常態:性別內平均 0、SD 1、秩不變", all(ok))
# 4. 群集:同群集同折;群集重抽權重在群集內相同
d2, info2, wf = V.build("norelate", "height", "PGS002803")
cl = None
import variants as VV
chk("10.6(i) 親屬配對檔對應率(官方 kinship 列為親屬者出現在配對中的比例)", info2["clusters"]["coverage_official_related"] > 0.9,
    round(info2["clusters"]["coverage_official_related"], 4))
w = wf(0)
# 群集代碼不在 d 內;以「同權重且同折」的弱檢查 + 權重總和 = 抽到的群集大小總和
chk("群集重抽權重為非負整數", np.all(w >= 0) and np.allclose(w, np.round(w)))
base = L.read_base(pop="in_pop_norelate", extra=["in_unrelated"])
lab, _ = V.relative_clusters(base)
pos = pd.Series(np.arange(len(base)), index=base.geno_id.values)
cl = lab[pos.reindex(d2["geno_id"]).values]
dfc = pd.DataFrame(dict(cl=cl, fold=d2["fold"], w=w))
chk("同一親屬群集的人在同一折", (dfc.groupby("cl").fold.nunique() == 1).all())
chk("同一親屬群集的人重抽權重相同", (dfc.groupby("cl").w.nunique() == 1).all())
del base
# 5. 主設定變體 = 主分析
p = os.path.join(L.C.MID, "sensitivity", "check_main_consistency.csv")
if os.path.exists(p):
    c = pd.read_csv(p)
    chk("主設定變體:點估計與前 200 次重抽值與主分析完全相同", (c.max_abs_point_diff.abs().max() < 1e-12) and (c.max_abs_boot_diff_first_reps.abs().max() < 1e-12),
        f"{len(c)} 組")
# 6. 9.5 的 RR 與主分析異質性表的 RR 相同
sc = pd.read_csv(os.path.join(L.OUT_REAL, "source_comparison_9_5.csv"))
import re
het = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(L.OUT_REAL, "*__heterogeneity.csv"))
                 if re.match(r"^[a-z0-9]+__PGS\d+__heterogeneity\.csv$", os.path.basename(f))])
h = het[het.metric == "inc_r2"].set_index(["score", "facet"]).RR
x = sc[sc.facet != "全體"].dropna(subset=["est_1"])
dd = [abs(r.est_1 - h[(r.score_1, r.facet)]) for r in x.itertuples()]
chk("9.5 的 RR 點估計與異質性表一致", max(dd) < 1e-10, f"max diff {max(dd):.2e}")
# 7. 9.4:合成資料埋入 PRS × 性別交互作用
base = L.read_base()
rng = np.random.default_rng(11)
prs = rng.standard_normal(len(base)); fem = base.female.values.astype(float)
y = prs * (1 + 0.5 * fem) + rng.standard_normal(len(base)) * 2
coef, wald = I94.fit("height", "SYN", base=base, y=y, prs_z=prs)
w_ = wald.set_index("facet").p
b_ = coef.set_index("term").coef["PRS_z×female"]
chk("9.4 數量:PRS×性別 係數≈0.5 且性別檢定 p<1e-6", abs(b_ - 0.5) < 0.05 and w_["性別"] < 1e-6, round(b_, 4))
chk("9.4 數量:其他面向 p>0.001(無埋入)", all(w_[f] > 0.001 for f in ["年齡層", "教育程度", "PC1 四分位", "晶片"]), w_.round(3).to_dict())
eta = -1 + prs * (0.4 + 0.3 * fem)
yb = (rng.random(len(base)) < 1 / (1 + np.exp(-eta))).astype(float)
coef, wald = I94.fit("t2d", "SYN", base=base, y=yb, prs_z=prs)
b_ = coef.set_index("term").coef["PRS_z×female"]
chk("9.4 二元:PRS×性別 log OR≈0.3", abs(b_ - 0.3) < 0.08, round(b_, 4))
# 8. 10.9:合成批次效應的 ICC(真值 0.0826)
est = []
for s in range(3):
    r = np.random.default_rng(100 + s); n = 30000; bb = r.integers(0, 60, n); e = r.normal(0, 0.3, 60)
    df = pd.DataFrame(dict(value=e[bb] + r.normal(0, 1, n), age=r.normal(50, 10, n), female=r.integers(0, 2, n).astype(float),
                           period=r.integers(0, 2, n).astype(str), batch=bb.astype(str)))
    o = B.icc(df); est.append((o["icc"], o["icc_anova"]))
est = np.array(est)
chk("10.9 ICC 合成回復(真值 0.083;3 次平均,REML 與 ANOVA)", np.all(np.abs(est.mean(0) - 0.0826) < 0.03), est.mean(0).round(4))
df = pd.DataFrame(res)
df.to_csv(os.path.join(L.OUT_DEV, "SYNTH_test_extensions.csv"), index=False)
print(f"{len(df)} 項,未通過 {int((~df.passed).sum())}")
