"""事後分析(非計畫所列;2026-12-09 記入更改紀錄):不含 PRS 的共同模型(只有共變項組 C)在各主要子群的
90% 預測區間覆蓋率(數量)與 O/E、校準斜率(二元;校準斜率為 2026-12-09 依 Codex 第二次審查擴充)。用途:說明 M0 的子群校準偏差有多少在沒有 PRS 時就已存在。
同樣的 5 折交叉擬合;只有點估計與二項/常態近似的標準誤,不做檢定。只輸出彙總(<10 遮蔽)。"""
import sys, numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, '/mnt/d/aris/twb_prs_calibration/02_程式'); import config
b = pd.read_parquet(config.DERIVED + '/analysis_base.parquet'); b = b[b.in_analysis_pop]
sel = pd.read_csv(config.SELECTED); sel = sel[sel.in_study == 'yes']
import glob, os, json
meta = {}
import re
_ok = lambda f, k: re.match(r'^[a-z0-9]+__PGS\d+__' + k + r'\.(json|csv)$', os.path.basename(f))   # 只取正式檔名
for m in [f for f in glob.glob(config.MID + '/analysis/*__meta.json') if _ok(f, 'meta')]:
    t = os.path.basename(m).split('__')[0]; meta[t] = pd.read_csv(m.replace('__meta.json', '__estimates.csv')).ttype.iloc[0]
FAC = [('Sex', 'sex_lab'), ('Age group', 'age_grp'), ('Education', 'edu4'), ('PC1 quartile', 'pc1_q')]
def design(x):
    a = (x.age - 50) / 10
    return np.column_stack([np.ones(len(x)), a, a**2, x.female, a * x.female, (x.chip == 'TWB2') * 1.0] + [x[f'PC{i}'] / b[f'PC{i}'].std() for i in range(1, 11)]).astype(float)
rows = []
for t, tt in sorted(meta.items()):
    d = b[b[t].notna()]; y = d[t].values.astype(float); X = design(d); out = np.empty(len(d))
    for k in sorted(d.fold5.unique()):
        te = (d.fold5 == k).values
        if tt == 'quant':
            be = np.linalg.lstsq(X[~te], y[~te], rcond=None)[0]; r = y[~te] - X[~te] @ be
            sd = np.sqrt((r**2).sum() / ((~te).sum() - X.shape[1])); out[te] = (np.abs(y[te] - X[te] @ be) <= 1.645 * sd)
        else:
            out[te] = sm.Logit(y[~te], X[~te]).fit(disp=0, maxiter=200).predict(X[te])
    d = d.assign(_o=out)
    for fn, col in [('Overall', None)] + FAC:
        for g, x in ([('all', d)] if col is None else d.groupby(col, observed=True)):
            if tt == 'quant':
                n = len(x); p = x._o.mean()
                rows.append(dict(trait=t, ttype=tt, facet=fn, subgroup=g, metric='cov90_covariates_only', n=n, cases='', estimate=p, se=np.sqrt(p * (1 - p) / n), status='ok' if n >= 1000 else '人數不足,未分析'))
            else:
                n = len(x); c = int(x[t].sum()); ok = c >= 100 and n - c >= 100
                oe = c / x._o.sum()
                rows.append(dict(trait=t, ttype=tt, facet=fn, subgroup=g, metric='oe_covariates_only', n=n, cases=c if c >= 10 else '<10', estimate=oe if ok else np.nan, se=oe / np.sqrt(c) if ok else np.nan, status='ok' if ok else '人數不足,未分析'))
                # 擴充(Codex 第二次審查必修 1):純共變項模型的校準斜率(與 E4 相同定義:logit 結局 ~ a + b·logit(預期風險),自由截距)
                sl, sse = np.nan, np.nan
                if ok:
                    lp = np.log(x._o.values / (1 - x._o.values))
                    f = sm.Logit(x[t].values.astype(float), np.column_stack([np.ones(len(x)), lp])).fit(disp=0, maxiter=200)
                    sl, sse = f.params[1], f.bse[1]
                rows.append(dict(trait=t, ttype=tt, facet=fn, subgroup=g, metric='cal_slope_covariates_only', n=n, cases=c if c >= 10 else '<10', estimate=sl, se=sse, status='ok' if ok else '人數不足,未分析'))
r = pd.DataFrame(rows)
# 與各分數的 M0 結果並列
est = pd.concat([pd.read_csv(f) for f in glob.glob(config.MID + '/analysis/*__estimates.csv') if _ok(f, 'estimates')])
est = est[est.metric.isin(['cov90', 'oe']) & est.facet_class.isin(['primary', 'overall', '主要', '全體']) if 'facet_class' in est else est.metric.isin(['cov90', 'oe'])]
r.to_csv(config.MID + '/analysis/posthoc_covariates_only_calibration.csv', index=False, encoding='utf-8-sig')
print(r.groupby(['ttype', 'status']).size()); print(est.facet.unique()[:12], est.subgroup.unique()[:20])
