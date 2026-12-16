"""lead 獨立檢查:一個數量分數在年齡層與性別的 E1(子群內增量 R²)與 E2(M0 折外 90% 覆蓋率)。自己的最小實作;與引擎輸出並列。只印彙總。"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/mnt/d/aris/twb_prs_calibration/02_程式'); import config
tr, pgs = sys.argv[1], sys.argv[2]
b = pd.read_parquet(config.DERIVED + '/analysis_base.parquet'); b = b[b.in_analysis_pop].set_index('geno_id')
sc = pd.concat([pd.read_parquet(f'{config.DERIVED}/scores/scores_{c}_all.parquet', columns=['IID', f'{pgs}__S__all']) for c in ('TWB1', 'TWB2')]).set_index('IID')
d = b.join(sc[f'{pgs}__S__all'].rename('s')); d['z'] = (d.s - d.s.mean()) / d.s.std(); d = d[d[tr].notna()]
def design(x, prs=True):
    cols = [x.age, x.age**2, x.female, x.age * x.female, (x.chip == 'TWB2') * 1.0] + [x[f'PC{i}'] for i in range(1, 11)] + ([x.z] if prs else [])
    X = np.column_stack([np.ones(len(x))] + cols).astype(float)
    return X
def r2(X, y):
    be = np.linalg.lstsq(X, y, rcond=None)[0]; return 1 - ((y - X @ be)**2).sum() / ((y - y.mean())**2).sum()
# M0 cross-fit
lo = np.empty(len(d)); hi = np.empty(len(d)); y = d[tr].values; X = design(d)
for k in sorted(d.fold5.unique()):
    te = (d.fold5 == k).values; be = np.linalg.lstsq(X[~te], y[~te], rcond=None)[0]
    res = y[~te] - X[~te] @ be; sd = np.sqrt((res**2).sum() / ((~te).sum() - X.shape[1]))
    mu = X[te] @ be; lo[te] = mu - 1.645 * sd; hi[te] = mu + 1.645 * sd
d['cov'] = (y >= lo) & (y <= hi)
e = pd.read_csv(f'{config.MID}/analysis/{tr}__{pgs}__estimates.csv')
for fac, col in (('性別', 'sex_lab'), ('年齡層', 'age_grp'), ('教育', 'edu4'), ('PC1', 'pc1_q')):
    for g, x in d.groupby(col, observed=True):
        m1 = r2(design(x), x[tr].values) - r2(design(x, False), x[tr].values)
        ee = e[(e.subgroup.astype(str) == str(g))]
        f = lambda m: ee[ee.metric == m].estimate.round(5).tolist()[:1]
        print(fac, g, len(x), 'E1 mine', round(m1, 5), 'eng', f('inc_r2'), '| cov mine', round(x['cov'].mean(), 5), 'eng', f('cov90'))
print(sorted(e.metric.unique()))
