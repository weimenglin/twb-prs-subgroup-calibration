"""lead 獨立檢查:先導分數的方向與增量 R²(自己的最小實作,不經主分析引擎)。只印彙總。"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/mnt/d/aris/twb_prs_calibration/02_程式'); import config
tag = sys.argv[1] if len(sys.argv) > 1 else 'pilot'
b = pd.read_parquet(config.DERIVED + '/analysis_base.parquet'); b = b[b.in_analysis_pop].set_index('geno_id')
sc = pd.concat([pd.read_parquet(f'{config.DERIVED}/scores/scores_{c}_{tag}.parquet').assign(_chip=c) for c in ('TWB1', 'TWB2')]).set_index('IID')
sel = pd.read_csv(config.SELECTED); sel = sel[sel.in_study == 'yes']
TR = {'身高': 'height', 'BMI': 'bmi', 'LDL-C': 'ldl'}
if len(sys.argv) > 2:
    import json; TR = json.loads(sys.argv[2])
def r2(X, y):
    X = np.column_stack([np.ones(len(y)), X]); be = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ be
    return 1 - r.var() / y.var(), be[-1]
rows = []
for _, s in sel.iterrows():
    col = f'{s.pgs_id}__S__all'
    if s.trait not in TR or col not in sc.columns: continue
    d = b.join(sc[[col, '_chip']], how='left')
    assert (d._chip == d.chip).all() and d[col].notna().all(), 'score join problem'
    z = (d[col] - d[col].mean()) / d[col].std()
    y = d[TR[s.trait]]; ok = y.notna()
    C = np.column_stack([d.age, d.age**2, d.female, d.age * d.female, (d.chip == 'TWB2') * 1.0] + [d[f'PC{i}'] for i in range(1, 11)])[ok.values]
    r0, _ = r2(C, y[ok].values); r1, beta = r2(np.column_stack([C, z[ok].values]), y[ok].values)
    zc = [z[(d.chip == c)].mean() for c in ('TWB1', 'TWB2')]
    rows.append(dict(trait=s.trait, pgs=s.pgs_id, cat=s.category, n=int(ok.sum()), incR2=round(r1 - r0, 4), beta_per_sd=round(beta, 4), zmean_TWB1=round(zc[0], 3), zmean_TWB2=round(zc[1], 3)))
print(pd.DataFrame(rows).to_string())
