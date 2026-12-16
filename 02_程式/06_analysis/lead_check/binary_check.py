"""lead 獨立檢查:二元性狀全體 AUC(PRS_z 單獨)、每 SD 勝算比、樣本病例數;與主分析引擎輸出比對。只印彙總。"""
import sys, glob, numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import rankdata
sys.path.insert(0, '/mnt/d/aris/twb_prs_calibration/02_程式'); import config
b = pd.read_parquet(config.DERIVED + '/analysis_base.parquet'); b = b[b.in_analysis_pop].set_index('geno_id')
sc = pd.concat([pd.read_parquet(f'{config.DERIVED}/scores/scores_{c}_all.parquet') for c in ('TWB1', 'TWB2')]).set_index('IID')
rows = []
for f in sorted([f for f in glob.glob(config.MID + '/analysis/*__PGS*__estimates.csv') if __import__('re').fullmatch(r'[a-z0-9]+__PGS\d+__estimates\.csv', __import__('os').path.basename(f))]):
    e = pd.read_csv(f)
    if e.ttype.iloc[0] != 'binary': continue
    tr, pgs = e.trait.iloc[0], e.score.iloc[0]
    d = b.join(sc[f'{pgs}__S__all'].rename('s')); z = (d.s - d.s.mean()) / d.s.std(); y = d[tr]; ok = y.notna().values
    yy = y[ok].values; zz = z[ok].values
    r = rankdata(zz); n1 = yy.sum(); n0 = len(yy) - n1; auc = (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    X = np.column_stack([np.ones(ok.sum()), d.age[ok], d.age[ok]**2, d.female[ok], d.age[ok] * d.female[ok], (d.chip[ok] == 'TWB2') * 1.0] + [d[f'PC{i}'][ok] for i in range(1, 11)] + [zz])
    X[:, 1] /= 10; X[:, 2] /= 1000; X[:, 4] /= 10
    orr = float(np.exp(sm.Logit(yy, X).fit(disp=0).params[-1]))
    o = e[(e.facet.isin(['overall', '全體', 'all'])) | (e.subgroup.isin(['overall', '全體', 'all']))]
    g = lambda m: float(o[o.metric == m].estimate.iloc[0]) if len(o[o.metric == m]) else np.nan
    rows.append(dict(trait=tr, pgs=pgs, n=int(len(yy)), cases=int(n1), auc_mine=round(auc, 5), auc_eng=round(g('auc'), 5), or_mine=round(orr, 4), or_eng=round(g('or_per_sd'), 4), oe_eng=round(g('oe'), 4), slope_eng=round(g('cal_slope'), 4)))
print(pd.DataFrame(rows).to_string())
