"""圖 S1、S2 用的彙總:PC1×PC2 分箱計數(全體、依父母籍貫、依收案地區)與各分數 PRS_z 依晶片的直方圖計數。<10 的格遮蔽。只輸出彙總。"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/mnt/d/aris/twb_prs_calibration/02_程式'); import config
out = config.MID + '/analysis'
b = pd.read_parquet(config.DERIVED + '/analysis_base.parquet', columns=['geno_id', 'chip', 'in_analysis_pop', 'PC1', 'PC2', 'origin', 'region'])
b = b[b.in_analysis_pop].set_index('geno_id')
def mask(n): return np.where(n < config.MIN_CELL, '<10', n.astype(str))
# S1
e1 = np.quantile(b.PC1, [0.005, 0.995]); e2 = np.quantile(b.PC2, [0.005, 0.995])
x = np.clip(np.digitize(b.PC1, np.linspace(e1[0], e1[1], 41)), 1, 40); y = np.clip(np.digitize(b.PC2, np.linspace(e2[0], e2[1], 41)), 1, 40)
rows = []
for by, col in (('all', None), ('origin', 'origin'), ('region', 'region')):
    g = pd.DataFrame({'xb': x, 'yb': y, 'grp': 'all' if col is None else b[col].astype(str).values})
    c = g.groupby(['grp', 'xb', 'yb']).size().reset_index(name='n'); c['by'] = by; rows.append(c)
s1 = pd.concat(rows); s1 = s1[s1.grp != 'nan']
s1['pc1_lo'] = np.linspace(e1[0], e1[1], 41)[s1.xb - 1]; s1['pc2_lo'] = np.linspace(e2[0], e2[1], 41)[s1.yb - 1]
s1['pc1_step'] = (e1[1] - e1[0]) / 40; s1['pc2_step'] = (e2[1] - e2[0]) / 40
s1['n'] = mask(s1.n.values); s1.to_csv(out + '/figS1_pc_bins.csv', index=False, encoding='utf-8-sig')
# S2
sel = pd.read_csv(config.SELECTED); sel = sel[sel.in_study == 'yes']
cols = [f'{p}__S__all' for p in sel.pgs_id]
sc = pd.concat([pd.read_parquet(f'{config.DERIVED}/scores/scores_{c}_all.parquet', columns=['IID'] + cols) for c in ('TWB1', 'TWB2')]).set_index('IID').reindex(b.index)
edges = np.linspace(-4, 4, 41); rows = []
for p in sel.pgs_id:
    s = sc[f'{p}__S__all']; z = (s - s.mean()) / s.std()
    for c in ('TWB1', 'TWB2'):
        zz = np.clip(z[b.chip == c].values, -3.999, 3.999); h = np.histogram(zz, edges)[0]
        rows.append(pd.DataFrame({'pgs_id': p, 'chip': c, 'z_lo': edges[:-1], 'z_hi': edges[1:], 'n': mask(h), 'n_total': len(zz)}))
pd.concat(rows).to_csv(out + '/figS2_prsz_hist.csv', index=False, encoding='utf-8-sig')
print('ok', len(s1), len(rows))
