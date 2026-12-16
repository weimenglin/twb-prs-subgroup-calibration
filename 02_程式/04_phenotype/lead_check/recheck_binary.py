"""lead 獨立重算:由 analysis_base 的原料欄重算二元性狀與 eGFR,只印彙總。"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/mnt/d/aris/twb_prs_calibration/02_程式'); import config
d = pd.read_parquet(config.DERIVED + '/analysis_base.parquet')
a = d[d.in_analysis_pop]
print('n', len(d), len(a))
def tab(name, mine):
    ref = a[name]
    agree = ((mine == ref) | (mine.isna() & ref.isna())).sum()
    print(name, 'case', int((ref == 1).sum()), 'ctrl', int((ref == 0).sum()), 'mine case', int((mine == 1).sum()), 'ctrl', int((mine == 0).sum()), 'disagree', len(a) - int(agree))
# eGFR CKD-EPI 2021
cr = a.creat_raw; fem = a.female.astype(bool); k = np.where(fem, 0.7, 0.9); al = np.where(fem, -0.241, -0.302)
eg = 142 * np.minimum(cr / k, 1) ** al * np.maximum(cr / k, 1) ** -1.200 * 0.9938 ** a.age * np.where(fem, 1.012, 1)
print('egfr maxdiff', float(np.nanmax(np.abs(eg - a.egfr))), 'n', int(a.egfr.notna().sum()))
m = pd.Series(np.where(a.egfr.isna(), np.nan, (a.egfr < 60) * 1.0), index=a.index); tab('lowegfr', m)
m = pd.Series(np.where(a.bmi.isna(), np.nan, (a.bmi >= 27) * 1.0), index=a.index); tab('obesity', m)
# htn
bp_ok = a.sbp.notna() & a.dbp.notna(); bp_pos = (a.sbp >= 140) | (a.dbp >= 90)
sr = a.sr_ht
m = pd.Series(np.nan, index=a.index); m[(bp_ok & ~bp_pos) & (sr == 0)] = 0; m[(bp_pos) | (sr == 1)] = 1; tab('htn', m)
lip_ok = a.ldl.notna() & a.tc.notna(); lip_pos = (a.ldl >= 160) | (a.tc >= 240)
m = pd.Series(np.nan, index=a.index); m[(lip_ok & ~lip_pos) & (a.sr_hl == 0)] = 0; m[lip_pos | (a.sr_hl == 1)] = 1; tab('hchol', m)
m = pd.Series(np.nan, index=a.index); m[a.sr_gout == 0] = 0; m[a.sr_gout == 1] = 1; tab('gout', m)
fp_pos = (a.fasting8 == 1) & (a.fpg >= 126); fp_known = (a.fasting8 == 1) & a.fpg.notna()
h_pos = a.hba1c >= 6.5
m = pd.Series(np.nan, index=a.index)
m[(a.hba1c < 6.5) & (a.sr_dm == 0) & (~fp_known | (a.fpg < 126))] = 0
m[h_pos | fp_pos | (a.sr_dm == 1)] = 1
excl = a.dm_kind_excl.fillna(False).astype(bool); m[excl] = np.nan; tab('t2d', m)
print(a[['sr_dm','sr_ht','sr_hl','sr_gout']].apply(lambda s: s.value_counts(dropna=False)).to_string())
print('dtypes', a[['fasting8','dm_kind_excl','sbp','ldl','tc']].dtypes.to_dict())
