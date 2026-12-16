"""6.5 方向檢查的佐證:PGS000883(eGFR)與其他腎功能分數、與實測值的個人層級相關(分析母群)。只輸出相關係數。"""
import sys, pandas as pd
sys.path.insert(0, '/mnt/d/aris/twb_prs_calibration/02_程式'); import config
ids = ['PGS000883', 'PGS003526', 'PGS004889', 'PGS019831', 'PGS019433']
b = pd.read_parquet(config.DERIVED + '/analysis_base.parquet', columns=['geno_id', 'in_analysis_pop', 'egfr', 'creat']); b = b[b.in_analysis_pop].set_index('geno_id')
sc = pd.concat([pd.read_parquet(f'{config.DERIVED}/scores/scores_{c}_all.parquet', columns=['IID'] + [f'{p}__S__all' for p in ids]) for c in ('TWB1', 'TWB2')]).set_index('IID').reindex(b.index)
sc.columns = ids
rows = [dict(a='PGS000883', b=p, pearson_r=round(sc.PGS000883.corr(sc[p]), 4), n=len(sc)) for p in ids[1:]]
rows += [dict(a='PGS000883', b='measured eGFR', pearson_r=round(sc.PGS000883.corr(b.egfr), 4), n=int(b.egfr.notna().sum())), dict(a='PGS000883', b='measured log creatinine', pearson_r=round(sc.PGS000883.corr(b.creat), 4), n=int(b.creat.notna().sum()))]
pd.DataFrame(rows).to_csv(config.MID + '/analysis/check_egfr_score_direction.csv', index=False, encoding='utf-8-sig'); print(pd.DataFrame(rows).to_string())
