import csv, json, re, subprocess, sys
OUT = sys.argv[1]
F = '41586_2025_9350_MOESM3_ESM.xlsx'   # local copy of the Supplementary Tables workbook of Chen HH et al. 2025 (see SUPP below); set this path before running
SEL = '/mnt/d/aris/twb_prs_calibration/03_中間結果/prs_survey/prs_selected.csv'
sel = [r for r in csv.DictReader(open(SEL, encoding='utf-8-sig')) if r['in_study'] == 'yes']
trait_of = {r['pgs_id']: r['trait'] for r in sel}

def sheet(name, keys):
    out = subprocess.run(['python3', '-I', 'xl2.py', F, name] + keys, capture_output=True, text=True).stdout.splitlines()
    rows = {}
    for line in out[1:]:
        v = line.split('\t')
        rows[v[0] if name != 'Table.S14' else v[1]] = v
    return rows

def r4(x):
    try: return f'{float(x):.4f}'
    except: return x

QT = {'PGS019823':'HT','PGS019815':'BMI','PGS019825':'LDL-C','PGS019820':'HbA1c','PGS019834':'UA','PGS019830':'SBP','PGS019817':'DBP',
      'PGS019832':'TC','PGS019833':'TG','PGS019822':'HDL-C','PGS019831':'sCR','PGS019816':'BUN','PGS019812':'AST','PGS019813':'ALT',
      'PGS019814':'T-BIL','PGS019829':'RBC','PGS019835':'WBC','PGS019819':'HB','PGS019821':'HCT','PGS019827':'PLT'}
BIN_LD = {'PGS018802':'272.11','PGS019433':'585.3','PGS018851':'278.1'}
BIN_MIX = {'PGS018727':'250.2','PGS019130':'401','PGS018826':'274.1'}
s9 = sheet('Table.S9', list(QT.values()) + list(BIN_LD.values()))
s14 = sheet('Table.S14', list(BIN_MIX.values()))
s1 = sheet('Table.S1', list(BIN_LD.values()) + list(BIN_MIX.values()))
s2 = sheet('Table.S2', list(QT.values()))

CHH = 'Chen HH et al. 2025 Nature 648:128–137;doi:10.1038/s41586-025-09350-y;PMC12675292'
SUPP = ('Supplementary Tables(41586_2025_9350_MOESM3_ESM.xlsx;經 WebFetch 取得,MD5 5732543c3cb8189689073a5d6e52b092 與 PMC XML 所載一致)')
cols = ['section','pgs_id','trait','method','metric_name','metric_definition','value','ci_or_se','validation_sample','n','source','verification','note']
rows = []
def add(**k): rows.append({c: k.get(c, '') for c in cols})

# ---------- A: Chen HH TWB external validation ----------
for pid, code in list(BIN_MIX.items()) + list(BIN_LD.items()):
    meth = 'PRSmix+' if pid in BIN_MIX else 'LDpred2'
    add(section='A_ChenHH2025_TWB外部驗證', pgs_id=pid, trait=trait_of[pid], method=meth, metric_name='AUC(95% CI)',
        metric_definition='Extended Data Fig. 7 圖說:「PRS performance is presented as AUC with 95% confidence interval」;TWB 疾病狀態取自基線問卷自述(Methods「External validation and comparison」);是否含共變項未在圖說說明',
        value='僅圖示,未取得數值', validation_sample='TWB(TWB2 晶片、無親緣、已移除 5,242 名 TPMI 重疊者)', n='88628',
        source=CHH + ';Extended Data Fig. 7;Results「PRS external validation and comparison」', verification='直接讀到原文(圖說與正文);數值未在正文或補充表出現',
        note=('補充表 S1–S16 都沒有 TWB 結果(已在 MOESM3 全部 16 個工作表的字串表中搜尋「TWB」「Taiwan Biobank」,都是 0 筆);Supplementary Information docx(16.7 MB)仍未讀。'
              + ('本性狀是否在 Extended Data Fig. 7 中出現未能確認(圖說只說病例 >30 才畫出;正文點名的 TWB 驗證性狀含 hypertension、type 2 diabetes、gout)' if code in ('272.11','585.3','278.1') else '正文點名此性狀在 TWB 驗證(PRSmix+)')))
for pid, code in QT.items():
    add(section='A_ChenHH2025_TWB外部驗證', pgs_id=pid, trait=trait_of[pid], method='LDpred2', metric_name='R²',
        metric_definition='—', value='原文未報告', validation_sample='TWB', n='',
        source=CHH + ';Methods「External validation and comparison」、Extended Data Fig. 7–8', verification='直接讀到原文',
        note='TWB 外部驗證只有疾病(問卷自述)的 AUC;正文、圖說與補充表都沒有數量性狀在 TWB 的 R²。可對照的只有 TPMI 內部驗證(見 A2 區)')
add(section='A_ChenHH2025_TWB外部驗證', pgs_id='(全部疾病)', trait='(TPMI 所有在 TWB 驗證的疾病)', method='PRSmix+(HTN、T2D、HBV、gout、kidney calculus)/LDpred2(其他)',
    metric_name='AUC 範圍', metric_definition='同上', value='0.548(glaucoma)至 0.712(prostate cancer)', validation_sample='TWB', n='88628',
    source=CHH + ';Results「PRS external validation and comparison」', verification='直接讀到原文(正文數字)', note='只供參考;兩端的性狀都不在本研究')

# ---------- A2: TPMI internal validation ----------
DEF_QT = ('S9 欄位:「r2 PRS」= 僅以 PRS 預測的 r²;「partial R2 for PRS adjusting for sex+age+array+PC」= 校正性別、年齡、晶片與 PC 後 PRS 的 partial R²(R 套件 rsq)。'
          '原文 Methods:表型為 EMR 中位數,做 quantile normalization 後分析')
for pid, code in QT.items():
    v = s9[code]; n2 = s2.get(code)
    add(section='A2_ChenHH2025_TPMI內部驗證(非TWB)', pgs_id=pid, trait=trait_of[pid], method='LDpred2', metric_name='r²(僅 PRS)',
        metric_definition=DEF_QT, value=r4(v[8]), ci_or_se=f'p={v[9]}', validation_sample='TPMI validation subset(無親緣,與 GWAS 及 training 不重疊)', n='20000(整體;此性狀有值人數未列)',
        source=CHH + ';' + SUPP + ' Table S9「The performance of PRS models from LDpred2」,列 ' + code, verification='直接讀到補充表',
        note='數值四捨五入至小數 4 位,原值見補充表。不是 TWB')
    add(section='A2_ChenHH2025_TPMI內部驗證(非TWB)', pgs_id=pid, trait=trait_of[pid], method='LDpred2', metric_name='partial R²(校正 sex+age+array+PC)',
        metric_definition=DEF_QT, value=r4(v[16]), ci_or_se=f'p={v[17]}', validation_sample='TPMI validation subset', n='20000(整體)',
        source=CHH + ';' + SUPP + ' Table S9,列 ' + code, verification='直接讀到補充表', note='不是 TWB')
DEF_BIN = ('AUC「PRS」= 僅 PRS;「PRS+sex+age+array+PC」= 含共變項的全模型 AUC(不是增量);SE 由 auctestr 計算。'
           '表型為 PheCode,病例須有 ≥2 次就診診斷')
for pid, code in list(BIN_LD.items()) + list(BIN_MIX.items()):
    if pid in BIN_LD:
        v = s9[code]; base = 0; tab = 'Table S9「…LDpred2」'
    else:
        v = s14[code][1:]; base = 0; tab = 'Table S14「…PRSmix+」'
    c = s1[code]; nca, nco = c[16], c[17]
    meth = 'LDpred2' if pid in BIN_LD else 'PRSmix+'
    add(section='A2_ChenHH2025_TPMI內部驗證(非TWB)', pgs_id=pid, trait=trait_of[pid], method=meth, metric_name='AUC(僅 PRS)', metric_definition=DEF_BIN,
        value=r4(v[2]), ci_or_se=f'SE={r4(v[3])}', validation_sample='TPMI validation subset', n=f'病例 {nca}/對照 {nco}(Table S1)',
        source=CHH + ';' + SUPP + f' {tab},列 {code};Table S1(PRS validation subset 人數)', verification='直接讀到補充表', note='不是 TWB')
    add(section='A2_ChenHH2025_TPMI內部驗證(非TWB)', pgs_id=pid, trait=trait_of[pid], method=meth, metric_name='AUC(PRS+sex+age+array+PC 全模型)', metric_definition=DEF_BIN,
        value=r4(v[6]), ci_or_se=f'SE={r4(v[7])}', validation_sample='TPMI validation subset', n=f'病例 {nca}/對照 {nco}',
        source=CHH + ';' + SUPP + f' {tab},列 {code}', verification='直接讀到補充表',
        note='不是 TWB' + (';S14 的 partial R² 欄位標題順序與 S9 不同(「p-value」標題在數值之前),疑似標題錯位,所以不列 S14 的 partial R²' if pid in BIN_MIX else ''))

# ---------- B: Chen CY 2023 ----------
CCY = 'Chen CY et al. 2023 Cell Genomics 3:100436;doi:10.1016/j.xgen.2023.100436;PMID 38116116;PMC10726425'
CCY_DEF = ('生物標記 PRS(PRS-CSx,EAS=TWB+BBJ 統合,EUR=UKB/聯盟)的線性組合預測疾病;共變項 年齡、性別、前 20 PC;TWB 保留樣本 n=10,285 隨機切成驗證 5,000/測試 5,285,重複 100 次;'
           '變異解釋量為 liability scale')
for t, v, d in [
    ('身高、BMI、LDL-C 等數量性狀本身', '原文未報告', '原文沒有報告數量性狀 PRS 對該性狀本身的 R²;PRS 只用於預測 5 種疾病'),
    ('肥胖(BMI ≥30)、過重(BMI ≥25)、高血壓(自述)', '>8%(各病的確切值在 Table S13,未讀到)', '正文:「explaining >8% of the variation for obesity, overweight, and hypertension」;肥胖、過重用 BMI PRS,高血壓用 BMI+DBP+SBP PRS'),
    ('高血脂(自述)', '3.6%', '用 BMI、HDL-C、LDL-C、TG 的 PRS 組合'),
    ('第二型糖尿病(自述)', 'HbA1c PRS:4.3%;HbA1c+BMI PRS:5.3%', '正文同句:AUC 由 0.626 升到 0.637'),
    ('五種疾病', 'AUC 0.61–0.68;OR(PRS 前 10% 對其餘 90%)2.0–2.8', '只有範圍,個別值在 Table S13(未讀到)')]:
    add(section='B_ChenCY2023_TWB', pgs_id='(非本研究分數)', trait=t, method='PRS-CSx(EAS+EUR 生物標記 PRS 線性組合)',
        metric_name='liability-scale 變異解釋量 / AUC / OR', metric_definition=CCY_DEF, value=v,
        validation_sample='TWB 保留樣本(TWBv2 晶片,與探索 GWAS 樣本無親緣)', n='10285(測試集每次 5,285)',
        source=CCY + ';Results(Figure 5 段)與 STAR Methods「Polygenic prediction」', verification='直接讀到原文',
        note=d + '。Table S13(mmc14.xlsx)未讀到:PMC 單檔連結回 404,Europe PMC 單檔連結回 403,Europe PMC 只提供全部補充檔打包的 42 MB zip(依禁止下載資料檔,沒有下載)。注意:這些 PRS 的權重來自含 TWB 的 GWAS,與本研究分數不同,不能直接比較')
add(section='B_ChenCY2023_TWB', pgs_id='(書目核對)', trait='—', method='—', metric_name='—', metric_definition='—', value='—',
    source=CCY, verification='references_verified.csv 鍵 ChenCY2023_TWB36QT 與 PMC JATS article-meta 一致(作者 Chen CY, Chen TT, Feng YCA;2023;Cell Genomics 3(12):100436)',
    note='計畫 6.5 引用的「Chen CY 2023」即此篇')

# ---------- C: PGS Catalog EAS performance ----------
perf = json.load(open('perf_nonTPMI.json'))
KEEP_MISMATCH = {'PPM016199','PPM016198','PPM016200'}  # Kim YJ T2D OR (different trait)
for pid, res in perf.items():
    for p in res:
        ss = p['sampleset']['samples']
        ab = sorted(set(s.get('ancestry_broad') or '' for s in ss))
        if not any(a in ('East Asian', 'Asian unspecified') for a in ab): continue
        if len(ab) > 1:
            note_multi = '多族群合併樣本(' + ';'.join(ab) + '),不是東亞專屬,只供參考'
        else: note_multi = ''
        if p['id'] in KEEP_MISMATCH or (pid == 'PGS001955' and 'TPMI' in str([c['name_short'] for s in ss for c in s.get('cohorts', [])])):
            continue
        s0 = ss[0]
        for k in ('effect_sizes', 'class_acc', 'othermetrics'):
            for m in p['performance_metrics'][k]:
                ci = f"[{m['ci_lower']}, {m['ci_upper']}]" if m.get('ci_lower') is not None else (f"SE={m['se']}" if m.get('se') else '')
                add(section='C_PGSCatalog_東亞表現(非TPMI)', pgs_id=pid, trait=trait_of[pid], method=p['publication']['firstauthor'] + ' ' + p['publication']['date_publication'][:4],
                    metric_name=m['name_long'] or m['name_short'],
                    metric_definition=f"表型:{p['phenotyping_reported']};共變項:{p.get('covariates') or '未載'};說明:{p.get('performance_comments') or '無'}",
                    value=str(m['estimate']), ci_or_se=ci,
                    validation_sample=f"{';'.join(ab)};{s0.get('ancestry_country') or ''};隊列 {','.join(c['name_short'] for c in s0.get('cohorts', []))}",
                    n=str(s0.get('sample_number') or ''),
                    source=f"PGS Catalog REST /rest/performance/search?pgs_id={pid}(查詢 2026-12-08),{p['id']};出處 {p['publication']['firstauthor']} {p['publication']['date_publication'][:4]} doi:{p['publication'].get('doi')}",
                    verification='依 PGS Catalog 中繼資料(未回原文核對數值)',
                    note=('Asian unspecified(MVP 亞裔美國人),不限東亞;' if 'Asian unspecified' in ab else '') + note_multi
                         + ('Smit 的 R² 以百分比表示;' if pid in ('PGS005202','PGS005199') else ''))
no_eas = [pid for pid, res in perf.items() if not any(any(a in ('East Asian','Asian unspecified') for a in set(s.get('ancestry_broad') or '' for s in p['sampleset']['samples'])) for p in res)]
add(section='C_PGSCatalog_東亞表現(非TPMI)', pgs_id=';'.join(no_eas), trait='—', method='—', metric_name='—', metric_definition='—',
    value='PGS Catalog 沒有東亞或亞裔樣本的表現紀錄', source='PGS Catalog REST /rest/performance/search(2026-12-08)', verification='依 PGS Catalog 中繼資料',
    note='其中 PGS002783、PGS002781(Kanoni 2022)各有一筆 UKB 多族群合併樣本(EUR+AFR+EAS+SAS,n=461,918;R²=0.14 與 0.13),不是東亞專屬,沒有列入。已排除:Kim YJ 2022 的 T2D OR 紀錄(PPM016198–200,性狀不同);PGS001955 在 TPMI 的骨折/骨鬆 OR(Chen JJ,PPM022387–96,性狀不同)')

with open(OUT, 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
from collections import Counter
print(len(rows), Counter(r['section'] for r in rows)); print('noEAS', no_eas)
