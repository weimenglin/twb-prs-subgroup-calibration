import csv, json, sys
OUT = sys.argv[1]
SEL = '/mnt/d/aris/twb_prs_calibration/03_中間結果/prs_survey/prs_selected.csv'
import os; META = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '03_中間結果', 'scores_check', 'phenotype_mapping_pgs_meta.json')
PHEWEB = '/mnt/d/aris/twb_prs_calibration/03_中間結果/prs_survey/raw/pheweb_phenotypes_api.json'
meta = json.load(open(META))
sel = [r for r in csv.DictReader(open(SEL, encoding='utf-8-sig')) if r['in_study'] == 'yes']
pw = {d['phenocode']: d for d in json.load(open(PHEWEB))}

D = '【直接讀到原文】'
M = '【依 PGS Catalog 中繼資料】'
I = '【推論,未直接證實】'

# ---------------- TWB definitions (plan section 5) ----------------
TWB = {
 '身高': '基線量測身高(cm);合理範圍外設缺失;不轉換',
 'BMI': '基線量測體重/身高²(kg/m²);不轉換',
 '腰圍': '基線量測腰圍(cm);不轉換',
 '體脂率': '體檢檔欄位 BODY_FAT_RATE(%);量測儀器/方法未在本工作包核對;不轉換',
 '收縮壓': '同次訪視可得讀數(最多 3 次)的平均(mmHg);無用藥校正(TWB 無結構化用藥欄位)',
 '舒張壓': '同次訪視可得讀數(最多 3 次)的平均(mmHg);無用藥校正',
 'HbA1c': '基線 HbA1c(%);不排除糖尿病者;無用藥校正;不轉換',
 '總膽固醇': '基線總膽固醇(mg/dL);無 statin 校正;不轉換',
 '三酸甘油酯': '基線三酸甘油酯(mg/dL);無用藥校正;取自然對數',
 'HDL-C': '基線 HDL-C(mg/dL);無用藥校正;不轉換',
 'LDL-C': '基線 LDL-C(mg/dL;TWB 釋出欄位,直接量測或計算未在本工作包核對);無 statin 校正;不轉換',
 '尿酸': '基線血清尿酸(mg/dL);無用藥校正;不轉換',
 '肌酸酐': '基線血清肌酸酐(mg/dL);取自然對數',
 'eGFR': 'CKD-EPI 2021(不含種族係數),由肌酸酐、年齡、性別計算(mL/min/1.73 m²);不取對數(計畫 5.1 取對數清單不含 eGFR)',
 'BUN': '基線 BUN(mg/dL);不轉換',
 'AST': '基線 AST(U/L);取自然對數',
 'ALT': '基線 ALT(U/L);低於偵測下限以下限一半代入;取自然對數',
 'GGT': '基線 GGT(U/L);低於偵測下限以下限一半代入;取自然對數',
 '白蛋白': '基線血清白蛋白(g/dL);不轉換',
 '總膽紅素': '基線總膽紅素(mg/dL);取自然對數',
 '紅血球數': '基線紅血球數;不轉換;未排除血液疾病者',
 '白血球數': '基線白血球數;不轉換;未排除血液疾病者',
 '血紅素': '基線血紅素(g/dL);不轉換',
 '血比容': '基線血比容(%);不轉換',
 '血小板數': '基線血小板數;不轉換',
 '跟骨骨密度': '跟骨超音波 T-score(TWB 欄位 T_SCORE;同檔另有 SOS、BUA);不轉換',
 '第二型糖尿病': '盛行狀態:HbA1c ≥ 6.5%、空腹(≥8 h)血糖 ≥ 126 mg/dL 或自述糖尿病為病例;對照須 HbA1c < 6.5% 且自述無糖尿病(有空腹血糖者另須 < 126);自述第一型/妊娠型排除',
 '高血壓': '盛行狀態:平均 SBP ≥ 140 或 DBP ≥ 90 mmHg 或自述高血壓為病例;對照須血壓未達標準且自述無',
 '痛風/高尿酸血症': '盛行狀態:自述痛風為病例,自述無為對照(唯一純自述定義)',
 '高膽固醇血症/血脂異常': '盛行狀態:LDL-C ≥ 160 或 TC ≥ 240 mg/dL 或自述「高血脂」為病例(自述題含高三酸甘油酯);對照須兩項檢驗未達標準且自述無',
 '慢性腎臟病': '「低 eGFR」:單次 eGFR(CKD-EPI 2021)< 60 為病例、≥ 60 為對照;不等於臨床 CKD',
 '肥胖': 'BMI ≥ 27 kg/m²(國健署標準)為病例,< 27 為對照;敏感度 BMI ≥ 30',
}

# ---------------- TPMI shared text ----------------
TPMI_SRC = 'TPMI GWAS set(Chen HH 2025;GWAS set n=363,447 的各性狀子集;以 TPMI training set 調參)'
TPMI_QT_DEF = ('TPMI 電子病歷(EMR)中的臨床量測(人體測量、生命徵象、檢驗值);排除極端值;'
               '對接受治療/用藥者的測值「移除或校正」(依先前研究;逐性狀做法寫在 Supplementary Information,未讀到);每人多筆合格測值取中位數')
TPMI_QT_COND = ('空腹與否:正文未述;用藥:治療/用藥者的測值被移除或校正(哪些性狀、移除或校正、校正量:未讀到 SI,未能確認);'
                '族群:醫院就診者 EMR(收案前 5 年起)')
TPMI_QT_TRANS = ('GWAS(SAIGE 混合模型)前對數量性狀做 quantile normalization;共變項:年齡、性別、年齡²、年齡/年齡²×性別、晶片、收案醫院、10 個 PC')
TPMI_EV = (D + 'Chen HH et al. 2025 Nature 648:128–137, doi:10.1038/s41586-025-09350-y, PMC12675292:Methods「Study population and phenotyping」「GWAS」'
           '(本地全文 03_中間結果/prs_survey/raw/chenhh2025_fulltext.txt)。'
           '未讀:Supplementary Information(41586_2025_9350_MOESM1_ESM.docx,16.7 MB;WebFetch 超過 10 MB 上限,以 HTTP range 只讀文字部分的做法被執行環境權限拒絕)。'
           + M + 'PGS Catalog REST /rest/score/{id}(trait_reported、trait_efo、samples_variants)。')
TPMI_BIN_DEF_T = ('PheCode {code}「{name}」:EMR 的 ICD-9/ICD-10 診斷碼對應 PheCode,病例須在 ≥2 次就診有此診斷;'
                  'PheWeb 列病例碼:{case};對照排除碼(PheCode 排除範圍):{ctrl}')
TPMI_BIN_COND = '診斷碼(就醫紀錄),≥2 次就診;無檢驗值或自述;盛行/新發不分(收案前 5 年起的累積病歷)'
TPMI_BIN_TRANS = 'SAIGE 混合模型邏輯斯迴歸;共變項同數量性狀(年齡、性別、年齡²、交互作用、晶片、收案醫院、10 PC)'
def tpmi_bin_ev(code):
    return (TPMI_EV + D + f'TPMI PheWeb /api/phenotypes 中 phenocode {code} 的 case_icd/control_icd/num_cases(本地 raw/pheweb_phenotypes_api.json)。'
            '注意:PGS Catalog 本分數 samples_variants.phenotyping_free 列的 ICD 碼與 PheWeb 該 PheCode 的病例碼不一致(見 notes),以 PheWeb 為準。')

def pheweb_bin(code):
    d = pw[code]
    ctrl = d['control_icd']
    if len(ctrl) > 160: ctrl = ctrl[:160] + '…(截斷)'
    return TPMI_BIN_DEF_T.format(code=code, name=d['phenostring'], case=d['case_icd'], ctrl=ctrl), int(d['num_cases']), int(d['num_controls'])

TPMI_QT_CODE = {'PGS019823':'HT','PGS019815':'BMI','PGS019825':'LDL-C','PGS019820':'HbA1c','PGS019834':'UA','PGS019830':'SBP',
 'PGS019817':'DBP','PGS019832':'TC','PGS019833':'TG','PGS019822':'HDL-C','PGS019831':'sCR','PGS019816':'BUN','PGS019812':'AST',
 'PGS019813':'ALT','PGS019814':'T-BIL','PGS019829':'RBC','PGS019835':'WBC','PGS019819':'HB','PGS019821':'HCT','PGS019827':'PLT'}
TPMI_BIN_CODE = {'PGS018727':'250.2','PGS019130':'401','PGS018826':'274.1','PGS018802':'272.11','PGS019433':'585.3','PGS018851':'278.1'}
TPMI_MED_SENS = {'SBP','DBP','LDL-C','TC','TG','HDL-C','HbA1c'}

# ---------------- shared evidence for non-TPMI groups ----------------
BBJ_DEF = ('BioBank Japan(BBJ;醫院收案、參與者至少罹患 47 種目標疾病之一)個人資料;表型取自參與醫院的臨床病歷,'
           'Weissbrod 2022 對數量表型做 inverse-rank normal transformation「as described elsewhere」(引 Sakaue 2021)。'
           'Sakaue 2021 的 BBJ 檢驗值處理:取收案首次就診的檢驗值;排除超出上下四分位 ±3×IQR 者')
BBJ_COND_BASE = ('Sakaue 2021 Methods:服降壓藥者 SBP +15、DBP +10 mmHg;服 statin 者 TC/0.8、量測 LDL/0.7、Friedewald LDL 以 TC/0.8 重算。'
                 '空腹:未述。Weissbrod 2022 的 BBJ 表型是否完全沿用此流程:原文只引用 Sakaue 做正規化,屬' + I)
BBJ_TRANS = 'inverse-rank normal transformation(Weissbrod 2022 Methods「Biobank Japan」);BOLT-LMM 以 BBJ 個人資料訓練(BOLT-LMM-BBJ)'
BBJ_EV = (D + 'Weissbrod O et al. 2022 Nat Genet 54:450–458(PMC9009299)Methods「Biobank Japan」:「We normalized quantitative phenotypes via inverse-rank normal transformation as described elsewhere」;'
          + D + 'Sakaue S et al. 2021 Nat Genet 53:1415–1424(PMC12208603)Methods 生物標記段(首次就診值、3×IQR、降壓藥 +15/+10、statin 校正);'
          + M + 'PGS Catalog REST(分數名、trait_reported)。')

UKB_W_DEF = 'UK Biobank 英國白人個人資料(Weissbrod 2022 沿用 Weissbrod 2020 PolyFun 的 49 個 UKB 性狀)'
UKB_W_TRANS = ('PolyFun 2020 Methods:性狀 QC「as described in our previous publications」(Loh 2018、Márquez-Luna);校正共變項(性別、年齡、年齡²、評估中心、晶片、前 20 PC、生化性狀另加 dilution factor)後在性別內做 quantile normalization;BOLT-LMM 訓練')
UKB_W_EV = (D + 'Weissbrod O et al. 2022 Nat Genet(PMC9009299)Results/Methods「restricting the set of 49 traits analyzed in ref. 35」;'
            + D + 'Weissbrod O et al. 2020 Nat Genet 52:1355–1363(PMC7710571)Online Methods「Functionally informed fine-mapping of 49 complex traits in the UK Biobank」(WebFetch 讀取);'
            '未讀:Loh 2018 補充表(性狀定義表)、UKB 欄位頁;' + M + 'PGS Catalog REST。')

GLGC_DEF = ('GLGC 2021(Graham 2021)各隊列脂質測值;多數隊列於初次門診量測;LDL 為直接量測或 Friedewald 計算(依隊列)')
GLGC_COND = ('用藥:服降膽固醇藥者 LDL-C/0.7、TC/0.8(HDL、TG 不校正);空腹:正文未統一規定(各隊列見 Supp Table 1,未逐一讀)')
GLGC_TRANS = 'TG 先取自然對數;按性別分開以年齡、年齡²、PC 與隊列共變項求殘差,再 inverse normalization'
GLGC_EV = (D + 'Graham SE et al. 2021 Nature 600:675–679(PMC8730582)Methods:「Triglyceride levels were natural-log transformed… Inverse normalization… dividing the LDL-C value by 0.7 and the TC value by 0.8」;'
           + M + 'PGS Catalog samples_variants.phenotyping_free「Lipid levels were measured during the initial clinic visit, and adjusted for lipid-lowering medication intake.」;')

DING_DEF = ('UKB 白人英國人(WB)基線(instance 0)量測;Ding 2023 以訓練個體做 GWAS(plink2,共變項 性別、年齡、PC1–16)後跑 LDpred2-auto')
DING_EV = (D + 'Ding Y et al. 2023 Nature 618:774–781(PMC10284707)Methods「LDpred2 PGS model training」(WebFetch);'
           + D + 'Privé F 公開程式 github.com/privefl/UKBB-PGS code/prepare-pheno-fields.R(各性狀 UKB 欄位、轉換與門檻);'
           + I + 'Ding 2023 正文未寫表型定義;其分數名(cont-decay-<pheno>)與 Privé 2022 的表型名稱一致(Privé 為共同作者),故推定沿用 Privé 的表型處理;'
           + M + 'PGS Catalog REST。')

CHENMH_DEF = ('Chen MH 2020 跨族群血球 GWAS(BCX;含 UKB、INTERVAL、BBJ 與其他隊列);排除血液癌症、急性疾病、骨髓增生不良、骨髓移植、先天/遺傳性貧血、HIV、末期腎病、脾切除、肝硬化、孕婦、化療或 EPO 治療者;'
              '排除極端值 WBC>200、HGB>20 g/dL、HCT>60%、PLT>1000(UKB、INTERVAL、BBJ 依 Astle 2016/Kanai 2018 各自流程)')
CHENMH_TRANS = '對性別、年齡、年齡²、前 10 PC、隊列共變項求殘差後做 rank-based inverse normal transformation;Zhang Y 2022 以此摘要統計跑 LDpred2'
CHENMH_EV = (D + 'Chen MH et al. 2020 Cell 182:1198–1213(PMC7480402)Methods「Phenotypes」;'
             + M + 'PGS Catalog samples_variants(GCST 編號、PMID 32888493);Zhang Y 2022 EBioMedicine(PMC9515437)只確認來源 GWAS(逐階段查核檔)。')

rows = []
def add(pid, **kw):
    rows.append(dict(pgs_id=pid, **kw))

for r in sel:
    pid = r['pgs_id']; t = r['trait']; m = meta[pid]
    base = dict(trait=t, category=r['category'], pgs_trait_reported=m['trait_reported'],
                pgs_trait_mapped='; '.join(e['id'] + ' ' + e['label'] for e in m['trait_efo']))
    tw = TWB.get(t, '')
    if t == '紅血球數': tw = TWB['紅血球數']
    rec = dict(base, twb_definition=tw, binary_case_def_diff='')
    if pid in TPMI_QT_CODE:
        code = TPMI_QT_CODE[pid]; n = int(pw[code]['num_cases'])
        rec.update(source_gwas=TPMI_SRC + f';方法 {m["method_name"]};PheWeb {code} n={n:,}',
                   source_pheno_definition=TPMI_QT_DEF + f'(TPMI 代碼 {code}「{pw[code]["phenostring"]}」)',
                   source_measurement_conditions=TPMI_QT_COND, source_transform=TPMI_QT_TRANS,
                   evidence=TPMI_EV + D + f'PheWeb phenocode {code} 樣本數(本地 raw/pheweb_phenotypes_api.json)。', evidence_type='直接(正文 Methods)+中繼資料;SI 未讀')
        if code in TPMI_MED_SENS:
            rec.update(suggested_match='近似', match_reason='同一量測項目;但 TPMI 為多次就醫測值的中位數,且對用藥/治療者的測值做移除或校正(逐性狀做法未讀到),TWB 為基線單次研究量測、無用藥校正')
        else:
            rec.update(suggested_match='相符', match_reason='同一量測項目;差異僅在 TPMI 取多次臨床測值中位數與 quantile normalization(轉換不改變性狀定義);用藥處理若涉及此性狀亦未讀到細節')
        if pid == 'PGS019822':
            rec['match_reason'] += ';PGS Catalog 把本分數 trait_efo 標成 EFO_0004195 LDL cholesterol,屬中繼資料錯誤(分數名 TPMI_HDL-C、trait_reported 與 PheWeb 皆為 HDL-C)'
        if code == 'UA':
            rec['match_reason'] += ';降尿酸藥使用者是否被移除未能確認'
        add(pid, **rec); continue
    if pid in TPMI_BIN_CODE:
        code = TPMI_BIN_CODE[pid]; dfn, nc, nk = pheweb_bin(code)
        catalog_icd = m['samples_variants'][0].get('phenotyping_free')
        rec.update(source_gwas=TPMI_SRC + f';方法 {m["method_name"]}' + ('(多性狀方法,作者在 TWB 驗證時指定)' if 'PRSmix' in m['method_name'] else '') + f';PheWeb {code} 病例 {nc:,}/對照 {nk:,}', source_pheno_definition=dfn,
                   source_measurement_conditions=TPMI_BIN_COND, source_transform=TPMI_BIN_TRANS,
                   evidence=tpmi_bin_ev(code) + f'PGS Catalog phenotyping_free 為「{catalog_icd}」。', evidence_type='直接(正文 Methods、PheWeb)+中繼資料',
                   suggested_match='近似')
        rec['binary_case_def_diff'] = {
         '250.2': '原始:ICD 診斷碼(E11/250.x0、250.x2),≥2 次就診,醫療紀錄累積(收案前 5 年起);TWB:基線 HbA1c/空腹血糖檢驗+自述,盛行狀態。TWB 會納入未診斷而檢驗達標者;TPMI 對照為無糖尿病相關碼者(含未就醫之未診斷者)',
         '401': '原始:ICD 診斷碼(401–405、I10–I16 等),≥2 次就診;TWB:基線血壓測值(≥140/90)+自述,盛行。TWB 含未診斷而單次訪視血壓達標者;服藥控制良好者在 TWB 只能靠自述判定',
         '274.1': '原始:ICD 痛風碼(274、M10、M1A),≥2 次就診;TWB:僅自述痛風,盛行。兩者都是「曾被診斷」概念,但 TWB 為自述(回憶誤差、未分急慢性),非病歷',
         '272.11': '原始:PheCode 272.11 純高膽固醇血症(ICD 272.0、E78.0),≥2 次就診;對照排除所有 272/E78 碼。TWB:LDL-C ≥160 或 TC ≥240 或自述「高血脂」(含高三酸甘油酯、混合型)。TWB 病例範圍明顯較寬,且含檢驗達標未診斷者',
         '585.3': '原始:PheCode 585.3「Chronic renal failure [CKD]」(ICD 585、N18、透析/腎移植相關碼 V45.1、V56、Z99.2 等),≥2 次就診;TWB:單次 eGFR(CKD-EPI 2021)< 60。原始為臨床診斷(含末期腎病、透析),TWB 為單次檢驗值,不需慢性(>3 個月)確認',
         '278.1': '原始:PheCode 278.1 肥胖(ICD 278.00/278.01、E66.x、BMI 碼 Z68.3/Z68.4 等),≥2 次就診,僅 4,576 名病例(就醫編碼的肥胖,偏向重度或因肥胖就醫者);TWB:基線 BMI ≥27。TWB 病例遠多且輕度者也算',
        }[code]
        rec['match_reason'] = {
         '250.2': '同一疾病;病例定義方式不同(診斷碼 vs 檢驗+自述)',
         '401': '同一疾病;病例定義方式不同(診斷碼 vs 測值+自述)',
         '274.1': '同一疾病;病歷診斷 vs 自述',
         '272.11': '相關疾病但範圍不同:原始只含純高膽固醇血症碼,TWB 為廣義高血脂(檢驗+自述);保守建議近似,lead 可考慮是否屬「不符」',
         '585.3': '計畫已將 TWB「低 eGFR」對應公開 CKD 分數;原始為 CKD 診斷碼(含末期腎病),TWB 為單次 eGFR<60,定義差異大',
         '278.1': '同一概念(肥胖),但原始為就醫診斷碼(病例少、偏重度),TWB 為 BMI ≥27 門檻;定義差異大,lead 可考慮是否屬「不符」',
        }[code]
        add(pid, **rec); continue
    rec['evidence_type'] = '直接+中繼資料'
    # ---------- non-TPMI ----------
    if pid in ('PGS002803', 'PGS002802'):
        rec.update(source_gwas='GIANT 2022(Yengo 2022)' + ('EAS 統合(n≈472,730)' if pid=='PGS002803' else '五族群統合(n≈5.3M)') + ';SBayesC 權重',
          source_pheno_definition='成人身高(各隊列;隊列別量測方式見 Yengo 2022 Supp Table 1–3,未逐一讀;含 23andMe)',
          source_measurement_conditions='無用藥校正問題;各隊列 QC 檢查性狀轉換(Methods「Quality control」)',
          source_transform='各隊列 GWAS 的轉換見 Supp Tables(未讀);預測分析時身高在性別內標準化',
          suggested_match='相符', match_reason='同一性狀(身高);差異只在各隊列量測/轉換細節',
          evidence=D + 'Yengo L et al. 2022 Nature 610:704–712(PMC9605867)Methods「GWAS meta-analysis」「Prediction analyses」;' + M + 'PGS Catalog REST。')
    elif pid in ('PGS005202', 'PGS005199'):
        rec.update(source_gwas='GIANT+23andMe BMI GWAS(五族群,約 5.1M);PRS-CSx ' + ('EAS 子分數(線性組合需五個子分數)' if pid=='PGS005202' else '--META 合併權重'),
          source_pheno_definition='BMI(kg/m²);GIANT 隊列多為量測;23andMe 以自述身高體重計算 BMI',
          source_measurement_conditions='無用藥校正;孕婦等排除依隊列',
          source_transform='每個 GWAS 前 BMI 依性別、祖源與病例/對照狀態做 rank-based inverse-normal transformation,並先迴歸掉年齡、年齡²、PC 與隊列共變項',
          suggested_match='相符', match_reason='同一性狀(BMI);部分樣本(23andMe)為自述身高體重,屬量測方式差異,已註記',
          evidence=D + 'Smit RAJ et al. 2025 Nat Med 31:3151–3168(PMC12443623)Methods(GWAS 段:「BMI (kg m−2) underwent rank-based inverse-normal transformation…」「23andMe… using self-reported height and weight」);' + M + 'PGS Catalog method_params。'
                   + ('注意:PGS005202 依 catalog 說明須與 AFR/AMR/EUR/SAS 四個子分數標準化後線性組合(EAS_PGS = 0.35zAMR+0.33zAFR+1zEAS+0.72zEUR+0.21zSAS),單用 EAS 子分數不等於原作者的最終分數——此為計分問題,請 lead 留意。' if pid=='PGS005202' else ''))
    elif pid in ('PGS003872', 'PGS003873', 'PGS003878'):
        lip = 'LDL-C' if pid != 'PGS003878' else 'HDL-C'
        rec.update(source_gwas=f'GLGC 2021 各族群 {lip} GWAS(catalog 本列 {m["samples_variants"][0]["source_GWAS_catalog"]});Shim 2023 PRS-CSx',
          source_pheno_definition=GLGC_DEF, source_measurement_conditions=GLGC_COND, source_transform=GLGC_TRANS,
          evidence=GLGC_EV + D + 'Shim I et al. 2023 Nat Commun 14:6535(PMC10584889)只用於確認權重來源(逐階段查核檔)。')
        if lip == 'LDL-C':
            rec.update(suggested_match='近似', match_reason='同一性狀;來源 GWAS 對降膽固醇藥使用者 LDL-C 除以 0.7(加回藥效),TWB 無法做此校正')
        else:
            rec.update(suggested_match='相符', match_reason='同一性狀;HDL-C 在 GLGC 不做用藥校正;差異僅在殘差化與 inverse normalization')
    elif pid in ('PGS004672', 'PGS002783', 'PGS002781', 'PGS003881'):
        lip = {'PGS004672':'TC','PGS002783':'TC','PGS002781':'HDL-C','PGS003881':'TG'}[pid]
        src = {'PGS004672':'GLGC 2021 EAS TC GWAS(Zhang J 2024 lassosum2)','PGS002783':'GLGC 2021 跨族群 TC 統合(排除 MGI、UKB;GCST90239673;Kanoni 2022 P+T)',
               'PGS002781':'GLGC 2021 跨族群 HDL 統合(排除 MGI、UKB;GCST90239649;Kanoni 2022 PRS-CS)','PGS003881':'GLGC 2021 多族群 TG(GCST90239661;Shim 2023 lassosum2)'}[pid]
        ev2 = {'PGS004672':D+'Zhang J et al. 2024 Nat Commun 15:3238(PMC11271575)確認權重來源;'+M+'trait_additional「Phenotype defined in GLGC」。',
               'PGS002783':D+'Kanoni S et al. 2022 Genome Biol 23:268(PMC9793579)Methods 確認權重來源。','PGS002781':D+'Kanoni S et al. 2022 Genome Biol(PMC9793579)。',
               'PGS003881':D+'Shim I et al. 2023 Nat Commun(PMC10584889)。'}[pid]
        rec.update(source_gwas=src, source_pheno_definition=GLGC_DEF, source_measurement_conditions=GLGC_COND, source_transform=GLGC_TRANS, evidence=GLGC_EV + ev2)
        if lip == 'TC':
            rec.update(suggested_match='近似', match_reason='同一性狀;來源 GWAS 對降膽固醇藥使用者 TC 除以 0.8,TWB 無法校正')
        else:
            rec.update(suggested_match='相符', match_reason=f'同一性狀;GLGC 對 {lip} 不做用藥校正;TG 兩邊都取自然對數' if lip=='TG' else f'同一性狀;GLGC 對 {lip} 不做用藥校正')
    elif pid in ('PGS002367','PGS002376','PGS002362','PGS002378','PGS002374','PGS002380','PGS002373'):
        name = m['name']
        cond = BBJ_COND_BASE
        if pid in ('PGS002376','PGS002362'):
            sm, mr = '近似', '同一性狀;BBJ 對服降壓藥者 SBP+15/DBP+10 mmHg(分數名 adjMEDz 亦指用藥校正),TWB 無用藥資料無法校正'
        elif pid == 'PGS002367':
            sm, mr = '相符', '同一檢驗項目;BBJ 為醫院收案病患(含糖尿病為目標疾病之一),是否排除糖尿病/用藥者原文未述(未能確認),已註記'
            cond = '是否排除糖尿病患或用藥者:Weissbrod 2022 與 Sakaue 2021 正文均未述(未能確認;BBJ 原始處理在 Kanai 2018,未讀);' + BBJ_COND_BASE
        elif pid == 'PGS002378':
            sm, mr = '相符', '同一性狀;Sakaue 的 statin 校正只用於 TC/LDL,不含 TG;差異在 inverse-rank normal 轉換(TWB 取 ln)'
        else:
            sm, mr = '相符', '同一血球計數;差異在 BBJ 醫院收案族群與 inverse-rank normal 轉換'
        rec.update(source_gwas=f'BBJ 個人資料(BOLT-LMM-BBJ,平均 N≈124K;分數名 {name})', source_pheno_definition=BBJ_DEF,
                   source_measurement_conditions=cond, source_transform=BBJ_TRANS, suggested_match=sm, match_reason=mr, evidence=BBJ_EV)
    elif pid == 'PGS002331':
        rec.update(source_gwas='UKB 英國人個人資料(BOLT-LMM,N≈318K;分數名 biochemistry_HbA1c)', source_pheno_definition=UKB_W_DEF + ';UKB 基線生化 HbA1c(單位 mmol/mol;欄位頁未讀)',
          source_measurement_conditions='是否排除糖尿病患或降血糖藥使用者:PolyFun/Weissbrod 正文未述,性狀 QC 推給 Loh 2018 等(未讀)→ 未能確認;UKB 抽血非空腹(一般知識,未在本包核對)',
          source_transform=UKB_W_TRANS, suggested_match='相符', match_reason='同一檢驗項目(單位 mmol/mol vs %,線性換算);是否排除糖尿病者未能確認,已註記', evidence=UKB_W_EV)
    elif pid == 'PGS002334':
        rec.update(source_gwas='UKB 英國人個人資料(BOLT-LMM,N≈337K;分數名 disease_HI_CHOL_SELF_REP)',
          source_pheno_definition='UKB 自述「high cholesterol」(由分數名與 catalog trait_reported 判斷;UKB 自述非癌症疾病碼與病例/對照的確切定義未讀到原文)',
          source_measurement_conditions='自述(UKB 基線訪談);無檢驗值;盛行狀態',
          source_transform=UKB_W_TRANS.replace('quantile normalization', 'quantile normalization(此段對數量性狀;二元性狀在 BOLT-LMM 中如何編碼未述)'),
          suggested_match='近似', match_reason='同屬高膽固醇概念;原始為純自述,TWB 為檢驗(LDL ≥160/TC ≥240)或自述「高血脂」(含高三酸甘油酯),TWB 範圍較寬',
          binary_case_def_diff='原始:UKB 基線自述 high cholesterol(盛行,自述);TWB:基線檢驗或自述高血脂(盛行)。TWB 含檢驗達標未自知者,且自述題含高三酸甘油酯',
          evidence=UKB_W_EV + '分數名 disease_HI_CHOL_SELF_REP 的「SELF_REP」屬' + I + '的命名解讀,原文定義表未讀到。', evidence_type='中繼資料+分數名推論;原文定義未讀')
    elif pid == 'PGS000755':
        rec.update(source_gwas='KoGES 都市+鄉村世代 SUA GWAS 統合(n=6,881;catalog GCST010512 = Cho 2020 本身)',
          source_pheno_definition='血清尿酸(mg/dL),KoGES 量測;樣本 eGFR > 60',
          source_measurement_conditions='GWAS 模型校正性別、年齡、BMI、eGFR、糖尿病、高血壓、高血脂、收縮壓、TC、HDL、TG(鄉村世代另校正降壓藥);未排除高血壓、糖尿病者;降尿酸藥未述',
          source_transform='線性迴歸(未述轉換);14 個位點(p<5e-8, r²≤0.2)',
          suggested_match='近似', match_reason='同一檢驗項目;但權重來自校正 BMI、eGFR、血脂、血壓等多項共變項的條件效應,且只納入 eGFR>60 者',
          evidence=D + 'Cho SK et al. 2020 Sci Rep 10:9179(PMC7280503)Methods「Association analysis」、Results「Characteristics of the participants」;' + M + 'PGS Catalog method_params。')
    elif pid == 'PGS003991':
        rec.update(source_gwas='GCST008972(Tin 2019 CKDGen 跨族群血清尿酸,n=457,690);Monti 2024 DBSLMM-auto',
          source_pheno_definition='血清尿酸(mg/dL),各隊列實驗室方法見 Tin 2019 Supp Table 1(未逐一讀)',
          source_measurement_conditions='降尿酸藥:Tin 2019 正文未述對尿酸測值做用藥處理(未能確認);空腹未述',
          source_transform='各研究以年齡、性別校正後的殘差對 SNP 迴歸(未述對數或正規化);Monti 以 UKB 欄位 30880(尿酸)調參(catalog samples_training)',
          suggested_match='相符', match_reason='同一檢驗項目、同一單位;只做年齡性別殘差化',
          evidence=D + 'Tin A et al. 2019 Nat Genet 51:1459–1474(PMC6858555)Online Methods「Phenotype definition…」「Study-specific association analysis」;' + M + 'PGS Catalog samples_variants(GCST008972)、samples_training「data field 30880」;Monti 2024 AJHG(PMC11267524)本地全文受出版者限制只含摘要,權重來源只依 catalog。',
          evidence_type='直接(來源 GWAS)+中繼資料(權重來源)')
    elif pid == 'PGS003728':
        rec.update(source_gwas='AGEN 2020(Spracklen 2020 Nature,GCST010118,77,418 病例/356,122 對照)183 個 lead variants 的 P+T 分數(位點數差異見 notes)',
          source_pheno_definition='各研究 T2D 定義不一(Spracklen Supp Table 1):醫師診斷/登錄(如 BBJ、DC/SP2)、空腹血糖 ≥7.0 mmol/L 或 >125 mg/dL、HbA1c ≥6.5%、WHO 1998/1999 標準、用藥、自述等;對照多要求無病史且血糖/HbA1c 低於門檻(部分更嚴格,如 HbA1c <6%)',
          source_measurement_conditions='多數研究排除 T1D/GAD 抗體陽性/MODY 或早發用胰島素者;作者註明仍可能混入 T1D、MODY;盛行為主(SCHS 為新發)',
          source_transform='各研究邏輯斯迴歸,BMI 未校正、性別合併模型(主分析)',
          suggested_match='近似', match_reason='同一疾病;來源為多種病例定義的統合,TWB 為檢驗+自述盛行定義;整體概念一致',
          binary_case_def_diff='原始:各研究混合(醫師診斷、檢驗門檻、用藥、自述),多為盛行;部分研究對照要求更嚴格(如 HbA1c <6%、空腹血糖 <5.6 mmol/L),使病例與對照分離更大。TWB:HbA1c ≥6.5%/空腹血糖 ≥126/自述,盛行,對照門檻為 <6.5%',
          evidence=D + 'Spracklen CN et al. 2020 Nature 582:240–245(PMC7292783)Methods「Study cohorts and quality control」、Supp Table 1「T2D Definition」(本地 raw/papers/supp/spracklen2020_supp.xlsx);'
                   + D + 'Wedekind LE et al. 2023 Diabetologia 66:847–860(PMC10036431)Methods「Polygenic scores」與 ESM Table S3(183 個 SNP);' + M + 'PGS Catalog(名稱 PS_T2D_183-AGEN、variants_number 183)。')
    elif pid in ('PGS003555','PGS003509','PGS003526','PGS003523','PGS003522','PGS003543','PGS003524'):
        info = {'PGS003555':('log_waist_circ','UKB 欄位 48 腰圍(cm),instance 0;log(y)<3.5 設缺失','取自然對數','相符','同一量測;原始取 log、TWB 不取 log(轉換差異已註記)'),
                'PGS003509':('fat_perc','UKB 欄位 23099 體脂率(%),instance 0,欄位類別為「Body composition by impedance」(生物電阻抗);除以 100','不取對數(÷100)','近似','同為體脂率;UKB 為生物電阻抗,TWB 體檢檔體脂率的量測儀器/方法未在本工作包核對(TWB 另有 Tanita 體脂檔),儀器與演算法不同會影響數值'),
                'PGS003526':('log_creatinine','UKB 欄位 30700 血清肌酸酐(µmol/L),instance 0;無門檻','取自然對數','相符','同一檢驗;兩邊都取對數(單位 µmol/L vs mg/dL 只差常數)'),
                'PGS003523':('log_AST','UKB 欄位 30650 AST(U/L),instance 0','取自然對數','相符','同一檢驗;兩邊都取自然對數'),
                'PGS003522':('log_ALT','UKB 欄位 30620 ALT(U/L),instance 0','取自然對數','相符','同一檢驗;兩邊都取自然對數'),
                'PGS003543':('log_log_gammaGT','UKB 欄位 30730 GGT(U/L),instance 0','取兩次對數 log(log(GGT))','相符','同一檢驗;原始為雙重對數、TWB 為單次對數(轉換差異已註記,不改變性狀)'),
                'PGS003524':('log_bilirubin','UKB 欄位 30840 總膽紅素(µmol/L),instance 0','取自然對數','相符','同一檢驗;兩邊都取對數')}[pid]
        rec.update(source_gwas='無獨立 GWAS:UKB WB 訓練個體(n≈35–37 萬)plink2 GWAS(性別、年齡、PC1–16)→ LDpred2-auto', source_pheno_definition=DING_DEF + f';表型 {info[0]}:{info[1]}',
          source_measurement_conditions='Privé 程式無用藥、疾病排除;UKB 抽血非空腹(一般知識,未在本包核對)', source_transform=info[2],
          suggested_match=info[3], match_reason=info[4], evidence=DING_EV + ('UKB Showcase 欄位 23099 頁(類別 Body composition by impedance)。' if pid=='PGS003509' else ''),
          evidence_type='直接(Ding 方法、Privé 程式)+推論(兩者的對應)')
    elif pid == 'PGS000883':
        rec.update(source_gwas='CKDGen eGFR 跨族群統合(Wuttke 2019,n=765,348;Yu 2021 排除 ARIC)+UKB GWAS(90% 樣本,n=451,508);LDpred',
          source_pheno_definition='肌酸酐為基礎的 eGFR(eGFRcr)。CKDGen:成人以 CKD-EPI(2009,Levey 2009)計算,Jaffé 法(2009 年前)肌酸酐 ×0.95 校正,eGFR winsorize 於 15–200。UKB GWAS:log(eGFRcr)',
          source_measurement_conditions='CKDGen 無用藥排除;UKB GWAS 共變項含糖尿病;CKD-EPI 2009 含種族(黑人)係數(對東亞人不影響)',
          source_transform='取對數 log(eGFR);CKDGen 以性別年齡校正之殘差對 SNP 迴歸;UKB 共變項:年齡、性別、糖尿病、前 40 PC',
          suggested_match='近似', match_reason='同為肌酸酐 eGFR;但公式不同(CKD-EPI 2009 vs TWB 的 2021 無種族版)且原始取對數、TWB 不取對數;兩式對非黑人高度相關但非線性等價',
          evidence=D + 'Wuttke M et al. 2019 Nat Genet 51:957–972(PMC6698888)Methods「Phenotype definition」「Genome-wide association studies」(log(eGFR));'
                   + D + 'Yu Z et al. 2021 JASN 32:3161–3173(PMC8638405)Methods「PRSs for Kidney Function」(WebFetch:「GWAS for log(eGFRcr)… adjusted for age, sex, diabetes, and the first 40 PCs」);'
                   + M + 'PGS Catalog samples_variants.phenotyping_free「log transformed eGFR based on 2012 CKD-EPI creatinine equation」——「2012」與原文不一致(原文 2009 creatinine 式;2012 是 cystatin C 式),以原文為準。')
    elif pid in ('PGS004331', 'PGS004328'):
        bun = pid == 'PGS004331'
        rec.update(source_gwas='無獨立 GWAS:UKB 無親緣白人英國人 GWAS set(n=174,488)PLINK2 線性迴歸 → LDpred2-inf 權重;以 PRS set 評估',
          source_pheno_definition=('UKB 血液生化「Urea (mmol/L)」(欄位 30670),instance 0(2006–2010 基線)' if bun else 'UKB 血液生化「Albumin」(欄位 30600,g/L),instance 0'),
          source_measurement_conditions='Jung 2024 正文未述用藥或疾病排除、空腹',
          source_transform='Methods 未述轉換;GWAS 共變項含年齡、性別、晶片與 PC(公式部分可讀)',
          suggested_match='相符', match_reason=('同一分析物:尿素(mmol/L)與 BUN(mg/dL)為線性換算(BUN = 尿素 × 2.8;Wuttke 2019 Methods),不改變相關性;校準時需注意單位' if bun else '同一檢驗;單位 g/L vs g/dL 為 10 倍換算'),
          evidence=D + 'Jung H et al. 2024 Commun Biol 7:180(PMC10864389)Results 性狀表、Methods「GWAS」「instance 0」;' + M + f'PGS Catalog(分數名 {m["name"]},trait_reported「{m["trait_reported"]}」)。')
    elif pid in ('PGS003343', 'PGS003342', 'PGS003344'):
        rec.update(source_gwas='KBA/KoGES(125,872 人)與 BBJ(162,255 人)GWAS 統合;取統合的 lead variants 與效應值(CV-GRS)',
          source_pheno_definition='KoGES 健檢量測的肝酵素(U/L);BBJ 部分依 BBJ 檢驗值處理',
          source_measurement_conditions='KoGES:排除正在接受可能影響代謝性狀之藥物或治療者(Supp Data 1,未讀細目);空腹未述',
          source_transform='KoGES:以量測值或「common log」(log10)值對年齡、性別、地區求殘差,再轉成近似常態(Supp Data 1);BBJ:inverse-rank normal',
          suggested_match='相符', match_reason='同一檢驗;差異在殘差化/轉換與用藥者排除(只影響權重估計樣本)',
          evidence=D + 'Kim YJ et al. 2022 Nat Commun 13:6642(PMC9636136)Methods「Phenotypes」「Statistical analysis」、Results「The interplay of common and rare variants…」;' + M + 'PGS Catalog REST。')
    elif pid in ('PGS003478','PGS003483','PGS003468','PGS003467'):
        rec.update(source_gwas=f'{m["samples_variants"][0]["source_GWAS_catalog"]}(Chen MH 2020 跨族群);Zhang Y 2022 LDpred2', source_pheno_definition=CHENMH_DEF,
          source_measurement_conditions='依上述排除血液疾病、孕婦等;無用藥校正', source_transform=CHENMH_TRANS,
          suggested_match='相符', match_reason='同一血球指標;來源 GWAS 排除血液疾病等(只影響權重估計樣本)並做 inverse normal 轉換', evidence=CHENMH_EV)
    elif pid == 'PGS000186':
        rec.update(source_gwas='Vuckovic 2020 UKB 歐洲裔血小板數 GWAS(n=408,112)條件獨立 sentinel variants(739 個)',
          source_pheno_definition='血小板數(PLT#);UKB 與 INTERVAL 依 Astle 2016 流程;其他隊列排除孕婦、急性病、血液癌症、化療、骨髓增生不良、骨髓移植、遺傳性貧血、HIV、末期腎病/透析、EPO、脾切除、肝硬化;PLT>1000 排除',
          source_measurement_conditions='無用藥校正;上述排除', source_transform='殘差(年齡、年齡²、性別、PC、隊列共變項)後 inverse normalization',
          suggested_match='相符', match_reason='同一血球指標', evidence=D + 'Vuckovic D et al. 2020 Cell 182:1214–1231(PMC7482360)Methods「Phenotype modeling and cohort level GWAS」;' + M + 'PGS Catalog(trait_additional「PLT#」)。'
                   + '注意:Astle 2016 的 UKB 細部處理未讀。')
    elif pid == 'PGS001955':
        rec.update(source_gwas='無獨立 GWAS:UKB 個人資料(西北歐裔訓練,n=391,124 per catalog)bigstatsr 懲罰迴歸(PLR)',
          source_pheno_definition='UKB 欄位 3148「Heel bone mineral density (BMD)」(g/cm²),instance 0;由 Sahara Clinical Bone Sonometer 跟骨超音波(SOS、BUA → QUI)估計的 BMD,非 DXA',
          source_measurement_conditions='log(y) < −2 設缺失;無排除條件', source_transform='取自然對數 log(BMD)',
          suggested_match='近似', match_reason='同為跟骨定量超音波;原始為估計 BMD(g/cm²,取 log),TWB 為 T-score(相對參考族群的標準差單位);儀器與參考值可能不同,兩者非同一尺度',
          evidence=D + 'Privé 公開程式 github.com/privefl/UKBB-PGS code/prepare-pheno-fields.R(欄位 3148、log、門檻);' + D + 'UKB Showcase 欄位 3148 頁(類別 Bone-densitometry of heel、g/cm²);'
                   + D + 'UK Biobank「Ultrasound Bone Densitometry」手冊 v1.0(2011-04-15)第 5.1 節:Sahara 由跟骨超音波估計 BMD 與 T-score;'
                   + M + 'PGS Catalog(名稱 portability-PLR_log_heel_BMD);Privé 2022 AJHG 本地全文只含摘要,未讀其表型章節。')
    elif pid == 'PGS004889':
        rec.update(source_gwas='CKDGen CKD GWAS(Wuttke 2019;GCST008064;n=625,219,含 64,164 病例;從 CKDGen 網站下載);Mandla 2024 PRS-CS-auto(1000G EUR LD)',
          source_pheno_definition='CKD = eGFR < 60 mL/min/1.73 m²(CKD-EPI 2009,肌酸酐;Jaffé 校正;多數研究為單次量測的橫斷面狀態)',
          source_measurement_conditions='無用藥排除;盛行(橫斷面)', source_transform='各研究邏輯斯迴歸(性別、年齡,研究別共變項)',
          suggested_match='近似', match_reason='病例定義幾乎相同(eGFR<60,檢驗值,橫斷面);差異在 eGFR 公式(CKD-EPI 2009 vs 2021)會使門檻附近者歸類不同',
          binary_case_def_diff='原始:eGFR(CKD-EPI 2009)<60,多為單次量測、盛行;TWB:eGFR(CKD-EPI 2021)<60,單次、盛行。2021 式對非黑人通常給出略低的 eGFR(一般知識,未在本包核對),TWB 的病例比例可能略不同。Mandla 2024 本身的評估結局則是 ICD-10 演算法(不影響權重)',
          evidence=D + 'Wuttke 2019(PMC6698888)Methods「Phenotype definition」:「CKD was defined as an eGFR below 60…」,n=625,219/64,164 病例;' + D + 'Mandla R et al. 2024 Genome Med 16:63(PMC11046943)Data availability:CKD PGS 摘要統計取自 CKDGen 網站 Wuttke_2019;' + M + 'PGS Catalog(GCST008064,PRS-CS-auto)。')
    else:
        raise SystemExit('unhandled ' + pid)
    add(pid, **rec)

cols = ['pgs_id','trait','category','pgs_trait_reported','pgs_trait_mapped','source_gwas','source_pheno_definition','source_measurement_conditions',
        'source_transform','twb_definition','suggested_match','match_reason','binary_case_def_diff','evidence','evidence_type']
assert len(rows) == 69, len(rows)
with open(OUT, 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for r in rows: w.writerow({c: r.get(c, '') for c in cols})
from collections import Counter
print(Counter(r['suggested_match'] for r in rows))
print([ (r['pgs_id'], r['trait']) for r in rows if not r['twb_definition']])
