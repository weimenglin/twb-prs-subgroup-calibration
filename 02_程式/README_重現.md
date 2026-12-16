# 重現說明

這份說明對應 `run_all.sh`(單一入口)。它把研究從原始資料重跑到全部彙總結果、表與圖。

## 前提

1. **資料存取權。** 需要台灣人體生物資料庫(TWB)核准的個人層級資料。沒有權限就無法重跑計分與分析;只能用 `03_中間結果/` 的彙總結果重跑步驟 9(表與圖)。
2. **路徑。** 全部集中在 `config.py`:
   - `RAW`:原始資料(唯讀;插補基因型的 bed 只存在其中的 zip 內,程式以串流讀取,不解壓到磁碟)。
   - `WORK`:工作副本(bim、fam、INFO、官方 kinship 與 PCA、問卷/體檢/檢驗檔)。
   - `DERIVED`:個人層級衍生檔唯一可寫入的位置。專案資料夾內只有彙總結果。
   - `PRIOR_REL_PAIRS`:敏感度分析 10.6(i) 用的親屬配對檔(先前專案由基因型算出)。
3. **環境。** Python 3.10.12;numpy 2.2.6、pandas 2.3.3、scipy 1.15.3、scikit-learn 1.7.2、statsmodels 0.15.0、pyarrow 25.0.1、matplotlib 3.10.9。不需要 PLINK。12 核、約 8 GB 記憶體即可;計分步驟的記憶體峰值約 5.6 GB,執行時不要同時跑其他工作。
4. **外部下載(需資料使用者同意)。** 只有 PGS Catalog 的 69 個已調和 GRCh38 計分檔(約 0.94 GiB;清單、MD5 與 SHA256 在 `03_中間結果/scores_check/download_log.csv`)。TPMI PheWeb 的三個檔在本研究執行時回 HTTP 403,未取得。
5. **亂數種子。** 20261207(`config.SEED`);各步驟由它衍生,寫在各程式內。

## 步驟與輸入輸出

| 步驟 | 內容 | 主要輸入 | 主要輸出 | 約略時間 |
|---|---|---|---|---|
| 0 | 彙總盤點、PRS 選分、檢定力近似 | 原始資料;`prs_survey/prs_candidates.csv`、`overlap_evidence_selected.csv`(人工查核的中繼資料與逐階段重疊證據) | `twb_inventory/`、`prs_survey/prs_selected.csv` | 1–2 小時 |
| 1 | 表型表與凍結的人數表(計分之前) | 問卷、體檢、檢驗、樣本表、官方 kinship 與 PCA | `DERIVED/analysis_base.parquet`;`step0_frozen/` | 10 分鐘 |
| 2 | 下載並核對計分檔 | PGS Catalog | `00_外部下載/pgs_catalog/`;`scores_check/` | 3–5 小時(EBI 限速) |
| 3 | 計分(兩種晶片各串流一次)與同人雙晶片比較 | 計分檔;插補基因型 zip;晶片原始基因型 | `DERIVED/scores/`;`scoring/all/`;`dualchip/` | 2.5 小時 |
| 4 | 主分析(1,000 次重抽)、推論彙整、9.4、9.5、表 S5、10.9、表 S16、事後分析 | 步驟 1、3 的輸出 | `analysis/`、`interaction_94/` | 5–6 小時 |
| 5 | 重新校準(8.3–8.4)與內部泛化(8.5) | 同上 | `recalibration/`、`internal_generalization/` | 4 小時 |
| 6 | 敏感度分析(第 10 節 1–7) | 同上 | `sensitivity/` | 17 小時 |
| 7 | 隨機四組檢定診斷(9.1) | 同上 | `analysis/inference_diag4_diag_random4_*.csv`;逐分數檔在 `analysis_diag4/` | 15 小時 |
| 8 | 事後診斷(第二次審查後新增) | 步驟 4、6 的輸出 | `analysis/posthoc_*.csv` | 見該腳本 |
| 9 | 表、圖、Excel 與檢核(完整性、遮蔽掃描、抽查) | `03_中間結果/` 全部彙總檔 | `04_表圖/` | 15 分鐘 |

`run_all.sh N` 可從第 N 步開始。批次步驟會略過已完成的工作。

## 不在單一入口內、需要人工的部分

- `prs_candidates.csv`(360 個候選分數的中繼資料)、`overlap_evidence_selected.csv`(逐階段樣本重疊證據)、`phenotype_mapping.csv`(表 S3)與 `published_twb_performance.csv`(表 S3b)來自對 PGS Catalog、GWAS Catalog 與原始文獻的人工查核;產生表格的程式在 `03_scores/03_build_phenotype_mapping.py`、`04_build_published_performance.py`,查核依據寫在各表的 evidence 欄。重跑時這些檔視為輸入。
- 論文與簡報:`05_最終交付/_build/`(`calc_numbers.py` → `build.py`;數字由結果檔計算,文字在範本中)與 `05_最終交付/_build_slides/make_slides.py`(簡報文字寫在程式內;其中每個數字都登記了來源檔與鍵值,由程式回查,結果在 `_check_report.txt`;結果檔變動時該檢查會失敗,需人工更新文字)。簡報的版面來自使用者的範本檔,不在本專案資料夾內。
- 審查材料包:`09_review/build_review_package.py`。

## 檢核

- 計分:`05_scoring/tests/run_tests.py`(合成資料對照獨立寫法)、真實資料的檢核位點逐人比對(`scoring/all/check_result_*.csv`)。
- 分析:`06_analysis/tests/`(單元檢查、合成資料的真值回復、遮蔽掃描);`07_recalibration/tests/`(R1 參數回復、conformal 覆蓋率、洩漏測試、與主分析引擎的 B0 逐人比對)。
- 主持人獨立重算:`04_phenotype/lead_check/`、`06_analysis/lead_check/`(母群人數、二元性狀定義、先導與二元分數的全體指標、一個分數的 14 個子群)。
- 表圖:`08_tables_figures/tests/test_spotcheck.py`、`04_表圖/completeness_check.csv`、`mask_scan.csv`。
