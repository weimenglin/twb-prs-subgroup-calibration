#!/usr/bin/env python3
"""依分析計畫第 2 節的事先寫定規則,從 prs_candidates.csv 選出每個性狀每一類的 PRS。
不使用任何 TWB 資料,也不使用任何分數在其他研究中的表現。輸出 prs_selected.csv 與 prs_selection_log.csv。"""
import csv, re, os
import sys
# 輸入輸出資料夾:可由第一個參數指定;預設為專案內的 03_中間結果/prs_survey/
B=(sys.argv[1] if len(sys.argv)>1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","03_中間結果","prs_survey")).rstrip("/")+"/"
rows=list(csv.DictReader(open(B+"prs_candidates.csv",encoding="utf-8-sig")))
# TPMI 作者在 TWB 外部驗證時指定的方法(Chen HH 2025, Results 'PRS external validation and comparison')
PRSMIX={"第二型糖尿病","高血壓","痛風/高尿酸血症","腎結石"}
# 多性狀組合分數(逐一依原論文方法判定,不用關鍵字比對)
MULTI={"PGS004923":"T2D metaGRS(44 個組成分數)","PGS012543":"Multi-trait PRS","PGS012530":"PRSCAD+(多性狀)","PGS004941":"CAD MetaPRS",
 "PGS004236":"PRSsum:收縮壓、舒張壓、高血壓三種性狀 PRS 的加總(Kurniansyah 2022)"}
# (b)(c) 類的逐階段重疊證據(overlap_evidence_selected.csv;若存在則套用):任何階段為 unconfirmed 或 contains_twb 者排除
# 逐階段查核檔是 (b)(c) 類重疊判定的唯一依據:檔案不存在、空白、鍵值重複或狀態不合法時停止。
OKSTAT={"evidence_no_twb","stage_absent"}; ALLSTAT=OKSTAT|{"unconfirmed","contains_twb"}; STAGES=("gwas_stage_status","tuning_stage_status","final_stage_status")
EV={}
_ev=list(csv.DictReader(open(B+"overlap_evidence_selected.csv",encoding="utf-8-sig")))
assert _ev, "逐階段查核檔為空"
for e in _ev:
    assert e["pgs_id"] not in EV, "逐階段查核檔鍵值重複:"+e["pgs_id"]
    assert all(e[c] in ALLSTAT for c in STAGES), "不合法的狀態:"+e["pgs_id"]
    EV[e["pgs_id"]]=e
# 性狀不符或代理性狀(依 PGS Catalog 的 trait_reported 與分數名稱判定;與任何表現無關)
MISMATCH={"PGS005251":"性狀不符(INFLA-Score)","PGS002768":"代理性狀(分數名 BMD_prscs,回報性狀為 Osteoporosis)",
 "PGS002764":"代理性狀(LDL 分數用於高膽固醇血症)","PGS002765":"代理性狀(收縮壓分數用於高血壓)","PGS002762":"代理性狀(尿酸分數用於痛風)",
 "PGS003909":"性狀不符(腿部脂肪率)","PGS004206":"性狀不符(直接膽紅素)","PGS004582":"性狀不符(孕期第一期血小板)",
 "PGS005144":"代理性狀(權重來自 BBJ 收縮壓 GWAS,用於高血壓;依逐階段查核檔)","PGS005145":"代理性狀(權重來自 BBJ BMI GWAS,用於肥胖;依逐階段查核檔)",
 "PGS004871":"基底 GWAS 的性狀未能確認(PGS Catalog 記為尿酸 GWAS GCST008972,原文敘述為痛風 GWAS);若為尿酸則屬代理性狀",
 "PGS003485":"性狀不符(BMI 校正後腰臀比)","PGS005095":"性狀不符(BMI 校正後腰臀比)","PGS005235":"性狀不符(Adiposity)"}
# 納入本研究的性狀(分析計畫第 2 節);其餘候選性狀只列於候選表
# 空腹血糖:依表型定義(空腹>=8 小時)可用率 73.8%,低於 90% 門檻,不納入
STUDY={"身高","BMI","腰圍","體脂率","收縮壓","舒張壓","HbA1c","總膽固醇","三酸甘油酯","HDL-C","LDL-C","尿酸","肌酸酐","eGFR","BUN","AST","ALT","GGT","白蛋白","總膽紅素","紅血球數","白血球數","血紅素","血比容","血小板數","跟骨骨密度",
 "第二型糖尿病","高血壓","痛風/高尿酸血症","高膽固醇血症/血脂異常","慢性腎臟病","肥胖"}
def num(s):
    m=re.match(r"\s*([\d,]+)",s or ""); return int(m.group(1).replace(",","")) if m else 0
def year(p):
    m=re.search(r"(19|20)\d\d",p); return int(m.group(0)) if m else 0
sel=[]; log=[]
assert len({(x["trait"],x["pgs_id"]) for x in rows})==len(rows)
traits=[]; [traits.append(x["trait"]) for x in rows if x["trait"] not in traits]
for t in traits:
    # (a) TPMI
    want="prsmix" if t in PRSMIX else "ldpred2"
    allA=[x for x in rows if x["trait"]==t and x["category"]=="a"]
    a=[x for x in allA if x["method"].lower().replace("-","").replace("+","")==want]
    if a:
        x=sorted(a,key=lambda x:x["pgs_id"])[0]; sel.append(dict(x,selected_category="a",rule="TPMI 作者指定方法("+want+")"))
        for y in allA:
            if y is not x: log.append(dict(trait=t,category="a",pgs_id=y["pgs_id"],decision="未選",reason="非 TPMI 作者在 TWB 驗證時指定的方法("+y["method"]+")"))
    else: log.append(dict(trait=t,category="a",pgs_id="",decision="無",reason="TPMI 無此性狀的分數"))
    for cat in "bc":
        cand=[x for x in rows if x["trait"]==t and x["category"]==cat]
        ok=[]
        for x in cand:
            why=None
            if x["pgs_id"] in EV and any(EV[x["pgs_id"]][c] not in OKSTAT for c in STAGES):
                why="逐階段查核未能確認或含 TWB("+"/".join(EV[x["pgs_id"]][c] for c in STAGES)+")"
            elif x["pgs_id"] not in EV and (x["twb_in_gwas"]!="no" or x["twb_in_tuning"]!="no"): why=f"初步查核即為重疊或未能確認(gwas={x['twb_in_gwas']},tuning={x['twb_in_tuning']})"
            elif x["pgs_id"] in MISMATCH: why=MISMATCH[x["pgs_id"]]
            elif "非東亞目標族群" in x["notes"]: why="同出處針對其他目標族群調參的版本"
            elif x["pgs_id"] in MULTI: why="多性狀組合分數:"+MULTI[x["pgs_id"]]
            elif x["pgs_id"] not in EV: why="未做逐階段查核(排序在已查核的入選分數之後,或查核輪次已結束)"
            if why: log.append(dict(trait=t,category=cat,pgs_id=x["pgs_id"],decision="排除",reason=why))
            else: ok.append(x)
        if not ok:
            log.append(dict(trait=t,category=cat,pgs_id="",decision="無",reason="沒有合格分數")); continue
        gw=lambda x: int(num(x["n_variants"])>=50000)   # 全基因組型的操作型定義:位點數 >= 50,000
        ok.sort(key=lambda x:(-gw(x),-num(x["gwas_n"]),-year(x["publication"]),x["pgs_id"]))
        x=ok[0]; sel.append(dict(x,selected_category=cat,rule="全基因組型(位點數>=50,000)優先→GWAS 樣本數(未載者排後)→年份→編號" + ("" if gw(x) else ";僅有少數位點型")))
        for y in ok[1:]: log.append(dict(trait=t,category=cat,pgs_id=y["pgs_id"],decision="未選",reason="排序在後"))
for x in sel:
    x["in_study"]="yes" if x["trait"] in STUDY else "no(性狀未納入:基線缺失多或非檢驗定義)"
    x["sparse"]="yes" if "僅有少數位點型" in x["rule"] else "no"
# 完備性檢查:每一筆候選恰有一個決定(入選或日誌)
_dec=[(x["trait"],x["pgs_id"]) for x in sel]+[(x["trait"],x["pgs_id"]) for x in log if x["pgs_id"]]
assert len(_dec)==len(set(_dec))==len(rows), (len(_dec),len(set(_dec)),len(rows))
assert all(x["selected_category"]=="a" or all(EV[x["pgs_id"]][c] in OKSTAT for c in STAGES) for x in sel)
f=list(rows[0].keys())+["selected_category","rule","in_study","sparse"]
w=csv.DictWriter(open(B+"prs_selected.csv","w",encoding="utf-8-sig",newline=""),fieldnames=f); w.writeheader(); w.writerows(sel)
w=csv.DictWriter(open(B+"prs_selection_log.csv","w",encoding="utf-8-sig",newline=""),fieldnames=["trait","category","pgs_id","decision","reason"]); w.writeheader(); w.writerows(log)
import collections
print(collections.Counter((x["in_study"][:3],x["selected_category"],x["sparse"]) for x in sel))
for x in sel:
  if x["in_study"]=="yes" and x["selected_category"]!="a": print(x["trait"],"|",x["selected_category"],x["pgs_id"],x["pgs_name"][:36],"|",x["publication"][:24],"|",x["method"][:16],"|",x["n_variants"],"|",x["gwas_ancestry"][:28],num(x["gwas_n"]),"|",x["genome_build"],"|",x["approx_file_size"],"|",x["verified_by"],"|",re.sub(r"trait_reported=","TR=",x["notes"])[:60])
print(len(sel))
