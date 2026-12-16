#!/usr/bin/env python3
"""分析計畫 4.1 的最終分析母群(lead 獨立寫法)與各子群面向人數。只輸出彙總;<10 遮蔽。"""
import os, csv, re, collections
W=os.path.expanduser("~/twb_work"); G=W+"/geno"; P=W+"/pheno/new"
OUT="/mnt/d/aris/twb_prs_calibration/03_中間結果/twb_inventory/F_final_population.csv"
def fam(p): return {l.split()[1] for l in open(p)}
def col(p,name):
    s=set()
    with open(p) as f:
        i=f.readline().split().index(name)
        for l in f: s.add(l.split()[i])
    return s
f1=fam(G+"/TWB1_imp/TWB1.liftOverTohg38.impu.GP.20251211.fam"); f2=fam(G+"/TWB2_imp/TWB2.hg38.impu.GP.20251211.fam")
kin=col(G+"/combined/combined.TWB1.TWB2.high.confidence.20251211.kinship.txt","IID")
pca=col(G+"/combined/combined.TWB1.TWB2.high.confidence.20251211.PCA.txt","IID")
ppl={}
for r in csv.DictReader(open(P+"/lab_info.csv",encoding="utf-8-sig")):
    if r["FOLLOW"]!="Baseline": continue
    a=r["TWB1_ID"].strip(); b=r["TWB2_ID"].strip()
    a=a if a in f1 else None; b=b if b in f2 else None
    if a or b: ppl[r["Release_No"]]=(a or b,"TWB1" if a else "TWB2",bool(r["Sample_Name"].strip()))
flow=collections.OrderedDict(); sub=collections.Counter(); seen=set()
steps=["1 可連結","2 每人一筆","3 去親緣","4 年齡性別不缺","5 排除定序者","6 在官方 PCA 檔(最終分析母群)"]
for s in steps: flow[s]=0
flow[steps[0]]=flow[steps[1]]=len(ppl)
org=lambda r,p: "閩南" if (r[p+"F"],r[p+"H"],r[p+"CHINA"],r[p+"AB"],r[p+"O"])==("1","0","0","0","0") else "客家" if (r[p+"F"],r[p+"H"],r[p+"CHINA"],r[p+"AB"],r[p+"O"])==("0","1","0","0","0") else "大陸各省" if (r[p+"F"],r[p+"H"],r[p+"CHINA"],r[p+"AB"],r[p+"O"])==("0","0","1","0","0") else "其他"
for r in csv.DictReader(open(P+"/release_list_survey.csv",encoding="utf-8-sig")):
    k=r["Release_No"]
    if r["FOLLOW"]!="Baseline" or k not in ppl or k in seen: continue
    seen.add(k); gid,chip,wgs=ppl[k]
    if gid in kin: continue
    flow[steps[2]]+=1
    try: age=float(r["AGE"])
    except: continue
    if r["SEX"] not in("1","2"): continue
    flow[steps[3]]+=1
    if wgs: continue
    flow[steps[4]]+=1
    if gid not in pca: continue
    flow[steps[5]]+=1
    sex="男" if r["SEX"]=="1" else "女"
    ag="<40" if age<40 else "40–49" if age<50 else "50–59" if age<60 else "≥60"
    e=r["EDUCATION"].strip(); edu={"1":"國中以下","2":"國中以下","3":"國中以下","4":"國中以下","5":"高中職","6":"大學專科","7":"研究所以上"}.get(e,"(缺失)")
    m=re.search(r"(19|20)\d\d",r["SURVEY_DATE"]); y=int(m.group(0)) if m else None
    per="(缺失或範圍外)" if (y is None or y<2008 or y>2021) else "2008–2014" if y<=2014 else "2015–2017" if y<=2017 else "2018–2021"
    fa,mo=org(r,"NATIVE_FA_"),org(r,"NATIVE_MOM_")
    po="父母皆"+fa if fa==mo and fa!="其他" else "其他組合"
    for d,v in [("性別",sex),("年齡層",ag),("教育程度",edu),("晶片",chip),("收案期",per),("父母籍貫",po),("性別×年齡層",sex+" "+ag),("晶片×收案期",chip+" "+per)]: sub[(d,v)]+=1
m=lambda n:"<10" if n<10 else n
with open(OUT,"w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f); w.writerow(["類別","項目","人數"])
    for s,n in flow.items(): w.writerow(["樣本流程",s,m(n)])
    for (d,v),n in sorted(sub.items()): w.writerow([d,v,m(n)])
print(open(OUT,encoding="utf-8-sig").read())
