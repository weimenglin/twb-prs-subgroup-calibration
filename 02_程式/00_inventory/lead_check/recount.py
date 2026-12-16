#!/usr/bin/env python3
"""Lead agent 的獨立重算:樣本流程與主要子群人數(只輸出彙總,<10 遮蔽)。寫法與 03/04 不同:用 set 運算,不讀 population.parquet。"""
import os, csv, collections
W=os.path.expanduser("~/twb_work"); G=W+"/geno"; P=W+"/pheno/new"
def fam(p): return {l.split()[1] for l in open(p)}
f1=fam(G+"/TWB1_imp/TWB1.liftOverTohg38.impu.GP.20251211.fam"); f2=fam(G+"/TWB2_imp/TWB2.hg38.impu.GP.20251211.fam")
kin=set()
with open(G+"/combined/combined.TWB1.TWB2.high.confidence.20251211.kinship.txt") as f:
    h=f.readline().split(); i=h.index("IID")
    for l in f: kin.add(l.split()[i])
pca=set()
with open(G+"/combined/combined.TWB1.TWB2.high.confidence.20251211.PCA.txt") as f:
    h=f.readline().split(); i=h.index("IID")
    for l in f: pca.add(l.split()[i])
people={}
for r in csv.DictReader(open(P+"/lab_info.csv",encoding="utf-8-sig")):
    if r["FOLLOW"]!="Baseline": continue
    a=r["TWB1_ID"].strip() if r["TWB1_ID"].strip() in f1 else None
    b=r["TWB2_ID"].strip() if r["TWB2_ID"].strip() in f2 else None
    if a or b: people[r["Release_No"]]=(a,b,bool(r["Sample_Name"].strip()))
sv={}
for r in csv.DictReader(open(P+"/release_list_survey.csv",encoding="utf-8-sig")):
    if r["FOLLOW"]=="Baseline" and r["Release_No"] in people and r["Release_No"] not in sv:
        sv[r["Release_No"]]=(r["AGE"],r["SEX"],r["EDUCATION"])
m=lambda n: "<10" if n<10 else n
print("linked persons",len(people),"TWB1",sum(1 for a,b,_ in people.values() if a),"TWB2",sum(1 for a,b,_ in people.values() if b),"both",sum(1 for a,b,_ in people.values() if a and b))
cnt=collections.Counter(); sub=collections.Counter()
for k,(a,b,wgs) in people.items():
    gid=a or b                      # TWB1 優先
    chip="TWB1" if a else "TWB2"
    if gid in kin: cnt["kin_drop"]+=1; continue
    cnt["unrel"]+=1
    age,sex,edu=sv.get(k,("","",""))
    try: age=float(age)
    except: cnt["age_missing"]+=1; continue
    if sex not in("1","2"): cnt["sex_missing"]+=1; continue
    cnt["unrel_agesex"]+=1
    if wgs: cnt["wgs"]+=1; continue
    cnt["main"]+=1
    if gid in pca: cnt["main_inPCA"]+=1
    ag="<40" if age<40 else "40-49" if age<50 else "50-59" if age<60 else ">=60"
    sub[("sex",sex)]+=1; sub[("age",ag)]+=1; sub[("chip",chip)]+=1; sub[("edu",edu)]+=1; sub[("sex×age",sex+"|"+ag)]+=1; sub[("chip×sex",chip+"|"+sex)]+=1
for k,v in cnt.items(): print(k,m(v))
for k in sorted(sub): print(k,m(sub[k]))
