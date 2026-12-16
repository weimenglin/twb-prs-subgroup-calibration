#!/usr/bin/env python3
"""分析計畫第 9 節的檢定力估計(純公式計算,不使用任何 TWB 個人資料)。
R²:SE ≈ sqrt(4R²(1-R²)²/n)(大樣本近似);AUC:Hanley & McNeil 1982。
最小可偵測差異(兩個獨立子群、雙尾 alpha、80% 檢定力)= (z_{1-alpha/2}+z_{0.8}) * sqrt(SE1²+SE2²)。"""
import math, csv
from statistics import NormalDist
z=lambda p: NormalDist().inv_cdf(p)
def se_r2(r2,n): return math.sqrt(4*r2*(1-r2)**2/n)
def se_auc(a,n1,n0):
    q1=a/(2-a); q2=2*a*a/(1+a)
    return math.sqrt((a*(1-a)+(n1-1)*(q1-a*a)+(n0-1)*(q2-a*a))/(n1*n0))
out=[]
for alpha,lab in [(0.05,"alpha=0.05"),(0.05/324,"alpha=0.05/324(Bonferroni 參考)")]:
    k=z(1-alpha/2)+z(0.8)
    for n in [5000,10000,20000,30000]:
        for r2 in [0.01,0.03,0.05,0.10,0.20]:
            d=k*math.sqrt(2)*se_r2(r2,n)
            out.append(["增量R²",lab,f"每組 n={n}",f"R²={r2}",round(d,4),f"{100*d/r2:.0f}%"])
    for n,prev in [(10000,0.02),(10000,0.05),(10000,0.10),(25000,0.02),(25000,0.05),(25000,0.10),(25000,0.20)]:
        for a in [0.55,0.60,0.65]:
            n1=int(n*prev); d=k*math.sqrt(2)*se_auc(a,n1,n-n1)
            out.append(["AUC",lab,f"每組 n={n},盛行率 {prev}(病例 {n1})",f"AUC={a}",round(d,4),""])
p="/mnt/d/aris/twb_prs_calibration/03_中間結果/power_table.csv"
w=csv.writer(open(p,"w",encoding="utf-8-sig",newline="")); w.writerow(["指標","顯著水準","子群大小","假設的真值","最小可偵測差異(80% 檢定力)","相對差異"]); w.writerows(out)
for r in out:
    if r[1]=="alpha=0.05": print(*r,sep=" | ")
