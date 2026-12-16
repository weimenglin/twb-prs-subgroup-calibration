#!/usr/bin/env python3
"""A3(MAF、hard call 缺失率)與 A5(讀取速度實測)。

插補 .bed 只存在於 F: 槽的 zip(deflate 壓縮)內,無法隨機存取:必須從頭依序解壓。
因此本程式:
  1. 依序串流解壓各插補 .bed 的前 R 個位點(從 chr1 開頭),量測吞吐量(MB/s)與記憶體峰值;
  2. 在 combined 的前 R 個位點中以固定種子隨機抽 2,000 個,解碼成 0/1/2 劑量矩陣(2,000 × 全樣本),
     並以一個固定的合成權重向量做一次矩陣–向量乘法,只量時間(結果丟棄,不是任何性狀的 PRS);
  3. 對串流到的所有位點計算 A1 頻率、MAF、hard call 缺失率(位點層級彙總),以及抽樣位點上每個樣本缺失率的分位數;
  4. 對本機已解壓的 TWB2_GP .bed(未壓縮)用 memory-map 隨機讀 2,000 個位點,作為「若先解壓到本機」的對照。
  選項 --full TWB1_imp:完整串流 TWB1_imp(全基因組)計算全部位點的 MAF 分布(約 15–25 分鐘)。
輸出:A5_read_speed.csv、A3_maf_streamed.csv、A3_maf_bins.csv、A3_callrate.csv(只含彙總)。
"""
import os, sys, time, zipfile, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=250_000)
ap.add_argument("--full", default="")
args = ap.parse_args()
rng = np.random.default_rng(SEED)

# 每個位元組 4 個樣本;PLINK 編碼 00=A1 純合、01=缺失、10=雜合、11=A2 純合
codes = np.array([[(b >> (2 * k)) & 3 for k in range(4)] for b in range(256)], dtype=np.uint8)
T_HOM1 = (codes == 0).sum(1).astype(np.uint16); T_MISS = (codes == 1).sum(1).astype(np.uint16)
T_HET = (codes == 2).sum(1).astype(np.uint16); T_HOM2 = (codes == 3).sum(1).astype(np.uint16)
DOSE = np.array([2, -1, 1, 0], dtype=np.int8)          # A1 劑量;-1 = 缺失
LUT4 = DOSE[codes]                                      # 256 × 4


def read_exact(f, nbytes):
    buf = bytearray()
    while len(buf) < nbytes:
        for attempt in range(60):
            try:
                chunk = f.read(nbytes - len(buf)); break
            except OSError as e:
                print("  read error", repr(e), "retry", attempt + 1, flush=True); time.sleep(10)
        else:
            raise RuntimeError("persistent read failure")
        if not chunk:
            raise EOFError
        buf += chunk
    return bytes(buf)


def nsamples(key):
    with open(F[key] + ".fam", "rb") as f:
        return sum(b.count(b"\n") for b in iter(lambda: f.read(1 << 24), b""))


def stream(key, R, pick=None):
    """依序串流前 R 個位點,回傳每位點 (n_hom1, n_het, n_hom2, n_miss) 與抽出的列。"""
    zf, member = ZIPS[key]
    N = nsamples(key); NB = (N + 3) // 4; pad = NB * 4 - N
    stats = np.zeros((R, 4), dtype=np.int64); picked = {}
    pick_set = set(pick.tolist()) if pick is not None else set()
    K = 16; done = 0
    t0 = time.time()
    with zipfile.ZipFile(os.path.join(ZIPDIR, zf)) as z:
        info = z.getinfo(member); M = (info.file_size - 3) // NB
        R = min(R, M)
        with z.open(member) as f:
            assert read_exact(f, 3) == b"\x6c\x1b\x01", "not SNP-major bed"
            t_dec = 0.0
            while done < R:
                n = min(K, R - done)
                buf = np.frombuffer(read_exact(f, n * NB), dtype=np.uint8).reshape(n, NB)
                t1 = time.time()
                stats[done:done + n, 0] = T_HOM1[buf].sum(1) - pad    # 補位碼為 00
                stats[done:done + n, 1] = T_HET[buf].sum(1)
                stats[done:done + n, 2] = T_HOM2[buf].sum(1)
                stats[done:done + n, 3] = T_MISS[buf].sum(1)
                t_dec += time.time() - t1
                if pick_set:
                    for i in range(n):
                        if done + i in pick_set:
                            picked[done + i] = buf[i].copy()
                done += n
    el = time.time() - t0
    return dict(N=N, NB=NB, M=M, R=R, sec=el, sec_count=t_dec, stats=stats[:R], picked=picked,
                ratio=info.compress_size / info.file_size, size=info.file_size, csize=info.compress_size)


speed, mafrows, binrows, callrows = [], [], [], []
bins = [0, 0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5001]


def summarize(key, s, label):
    st = s["stats"]; n_obs = st[:, :3].sum(1)
    a1 = (2 * st[:, 0] + st[:, 1]) / np.maximum(2 * n_obs, 1)
    maf = np.minimum(a1, 1 - a1); miss = st[:, 3] / s["N"]
    q = lambda x, p: float(np.quantile(x, p))
    mafrows.append({"檔案": key, "範圍": label, "位點數": len(st), "A1 頻率<0.5(A1 為次要)": int((a1 < 0.5).sum()),
                    "A1 頻率=0.5": int((a1 == 0.5).sum()), "A1 頻率>0.5": int((a1 > 0.5).sum()),
                    "MAF P5": q(maf, .05), "MAF P25": q(maf, .25), "MAF P50": q(maf, .5), "MAF P75": q(maf, .75),
                    "MAF=0(單型)": int((maf == 0).sum())})
    h, _ = np.histogram(maf, bins=bins)
    for i in range(len(h)):
        binrows.append({"檔案": key, "範圍": label, "MAF 區間": f"[{bins[i]}, {min(bins[i + 1], 0.5)}{']' if i == len(h) - 1 else ')'}", "位點數": int(h[i])})
    callrows.append({"檔案": key, "範圍": label, "位點數": len(st), "缺失率 P50": q(miss, .5), "P90": q(miss, .9), "P99": q(miss, .99), "最大": float(miss.max()),
                     "缺失率>2% 位點數": int((miss > 0.02).sum()), "缺失率>5% 位點數": int((miss > 0.05).sum())})
    return a1


# ---------- 1. combined:串流 + 隨機 2,000 位點 ----------
R = args.rows
pick = np.sort(rng.choice(R, 2000, replace=False))
mem0 = peak_mem_mb()
s = stream("combined", R, pick)
a1c = summarize("combined", s, f"前 {s['R']} 個位點(chr1 起)")
mb = s["R"] * s["NB"] / 1e6
speed.append({"測試": "combined zip 依序串流", "位點數": s["R"], "樣本數": s["N"], "解壓後 MB": round(mb), "秒": round(s["sec"], 1),
              "解壓後 MB/s": round(mb / s["sec"], 1), "其中計數耗時 秒": round(s["sec_count"], 1),
              "全檔解壓後 GB": round(s["size"] / 1e9, 1), "壓縮比": round(s["ratio"], 3),
              "估計全檔一次串流 分鐘": round(s["size"] / 1e6 / (mb / s["sec"]) / 60, 1), "記憶體峰值 MB": round(peak_mem_mb())})
# 解碼 2,000 位點為劑量並做一次矩陣–向量乘法(合成權重;結果丟棄)
rows = np.stack([s["picked"][i] for i in pick])
t0 = time.time()
G = LUT4[rows].reshape(len(pick), -1)[:, :s["N"]]              # 2000 × N, int8
Gf = G.astype(np.float32); miss = G < 0
mu = np.where(miss, 0, Gf).sum(1) / np.maximum((~miss).sum(1), 1)
Gf[miss] = np.broadcast_to(mu[:, None], Gf.shape)[miss]
w = rng.standard_normal(len(pick)).astype(np.float32)
_ = w @ Gf
t_dec = time.time() - t0
smiss = miss.mean(0)
callrows.append({"檔案": "combined", "範圍": "抽樣 2,000 位點上每個樣本的缺失率", "位點數": 2000, "缺失率 P50": float(np.quantile(smiss, .5)),
                 "P90": float(np.quantile(smiss, .9)), "P99": float(np.quantile(smiss, .99)),  # 個人層級的最大值不輸出
                
                 "缺失率>2% 位點數": f"樣本數 {mask_n(int((smiss > 0.02).sum()))}", "缺失率>5% 位點數": f"樣本數 {mask_n(int((smiss > 0.05).sum()))}"})
speed.append({"測試": "解碼 2,000 位點 × 全樣本為劑量 + 平均插補缺失 + 一次加權和(合成權重)", "位點數": 2000, "樣本數": s["N"],
              "秒": round(t_dec, 2), "估計 100 萬位點的解碼+加權 分鐘(線性外推)": round(t_dec * 500 / 60, 1), "記憶體峰值 MB": round(peak_mem_mb())})
speed.append({"測試": "combined 讀 2,000 隨機位點的總耗時(必須串流到最後一個抽中位點)", "位點數": 2000, "樣本數": s["N"],
              "秒": round(s["sec"] * (pick[-1] + 1) / s["R"] + t_dec, 1), "備註": f"抽樣範圍限前 {R} 個位點;全基因組隨機抽樣則需串流整檔"})
del G, Gf, miss, rows, s

# ---------- 2. TWB2_imp、TWB1_imp:串流前段 ----------
for key, Rk in (("TWB2_imp", min(R, 150_000)), ("TWB1_imp", min(R, 250_000))):
    s = stream(key, Rk)
    summarize(key, s, f"前 {s['R']} 個位點(chr1 起)")
    mb = s["R"] * s["NB"] / 1e6
    speed.append({"測試": f"{key} zip 依序串流", "位點數": s["R"], "樣本數": s["N"], "解壓後 MB": round(mb), "秒": round(s["sec"], 1),
                  "解壓後 MB/s": round(mb / s["sec"], 1), "其中計數耗時 秒": round(s["sec_count"], 1),
                  "全檔解壓後 GB": round(s["size"] / 1e9, 1), "壓縮比": round(s["ratio"], 3),
                  "估計全檔一次串流 分鐘": round(s["size"] / 1e6 / (mb / s["sec"]) / 60, 1), "記憶體峰值 MB": round(peak_mem_mb())})
    del s

# ---------- 3. 本機未壓縮 bed 的 memory-map 隨機讀 ----------
key = "TWB2_GP"; N = nsamples(key); NB = (N + 3) // 4
M = (os.path.getsize(F[key] + ".bed") - 3) // NB
mm = np.memmap(F[key] + ".bed", dtype=np.uint8, mode="r", offset=3, shape=(M, NB))
sel = np.sort(rng.choice(M, 2000, replace=False))
t0 = time.time(); X = np.asarray(mm[sel]); t_rd = time.time() - t0
t0 = time.time(); G = LUT4[X].reshape(2000, -1)[:, :N].astype(np.float32); _ = rng.standard_normal(2000).astype(np.float32) @ G; t_d = time.time() - t0
speed.append({"測試": "本機未壓縮 TWB2_GP .bed memory-map 隨機讀 2,000 位點(對照:若先解壓到本機)", "位點數": 2000, "樣本數": N,
              "秒": round(t_rd, 2), "備註": f"另解碼+加權 {t_d:.2f} 秒;頁快取狀態未控制(無 sudo 無法清除)", "記憶體峰值 MB": round(peak_mem_mb())})
del mm, X, G

# ---------- 4. 選項:完整串流一個檔 ----------
if args.full:
    s = stream(args.full, 10 ** 9)
    bim = pd.read_csv(F[args.full] + ".bim", sep="\t", header=None, usecols=[0], dtype=str, names=["chr"])
    assert len(bim) == s["R"], "bim 行數與 bed 位點數不符"
    summarize(args.full, s, "全基因組(完整串流)")
    for c in ("22", "1"):
        m = (bim.chr == c).values
        sub = dict(s); sub["stats"] = s["stats"][m]
        summarize(args.full, sub, f"chr{c}(完整串流)")
    mb = s["R"] * s["NB"] / 1e6
    speed.append({"測試": f"{args.full} zip 完整串流(全檔)", "位點數": s["R"], "樣本數": s["N"], "解壓後 MB": round(mb), "秒": round(s["sec"], 1),
                  "解壓後 MB/s": round(mb / s["sec"], 1), "其中計數耗時 秒": round(s["sec_count"], 1), "記憶體峰值 MB": round(peak_mem_mb())})

write_csv(pd.DataFrame(speed), "A5_read_speed.csv" if not args.full else "A5_read_speed_full.csv")
write_csv(pd.DataFrame(mafrows), "A3_maf_streamed.csv" if not args.full else "A3_maf_full.csv")
write_csv(pd.DataFrame(binrows), "A3_maf_bins.csv" if not args.full else "A3_maf_bins_full.csv")
write_csv(pd.DataFrame(callrows), "A3_callrate.csv" if not args.full else "A3_callrate_full.csv")
print("done; peak MB", round(peak_mem_mb()), flush=True)
