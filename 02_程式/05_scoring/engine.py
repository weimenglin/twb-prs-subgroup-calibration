#!/usr/bin/env python3
"""計分引擎:從 zip 內的 PLINK bed 依序串流,一次算出所有分數 × 原子 × 補值版本(工作包步驟 4、8)。

PLINK 1 bed(SNP-major,magic 0x6c 0x1b 0x01):每個位點 ceil(N/4) 位元組;每位元組由低位元起依序放 4 個樣本,
2-bit 碼:00 = A1 同型合子(A1 個數 2)、01 = 缺失、10 = 異型合子(1)、11 = A2 同型合子(0)。
最後一個位元組不足 4 個樣本的部分為補位(碼 00),一律截掉。

對每個區塊(K 個位點 × N 人):
  G0 = A1 個數(缺失記 0),float64 稠密矩陣;M = 缺失指示(稀疏,(位點, 樣本) 對)。
  各遮罩 k 的 A1 平均 mean_k[v] = Σ_{i∈k, 非缺失} G0 / 非缺失人數。
  分數(以 A1 個數表示):effect 個數 e = a + b·d,b = +1(effect = A1)或 −1(effect = A2),a = 0 或 2。
  Σ_v w(a + b·d̃),d̃ = G0 + M·mean  ⇒  常數 Σ w·a(事後加) + G0ᵀ(w·b) + Mᵀ(w·b·mean_k)。
  acc_g[:, g] += G0ᵀ W_g        (稠密 dgemm,in-place)
  acc_m[:, m] += Mᵀ W_m          (稀疏;W_m 含 w·b·mean_k 與加權缺失用的 |w|)
全部 float64。
"""
import hashlib
import os
import queue
import resource
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from scipy.linalg import blas

MAGIC = b"\x6c\x1b\x01"
_codes = np.array([[(b >> (2 * k)) & 3 for k in range(4)] for b in range(256)], dtype=np.uint8)
LUT_G0 = np.array([2.0, 0.0, 1.0, 0.0])[_codes]            # 256 × 4,缺失 → 0
LUT_I8 = np.array([2, -1, 1, 0], dtype=np.int8)[_codes]     # 256 × 4,缺失 → −1


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def read_exact(f, nbytes, log):
    buf = bytearray()
    while len(buf) < nbytes:
        for attempt in range(60):
            try:
                chunk = f.read(nbytes - len(buf))
                break
            except OSError as e:
                log(f"  read error {e!r}; retry {attempt + 1}")
                time.sleep(10)
        else:
            raise RuntimeError("persistent read failure")
        if not chunk:
            raise EOFError("bed 提前結束")
        buf += chunk
    return bytes(buf)


def missing_pairs(buf, N):
    """buf: k × NB uint8。回傳缺失的 (位點列 i, 樣本 j)(已排除補位)。"""
    x = buf ^ np.uint8(0x55)
    y = (x | (x >> 1)) & np.uint8(0x55)
    z = (~y) & np.uint8(0x55)
    ii, jb = np.nonzero(z)
    if len(ii) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    zz = z[ii, jb]
    I, J = [], []
    for k in range(4):
        s = ((zz >> (2 * k)) & 1).astype(bool)
        I.append(ii[s])
        J.append(jb[s].astype(np.int64) * 4 + k)
    I = np.concatenate(I).astype(np.int64)
    J = np.concatenate(J)
    keep = J < N
    return I[keep], J[keep]


class Plan:
    """一個晶片的計分計畫(與檔案無關的純陣列),由 run_scoring 建立。
    union_rows:要讀的 bed 列(遞增);rec_row/rec_g/rec_coef:每筆 (位點, 分數原子) 紀錄,依 rec_row 排序;
    g2m_main[g]:G 欄 g 對應的 M 主補值欄;g2m_split[g]:S 原子的切分補值起始欄(−1 = 非 S);g2m_miss[g]:加權缺失欄(−1 = 非 S);
    masks:N × K 的 0/1 矩陣(第 0 欄 = 全部樣本);split_mask_ids:切分補值欄依序使用的遮罩編號。"""

    def __init__(self, N, union_rows, rec_row, rec_g, rec_coef, Cg, Cm, g2m_main, g2m_split, g2m_miss,
                 masks, split_mask_ids, check_rows=(), dual_idx=(), dual_rows=()):
        self.N = N
        self.union_rows = np.asarray(union_rows, np.int64)
        o = np.argsort(rec_row, kind="stable")
        self.rec_row = np.asarray(rec_row, np.int32)[o]       # bed 列 < 2^31
        self.rec_g = np.asarray(rec_g, np.int32)[o]
        self.rec_coef = np.asarray(rec_coef, np.float64)[o]
        del o
        assert len(rec_row) == 0 or int(np.max(rec_row)) < 2 ** 31 - 1
        self.Cg, self.Cm = int(Cg), int(Cm)
        self.g2m_main = np.asarray(g2m_main, np.int64)
        self.g2m_split = np.asarray(g2m_split, np.int64)
        self.g2m_miss = np.asarray(g2m_miss, np.int64)
        self.masks = np.ascontiguousarray(masks, dtype=np.float64)
        self.split_mask_ids = list(split_mask_ids)
        self.check_rows = np.unique(np.asarray(check_rows, np.int64))
        self.dual_idx = np.asarray(dual_idx, np.int64)
        self.dual_rows = np.unique(np.asarray(dual_rows, np.int64))
        assert np.all(np.diff(self.union_rows) > 0)
        assert np.isin(self.rec_row, self.union_rows).all()
        assert np.isin(self.check_rows, self.union_rows).all() and np.isin(self.dual_rows, self.union_rows).all()
        pair = self.rec_row.astype(np.int64) * (self.Cg + 1) + self.rec_g
        assert len(np.unique(pair)) == len(pair), "同一 (位點, G 欄) 有多筆紀錄"


def stream(zip_path, member, plan, log=print, block=None, read_rows=None, threads=8, do_md5=True,
           progress_every=60.0, stop_after_rows=None):
    """stop_after_rows:只供效能量測(讀到該列即停,不做 CRC/MD5 完整性檢查);正式計分一律為 None。"""
    N = plan.N
    NB = (N + 3) // 4
    K = block or int(max(256, min(4096, 2 ** int(np.log2(max(6e7 / N, 1))))))
    R = read_rows or int(max(64, (64 << 20) // NB))
    U = len(plan.union_rows)
    Km = plan.masks.shape[1]
    n_mask = plan.masks.sum(0)
    acc_g = np.zeros((N, plan.Cg), dtype=np.float64, order="F")
    acc_m = np.zeros((N, plan.Cm), dtype=np.float64)
    vs_sum = np.zeros((U, Km))      # 各遮罩 A1 個數和
    vs_obs = np.zeros((U, Km))      # 各遮罩非缺失人數
    check_raw, check_eng = {}, {}
    dual = np.full((len(plan.dual_rows), len(plan.dual_idx)), -9, dtype=np.int8)
    dual_pos = {r: i for i, r in enumerate(plan.dual_rows)}
    G0buf = np.empty((K, N), dtype=np.float64)
    pool = ThreadPoolExecutor(threads)
    info = {}

    # ---------- 讀取執行緒 ----------
    q = queue.Queue(maxsize=3)
    mq = queue.Queue(maxsize=4)
    md5 = hashlib.md5()

    def md5_worker():
        while True:
            b = mq.get()
            if b is None:
                return
            md5.update(b)

    def reader():
        try:
            with zipfile.ZipFile(zip_path) as z:
                zi = z.getinfo(member)
                M = (zi.file_size - 3) // NB
                if 3 + M * NB != zi.file_size:
                    raise RuntimeError("bed 大小與樣本數不符")
                info.update(M=M, file_size=zi.file_size, compress_size=zi.compress_size, CRC=zi.CRC)
                with z.open(member) as f:
                    head = read_exact(f, 3, log)
                    if head != MAGIC:
                        raise RuntimeError("非 SNP-major PLINK bed")
                    if do_md5:
                        mq.put(head)
                    r0 = 0
                    Mstop = M if stop_after_rows is None else min(M, stop_after_rows)
                    while r0 < Mstop:
                        n = min(R, Mstop - r0)
                        raw = read_exact(f, n * NB, log)
                        if do_md5:
                            mq.put(raw)
                        arr = np.frombuffer(raw, dtype=np.uint8).reshape(n, NB)
                        lo = np.searchsorted(plan.union_rows, r0)
                        hi = np.searchsorted(plan.union_rows, r0 + n)
                        sel = np.ascontiguousarray(arr[plan.union_rows[lo:hi] - r0]) if hi > lo else None
                        q.put(("data", r0 + n, lo, sel))
                        r0 += n
                    if stop_after_rows is None:
                        extra = f.read(1)   # 讀到檔尾,觸發 zipfile 的 CRC 檢查
                        if extra:
                            raise RuntimeError("bed 尾端有多餘位元組")
            q.put(("end", None, None, None))
        except BaseException as e:  # noqa: BLE001
            q.put(("error", repr(e), None, None))
        finally:
            if do_md5:
                mq.put(None)

    th_md5 = threading.Thread(target=md5_worker, daemon=True)
    th = threading.Thread(target=reader, daemon=True)
    if do_md5:
        th_md5.start()
    th.start()

    def decode_into(buf, k):
        step = max(1, (k + threads - 1) // threads)

        def work(a):
            b = min(a + step, k)
            G0buf[a:b] = LUT_G0[buf[a:b]].reshape(b - a, -1)[:, :N]
        list(pool.map(work, range(0, k, step)))
        return G0buf[:k]

    t0 = time.time()
    tlast = t0
    t_comp = 0.0
    done_u = 0
    rows_read = 0
    pend, pend_n, pend_u0 = [], 0, None
    split_ids = plan.split_mask_ids
    nsplit = len(split_ids)
    n_zero_obs = np.zeros(Km, dtype=np.int64)

    tparts = dict(decode=0.0, missing=0.0, masks=0.0, gemm=0.0, sparse=0.0, other=0.0)
    # 缺失項(Mᵀ W_m)累積數個區塊後一次相乘:輸出 N × Cm 的稠密加法成本因此攤提
    KM = max(K, int(min(16 * K, (256 << 20) // max(1, 8 * plan.Cm))))
    mpend = dict(W=[], i=[], j=[], n=0)

    def flush_m():
        if mpend["n"] == 0:
            return
        tf = time.time()
        Wm = np.concatenate(mpend["W"]) if len(mpend["W"]) > 1 else mpend["W"][0]
        mi = np.concatenate(mpend["i"])
        mj = np.concatenate(mpend["j"])
        MT = sp.csr_matrix((np.ones(len(mi)), (mj, mi)), shape=(N, Wm.shape[0]))
        CH = max(1024, (N + 2 * threads - 1) // (2 * threads))

        def spwork(s0):
            s1 = min(N, s0 + CH)
            sub = MT[s0:s1]
            if sub.nnz:
                acc_m[s0:s1] += sub @ Wm      # 各執行緒寫不同的樣本列,互不重疊
        list(pool.map(spwork, range(0, N, CH)))
        mpend.update(W=[], i=[], j=[], n=0)
        tparts["sparse"] += time.time() - tf

    def process(u0, buf):
        nonlocal t_comp
        tc = time.time()
        k = buf.shape[0]
        rows = plan.union_rows[u0:u0 + k]
        G0 = decode_into(buf, k)
        t1 = time.time(); tparts["decode"] += t1 - tc
        step = max(1, (k + threads - 1) // threads)
        parts = list(pool.map(lambda a: missing_pairs(buf[a:a + step], N), range(0, k, step)))
        mi = np.concatenate([p[0] + a for p, a in zip(parts, range(0, k, step))])
        mj = np.concatenate([p[1] for p in parts])
        t2 = time.time(); tparts["missing"] += t2 - t1
        # 各遮罩的 A1 和與非缺失數
        S = G0 @ plan.masks                                   # k × Km
        if len(mi):
            Mcsr = sp.csr_matrix((np.ones(len(mi)), (mi, mj)), shape=(k, N))
            miss = np.asarray(Mcsr @ plan.masks)
        else:
            miss = np.zeros((k, Km))
        obs = n_mask[None, :] - miss
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = S / obs
        n_zero_obs[:] += (obs == 0).sum(0)
        vs_sum[u0:u0 + k] = S
        vs_obs[u0:u0 + k] = obs
        t3 = time.time(); tparts["masks"] += t3 - t2
        # 本區塊的紀錄
        a = np.searchsorted(plan.rec_row, rows[0])
        b = np.searchsorted(plan.rec_row, rows[-1], side="right")
        rr, gg, cc = plan.rec_row[a:b], plan.rec_g[a:b], plan.rec_coef[a:b]
        li = np.searchsorted(rows, rr)
        if b > a:
            Wg = np.zeros((k, plan.Cg), order="F")
            Wg[li, gg] = cc
            out = blas.dgemm(1.0, G0.T, Wg, beta=1.0, c=acc_g, overwrite_c=1)
            assert out is acc_g or np.shares_memory(out, acc_g), "dgemm 未就地累加"
            t4 = time.time(); tparts["gemm"] += t4 - t3
            if len(mi):
                Wm = np.zeros((k, plan.Cm))
                Wm[li, plan.g2m_main[gg]] = cc * mean[li, 0]
                sS = plan.g2m_split[gg] >= 0
                for t, mk in enumerate(split_ids):
                    Wm[li[sS], plan.g2m_split[gg[sS]] + t] = cc[sS] * mean[li[sS], mk]
                sM = plan.g2m_miss[gg] >= 0
                Wm[li[sM], plan.g2m_miss[gg[sM]]] = np.abs(cc[sM])
                mpend["W"].append(Wm)
                mpend["i"].append(mi + mpend["n"])
                mpend["j"].append(mj)
                mpend["n"] += k
                if mpend["n"] >= KM:
                    flush_m()
        # 檢核位點:原始位元組 + 引擎解碼值
        if len(plan.check_rows):
            for r in plan.check_rows[np.isin(plan.check_rows, rows)]:
                i = int(np.searchsorted(rows, r))
                check_raw[int(r)] = buf[i].tobytes()
                d = G0[i].astype(np.int8)
                d[mj[mi == i]] = -1
                check_eng[int(r)] = d
        if len(plan.dual_rows):
            for r in plan.dual_rows[np.isin(plan.dual_rows, rows)]:
                i = int(np.searchsorted(rows, r))
                dual[dual_pos[int(r)]] = LUT_I8[buf[i]].reshape(-1)[:N][plan.dual_idx]
        t_comp += time.time() - tc

    while True:
        kind, rr, lo, sel = q.get()
        if kind == "error":
            raise RuntimeError(f"讀取失敗:{rr}")
        if kind == "data":
            rows_read = rr
            if sel is not None and len(sel):
                if pend_n == 0:
                    pend_u0 = lo
                pend.append(sel)
                pend_n += len(sel)
                while pend_n >= K:
                    allb = np.concatenate(pend) if len(pend) > 1 else pend[0]
                    process(pend_u0, allb[:K])
                    done_u = pend_u0 + K
                    rest = allb[K:]
                    pend = [rest] if len(rest) else []
                    pend_u0 += K
                    pend_n = len(rest)
        if kind == "end":
            if pend_n:
                allb = np.concatenate(pend) if len(pend) > 1 else pend[0]
                process(pend_u0, allb)
                done_u = pend_u0 + pend_n
            flush_m()
            break
        now = time.time()
        if now - tlast >= progress_every:
            tlast = now
            M = info.get("M", 1)
            el = now - t0
            mbps = rows_read * NB / 1e6 / el
            eta = (M - rows_read) * NB / 1e6 / max(mbps, 1e-9) / 60
            log(f"  進度 {rows_read:,}/{M:,} 位點 ({100 * rows_read / M:.1f}%),已計分 {done_u:,}/{U:,};"
                f"{el / 60:.1f} 分;解壓 {mbps:.0f} MB/s;估計剩 {eta:.0f} 分;計算耗時 {t_comp / 60:.1f} 分;"
                f"RSS {rss_mb():.0f} MB,峰值 {peak_mb():.0f} MB")
    th.join()
    if do_md5:
        th_md5.join()
    pool.shutdown()
    assert done_u == U, f"處理位點數 {done_u} ≠ {U}"
    el = time.time() - t0
    info.update(seconds=el, compute_seconds=t_comp, compute_parts={k: round(v, 1) for k, v in tparts.items()}, block=K, read_rows=R, md5=md5.hexdigest() if do_md5 else "",
                peak_mb=peak_mb(), n_union=U, n_zero_obs=n_zero_obs.tolist())
    log(f"  串流完成:{el / 60:.1f} 分(計算 {t_comp / 60:.1f} 分),峰值記憶體 {peak_mb():.0f} MB")
    return dict(acc_g=np.ascontiguousarray(acc_g), acc_m=acc_m, vs_sum=vs_sum, vs_obs=vs_obs,
                check_raw=check_raw, check_eng=check_eng, dual=dual, info=info)
