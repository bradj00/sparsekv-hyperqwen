# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sparsekv-hyperqwen contributors
"""Build the packkv tables for a model from host-tier dumps (CPU): per sparse layer, channel classes (k-means on
code histograms) + length-limited canonical Huffman per class, and the slot size = header + the largest block-layer
record bytes seen over all dumps (+ margin), rounded to 16.
usage: python -m sparsekv.pack_calibrate OUT.npz DUMP_CTX_DIR [DUMP_CTX_DIR ...]   (dirs hold L03/host.npy, ...)
env: PACK_LC (10), PACK_MARGIN (0.03), PACK_LAYERS (3,7,...,63)"""
import heapq
import json
import os
import sys

import numpy as np

from sparsekv import packkv as pk


def pm_lengths(w, L):
    n = len(w)
    orig = sorted([(float(w[i]), (i,)) for i in range(n)])
    pkg = list(orig)
    for _ in range(L - 1):
        paired = [(pkg[k][0] + pkg[k + 1][0], pkg[k][1] + pkg[k + 1][1]) for k in range(0, len(pkg) - 1, 2)]
        pkg = sorted(orig + paired, key=lambda x: x[0])
    lens = np.zeros(n, np.int64)
    for _, syms in pkg[: 2 * n - 2]:
        for s in syms:
            lens[s] += 1
    return lens


def kmeans(P, k, it=40, seed=0):
    rng = np.random.default_rng(seed)
    C = P[rng.choice(len(P), k, replace=False)].copy()
    for _ in range(it):
        a = np.argmin(-(P @ np.log2(np.maximum(C, 1e-9)).T), 1)
        for j in range(k):
            if (a == j).any():
                C[j] = P[a == j].mean(0)
    return a


def load(d, l):
    p = f"{d}/L{l:02d}"
    m = np.load(f"{p}/host_mask.npy")
    n = (int(np.argmin(m)) if not m.all() else len(m)) * 864
    return np.asarray(np.load(f"{p}/host.npy", mmap_mode="r")[:n])


def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    LC = int(os.environ.get("PACK_LC", "10"))
    layers = [int(x) for x in os.environ.get("PACK_LAYERS", ",".join(str(x) for x in range(3, 64, 4))).split(",")]
    HKV, BS = 4, 864
    HDR = pk.hdr_bytes(HKV, BS)
    cls = np.zeros((len(layers), 2, HKV, 256), np.int8)
    lens = np.zeros((len(layers), 2, pk.NT, pk.NSYM), np.int32)
    mean = np.zeros(len(layers), np.int64)
    report = []
    for li, l in enumerate(layers):
        hosts = [load(d, l) for d in dirs]
        syms = [[pk.ref_symbols(h[:, :, f * 136:(f + 1) * 136]) for f in range(2)] for h in hosts]
        for f in range(2):
            cnt = np.zeros((HKV * 256, pk.NSYM), np.int64)
            ch = np.arange(HKV * 256, dtype=np.int64)[None, :] * pk.NSYM
            for s in syms:
                x = s[f].reshape(len(s[f]), HKV * 256)
                cnt += np.bincount((x + ch).ravel(), minlength=HKV * 256 * pk.NSYM).reshape(HKV * 256, pk.NSYM)
            P = (cnt + 0.5) / (cnt + 0.5).sum(1, keepdims=True)
            a = kmeans(P, pk.NCLS)
            cls[li, f] = a.reshape(HKV, 256)
            for j in range(pk.NCLS):
                lens[li, f, j] = pm_lengths(cnt[a == j].sum(0) + 1 if (a == j).any() else np.ones(pk.NSYM), LC)
            lens[li, f, pk.ESC] = 4
        worst, tot, nblk, allb = 0, 0, 0, []
        for h, s in zip(hosts, syms):
            T = len(h) // BS * BS
            rec = np.zeros((T, HKV, 2), np.int64)
            for f in range(2):
                for hh in range(HKV):
                    ln = lens[li, f][cls[li, f, hh].astype(np.int64)[None, :], s[f][:T, hh]]
                    r = 8 + (ln[:, :128].sum(1) + 7) // 8 + (ln[:, 128:].sum(1) + 7) // 8
                    r += r & 1
                    rec[:, hh, f] = np.where(r > 136, 138, r)
            blk = rec.reshape(T // BS, -1).sum(1)
            worst = max(worst, int(blk.max()))
            allb.append(blk)
            tot += int(blk.sum())
            nblk += len(blk)
        allb = np.concatenate(allb)
        mean[li] = HDR + int(np.ceil(tot / nblk))
        raw = 2 * HKV * BS * 136
        report.append(dict(layer=l, mean_rec=round(tot / nblk / raw, 4), p99=round(np.percentile(allb, 99) / raw, 4),
                           worst_rec=round(worst / raw, 4), mean_bytes=int(mean[li]),
                           sd_rec=round(float(allb.std() / raw), 4)))
        print(json.dumps(report[-1]), flush=True)
    t = pk.PackTables(cls, lens, mean, LC, BS, HKV)
    t.save(out)
    raw_all = 2 * HKV * BS * 136 * len(layers)
    print(json.dumps(dict(out=out, digest=t.digest(), mean_sum=int(mean.sum()), raw=raw_all,
                          vs_raw=round(mean.sum() / raw_all - 1, 4),
                          budget_vs_raw=round(pk.layer_block_bytes(t).sum() / raw_all - 1, 4))))


if __name__ == "__main__":
    main()
