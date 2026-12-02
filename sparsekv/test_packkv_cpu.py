# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sparsekv-hyperqwen contributors
"""packkv CPU suite (TRITON_INTERPRET=1, no GPU). On real engine int8 rows of one dump layer (+ injected
high-entropy tokens = escape records):
  write_blocks (sizes from int8 -> exact pages -> header -> streams) == CPU reference encoder, byte for byte
  fill_blocks: codes/scales == quant_rows4_ref rows (MODE 0); int8 rows == dequant_rows4_ref (MODE 1)
  fill_misses (global and per-slot pool) == dequant_rows4_ref in the right hot / staging rows
  rewrite of a block (pages freed + reused), shelf parts -> restore into a fresh mirror -> same decode,
  page pool exhaustion -> MemoryError
usage: TRITON_INTERPRET=1 python -m sparsekv.test_packkv_cpu <dump layer dir with kv8.npy> [nblk]"""
import os, sys, types
os.environ.setdefault("TRITON_INTERPRET", "1")
import numpy as np
import torch
import sparsekv.packkv as pk
from sparsekv.tier import quant_rows4_ref, dequant_rows4_ref
if os.environ.get("TRITON_INTERPRET") == "1":
    import sparsekv.tier as _tier
    pk.libdevice = _tier.libdevice = types.SimpleNamespace(rint=lambda x: (x + 12582912.0) - 12582912.0)  # RNE, |x|<2^22
from sparsekv.pack_calibrate import kmeans, pm_lengths

D = sys.argv[1]; NBK = int(sys.argv[2]) if len(sys.argv) > 2 else 2
HKV, BS = 4, 864
k8 = np.asarray(np.load(f"{D}/kv8.npy", mmap_mode="r")[:BS * NBK]).copy()          # [T, HKV, 520] int8 rows
rng = np.random.default_rng(0)
k8[3:6, :, 0:256] = rng.integers(-127, 128, (3, HKV, 256))                            # high entropy -> escapes
kv = torch.from_numpy(np.ascontiguousarray(k8.reshape(NBK, BS, HKV, 520).transpose(0, 2, 1, 3)))
raw4 = quant_rows4_ref(kv)                                                            # [NBK, HKV, BS, 272]
want8 = dequant_rows4_ref(raw4)
# tables for this one layer
r4 = raw4.numpy()
cls = np.zeros((1, 2, HKV, 256), np.int8); lens = np.zeros((1, 2, 17, 15), np.int32)
for f in range(2):
    sym = pk.ref_symbols(r4[..., f * 136:(f + 1) * 136]).transpose(0, 2, 1, 3).reshape(-1, HKV * 256)
    cnt = np.stack([np.bincount(sym[:, c], minlength=15) for c in range(HKV * 256)])
    a = kmeans((cnt + .5) / (cnt + .5).sum(1, keepdims=True), 16)
    cls[0, f] = a.reshape(HKV, 256)
    for j in range(16):
        lens[0, f, j] = pm_lengths(cnt[a == j].sum(0) + 1 if (a == j).any() else np.ones(15), 10)
    lens[0, f, 16] = 4
tab = pk.PackTables(cls, lens, np.array([800000]), 10, BS, HKV)
ok = {}
HB = NBK + 3
m = pk.PackedHostMirror(1, HB, HKV, BS, tab, device="cpu", pinned=False)
gids = torch.arange(NBK, dtype=torch.int32); hl = [3, 0, 1, 2][:NBK]; hids = torch.tensor(hl, dtype=torch.int32)
m.write_blocks([kv], [0], gids, hids, hl)
def blockstr(mm, hb):
    pg, nb = mm.pages[0][hb], int(mm.nbytes_bl[0, hb])
    return np.concatenate([mm.host[0][p * mm.P:(p + 1) * mm.P].numpy() for p in pg])[:nb]
ok["encoder == CPU reference"] = all(np.array_equal(blockstr(m, hl[i]), pk.ref_encode_block_layer(r4[i], tab, 0)[0])
                                     for i in range(NBK))
def check_decode(mm, hbs, tag):
    di = torch.arange(len(hbs), dtype=torch.int32); si = torch.tensor(hbs, dtype=torch.int32)
    o0 = torch.zeros((len(hbs), HKV, BS, 528), dtype=torch.int8)
    mm.fill_blocks(0, o0, di, si, mode=0)
    o = o0.numpy(); good = True
    for i in range(len(hbs)):
        for f in range(2):
            good &= np.array_equal(o[i, :, :, f * 264:f * 264 + 256].astype(np.int64),
                                   pk.ref_symbols(r4[i][..., f * 136:f * 136 + 136]) - 7)
            good &= np.array_equal(o[i, :, :, f * 264 + 256:f * 264 + 264].view(np.uint8),
                                   r4[i][..., f * 136 + 128:f * 136 + 136].view(np.uint8))
    o1 = torch.zeros((len(hbs), HKV, BS, 520), dtype=torch.int8)
    mm.fill_blocks(0, o1, di, si, mode=1)
    ok[f"{tag}: codes == quant_rows4_ref"] = bool(good)
    ok[f"{tag}: int8 == dequant_rows4_ref"] = bool(torch.equal(o1, want8[:len(hbs)]))
check_decode(m, hl, "decode")
if os.environ.get("DIAG"):
    for i, hbx in enumerate(hl):
        o0 = torch.zeros((1, HKV, BS, 528), dtype=torch.int8)
        m.fill_blocks(0, o0, torch.tensor([0], dtype=torch.int32), torch.tensor([hbx], dtype=torch.int32), mode=0)
        o = o0.numpy()[0]; bad = []
        for f in range(2):
            want = pk.ref_symbols(r4[i][..., f * 136:f * 136 + 136]) - 7
            mm_ = (o[:, :, f * 264:f * 264 + 256].astype(np.int64) != want).any(-1)
            for h in range(HKV):
                tt = np.nonzero(mm_[h])[0]
                if len(tt): bad.append((h, f, len(tt), int(tt[0])))
        print("DIAG block", i, "hb", hbx, "pages", m.pages[0][hbx][:3], "...", len(m.pages[0][hbx]), "bad (h,f,n,first t)", bad[:8])
        print("DIAG pt row", m.pt[0, hbx, :6].tolist())
        np.savez(os.path.join(os.environ.get("PACKKV_DIAG_DIR", "/tmp"), f"diag_hb{hbx}.npz"), host=m.host[0].numpy(), pt=m.pt[0].numpy(), out=o,
                 r4=r4[i], pages=np.array(m.pages[0][hbx]), nb=int(m.nbytes_bl[0, hbx]), cls=tab.cls, lut=tab.lut, lens=tab.lens)
    sys.exit(0)
# miss fill
C = 12; blk = NBK - 1; hb = hl[blk]
toks = [5, 100, 863, 0, 4, 2, 700, 3, 1, 50, 60, 70]
codes = [3, 3, 1, 3, 4, 3, 2, 3, 4, 3, 3, 3]
rank, k = [], 0
for c in codes:
    rank.append(k if c == 3 else 0); k += c == 3
scr = types.SimpleNamespace(code=torch.tensor([codes], dtype=torch.int8),
                            src=torch.tensor([[hb * BS + t for t in toks]], dtype=torch.int64),
                            rank=torch.tensor([rank], dtype=torch.int32),
                            victim=torch.arange(7, 7 + 32, dtype=torch.int32),
                            base=torch.tensor([0], dtype=torch.int32), nvict=torch.tensor([4], dtype=torch.int32))
nval = torch.tensor([C], dtype=torch.int32)
hot = torch.zeros((64, HKV, 520), dtype=torch.int8); stg = torch.zeros((2, HKV, BS, 520), dtype=torch.int8)
sbt = torch.tensor([[1]], dtype=torch.int32)
m.fill_misses(0, nval, scr, hot, stg, sbt, C, 1, glob=True)
good = True
for j, (t, c, rk) in enumerate(zip(toks, codes, rank)):
    w = want8[blk][:, t]
    if c == 3 and rk < 4:
        good &= torch.equal(hot[7 + rk], w)
    elif c >= 3:
        good &= torch.equal(stg[1, :, j], w)
    else:
        good &= not stg[1, :, j].any()
ok["miss fill global pool"] = bool(good)
scr.code = torch.where(scr.code == 4, torch.ones_like(scr.code), scr.code)
hot2 = torch.zeros((32, HKV, 520), dtype=torch.int8)
m.fill_misses(0, nval, scr, hot2, stg, sbt, C, 1, req_slot=torch.tensor([1], dtype=torch.int32), hot_rows=16,
              kv_slots=2, glob=False)
ok["miss fill per-slot pool"] = all(torch.equal(hot2[16 + 7 + rk], want8[blk][:, t])
                                    for t, c, rk in zip(toks, codes, rank) if c == 3)
# shelf round trip into a fresh mirror
parts, meta = m.block_parts(hl[0])
m2 = pk.PackedHostMirror(1, HB, HKV, BS, tab, device="cpu", pinned=False)
dst = m2.restore_parts(4, meta, None)
ok["shelf parts sizes match"] = [t.numel() for t in dst] == [t.numel() for t in parts]
for a_, b_ in zip(dst, parts):
    a_.copy_(b_)
m2.finish_restore(4)
o1 = torch.zeros((1, HKV, BS, 520), dtype=torch.int8)
m2.fill_blocks(0, o1, torch.tensor([0], dtype=torch.int32), torch.tensor([4], dtype=torch.int32))
ok["shelf restore decode == dequant_rows4_ref"] = bool(torch.equal(o1[0], want8[0]))
# real shelf file round trip (disk_tier): header must hold the parts list, restore via the header callable
import tempfile
from sparsekv.disk_tier import DiskStore as DiskTier
with tempfile.TemporaryDirectory() as td:
    dt = DiskTier(td, 1 << 30, {"t": "packkv-test"})
    parts, meta = m.block_parts(hl[0])
    nbw = dt.write("kv", "k0", parts, None, 0, meta=meta)
    m4 = pk.PackedHostMirror(1, HB, HKV, BS, tab, device="cpu", pinned=False)
    okr = dt.read_into("kv", "k0", lambda h: m4.restore_parts(2, h.get("meta"), None))
    if okr:
        m4.finish_restore(2)
    o1 = torch.zeros((1, HKV, BS, 520), dtype=torch.int8)
    m4.fill_blocks(0, o1, torch.tensor([0], dtype=torch.int32), torch.tensor([2], dtype=torch.int32))
    ok["shelf FILE round trip (disk_tier) decode"] = bool(okr) and nbw > 0 and bool(torch.equal(o1[0], want8[0]))
# rewrite block hl[0] with block 1's content (pages freed and reallocated), then decode
free0 = len(m.free[0])
if NBK > 1:
    m.write_blocks([kv], [0], torch.tensor([1], dtype=torch.int32), torch.tensor([hl[0]], dtype=torch.int32), [hl[0]])
    o1 = torch.zeros((1, HKV, BS, 520), dtype=torch.int8)
    m.fill_blocks(0, o1, torch.tensor([0], dtype=torch.int32), torch.tensor([hl[0]], dtype=torch.int32))
    ok["rewrite (pages reused) decode"] = bool(torch.equal(o1[0], want8[1]))
# exhaustion without a reservation: never raises; the block-layer reads as zero rows (NULL block), not shelvable
m3 = pk.PackedHostMirror(1, HB, HKV, BS, tab, device="cpu", pinned=False)
m3.free[0] = m3.free[0][:3]
try:
    m3.write_blocks([kv], [0], gids[:1], hids[:1], hl[:1]); raised = False
except MemoryError:
    raised = True
o1 = torch.zeros((1, HKV, BS, 520), dtype=torch.int8)
m3.fill_blocks(0, o1, torch.tensor([0], dtype=torch.int32), torch.tensor([hl[0]], dtype=torch.int32))
zero8 = dequant_rows4_ref(torch.zeros((1, HKV, BS, 272), dtype=torch.int8))
ok["no pages + no reservation: no raise, NULL block == dequant(zero rows)"] = (not raised) and m3.stats["lost_block_layers"] == 1 \
    and bool(torch.equal(o1, zero8))
ok["lost block is not shelvable"] = m3.block_meta(hl[0]) is None
ok["restore with a full pool falls back (no parts)"] = m3.restore_parts(1, meta, None) == []
# pages run out BEFORE host blocks: HostCache (page-aware guard + alloc) on a mirror with ~2 blocks of pages, 5 blocks
from sparsekv.tier_connector import HostCache
m5 = pk.PackedHostMirror(1, 5, HKV, BS, tab, device="cpu", pinned=False)
m5.free[0] = m5.free[0][-240:]                       # 240 pages: two block-layers of ~100 pages, MAXPG 117
hc = HostCache(5); hc.pager = m5
def wr(hb, src):
    m5.write_blocks([kv], [0], torch.tensor([src], dtype=torch.int32), torch.tensor([hb], dtype=torch.int32), [hb])
a0 = hc.alloc("h0"); wr(a0, 0); hc.release(a0)       # a0 cached in the LRU
av = hc.avail()
ok["guard: avail is page-bounded (< free + LRU blocks)"] = av < len(hc.free) + len(hc.lru)
b0 = hc.alloc("h1"); wr(b0, 1)
c0 = hc.alloc("h2")                                    # needs the LRU block's pages: evicts h0
ok["alloc evicts an LRU block for pages"] = hc.lookup("h0") is None and hc.stats["evict"] >= 1
wr(c0, 0)
try:
    hc.alloc("h3"); starved = False                    # b0, c0 referenced, no LRU: page pool exhausted
except MemoryError:
    starved = True
ok["pages exhausted -> hc.alloc raises MemoryError (guard safety net), write never fails"] = starved and \
    m5.stats["lost_block_layers"] == 0 and len(hc.free) >= 1
o2 = torch.zeros((2, HKV, BS, 520), dtype=torch.int8)
m5.fill_blocks(0, o2, torch.arange(2, dtype=torch.int32), torch.tensor([b0, c0], dtype=torch.int32))
ok["blocks written under page pressure decode right"] = bool(torch.equal(o2[0], want8[1])) and bool(torch.equal(o2[1], want8[0]))
ratio = m.stats["bytes_written"] / m.stats["raw_bytes"]
print({k_: v for k_, v in ok.items()}, "ratio %.4f" % ratio)
print("RESULT", "ALL OK" if all(ok.values()) else "FAIL")
