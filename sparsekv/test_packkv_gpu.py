# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sparsekv-hyperqwen contributors
"""packkv on a card: bit-exactness against the int4 path of the same tree + timing.
usage: python -m sparsekv.test_packkv_gpu <dump ctx dir (L03/kv8.npy ...)> <tables.npz> [nblk]
(1) write_blocks (GPU int8 cache -> packed host) then fill_blocks: codes == quant_blocks_to_host4 rows (MODE 0) and
    int8 rows == copy_blocks_from_host4 (MODE 1), from the UVA mirror and from a landing copy
(2) gather_rows_tiered_global with packed=... == the int4 mirror path: staging rows, pool rows, tags, stats
(3) shelf parts -> restore into a fresh mirror -> same decode; rewrite with pages reused
(4) timing vs the int4 path"""
import json, sys, time
import numpy as np, torch, triton
from sparsekv import packkv as pk
from sparsekv.tier import (HotBuffer, TierScratch, alloc_pinned, uva_view, quant_blocks_to_host4,
                           copy_blocks_from_host4, gather_rows_tiered_global)

D, TP = sys.argv[1], sys.argv[2]; NBK = int(sys.argv[3]) if len(sys.argv) > 3 else 64
dev = torch.device("cuda"); HKV, BS = 4, 864
tab = pk.PackTables.load(TP)
LAY = [(0, 3), (7, 31), (15, 63)]
res = {"gpu": torch.cuda.get_device_name(), "tables": tab.digest()}
def timeit(fn, it=10):
    fn(); torch.cuda.synchronize(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(it): fn()
    b.record(); torch.cuda.synchronize(); return round(a.elapsed_time(b) / it, 4)
HB = NBK + 8
m = pk.PackedHostMirror(16, HB, HKV, BS, tab, device=dev)
kvs = [None] * 16; raw = {}
ok = True
gids = torch.arange(NBK, dtype=torch.int32, device=dev); hids = torch.arange(3, 3 + NBK, dtype=torch.int32, device=dev)
for li, l in LAY:
    k8 = np.load(f"{D}/L{l:02d}/kv8.npy", mmap_mode="r")[:NBK * BS]
    kv = torch.from_numpy(np.ascontiguousarray(np.asarray(k8).reshape(NBK, BS, HKV, 520).transpose(0, 2, 1, 3))).to(dev)
    kvs[li] = kv
    r4 = torch.empty((HB, HKV, BS, 272), dtype=torch.int8, device=dev)
    quant_blocks_to_host4(kv, gids, r4, hids)
    raw[li] = r4
m.write_blocks(kvs, [li for li, _ in LAY], gids, hids, hids.tolist())
torch.cuda.synchronize()
res["used_frac_of_raw"] = {l: round(float(m.nbytes_bl[li, 3:3 + NBK].mean()) / (2 * HKV * BS * 136), 4) for li, l in LAY}
res["pages_frac_of_raw"] = {l: round(sum(len(m.pages[li][h]) for h in range(3, 3 + NBK)) * m.P / NBK / (2 * HKV * BS * 136), 4)
                            for li, l in LAY}
for li, l in LAY:
    di = torch.arange(NBK, dtype=torch.int32, device=dev)
    o0 = torch.zeros((NBK, HKV, BS, 528), dtype=torch.int8, device=dev)
    m.fill_blocks(li, o0, di, hids, mode=0)
    r = raw[li][3:3 + NBK].cpu().numpy(); o = o0.cpu().numpy()
    for f in range(2):
        okc = np.array_equal(o[..., f * 264:f * 264 + 256].astype(np.int64), pk.ref_symbols(r[..., f * 136:f * 136 + 136]) - 7)
        oks = np.array_equal(o[..., f * 264 + 256:f * 264 + 264].view(np.uint8), r[..., f * 136 + 128:f * 136 + 136].view(np.uint8))
        ok &= okc and oks
    o1 = torch.zeros((NBK, HKV, BS, 520), dtype=torch.int8, device=dev); ref = torch.zeros_like(o1)
    m.fill_blocks(li, o1, di, hids, mode=1)
    copy_blocks_from_host4(ref, di, raw[li], hids)
    ok &= torch.equal(o1, ref)
    land = torch.empty((NBK + 2) * m.land_bytes_per_block(), dtype=torch.uint8, device=dev)
    lid = (torch.arange(NBK, dtype=torch.int32, device=dev) * 7) % (NBK + 2)  # scattered slots
    lid = torch.randperm(NBK + 2, device=dev)[:NBK].to(torch.int32)
    m.land_blocks(li, hids, lid, land)
    o2 = torch.zeros_like(o1)
    m.fill_blocks(li, o2, di, lid, land=land)
    ok_land = torch.equal(o2, ref)
    ok &= ok_land
res["blocks_bitexact"] = bool(ok)
res["landing_bitexact"] = bool(ok_land)
# (2) tiered gather, global pool: all picks are host blocks (gpu_bt = -1); compare with the int4 mirror path
nreq, C = 8, 3136
li, l = LAY[1]
r4u = alloc_pinned((HB, HKV, BS, 272), torch.int8); r4u.copy_(raw[li].cpu()); r4d = uva_view(r4u)
kvdummy = torch.zeros((4, HKV, BS, 520), dtype=torch.int8, device=dev)
maxblk = NBK
gbt = torch.full((nreq, maxblk), -1, dtype=torch.int32, device=dev)
hbt = (torch.arange(maxblk, dtype=torch.int32, device=dev) + 3)[None].repeat(nreq, 1).contiguous()
g = torch.Generator(device="cpu").manual_seed(0)
idx = torch.stack([torch.randperm(NBK * BS, generator=g)[:C].sort().values for _ in range(nreq)]).to(torch.int32).to(dev)
nv = torch.full((nreq,), C, dtype=torch.int32, device=dev)
nbs = -(-C // BS)
steps = [idx, torch.roll(idx, shifts=37, dims=1).sort(1).values.contiguous(),
         torch.stack([torch.randperm(NBK * BS, generator=g)[:C].sort().values for _ in range(nreq)]).to(torch.int32).to(dev)]
outs = []
for mode in ("int4", "packed"):
    hot = HotBuffer(1, 1, 50176, HKV, 520, max_ctx=HB * BS, device=dev, kv_slots=1)
    scr = TierScratch(nreq + 8, C, dev, glob=True)
    st_kv = torch.zeros((nreq * nbs + 1, HKV, BS, 520), dtype=torch.int8, device=dev)
    st_bt = torch.arange(nreq * nbs, dtype=torch.int32, device=dev).view(nreq, nbs)
    slots = torch.zeros(nreq, dtype=torch.int32, device=dev)
    sel = []
    for step in range(3):  # step 1: all misses (pool fills); 2-3: hits + new misses
        hot.next_step()
        ii = steps[step]
        if mode == "int4":
            gather_rows_tiered_global(kvdummy, gbt, r4d, hbt, ii, nv, st_kv, st_bt, hot, 0, slots, scr, cached_slots=8)
        else:
            gather_rows_tiered_global(kvdummy, gbt, st_kv, hbt, ii, nv, st_kv, st_bt, hot, 0, slots, scr, cached_slots=8,
                                      packed=(m, li))
        sel.append(st_kv.clone())
    outs.append((sel, hot.kv.clone(), hot.tag.clone(), hot.stats.clone()))
a, b = outs
res["gather_bitexact"] = bool(all(torch.equal(x, y) for x, y in zip(a[0], b[0])) and torch.equal(a[1], b[1])
                              and torch.equal(a[2], b[2]) and torch.equal(a[3], b[3]))
res["gather_stats_hit_miss_res"] = a[3].tolist()
# (4) timing
tim = {}
for li, l in LAY[1:2]:
    di = torch.arange(NBK, dtype=torch.int32, device=dev); o1 = torch.empty((NBK, HKV, BS, 520), dtype=torch.int8, device=dev)
    tim[f"dense_{NBK}blk_ms"] = {"int4_uva": timeit(lambda: copy_blocks_from_host4(o1, di, r4d, hids)),
                                 "packed_uva": timeit(lambda: m.fill_blocks(li, o1, di, hids))}
    r4dev = raw[li]
    tim[f"dense_{NBK}blk_ms"]["int4_device"] = timeit(lambda: copy_blocks_from_host4(o1, di, r4dev, hids))
    tim[f"dense_{NBK}blk_ms"]["packed_land_copy"] = timeit(lambda: m.land_blocks(li, hids, lid, land))
    tim[f"dense_{NBK}blk_ms"]["packed_from_land"] = timeit(lambda: m.fill_blocks(li, o1, di, lid, land=land))
    for nb in (1, 8):
        g1, h1 = gids[:nb], hids[:nb]
        tim[f"write_{nb}blk_1layer_ms"] = {"int4_uva": timeit(lambda: quant_blocks_to_host4(kvs[li], g1, r4d, h1)),
                                           "packed": timeit(lambda: m.write_blocks(kvs, [li], g1, h1, h1.tolist()))}
        tim[f"write_{nb}blk_3layers_ms_packed"] = timeit(lambda: m.write_blocks(kvs, [x for x, _ in LAY], g1, h1, h1.tolist()))
for mode in ("int4", "packed"):
    for frac in (0.09, 1.0):
        hot = HotBuffer(1, 1, 50176, HKV, 520, max_ctx=HB * BS, device=dev, kv_slots=1)
        scr = TierScratch(nreq + 8, C, dev, glob=True)
        st_kv = torch.zeros((nreq * nbs + 1, HKV, BS, 520), dtype=torch.int8, device=dev)
        st_bt = torch.arange(nreq * nbs, dtype=torch.int32, device=dev).view(nreq, nbs)
        slots = torch.zeros(nreq, dtype=torch.int32, device=dev)
        hot.next_step()
        def run():
            if mode == "int4":
                gather_rows_tiered_global(kvdummy, gbt, r4d, hbt, idx, nv, st_kv, st_bt, hot, 0, slots, scr, cached_slots=8)
            else:
                gather_rows_tiered_global(kvdummy, gbt, st_kv, hbt, idx, nv, st_kv, st_bt, hot, 0, slots, scr,
                                          cached_slots=8, packed=(m, LAY[1][0]))
        if frac < 1:  # warm the pool so that ~frac of the picks miss: fill once, then make ~frac of rows stale
            run(); hot.next_step(); hot.tag[0, : int(frac * hot.H)] = -1; torch.cuda.synchronize()
            # a resident-pool run re-hits; timing a hit-heavy step approximates the decode steady state
        tim[f"gather_{mode}_8req_C{C}_miss{frac}_ms"] = timeit(run, 5)
res["timing"] = tim
# (3) shelf round trip + rewrite (a shelf block holds every layer: fill the others with layer LAY[0]'s blocks)
print("PARTIAL", json.dumps(res), flush=True)
for l_ in range(16):
    if kvs[l_] is None:
        kvs[l_] = kvs[LAY[0][0]]
m.write_blocks(kvs, [l_ for l_ in range(16) if l_ not in [x for x, _ in LAY]], gids[:1], hids[:1], hids[:1].tolist())
li = LAY[2][0]
parts, meta = m.block_parts(3)
m2 = pk.PackedHostMirror(16, HB, HKV, BS, tab, device=dev)
st = torch.cuda.Stream()
dstp = m2.restore_parts(5, meta, st)
same_sizes = [t.numel() for t in dstp] == [t.numel() for t in parts]
for a_, b_ in zip(dstp, parts):
    a_.copy_(b_)
m2.finish_restore(5)
o1 = torch.zeros((1, HKV, BS, 520), dtype=torch.int8, device=dev); ref = torch.zeros_like(o1)
m2.fill_blocks(li, o1, torch.tensor([0], dtype=torch.int32, device=dev), torch.tensor([5], dtype=torch.int32, device=dev))
copy_blocks_from_host4(ref, torch.tensor([0], dtype=torch.int32, device=dev), raw[li], hids[:1])
rest_ok = bool(torch.equal(o1, ref)) and same_sizes
m.write_blocks(kvs, [li], gids[1:2], hids[:1], hids[:1].tolist())   # block 3 now holds GPU block 1
m.fill_blocks(li, o1, torch.tensor([0], dtype=torch.int32, device=dev), hids[:1])
copy_blocks_from_host4(ref, torch.tensor([0], dtype=torch.int32, device=dev), raw[li], hids[1:2])
import tempfile
from sparsekv.disk_tier import DiskStore as DiskTier
with tempfile.TemporaryDirectory() as td:
    dt = DiskTier(td, 1 << 30, {"t": "packkv-gpu-test"})
    parts_f, meta_f = m.block_parts(3)   # block 3 holds GPU block 1 in layer li after the rewrite
    nbw = dt.write("kv", "k4", parts_f, None, 0, meta=meta_f)
    m3 = pk.PackedHostMirror(16, HB, HKV, BS, tab, device=dev)
    okr = dt.read_into("kv", "k4", lambda h: m3.restore_parts(6, h.get("meta"), st))
    if okr:
        m3.finish_restore(6)
    o3 = torch.zeros((1, HKV, BS, 520), dtype=torch.int8, device=dev); r3 = torch.zeros_like(o3)
    m3.fill_blocks(li, o3, torch.tensor([0], dtype=torch.int32, device=dev), torch.tensor([6], dtype=torch.int32, device=dev))
    copy_blocks_from_host4(r3, torch.tensor([0], dtype=torch.int32, device=dev), raw[li], hids[1:2])
    res["shelf_file_roundtrip_bitexact"] = bool(okr) and nbw > 0 and bool(torch.equal(o3, r3))
    res["shelf_file_bytes"] = int(nbw)
res["shelf_restore_and_rewrite_bitexact"] = rest_ok and bool(torch.equal(o1, ref))
res["pool_free_frac"] = round(m.pool_free_frac(), 4)
print(json.dumps(res))
