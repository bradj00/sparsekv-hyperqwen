# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sparsekv-hyperqwen contributors
"""GPU memory taken by the first launch of each packkv kernel (context local-memory growth for register spills),
and the compiled kernels' registers / spills. usage: python -m sparsekv.pack_memprobe <tables.npz>"""
import json, sys
import torch
import triton
import sparsekv.packkv as pk
from sparsekv.tier import HotBuffer, TierScratch, gather_rows_tiered_global

dev = "cuda"
tab = pk.PackTables.load(sys.argv[1])
HKV, BS, L = 4, 864, tab.L
torch.cuda.init(); torch.zeros(1, device=dev); torch.cuda.synchronize()
def free():
    torch.cuda.synchronize(); return torch.cuda.mem_get_info()[0] >> 20
res = {"free0_mb": free()}
m = pk.PackedHostMirror(L, 16, HKV, BS, tab, device=dev)
res["after_init_mb"] = res["free0_mb"] - free()
kv = torch.randint(-127, 128, (8, HKV, BS, 520), dtype=torch.int8, device=dev)
kvs = [kv] * L
g = torch.arange(4, dtype=torch.int32, device=dev); h = torch.arange(4, dtype=torch.int32, device=dev) + 2
f0 = free(); m.write_blocks(kvs, list(range(L)), g, h, h.tolist()); res["first_write_mb"] = f0 - free()
o = torch.zeros((4, HKV, BS, 520), dtype=torch.int8, device=dev)
f0 = free(); m.fill_blocks(0, o, torch.arange(4, dtype=torch.int32, device=dev), h); res["first_fill_blocks_mb"] = f0 - free()
nreq, C = 8, 3136
hot = HotBuffer(1, 1, 50176, HKV, 520, max_ctx=16 * BS, device=dev, kv_slots=1)
scr = TierScratch(nreq + 8, C, dev, glob=True)
nbs = -(-C // BS)
st_kv = torch.zeros((nreq * nbs + 1, HKV, BS, 520), dtype=torch.int8, device=dev)
st_bt = torch.arange(nreq * nbs, dtype=torch.int32, device=dev).view(nreq, nbs)
gbt = torch.full((nreq, 4), -1, dtype=torch.int32, device=dev)
hbt = (torch.arange(4, dtype=torch.int32, device=dev) + 2)[None].repeat(nreq, 1).contiguous()
idx = torch.stack([torch.randperm(4 * BS)[:C].sort().values for _ in range(nreq)]).to(torch.int32).to(dev)
nv = torch.full((nreq,), C, dtype=torch.int32, device=dev)
f0 = free()
hot.next_step()
gather_rows_tiered_global(kv, gbt, st_kv, hbt, idx, nv, st_kv, st_bt, hot, 0, torch.zeros(nreq, dtype=torch.int32, device=dev),
                          scr, cached_slots=8, packed=(m, 0))
res["first_fill_misses_mb"] = f0 - free()
ks = {}
for name in ("_pk_size8_kernel", "_pk_place_kernel", "_pk_enc_kernel", "_pk_fill_kernel", "_pk_blocks_kernel"):
    fn = getattr(pk, name)
    try:
        for c in fn.device_caches[torch.cuda.current_device()][0].values():
            ks.setdefault(name, []).append({"regs": c.n_regs, "spills": c.n_spills, "shared": c.metadata.shared,
                                            "warps": c.metadata.num_warps})
    except Exception as e:  # triton version differences
        ks[name] = repr(e)
res["kernels"] = ks
print(json.dumps(res))
