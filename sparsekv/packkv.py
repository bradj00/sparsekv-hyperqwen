# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sparsekv-hyperqwen contributors
"""sparsekv/packkv.py -- lossless Huffman packing of the int4 host KV tier (SPARSE_TIER_HOST_PACK=1).

What it stores. The int4 host row of a token and KV head (sparsekv.tier W4H = 272 B) is two halves (K, V) of
[128 B nibbles | 4 fp16 scales]; nibble byte d holds code q[d] (low) and q[128 + d] (high), q in -7..7. Packed, each
half is one RECORD:
    [4 fp16 scales, 8 B][stream A ->][pad][<- stream B]           (padded to an even length, at most 136 B; escape records 138 B)
stream A codes channels 0..127 (LSB-first, forward from byte 8), stream B codes channels 128..255 (LSB-first, written
backwards from the record end), so two GPU lanes decode one record at once. Channel c of head h, half f uses Huffman
table cls[l, f, h, c] (16 per layer and half, canonical, length-limited to LC bits). A record that would exceed 136 B
is an ESCAPE (flat 4-bit table 16, flagged by its length, ESCREC = 138 B). Decoding is bit-exact: the
original 272 B row comes back, so the fused fetch produces the same pthfa int8 row as tier._dq4_half.

Storage. One block-layer (BS tokens x HKV heads x 2 halves of one sparse layer) is a byte string
    [int32 seg_base[NSEG]][uint16 off[NSEG][BS + 1]] (header, HDR bytes) then the records of the NSEG = 2 x HKV
    segments (segment = head h, half f = 2h + f; records in token order; off in 2-byte units from seg_base),
stored in PAGES of PAGE bytes from a per-layer pinned page pool: pt[l, hb, k] = page of bytes [k*PAGE, (k+1)*PAGE)
of block hb's string (records may straddle two pages). Pages are allocated on the CPU with the exact size: one
size kernel for all layers of a spill, one small device->host copy, then placement + streams. The pool holds
HB x (calibrated mean block-layer bytes x (1 + MARGIN) + PAGE / 2) per layer; running out raises MemoryError
(never silent corruption). The GPU reads the pages through a UVA view, like the int4 mirror.

Kernels (all Triton): sizes straight from the GPU int8 cache (the tier._q4_half math), quant4 into a device scratch,
placement (prefix sums, header), streams; decode = miss fill for the global / per-slot hot pool (decode gathers)
and whole-block fill (dense prefill staging).
"""
from __future__ import annotations

import hashlib
import os
import warnings

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    try:
        from triton.language.extra import libdevice
    except ImportError:  # pragma: no cover
        from triton.language.extra.cuda import libdevice
except Exception:  # pragma: no cover
    triton = None
    tl = None

NSYM, NCLS, ESC, NT = 15, 16, 16, 17
HALF = 136
ESCREC = 138     # length of an escape record (flat 4-bit codes); normal records are <= 136 B, so the length
                 # alone flags an escape (the scales are stored verbatim: stale cache rows can have any sign bit)
P_DEC = 1024     # persistent programs for the decode kernels (scratch = P x records x 144 B)
P_ENC = 512
WRITE_CHUNK = 32 # blocks per encode pass (one size readback each); sizes the preallocated encode buffers
SPAN = 144       # scratch bytes per record (136 + refill slack)


def page_bytes() -> int:
    return int(os.environ.get("SPARSE_TIER_HOST_PACK_PAGE", "8192"))


def margin() -> float:
    return float(os.environ.get("SPARSE_TIER_HOST_PACK_MARGIN", "0.03"))


def enabled() -> bool:
    return os.environ.get("SPARSE_TIER_HOST_PACK", "0") == "1"


def tables_path() -> str:
    p = os.environ.get("SPARSE_TIER_HOST_PACK_TABLES")
    if p:
        return p
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (os.path.join(here, "pack_tables.npz"),):
        if os.path.exists(c):
            return c
    raise FileNotFoundError("SPARSE_TIER_HOST_PACK=1 needs SPARSE_TIER_HOST_PACK_TABLES=<tables .npz>")


def hdr_bytes(hkv: int, bs: int) -> int:
    n = 4 * 2 * hkv + 2 * 2 * hkv * (bs + 1)
    return -(-n // 16) * 16


def ovf_bytes(hkv: int, bs: int) -> int:
    return hdr_bytes(hkv, bs) + 2 * hkv * bs * ESCREC


# ------------------------------------------------------------------------------------------------ tables (CPU)
def canonical_rev(lens) -> np.ndarray:
    lens = [int(x) for x in lens]
    order = sorted(range(len(lens)), key=lambda s: (lens[s], s))
    code = [0] * len(lens)
    c, prev = 0, lens[order[0]]
    for i, s in enumerate(order):
        if i:
            c = (c + 1) << (lens[s] - prev)
        code[s], prev = c, lens[s]
    return np.array([int(format(code[s], f"0{lens[s]}b")[::-1], 2) for s in range(len(lens))], np.int64)


class PackTables:
    """cls [L, 2, HKV, 256] int8, lens [L, 2, 17, 15] int32, mean [L] calibrated mean block-layer bytes (header
    included), LC (max code length)."""

    def __init__(self, cls, lens, mean, lc: int, bs: int, hkv: int):
        self.cls = np.asarray(cls, np.int8)
        self.lens = np.asarray(lens, np.int32)
        self.mean = np.asarray(mean, np.int64)
        self.LC, self.BS, self.HKV = int(lc), int(bs), int(hkv)
        L = self.cls.shape[0]
        self.L = L
        self.rev = np.zeros_like(self.lens)
        self.lut = np.zeros((L, 2, NT, 1 << self.LC), np.int16)
        for l in range(L):
            for f in range(2):
                for t in range(NT):
                    ln = self.lens[l, f, t]
                    assert ln.min() >= 1 and ln.max() <= self.LC and (2.0 ** -ln.astype(float)).sum() <= 1 + 1e-9
                    rv = canonical_rev(ln)
                    self.rev[l, f, t] = rv
                    for s in range(NSYM):
                        self.lut[l, f, t, int(rv[s])::1 << int(ln[s])] = s | (int(ln[s]) << 8)
        assert (self.lens[:, :, ESC] == 4).all()
        assert (self.mean >= hdr_bytes(hkv, bs)).all()

    @staticmethod
    def load(path: str) -> "PackTables":
        z = np.load(path)
        return PackTables(z["cls"], z["lens"], z["mean"], int(z["LC"]), int(z["BS"]), int(z["HKV"]))

    def save(self, path: str) -> None:
        np.savez(path, cls=self.cls, lens=self.lens, mean=self.mean, LC=self.LC, BS=self.BS, HKV=self.HKV)

    def digest(self) -> str:
        """Identity of the code tables (the shelf fingerprint): the mean is sizing only."""
        h = hashlib.sha256()
        for a in (self.cls, self.lens, np.array([self.LC, self.BS, self.HKV])):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]


def layer_block_bytes(t: "PackTables") -> np.ndarray:
    """Pool bytes budgeted per block and layer: mean x (1 + margin) + half a page (internal fragmentation)."""
    return (t.mean * (1.0 + margin()) + page_bytes() / 2).astype(np.int64)


def block_bytes(path: str | None = None) -> int:
    """Host bytes per pool block over all sparse layers (what host_pool_blocks divides the budget by)."""
    return int(layer_block_bytes(PackTables.load(path or tables_path())).sum())


# ------------------------------------------------------------------------------------------------ CPU reference
def ref_symbols(half_rows: np.ndarray) -> np.ndarray:
    """[..., 136] int8 half rows -> [..., 256] symbols 0..14 (channel order)."""
    b = half_rows[..., :128].view(np.uint8).astype(np.int16)
    lo = b & 15
    lo = np.where(lo > 7, lo - 16, lo)
    hi = b >> 4
    hi = np.where(hi > 7, hi - 16, hi)
    return (np.concatenate([lo, hi], -1) + 7).astype(np.int64)


def ref_encode_block_layer(rows: np.ndarray, tab: PackTables, l: int):
    """rows [HKV, BS, 272] int8 (one block of one layer) -> (block-layer byte string, True). Same bytes as the GPU."""
    HKV, BS = rows.shape[:2]
    NSEG, HDR = 2 * HKV, hdr_bytes(HKV, BS)
    recs = []
    for h in range(HKV):
        for f in range(2):
            half = rows[h, :, f * 136:(f + 1) * 136]
            sym = ref_symbols(half)
            cl = tab.cls[l, f, h].astype(np.int64)
            ln = tab.lens[l, f][cl[None, :], sym]
            na = (ln[:, :128].sum(1) + 7) // 8
            nb = (ln[:, 128:].sum(1) + 7) // 8
            rec = 8 + na + nb
            rec += rec & 1
            recs.append((half, sym, rec, rec > HALF))
    total = HDR + sum(int(np.where(e, ESCREC, r).sum()) for _, _, r, e in recs)
    fits, esc_all = True, False
    out = np.zeros(total, np.uint8)
    pos = HDR
    for seg, (half, sym, rec, esc) in enumerate(recs):
        f, h = seg % 2, seg // 2
        esc = esc | esc_all
        rec = np.where(esc, ESCREC, rec)
        out[4 * seg:4 * seg + 4] = np.array([pos], np.int32).view(np.uint8)
        offs = np.concatenate([[0], np.cumsum(rec)]) // 2
        o = 4 * NSEG + 2 * seg * (BS + 1)
        out[o:o + 2 * (BS + 1)] = offs.astype(np.uint16).view(np.uint8)
        for t in range(BS):
            r = int(rec[t])
            sc = half[t, 128:136].copy().view(np.uint8).copy()
            tabid = np.full(256, ESC) if esc[t] else tab.cls[l, f, h].astype(np.int64)
            def bits(ch):
                bl = []
                for c in ch:
                    s = int(sym[t, c]); tt = int(tabid[c])
                    L_ = int(tab.lens[l, f, tt, s]); rv = int(tab.rev[l, f, tt, s])
                    bl += [(rv >> k) & 1 for k in range(L_)]
                return np.packbits(np.array(bl + [0] * (-len(bl) % 8), np.uint8), bitorder="little")
            a, b = bits(range(128)), bits(range(128, 256))
            rr = out[pos:pos + r]
            rr[:8] = sc
            rr[8:8 + len(a)] = a
            rr[r - len(b):r] = b[::-1]
            pos += r
    return out, fits


def ref_decode_record(buf: np.ndarray, start: int, ln: int, tab: PackTables, l: int, f: int, h: int) -> np.ndarray:
    """-> the original 136 B half row (int8)."""
    sc = buf[start:start + 8].copy()
    esc = ln == ESCREC
    q = np.zeros(256, np.int64)
    for s in range(2):
        p = start + 8 if s == 0 else start + ln - 1
        acc, nb = 0, 0
        for j in range(128):
            c = j + 128 * s
            while nb < tab.LC:
                acc |= int(buf[p]) << nb
                nb += 8
                p += 1 if s == 0 else -1
            t = ESC if esc else int(tab.cls[l, f, h, c])
            e = int(tab.lut[l, f, t, acc & ((1 << tab.LC) - 1)])
            q[c] = (e & 255) - 7
            acc >>= e >> 8
            nb -= e >> 8
    out = np.zeros(136, np.uint8)
    out[:128] = ((q[128:] * 16 + (q[:128] & 15)) & 255).astype(np.uint8)
    out[128:] = sc
    return out.view(np.int8)


# ------------------------------------------------------------------------------------------------ Triton kernels
if triton is not None:

    @triton.jit
    def _pk_codes8(rowp, m, R: tl.constexpr):
        """[R] pointers to pthfa int8 half rows (256 int8 + fp32 scale) -> int4 symbols (lo dims 0..127, hi 128..255),
        exactly tier._q4_half's requantisation (q4 = rint(q8 * 7 / max(amax_64, 1)), clamped to -7..7) plus 7."""
        c = tl.arange(0, 128)
        lo = tl.load(rowp[:, None] + c[None, :], mask=m[:, None], other=0).to(tl.float32)
        hi = tl.load(rowp[:, None] + 128 + c[None, :], mask=m[:, None], other=0).to(tl.float32)
        lo3 = tl.reshape(lo, [R, 2, 64])
        hi3 = tl.reshape(hi, [R, 2, 64])
        alo = tl.maximum(tl.max(tl.abs(lo3), 2), 1.0)
        ahi = tl.maximum(tl.max(tl.abs(hi3), 2), 1.0)
        qlo = tl.minimum(tl.maximum(libdevice.rint(lo3 * 7.0 / alo[:, :, None]), -7.0), 7.0)
        qhi = tl.minimum(tl.maximum(libdevice.rint(hi3 * 7.0 / ahi[:, :, None]), -7.0), 7.0)
        return tl.reshape(qlo, [R, 128]).to(tl.int32) + 7, tl.reshape(qhi, [R, 128]).to(tl.int32) + 7

    @triton.jit
    def _pk_size8_kernel(kv_ptr, K_SB, K_SH, K_ST, gid_ptr, nblk, cls_ptr, lens_ptr, size_ptr, tot_ptr,
                         HKV: tl.constexpr, BS: tl.constexpr, R: tl.constexpr, NP: tl.constexpr):
        """size[i, seg, t] = record bytes (negative = escape) of GPU cache block gid[i] (pthfa int8, one layer)."""
        NSEG: tl.constexpr = 2 * HKV
        NCH: tl.constexpr = (BS + R - 1) // R
        r = tl.arange(0, R)
        c = tl.arange(0, 128)
        for w in range(tl.program_id(0), nblk * NSEG * NCH, NP):
            i = w // (NSEG * NCH)
            seg = (w // NCH) % NSEG
            t = (w % NCH) * R + r
            m = t < BS
            h = seg // 2
            f = seg % 2
            g = tl.load(gid_ptr + i).to(tl.int64)
            rowp = kv_ptr + g * K_SB + h * K_SH + t.to(tl.int64) * K_ST + f * 260
            slo, shi = _pk_codes8(rowp, m, R)
            clo = tl.load(cls_ptr + (f * HKV + h) * 256 + c).to(tl.int32)
            chi = tl.load(cls_ptr + (f * HKV + h) * 256 + 128 + c).to(tl.int32)
            la = tl.load(lens_ptr + (f * 17 + clo[None, :]) * 15 + slo)
            lb = tl.load(lens_ptr + (f * 17 + chi[None, :]) * 15 + shi)
            rec = 8 + (tl.sum(la, 1) + 7) // 8 + (tl.sum(lb, 1) + 7) // 8
            rec = rec + (rec & 1)
            rec = tl.where(rec > 136, -138, rec)
            tl.store(size_ptr + (i * NSEG + seg) * BS + t, rec, mask=m)
            tl.atomic_add(tot_ptr + i, tl.sum(tl.where(m, tl.abs(rec), 0), 0))

    @triton.jit
    def _pk_place_kernel(size_ptr, hb_ptr, pt_ptr, host_ptr, roff_ptr,
                         HKV: tl.constexpr, BS: tl.constexpr, BSP: tl.constexpr, HDR: tl.constexpr,
                         PAGE: tl.constexpr, MAXPG: tl.constexpr):
        """One program per block: header (segment bases, offsets) into page 0 of the block-layer, virtual record
        offsets into roff [nblk, NSEG, BS] (int64)."""
        NSEG: tl.constexpr = 2 * HKV
        i = tl.program_id(0)
        hb = tl.load(hb_ptr + i).to(tl.int64)
        sg = tl.arange(0, NSEG)[:, None]
        t = tl.arange(0, BSP)[None, :]
        m = (t < BS) & (sg >= 0)
        rec = tl.abs(tl.load(size_ptr + (i * NSEG + sg) * BS + t, mask=m, other=0))
        segtot = tl.sum(rec, 1)
        segbase = HDR + tl.cumsum(segtot, 0) - segtot
        cum = tl.cumsum(rec, 1) - rec
        s1 = tl.arange(0, NSEG)
        vb = 4 * s1                                                          # header bytes (virtual), page-mapped
        pb = tl.load(pt_ptr + hb * MAXPG + vb // PAGE).to(tl.int64) * PAGE + vb % PAGE
        tl.store((host_ptr + pb).to(tl.pointer_type(tl.int32)), segbase.to(tl.int32))
        vo = 4 * NSEG + 2 * (sg * (BS + 1) + t)
        po = tl.load(pt_ptr + hb * MAXPG + vo // PAGE, mask=m, other=0).to(tl.int64) * PAGE + vo % PAGE
        tl.store((host_ptr + po).to(tl.pointer_type(tl.int16)), (cum // 2).to(tl.int16), mask=m)
        ve = 4 * NSEG + 2 * (sg * (BS + 1) + BS) + t * 0
        me = (t == 0) & (sg >= 0)
        pe = tl.load(pt_ptr + hb * MAXPG + ve // PAGE, mask=me, other=0).to(tl.int64) * PAGE + ve % PAGE
        tl.store((host_ptr + pe).to(tl.pointer_type(tl.int16)), (segtot[:, None] // 2 + t * 0).to(tl.int16), mask=me)
        tl.store(roff_ptr + (i * NSEG + sg) * BS + t, (segbase[:, None] + cum).to(tl.int64), mask=m)

    @triton.jit
    def _pk_enc_kernel(src_ptr, S_SB, S_SH, S_ST, nblk, hb_ptr, cls_ptr, lens_ptr, rev_ptr, size_ptr, roff_ptr,
                       pt_ptr, host_ptr, scr_ptr, HKV: tl.constexpr, BS: tl.constexpr, R: tl.constexpr,
                       PAGE: tl.constexpr, MAXPG: tl.constexpr, NP: tl.constexpr):
        """Write the records (scales + stream A forward + stream B backward) of raw int4 rows src [nblk, HKV, BS, 272]
        (device) at their virtual offsets roff, through the page table."""
        NSEG: tl.constexpr = 2 * HKV
        NCH: tl.constexpr = (BS + R - 1) // R
        r = tl.arange(0, R)
        srow = (tl.program_id(0).to(tl.int64) * R + r.to(tl.int64)) * 512   # [R]: A at +0, B at +256
        e32 = tl.arange(0, 32)
        for w in range(tl.program_id(0), nblk * NSEG * NCH, NP):
            i = w // (NSEG * NCH)
            seg = (w // NCH) % NSEG
            t = (w % NCH) * R + r
            m = t < BS
            h = seg // 2
            f = seg % 2
            hb = tl.load(hb_ptr + i).to(tl.int64)
            src = src_ptr + i.to(tl.int64) * S_SB + h * S_SH + t.to(tl.int64) * S_ST + f * 136
            sz = tl.load(size_ptr + (i * NSEG + seg) * BS + t, mask=m, other=8)
            roff = tl.load(roff_ptr + (i * NSEG + seg) * BS + t, mask=m, other=0)
            esc = sz < 0
            rec = tl.abs(sz)
            bufa = tl.zeros([R], tl.int64)
            bufb = tl.zeros([R], tl.int64)
            na = tl.zeros([R], tl.int32)
            nb = tl.zeros([R], tl.int32)
            wa = srow
            wb = srow + 256
            ta = tl.zeros([R], tl.int32)
            tb = tl.zeros([R], tl.int32)
            for j in range(128):
                xb = tl.load(src + j, mask=m, other=0).to(tl.int32)
                sa = ((xb << 28) >> 28) + 7
                sb = (xb >> 4) + 7
                ca = tl.where(esc, 16, tl.load(cls_ptr + (f * HKV + h) * 256 + j).to(tl.int32))
                cb = tl.where(esc, 16, tl.load(cls_ptr + (f * HKV + h) * 256 + 128 + j).to(tl.int32))
                la = tl.load(lens_ptr + (f * 17 + ca) * 15 + sa)
                lb = tl.load(lens_ptr + (f * 17 + cb) * 15 + sb)
                ra = tl.load(rev_ptr + (f * 17 + ca) * 15 + sa).to(tl.int64)
                rb = tl.load(rev_ptr + (f * 17 + cb) * 15 + sb).to(tl.int64)
                bufa = bufa | (ra << na.to(tl.int64))
                bufb = bufb | (rb << nb.to(tl.int64))
                na += la
                nb += lb
                ta += la
                tb += lb
                fa = na >= 32
                fb = nb >= 32
                tl.store((scr_ptr + wa).to(tl.pointer_type(tl.int32)), (bufa & 0xFFFFFFFF).to(tl.int32), mask=fa)
                tl.store((scr_ptr + wb).to(tl.pointer_type(tl.int32)), (bufb & 0xFFFFFFFF).to(tl.int32), mask=fb)
                bufa = tl.where(fa, bufa >> 32, bufa)
                bufb = tl.where(fb, bufb >> 32, bufb)
                na = tl.where(fa, na - 32, na)
                nb = tl.where(fb, nb - 32, nb)
                wa = tl.where(fa, wa + 4, wa)
                wb = tl.where(fb, wb + 4, wb)
            tl.store((scr_ptr + wa).to(tl.pointer_type(tl.int32)), (bufa & 0xFFFFFFFF).to(tl.int32))
            tl.store((scr_ptr + wb).to(tl.pointer_type(tl.int32)), (bufb & 0xFFFFFFFF).to(tl.int32))
            tl.debug_barrier()
            nA = (ta + 7) // 8
            nB = (tb + 7) // 8
            for ec in tl.static_range(0, 160, 32):                          # record bytes in 32-wide pieces (no spills)
                ee = ec + e32
                sc = tl.load(src[:, None] + 128 + tl.minimum(ee[None, :], 7), mask=m[:, None], other=0).to(tl.int32) & 255
                ea = ee[None, :] - 8
                va = tl.load(scr_ptr + srow[:, None] + tl.minimum(tl.maximum(ea, 0), 255)).to(tl.int32) & 255
                eb = rec[:, None] - 1 - ee[None, :]
                vb = tl.load(scr_ptr + srow[:, None] + 256 + tl.minimum(tl.maximum(eb, 0), 255)).to(tl.int32) & 255
                v = tl.where(ee[None, :] < 8, sc, tl.where(ea < nA[:, None], va, tl.where(eb < nB[:, None], vb, 0)))
                wm = m[:, None] & (ee[None, :] < rec[:, None])
                vo = roff[:, None] + ee[None, :]                            # virtual byte offsets
                pg = tl.load(pt_ptr + hb * MAXPG + vo // PAGE, mask=wm, other=0).to(tl.int64)
                tl.store(host_ptr + pg * PAGE + vo % PAGE, v.to(tl.uint8), mask=wm)
            tl.debug_barrier()

    @triton.jit
    def _pk_decode(host_ptr, start0, base1, lim, ln, act, f, h, s, dstp, srow, cls_ptr, lut_ptr,
                   HKV: tl.constexpr, LC: tl.constexpr, MODE: tl.constexpr):
        """Lanes = (record, stream s). Record bytes [0, lim) at host+start0, [lim, ln) at host+base1 (page break).
        Each lane stages 128 B of its record into the record's scratch row (144 B at srow), then decodes its stream
        into dstp (MODE 1: the 260 B pthfa int8 half row; MODE 0, tests: 256 codes + 4 raw scale words)."""
        e = tl.arange(0, 128)
        v = s[:, None] * 128 + e[None, :]
        addr = tl.where(v < lim[:, None], start0[:, None] + v, base1[:, None] + (v - lim[:, None]))
        x = tl.load(host_ptr + addr, mask=act[:, None] & (v < ln[:, None]), other=0)
        tl.store(srow[:, None] + v, x, mask=v < 144)
        tl.debug_barrier()
        sp = srow.to(tl.pointer_type(tl.int16))
        b0 = tl.load(sp + 0).to(tl.int32) & 0xFFFF
        b1 = tl.load(sp + 1).to(tl.int32) & 0xFFFF
        b2 = tl.load(sp + 2).to(tl.int32) & 0xFFFF
        b3 = tl.load(sp + 3).to(tl.int32) & 0xFFFF
        esc = ln == 138
        if MODE == 1:
            s0 = b0.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
            s1 = b1.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
            s2 = b2.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
            s3 = b3.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
            smax = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
            s8 = tl.where(smax > 0, smax * 7.0 / 127.0, 1.0)
            ga = tl.where(s == 0, s0 / s8, s2 / s8)
            gb = tl.where(s == 0, s1 / s8, s3 / s8)
        fwd = s == 0
        p = tl.where(fwd, srow + 8, srow + ln)
        step = tl.where(fwd, 1, -1)
        d0 = tl.where(fwd, 0, -1)
        buf = tl.zeros(ln.shape, tl.int64)
        nb = tl.zeros(ln.shape, tl.int32)
        cb = cls_ptr + (f * HKV + h) * 256 + s * 128
        lb = lut_ptr + f * (17 << LC)
        MASK: tl.constexpr = (1 << LC) - 1
        for jj in range(32):
            w = tl.zeros(ln.shape, tl.int32)
            for k in tl.static_range(4):
                j = jj * 4 + k
                need = nb < LC
                q0 = tl.load(p + d0, mask=need & act, other=0).to(tl.int64) & 255
                q1 = tl.load(p + d0 + step, mask=need & act, other=0).to(tl.int64) & 255
                q2 = tl.load(p + d0 + 2 * step, mask=need & act, other=0).to(tl.int64) & 255
                q3 = tl.load(p + d0 + 3 * step, mask=need & act, other=0).to(tl.int64) & 255
                vv = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
                buf = tl.where(need, buf | (vv << nb.to(tl.int64)), buf)
                nb = tl.where(need, nb + 32, nb)
                p = tl.where(need, p + 4 * step, p)
                c = tl.where(esc, 16, tl.load(cb + j).to(tl.int32))
                ent = tl.load(lb + (c << LC) + (buf & MASK).to(tl.int32)).to(tl.int32) & 0xFFFF
                ll = ent >> 8
                buf = buf >> ll.to(tl.int64)
                nb = nb - ll
                q = (ent & 255) - 7
                if MODE == 1:
                    g = tl.where(jj < 16, ga, gb)
                    a = tl.minimum(tl.maximum(libdevice.rint(q.to(tl.float32) * g), -127.0), 127.0).to(tl.int32)
                    w = w | ((a & 255) << (8 * k))
                else:
                    w = w | ((q & 255) << (8 * k))
            tl.store((dstp + s * 128 + jj * 4).to(tl.pointer_type(tl.int32)), w, mask=act)
        if MODE == 1:
            tl.store((dstp + 256).to(tl.pointer_type(tl.float32)), s8, mask=act & fwd)
        else:
            op = (dstp + 256).to(tl.pointer_type(tl.int16))
            tl.store(op + 0, b0.to(tl.int16), mask=act & fwd)
            tl.store(op + 1, b1.to(tl.int16), mask=act & fwd)
            tl.store(op + 2, b2.to(tl.int16), mask=act & fwd)
            tl.store(op + 3, b3.to(tl.int16), mask=act & fwd)
        tl.debug_barrier()

    @triton.jit
    def _pk_rec_addr(host_ptr, pt_ptr, hb, t, seg, m, HKV: tl.constexpr, BS: tl.constexpr, PAGE: tl.constexpr,
                     MAXPG: tl.constexpr):
        """Record (hb, t, seg) of a layer: (start0, base1, lim, len) for _pk_decode (int64 byte offsets from host)."""
        NSEG: tl.constexpr = 2 * HKV
        vb = 4 * seg
        pb = tl.load(pt_ptr + hb * MAXPG + vb // PAGE, mask=m, other=0).to(tl.int64) * PAGE + vb % PAGE
        sb = tl.load((host_ptr + pb).to(tl.pointer_type(tl.int32)), mask=m, other=0).to(tl.int64)
        vo = 4 * NSEG + 2 * (seg * (BS + 1) + t)                            # o0 and o1 never straddle (even, PAGE even)
        po = tl.load(pt_ptr + hb * MAXPG + vo // PAGE, mask=m, other=0).to(tl.int64) * PAGE + vo % PAGE
        vo1 = vo + 2
        po1 = tl.load(pt_ptr + hb * MAXPG + vo1 // PAGE, mask=m, other=0).to(tl.int64) * PAGE + vo1 % PAGE
        o0 = tl.load((host_ptr + po).to(tl.pointer_type(tl.int16)), mask=m, other=0).to(tl.int64) & 0xFFFF
        o1 = tl.load((host_ptr + po1).to(tl.pointer_type(tl.int16)), mask=m, other=0).to(tl.int64) & 0xFFFF
        vs = sb + 2 * o0
        k0 = vs // PAGE
        in0 = vs - k0 * PAGE
        b0 = tl.load(pt_ptr + hb * MAXPG + k0, mask=m, other=0).to(tl.int64) * PAGE
        b1 = tl.load(pt_ptr + hb * MAXPG + k0 + 1, mask=m & (k0 + 1 < MAXPG), other=0).to(tl.int64) * PAGE
        return b0 + in0, b1, PAGE - in0, 2 * (o1 - o0)

    @triton.jit
    def _pk_fill_kernel(nvalid_ptr, code_ptr, src_ptr, rank_ptr, victim_ptr, base_ptr, nvict_ptr, slot_ptr,
                        host_ptr, pt_ptr, hot_ptr, stg_ptr, ST_SB, ST_SH, ST_ST, sbt_ptr,
                        C, NBS, nreq, HH, KVS, cls_ptr, lut_ptr, scr_ptr,
                        HKV: tl.constexpr, BS: tl.constexpr, W: tl.constexpr, JB: tl.constexpr, LC: tl.constexpr,
                        PAGE: tl.constexpr, MAXPG: tl.constexpr, GLOBAL: tl.constexpr, NP: tl.constexpr):
        """Packed version of tier._tier_fill4_g_kernel (GLOBAL) / _tier_fill4_kernel: every host miss (code >= 3) of
        the selection is decoded into its victim hot row or its staging row (same destination rule)."""
        NL: tl.constexpr = JB * HKV * 4
        lane = tl.arange(0, NL)
        s = lane % 2
        f = (lane // 2) % 2
        h = (lane // 4) % HKV
        jc = lane // (4 * HKV)
        srow = scr_ptr + (tl.program_id(0).to(tl.int64) * (NL // 2) + (lane // 2).to(tl.int64)) * 144
        NJB = (C + JB - 1) // JB
        for wk in range(tl.program_id(0), nreq * NJB, NP):
            r = wk // NJB
            j = (wk % NJB) * JB + jc
            n = tl.load(nvalid_ptr + r)
            mj = j < n
            code = tl.load(code_ptr + r * C + j, mask=mj, other=0).to(tl.int32)
            act = mj & (code >= 3)
            if tl.sum(act.to(tl.int32), 0) > 0:
                sv = tl.load(src_ptr + r * C + j, mask=act, other=0).to(tl.int64)
                hb = sv // BS
                t = sv - hb * BS
                st0, bs1, lim, ln = _pk_rec_addr(host_ptr, pt_ptr, hb, t, h * 2 + f, act, HKV, BS, PAGE, MAXPG)
                rk = tl.load(rank_ptr + r * C + j, mask=act, other=0)
                dblk = tl.load(sbt_ptr + r * NBS + j // BS, mask=act, other=0).to(tl.int64)
                dstg = stg_ptr + dblk * ST_SB + h * ST_SH + (j % BS) * ST_ST + f * 260
                if GLOBAL:
                    nv = tl.load(nvict_ptr)
                    g = tl.load(base_ptr + r) + rk
                    put = (code == 3) & (g < nv)
                    v = tl.load(victim_ptr + g, mask=act & put, other=0).to(tl.int64)
                    dstp = tl.where(put, hot_ptr + v * (HKV * W) + h * W + f * 260, dstg)
                else:
                    sl = tl.load(slot_ptr + r).to(tl.int64)
                    put = sl < KVS
                    v = tl.load(victim_ptr + r * C + rk, mask=act & put, other=0).to(tl.int64)
                    dstp = tl.where(put, hot_ptr + (sl * HH + v) * (HKV * W) + h * W + f * 260, dstg)
                _pk_decode(host_ptr, st0, bs1, lim, ln, act, f, h, s, dstp, srow, cls_ptr, lut_ptr, HKV, LC, 1)

    @triton.jit
    def _pk_blocks_kernel(dst_ptr, D_SB, D_SH, D_ST, dst_ids_ptr, src_ids_ptr, n, host_ptr, pt_ptr,
                          cls_ptr, lut_ptr, scr_ptr,
                          HKV: tl.constexpr, BS: tl.constexpr, RT: tl.constexpr, LC: tl.constexpr,
                          PAGE: tl.constexpr, MAXPG: tl.constexpr, MODE: tl.constexpr, HW: tl.constexpr,
                          NP: tl.constexpr):
        """dst[dst_ids[i]] (pthfa int8 blocks [Hkv, BS, 520]) = packed host block src_ids[i] of this layer (UVA).
        MODE 0 (tests): 264 B code rows per half."""
        NSEG: tl.constexpr = 2 * HKV
        NCH: tl.constexpr = (BS + RT - 1) // RT
        lane = tl.arange(0, 2 * RT)
        s = lane % 2
        rr = lane // 2
        srow = scr_ptr + (tl.program_id(0).to(tl.int64) * RT + rr.to(tl.int64)) * 144
        for wk in range(tl.program_id(0), n * NSEG * NCH, NP):
            i = wk // (NSEG * NCH)
            seg = (wk // NCH) % NSEG
            t = (wk % NCH) * RT + rr
            act = t < BS
            hb = tl.load(src_ids_ptr + i).to(tl.int64) + rr * 0
            db = tl.load(dst_ids_ptr + i).to(tl.int64)
            st0, bs1, lim, ln = _pk_rec_addr(host_ptr, pt_ptr, hb, t, seg + rr * 0, act, HKV, BS, PAGE, MAXPG)
            h = seg // 2
            f = seg % 2
            dstp = dst_ptr + db * D_SB + h * D_SH + t.to(tl.int64) * D_ST + f * HW
            _pk_decode(host_ptr, st0, bs1, lim, ln, act, f + rr * 0, h + rr * 0, s, dstp, srow, cls_ptr, lut_ptr,
                       HKV, LC, MODE)


if triton is not None:

    @triton.jit
    def _pk_land_kernel(host_ptr, pt_ptr, npg_ptr, hb_ptr, li_ptr, n, land_ptr, PAGE: tl.constexpr,
                        MAXPG: tl.constexpr, NP: tl.constexpr):
        """S5 prefetch of packed blocks: the pages of host block hb_ids[i] (this layer) -> landing slot li[i] (pages
        contiguous, slot = MAXPG pages). UVA reads on a side stream with few programs (overlaps the compute stream)."""
        W4: tl.constexpr = PAGE // 4
        c = tl.arange(0, 1024)
        for w in range(tl.program_id(0), n * MAXPG, NP):
            i = w // MAXPG
            k = w % MAXPG
            hb = tl.load(hb_ptr + i).to(tl.int64)
            if k < tl.load(npg_ptr + hb):
                src = (host_ptr + tl.load(pt_ptr + hb * MAXPG + k).to(tl.int64) * PAGE).to(tl.pointer_type(tl.int32))
                dst = (land_ptr + (tl.load(li_ptr + i).to(tl.int64) * MAXPG + k) * PAGE).to(tl.pointer_type(tl.int32))
                for o in tl.static_range(0, W4, 1024):
                    tl.store(dst + o + c, tl.load(src + o + c))


# ------------------------------------------------------------------------------------------------ runtime object
class PackedHostMirror:
    """Replaces tier.HostKVMirror when SPARSE_TIER_HOST_PACK=1. host[l] / dev[l]: layer l's pinned page pool and
    its UVA view; pt [L, HB, MAXPG] int32 page table (device); pages / nbytes: the CPU copy of every block-layer's
    pages and byte length (the allocator lives on the CPU, thread-safe: the shelf reader threads restore into it)."""

    def __init__(self, num_layers: int, num_host_blocks: int, hkv: int, bs: int, tables: PackTables, device="cuda",
                 pinned: bool = True):
        import threading
        assert tables.L == num_layers and tables.BS == bs and tables.HKV == hkv, (tables.L, tables.BS, tables.HKV)
        self.L, self.HB, self.hkv, self.bs = num_layers, num_host_blocks, hkv, bs
        self.t = tables
        self.P = page_bytes()
        self.HDR = hdr_bytes(hkv, bs)
        self.MAXPG = -(-ovf_bytes(hkv, bs) // self.P)
        assert self.P % 16 == 0
        per = layer_block_bytes(tables)
        self.NP = [int(-(-self.HB * int(per[l]) // self.P)) + 2 * self.MAXPG for l in range(self.L)]
        if pinned:
            from sparsekv.tier import alloc_pinned, uva_view
            self.host = [alloc_pinned((self.NP[l] * self.P,), torch.uint8) for l in range(self.L)]
            self.dev = [uva_view(h) for h in self.host]
        else:  # CPU tests (TRITON_INTERPRET): plain tensors
            self.host = [torch.zeros(self.NP[l] * self.P, dtype=torch.uint8) for l in range(self.L)]
            self.dev = self.host
        d = device
        self.pt = torch.zeros((self.L, self.HB, self.MAXPG), dtype=torch.int32, device=d)
        self.npg = torch.zeros((self.L, self.HB), dtype=torch.int32, device=d)   # pages per block-layer (S5 landing)
        self.pt_land = None
        self._pending: dict = {}            # shelf restores in flight: hb -> (CPU buffers, page lists)
        self.pages = [[None] * self.HB for _ in range(self.L)]
        self.nbytes_bl = np.zeros((self.L, self.HB), np.int64)
        # the last 2*MAXPG pages of every layer: a NULL block (valid encoding of all-zero rows; a block-layer that could
        # not get pages points here) and a TRASH block (encode target of such a block-layer, never read)
        self.null_pg = [list(range(self.NP[l] - 2 * self.MAXPG, self.NP[l] - self.MAXPG)) for l in range(self.L)]
        self.trash_pg = [list(range(self.NP[l] - self.MAXPG, self.NP[l])) for l in range(self.L)]
        self.free = [list(range(self.NP[l] - 2 * self.MAXPG - 1, -1, -1)) for l in range(self.L)]
        self.lock = threading.Lock()
        # page reservations (scheduler side, HostCache.alloc): a host block about to be written or restored holds
        # MAXPG pages per layer (the exact upper bound of a block-layer), so its write can never run out of pages
        self.resv: dict = {}                # hb -> set of layers still reserved
        self.resv_pg = [0] * self.L         # pages reserved per layer
        self.lru_pg = [0] * self.L          # pages held by unreferenced (LRU, evictable) host blocks, per layer
        self._lru_cnt: dict = {}            # hb -> pages per layer counted when it entered the LRU
        self.lost = np.zeros((self.L, self.HB), bool)
        # pages of overwritten block-layers wait until every GPU kernel enqueued before the overwrite is done (a
        # decode of the old content may still be in flight when a shelf reader thread would reuse the page)
        self.quarantine: list = []          # [(event or None, layer, pages)]
        self.cstream = None                 # the compute stream (seen by write_blocks)
        self.cls = torch.from_numpy(tables.cls).to(d)
        self.lens = torch.from_numpy(tables.lens).to(d)
        self.rev = torch.from_numpy(tables.rev.astype(np.int32)).to(d)
        self.lut = torch.from_numpy(tables.lut).to(d)
        self.LC = tables.LC
        CH = WRITE_CHUNK
        NSEG = 2 * hkv
        self._size = torch.empty((self.L * CH, NSEG, bs), dtype=torch.int32, device=d)
        self._tot = torch.zeros(self.L * CH, dtype=torch.int32, device=d)
        self._src4 = torch.empty((CH, hkv, bs, 272), dtype=torch.int8, device=d)
        self._roff = torch.empty((CH, NSEG, bs), dtype=torch.int64, device=d)
        self._ar = torch.arange(CH, dtype=torch.int32, device=d)
        self.enc_scr = torch.empty(P_ENC * 64 * 512, dtype=torch.uint8, device=d)
        self.dec_scr = torch.empty(P_DEC * 64 * SPAN, dtype=torch.uint8, device=d)
        self.stats = {"blocks_written": 0, "bytes_written": 0, "raw_bytes": 0, "restored": 0, "lost_block_layers": 0,
                      "resv_fail": 0}
        self._write_null()

    @property
    def nbytes(self) -> int:
        return sum(h.numel() for h in self.host)

    def pool_free_frac(self) -> float:
        q = [0] * self.L
        for _, l, pg in self.quarantine:
            q[l] += len(pg)
        return min((len(self.free[l]) + q[l] - self.resv_pg[l]) / self.NP[l] for l in range(self.L))

    # -------- allocator (CPU)
    def _reclaim(self, wait: bool = False) -> None:
        """Free quarantined pages whose event has passed (caller holds the lock); wait=True: wait for all."""
        keep = []
        for ev, l, pg in self.quarantine:
            if ev is None or ev.query() or wait:
                if wait and ev is not None:
                    ev.synchronize()
                self.free[l].extend(reversed(pg))
            else:
                keep.append((ev, l, pg))
        self.quarantine = keep

    def _write_null(self) -> None:
        """NULL block: every record an escape record of all-zero symbols (q = 0) with zero scales -> decodes to all-zero
        rows (scale 1.0). Header + records written straight into the NULL pages of every layer (CPU)."""
        NSEG, BS = 2 * self.hkv, self.bs
        hdr = np.zeros(self.HDR, np.uint8)
        segb = (self.HDR + np.arange(NSEG) * BS * ESCREC).astype(np.int32)
        hdr[:4 * NSEG] = segb.view(np.uint8)
        offs = (np.arange(BS + 1) * (ESCREC // 2)).astype(np.uint16)
        for seg in range(NSEG):
            o = 4 * NSEG + 2 * seg * (BS + 1)
            hdr[o:o + 2 * (BS + 1)] = offs.view(np.uint8)
        for l in range(self.L):
            body = np.zeros((NSEG, BS, ESCREC), np.uint8)
            for seg in range(NSEG):
                c = int(self.t.rev[l, seg % 2, ESC, 7])      # 4-bit flat code of symbol 7 (q = 0), LSB first
                byte = c | (c << 4)
                body[seg, :, 8:8 + 64] = byte
                body[seg, :, ESCREC - 64:ESCREC] = byte
            blob = np.concatenate([hdr, body.reshape(-1)])
            for k, p in enumerate(self.null_pg[l]):
                part = blob[k * self.P:(k + 1) * self.P]
                if len(part):
                    self.host[l][p * self.P:p * self.P + len(part)].copy_(torch.from_numpy(part.copy()))
        self.null_bytes = int(len(blob))

    def _avail(self, l: int, hb: int) -> int:
        """Pages block hb may take on layer l: free pages minus the other blocks' reservations."""
        own = self.MAXPG if (hb in self.resv and l in self.resv[hb]) else 0
        return len(self.free[l]) - (self.resv_pg[l] - own)

    def _unreserve(self, l: int, hb: int) -> None:
        r = self.resv.get(hb)
        if r is not None and l in r:
            r.discard(l)
            self.resv_pg[l] -= self.MAXPG
            if not r:
                del self.resv[hb]

    def _assign(self, l: int, hb: int, nbytes: int, ev=None):
        """Give block hb of layer l exactly the pages for nbytes (caller holds the lock). Its old pages go to the
        quarantine until event ev (recorded on the compute stream before this call's writes) has passed. None if
        the pool cannot serve it (only possible for a block without a reservation): the caller treats it as lost."""
        self._release_layer(l, hb, ev)
        need = -(-int(nbytes) // self.P)
        if need > self._avail(l, hb):
            self._reclaim()
        if need > self._avail(l, hb):
            self._reclaim(wait=True)
        if need > self._avail(l, hb):
            self._unreserve(l, hb)
            return None
        pg = [self.free[l].pop() for _ in range(need)]
        self._unreserve(l, hb)
        self.pages[l][hb] = pg
        self.nbytes_bl[l, hb] = nbytes
        self.lost[l, hb] = False
        return pg

    def _release_layer(self, l: int, hb: int, ev=None) -> None:
        old = self.pages[l][hb]
        if old is not None and not self.lost[l, hb]:
            self.quarantine.append((ev, l, old))
        self.pages[l][hb] = None
        self.nbytes_bl[l, hb] = 0
        self.lost[l, hb] = False

    def _event(self):
        if self.cstream is None:
            return None
        ev = torch.cuda.Event()
        ev.record(self.cstream)
        return ev

    # -------- scheduler-side page accounting (HostCache hooks; the scheduler runs in the worker's process)
    def release_block(self, hb: int) -> None:
        """Host block hb's content is dead (reallocated or freed): its pages go to the quarantine, its reservation
        is dropped."""
        ev = self._event()
        with self.lock:
            for l in range(self.L):
                self._release_layer(l, hb, ev)
                self._unreserve(l, hb)

    def reserve(self, hb: int) -> bool:
        """Reserve MAXPG pages on every layer for host block hb (about to be written or restored). False if some
        layer cannot (the caller evicts an LRU block and retries, or gives up = host pool exhausted)."""
        with self.lock:
            if hb in self.resv and len(self.resv[hb]) == self.L:
                return True
            for attempt in range(2):
                if all(len(self.free[l]) - self.resv_pg[l] >= self.MAXPG for l in range(self.L)):
                    break
                self._reclaim(wait=attempt == 1)
            else:
                self.stats["resv_fail"] += 1
                return False
            r = self.resv.setdefault(hb, set())
            for l in range(self.L):
                if l not in r:
                    r.add(l)
                    self.resv_pg[l] += self.MAXPG
            return True

    def lru_note(self, hb: int, d: int) -> None:
        """HostCache: block hb entered (d = +1) or left (d = -1) the LRU of unreferenced cached blocks."""
        with self.lock:
            if d > 0:
                cnt = [len(self.pages[l][hb]) if self.pages[l][hb] is not None and not self.lost[l, hb] else 0
                       for l in range(self.L)]
                old = self._lru_cnt.pop(hb, None)
                if old is not None:
                    for l in range(self.L):
                        self.lru_pg[l] -= old[l]
                self._lru_cnt[hb] = cnt
            else:
                cnt = self._lru_cnt.pop(hb, None)
                if cnt is None:
                    return
            for l in range(self.L):
                self.lru_pg[l] += d * cnt[l]

    def avail_blocks(self) -> int:
        """Host blocks the page pool can still take at the calibrated mean size (free + quarantined + evictable LRU
        pages, minus reservations) -- the page side of the host-pool guard."""
        with self.lock:
            q = [0] * self.L
            for _, l, pg in self.quarantine:
                q[l] += len(pg)
            per = layer_block_bytes(self.t)
            return int(min((len(self.free[l]) + q[l] + self.lru_pg[l] - self.resv_pg[l]) * self.P // int(per[l])
                           for l in range(self.L)))

    def _upload_pt(self, rows, stream=None) -> None:
        """rows: [(l, hb, pages)] -> pt on the device (one H2D + one scatter)."""
        if not rows:
            return
        tab = np.zeros((len(rows), self.MAXPG), np.int32)
        li = np.array([r[0] for r in rows], np.int64)
        hi = np.array([r[1] for r in rows], np.int64)
        for k, (_, _, pg) in enumerate(rows):
            tab[k, :len(pg)] = pg
        dev = self.pt.device
        ctx = torch.cuda.stream(stream) if stream is not None else _nullctx()
        npg = np.array([len(r[2]) for r in rows], np.int32)
        with ctx:
            t = torch.from_numpy(tab).to(dev, non_blocking=False)
            lid, hid = torch.from_numpy(li).to(dev), torch.from_numpy(hi).to(dev)
            self.pt[lid, hid] = t
            self.npg[lid, hid] = torch.from_numpy(npg).to(dev)

    # -------- encode (GPU kv blocks -> packed host pages), eager
    def write_blocks(self, kvs_by_layer, layers, gids, hids, hids_list, chunk: int = 0) -> None:
        """Pack GPU cache blocks gids (int32 device) of the given layers into host blocks hids (device + python list).
        One device->host sync per chunk (the exact sizes for the page allocation)."""
        from sparsekv.tier import _quant4_blocks_kernel
        chunk = chunk or WRITE_CHUNK
        assert chunk <= WRITE_CHUNK
        n = gids.numel()
        HKV, BS = self.hkv, self.bs
        NSEG = 2 * HKV
        R = 64
        nl = len(layers)
        assert nl <= self.L
        for a in range(0, n, chunk):
            g, hb, hbl = gids[a:a + chunk], hids[a:a + chunk], hids_list[a:a + chunk]
            m = g.numel()
            nw = m * NSEG * triton.cdiv(BS, R)
            P = min(P_ENC, nw)
            tot_d = self._tot[:nl * m]
            tot_d.zero_()
            for k, l in enumerate(layers):
                kv = kvs_by_layer[l]
                _pk_size8_kernel[(P,)](kv, kv.stride(0), kv.stride(1), kv.stride(2), g, m, self.cls[l], self.lens[l],
                                       self._size[k * m:(k + 1) * m], tot_d[k * m:(k + 1) * m],
                                       HKV=HKV, BS=BS, R=R, NP=P, num_warps=4)
            tot = tot_d.cpu().numpy().astype(np.int64).reshape(nl, m) + self.HDR   # the one sync
            if torch.cuda.is_available():
                self.cstream = torch.cuda.current_stream(g.device)
                ev = torch.cuda.Event()
                ev.record(self.cstream)
            else:
                ev = None
            rows, lost = [], []
            with self.lock:
                self._reclaim()
                for k, l in enumerate(layers):
                    for i in range(m):
                        pg = self._assign(l, int(hbl[i]), int(tot[k, i]), ev)
                        if pg is None:  # no pages (unreserved write): encode into TRASH, then point at NULL
                            pg = self.trash_pg[l]
                            lost.append((l, int(hbl[i])))
                        rows.append((l, int(hbl[i]), pg))
            self._upload_pt(rows)
            ar = self._ar[:m]
            src4 = self._src4
            for k, l in enumerate(layers):
                kv = kvs_by_layer[l]
                _quant4_blocks_kernel[(m, HKV, triton.cdiv(BS, 16))](
                    kv, kv.stride(0), kv.stride(1), kv.stride(2), g,
                    src4, src4.stride(0), src4.stride(1), src4.stride(2), ar, BS=BS, TB=16, num_warps=4)
                sz = self._size[k * m:(k + 1) * m]
                _pk_place_kernel[(m,)](sz, hb, self.pt[l], self.dev[l], self._roff, HKV=HKV, BS=BS,
                                       BSP=triton.next_power_of_2(BS), HDR=self.HDR, PAGE=self.P, MAXPG=self.MAXPG,
                                       num_warps=8)
                _pk_enc_kernel[(P,)](src4, src4.stride(0), src4.stride(1), src4.stride(2), m, hb, self.cls[l],
                                     self.lens[l], self.rev[l], sz, self._roff, self.pt[l], self.dev[l], self.enc_scr,
                                     HKV=HKV, BS=BS, R=R, PAGE=self.P, MAXPG=self.MAXPG, NP=P, num_warps=4)
            if lost:
                with self.lock:
                    for l, h in lost:
                        self.pages[l][h] = self.null_pg[l]
                        self.nbytes_bl[l, h] = self.null_bytes
                        self.lost[l, h] = True
                self._upload_pt([(l, h, self.null_pg[l]) for l, h in lost])  # after the encode (same stream)
                self.stats["lost_block_layers"] += len(lost)
                warnings.warn(f"packkv: {len(lost)} block-layers found no pages and read as zero rows "
                              f"(host blocks {sorted({h for _, h in lost})[:8]}); the page reservation should prevent this")
            self.stats["blocks_written"] += m
            self.stats["bytes_written"] += int(tot.sum())
            self.stats["raw_bytes"] += nl * m * NSEG * BS * HALF

    # -------- decode
    def land_bytes_per_block(self) -> int:
        return self.MAXPG * self.P

    def land_blocks(self, l: int, hb_ids: torch.Tensor, land_ids: torch.Tensor, land: torch.Tensor, nprog: int = 48):
        """Copy the pages of host blocks hb_ids (layer l) into landing slots land_ids (caller's stream)."""
        n = hb_ids.numel()
        if n == 0:
            return
        _pk_land_kernel[(nprog,)](self.dev[l], self.pt[l], self.npg[l], hb_ids, land_ids, n, land,
                                  PAGE=self.P, MAXPG=self.MAXPG, NP=nprog, num_warps=4)

    def fill_blocks(self, l: int, dst: torch.Tensor, dst_ids: torch.Tensor, src_ids: torch.Tensor, mode: int = 1,
                    land: torch.Tensor | None = None):
        """dst[dst_ids[i]] = pthfa int8 rows of packed host block src_ids[i] (layer l); with land: of landing slot
        src_ids[i] (filled by land_blocks; identity page table)."""
        n = dst_ids.numel()
        if n == 0:
            return
        HKV, BS = self.hkv, self.bs
        RT = 32
        nw = n * 2 * HKV * triton.cdiv(BS, RT)
        P = min(P_DEC, nw)
        host, pt = self.dev[l], self.pt[l]
        if land is not None:
            nl = land.numel() // (self.MAXPG * self.P)
            if self.pt_land is None or self.pt_land.shape[0] < nl:
                self.pt_land = torch.arange(nl * self.MAXPG, dtype=torch.int32, device=dst.device).view(nl, self.MAXPG)
            host, pt = land, self.pt_land
        _pk_blocks_kernel[(P,)](dst, dst.stride(0), dst.stride(1), dst.stride(2), dst_ids, src_ids, n, host,
                                pt, self.cls[l], self.lut[l], self.dec_scr,
                                HKV=HKV, BS=BS, RT=RT, LC=self.LC, PAGE=self.P, MAXPG=self.MAXPG, MODE=mode,
                                HW=260 if mode == 1 else 264, NP=P, num_warps=4)

    def fill_misses(self, l: int, n_valid, scratch, hot_kv, staging_kv, staging_bt, C: int, nreq: int, req_slot=None,
                    hot_rows: int = 0, kv_slots: int = 1, glob: bool = True, jb: int = 4) -> None:
        HKV, BS = self.hkv, self.bs
        W = staging_kv.shape[-1]
        assert self.dec_scr.numel() >= P_DEC * (jb * HKV * 2) * SPAN
        P = max(1, min(P_DEC, nreq * triton.cdiv(C, jb)))
        _pk_fill_kernel[(P,)](
            n_valid, scratch.code, scratch.src, scratch.rank, scratch.victim,
            scratch.base if glob else scratch.code, scratch.nvict if glob else scratch.code,
            req_slot if req_slot is not None else n_valid,
            self.dev[l], self.pt[l], hot_kv, staging_kv,
            staging_kv.stride(0), staging_kv.stride(1), staging_kv.stride(2), staging_bt,
            C, staging_bt.stride(0), nreq, hot_rows, kv_slots, self.cls[l], self.lut[l], self.dec_scr,
            HKV=HKV, BS=BS, W=W, JB=jb, LC=self.LC, PAGE=self.P, MAXPG=self.MAXPG, GLOBAL=glob, NP=P, num_warps=4)

    # -------- shelf
    def block_meta(self, hb: int) -> dict | None:
        """Shelf header extras of block hb (per-layer byte lengths); None if a layer is lost (not shelvable)."""
        with self.lock:
            if self.lost[:, hb].any() or any(self.pages[l][hb] is None for l in range(self.L)):
                return None
            return {"pack_bytes": [int(self.nbytes_bl[l, hb]) for l in range(self.L)], "pack_page": self.P}

    def block_parts(self, hb: int) -> tuple[list[torch.Tensor], dict]:
        """One contiguous CPU tensor per layer (block hb's pages gathered, cut to the layer's length: a CPU copy, so
        the shelf file keeps one part per layer like the unpacked tier) + the per-layer byte lengths for the file
        header. The caller holds the block (no rewrite while it is read)."""
        parts, lens = [], []
        with self.lock:
            spans = []
            for l in range(self.L):
                pg, nb = self.pages[l][hb], int(self.nbytes_bl[l, hb])
                assert pg is not None, f"packkv: block {hb} layer {l} has no data"
                spans.append((l, list(pg), nb))
        for l, pg, nb in spans:
            out = torch.empty(nb, dtype=torch.uint8)
            for k, p in enumerate(pg):
                n = min(self.P, nb - k * self.P)
                out[k * self.P:k * self.P + n].copy_(self.host[l][p * self.P:p * self.P + n])
            parts.append(out)
            lens.append(nb)
        return parts, {"pack_bytes": lens, "pack_page": self.P}

    def restore_parts(self, hb: int, meta: dict | None, stream) -> list[torch.Tensor]:
        """Shelf restore of block hb, step 1: pages allocated from the header's sizes (page table uploaded on
        `stream`) and one CPU tensor per layer returned to read the file into; finish_restore(hb) scatters them into
        the pages after a good read (drop_restore(hb) after a bad one). [] = refuse (the reader falls back)."""
        if not meta or meta.get("pack_page") != self.P or len(meta.get("pack_bytes", ())) != self.L:
            return []
        if not all(0 < int(nb) <= ovf_bytes(self.hkv, self.bs) for nb in meta["pack_bytes"]):
            return []
        rows = []
        ev = None
        if self.cstream is not None:
            ev = torch.cuda.Event()
            ev.record(self.cstream)
        with self.lock:
            self._reclaim()
            for l, nb in enumerate(meta["pack_bytes"]):
                pg = self._assign(l, hb, int(nb), ev)
                if pg is None:  # no pages: give back what this restore took, the reader falls back to recompute
                    for l2 in range(self.L):
                        self._release_layer(l2, hb, ev)
                        self._unreserve(l2, hb)
                    return []
                rows.append((l, hb, pg))
            bufs = [torch.empty(int(nb), dtype=torch.uint8) for nb in meta["pack_bytes"]]
            self._pending[hb] = (bufs, [r[2] for r in rows])
        self._upload_pt(rows, stream)
        if stream is not None:
            stream.synchronize()
        return bufs

    def finish_restore(self, hb: int) -> None:
        with self.lock:
            bufs, pgs = self._pending.pop(hb)
        for l, (buf, pg) in enumerate(zip(bufs, pgs)):
            nb = buf.numel()
            for k, p in enumerate(pg):
                n = min(self.P, nb - k * self.P)
                self.host[l][p * self.P:p * self.P + n].copy_(buf[k * self.P:k * self.P + n])
        self.stats["restored"] += 1

    def drop_restore(self, hb: int) -> None:
        with self.lock:
            self._pending.pop(hb, None)

    def close(self):
        from sparsekv.tier import free_pinned
        self.dev = None
        for h in self.host:
            free_pinned(h)


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
