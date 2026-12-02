# SPDX-License-Identifier: Apache-2.0
"""KVSHRINK-SUMMARY: one summary row per unpicked 864-block in sparse decode (SPARSE_SUMMARY=1).

For every eligible block b of a sparse decode request (1 <= b, (b+1)*BS <= seq_len - WIN) the tokens of b that the
selection did NOT pick are represented by one pseudo-row:
    k_b = mean of the unpicked keys, v_b = mean of their values, m_b = their count,
    logit = q . k_b * scale + log(m_b) + 0.5 * scale^2 * sum_d q_d^2 var_d(unpicked keys)
(the second-order term of log mean exp(q.k*scale) over the block; CPU study on real 196-240K dumps: -35..-60 % attention
error vs the engine's own picks, kvshrink RESULTS.md). The attention output of pthfa over the staged rows is merged
with these rows by their log-sum-exp, which is recomputed here over the same staged int8 rows (pthfa does not export
it). Nothing in pthfa changes.

Data: per host block, per sparse layer, per KV head: mean K, mean V, mean K^2 (fp16, [HB, Hkv, 3, D]) written when the
block is mirrored (block_stats). Per decode step: sums of the picked rows per block (atomics into a fp32 workspace,
pick_sums), then summ_merge, which also zeroes the workspace entries it read. All kernels are CUDA-graph safe.
"""
from __future__ import annotations
import os  # KVSHRINK-FAST

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None


# ------------------------------------------------------------------------------------------------ torch references
def _deq(rows):
    """[..., 520] int8 pthfa rows -> K, V float32 [..., 256]."""
    k = rows[..., :256].float() * rows[..., 256:260].contiguous().view(torch.float32)
    v = rows[..., 260:516].float() * rows[..., 516:520].contiguous().view(torch.float32)
    return k, v


def block_stats_ref(kv_block):
    """kv_block [Hkv, BS, 520] int8 -> [Hkv, 3, 256] float (mean K, mean V, mean K^2)."""
    k, v = _deq(kv_block)
    return torch.stack([k.mean(1), v.mean(1), (k * k).mean(1)], 1)


def summ_merge_ref(q, out, st_rows, idx, n_valid, seq_len, stats_by_block, scale, ksel, win, bs):
    """One request. q [T, Hq, D] float, out [T, Hq, D] float (pthfa output over st_rows), st_rows [C, Hkv, 520] int8
    staged rows in idx order, idx [C] positions, stats_by_block: dict logical block -> [Hkv, 3, D] (missing = no host
    block). Returns the merged output [T, Hq, D]."""
    T, Hq, D = q.shape
    Hkv = st_rows.shape[1]
    G = Hq // Hkv
    nv = int(n_valid)
    if nv >= seq_len:
        return out.clone()
    k, v = _deq(st_rows[:nv])
    j = torch.arange(nv)
    res = out.clone()
    lim = (seq_len - win) // bs
    picks = idx[:ksel]
    for h in range(Hkv):
        qh = q[:, h * G:(h + 1) * G].float()  # [T, G, D]
        lg = torch.einsum("tgd,jd->tgj", qh, k[:, h]) * scale
        mask = j[None, :] > (nv - T + torch.arange(T))[:, None]
        lg = lg.masked_fill(mask[:, None, :], float("-inf"))
        lse = torch.logsumexp(lg, -1)  # [T, G]
        sl_, sv_, s2_, ls_ = [], [], [], []
        for b in range(1, lim):
            if b not in stats_by_block:
                continue
            st = stats_by_block[b][h].float()
            pm = (picks >= b * bs) & (picks < (b + 1) * bs)
            cnt = int(pm.sum())
            m = bs - cnt
            if m <= 0:
                continue
            pk = k[:ksel, h][pm] if cnt else torch.zeros(0, D)
            pv = v[:ksel, h][pm] if cnt else torch.zeros(0, D)
            mk = (bs * st[0] - pk.sum(0)) / m
            mv = (bs * st[1] - pv.sum(0)) / m
            var = (st[2] - st[0] * st[0]).clamp_min(0)  # KVSHRINK-FV: full-block variance
            sl_.append(mk); sv_.append(mv); s2_.append(var); ls_.append(math.log(m))
        if not sl_:
            continue
        Ks, Vs, Vr, Ls = torch.stack(sl_), torch.stack(sv_), torch.stack(s2_), torch.tensor(ls_)
        ls = torch.einsum("tgd,ed->tge", qh, Ks) * scale + Ls + 0.5 * scale * scale * torch.einsum("tgd,ed->tge", qh * qh, Vr)
        M = torch.maximum(lse, ls.amax(-1))
        wm = torch.exp(lse - M)
        ws = torch.exp(ls - M[..., None])
        num = out[:, h * G:(h + 1) * G].float() * wm[..., None] + torch.einsum("tge,ed->tgd", ws, Vs)
        res[:, h * G:(h + 1) * G] = num / (wm + ws.sum(-1))[..., None]
    return res


if triton is not None:

    @triton.jit
    def _block_stats_kernel(src_ptr, S0, S1, S2, src_ids_ptr, dst_ptr, D0, D1, dst_ids_ptr,
                            BS: tl.constexpr, TB: tl.constexpr):
        i = tl.program_id(0)
        h = tl.program_id(1)
        sb = tl.load(src_ids_ptr + i).to(tl.int64)
        db = tl.load(dst_ids_ptr + i).to(tl.int64)
        d = tl.arange(0, 256)
        sk = tl.zeros([256], dtype=tl.float32)
        sv = tl.zeros([256], dtype=tl.float32)
        s2 = tl.zeros([256], dtype=tl.float32)
        for t0 in range(0, BS, TB):
            t = t0 + tl.arange(0, TB)
            m = (t < BS)[:, None]
            row = src_ptr + sb * S0 + h * S1 + t[:, None] * S2
            k = tl.load(row + d[None, :], mask=m, other=0).to(tl.float32)
            ks = tl.load((row + 256).to(tl.pointer_type(tl.float32)), mask=m, other=0.0)
            v = tl.load(row + 260 + d[None, :], mask=m, other=0).to(tl.float32)
            vs = tl.load((row + 516).to(tl.pointer_type(tl.float32)), mask=m, other=0.0)
            k = k * ks
            v = v * vs
            sk += tl.sum(k, 0)
            sv += tl.sum(v, 0)
            s2 += tl.sum(k * k, 0)
        o = dst_ptr + db * D0 + h * D1
        tl.store(o + d, (sk / BS).to(tl.float16))
        tl.store(o + 256 + d, (sv / BS).to(tl.float16))
        tl.store(o + 512 + d, (s2 / BS).to(tl.float16))

    @triton.jit
    def _pick_sums_kernel(idx_ptr, nv_ptr, sl_ptr, C, stg_ptr, G0, G1, G2, sbt_ptr, SBT0, ws_ptr, W0, W1, W2,
                          cnt_ptr, CN0, CN1, KSEL, BS: tl.constexpr, TB: tl.constexpr):
        r = tl.program_id(0)
        h = tl.program_id(1)
        j = tl.program_id(2) * TB + tl.arange(0, TB)
        nv = tl.load(nv_ptr + r)
        sl = tl.load(sl_ptr + r)
        ok = (j < KSEL) & (j < nv) & (nv < sl)
        pos = tl.load(idx_ptr + r * C + j, mask=ok, other=0)
        blk = (pos // BS).to(tl.int64)
        sblk = tl.load(sbt_ptr + r * SBT0 + j // BS, mask=ok, other=0).to(tl.int64)
        d = tl.arange(0, 256)
        row = stg_ptr + sblk[:, None] * G0 + h * G1 + (j % BS)[:, None] * G2
        m2 = ok[:, None]
        k = tl.load(row + d[None, :], mask=m2, other=0).to(tl.float32)
        ks = tl.load((row + 256).to(tl.pointer_type(tl.float32)), mask=m2, other=0.0)
        v = tl.load(row + 260 + d[None, :], mask=m2, other=0).to(tl.float32)
        vs = tl.load((row + 516).to(tl.pointer_type(tl.float32)), mask=m2, other=0.0)
        k = k * ks
        v = v * vs
        w = ws_ptr + r * W0 + h * W1 + blk[:, None] * W2 + d[None, :]
        tl.atomic_add(w, k, mask=m2)
        tl.atomic_add(w + 256, v, mask=m2)  # KVSHRINK-FV: no K^2 sums (variance from the full block)
        tl.atomic_add(cnt_ptr + r * CN0 + h * CN1 + blk, tl.where(ok, 1.0, 0.0), mask=ok)

    @triton.jit
    def _summ_merge_kernel(q_ptr, Q0, Q1, out_ptr, O0, O1, qsl_ptr, nv_ptr, sl_ptr,
                           stg_ptr, G0, G1, G2, sbt_ptr, SBT0, hbt_ptr, HBT0, HBTW,
                           st_ptr, ST0, ST1, ws_ptr, W0, W1, W2, cnt_ptr, CN0, CN1, scale,
                           WIN, BS: tl.constexpr, G: tl.constexpr, MT: tl.constexpr, BT: tl.constexpr,
                           BB: tl.constexpr, TT: tl.constexpr = 8, CLEAN: tl.constexpr = True):
        r = tl.program_id(0)
        h = tl.program_id(1)
        tile = tl.program_id(2)
        nv = tl.load(nv_ptr + r)
        sl = tl.load(sl_ptr + r)
        q0 = tl.load(qsl_ptr + r)
        ql = tl.load(qsl_ptr + r + 1) - q0
        mrow = tl.arange(0, MT)
        t = tile * TT + mrow // G  # KVSHRINK-LOCAL: row tiles (prefill chunks); decode = one tile
        g = mrow % G
        row_ok = (mrow < TT * G) & (t < ql)
        d = tl.arange(0, 256)
        nzero = tl.cdiv(tl.maximum(sl - WIN, 0), BS)  # every block a pick can sit in (workspace cleanup)
        sparse = nv < sl
        qp = q_ptr + (q0 + t).to(tl.int64)[:, None] * Q0 + (h * G + g)[:, None] * Q1 + d[None, :]
        qb = tl.load(qp, mask=row_ok[:, None] & sparse, other=0.0).to(tl.bfloat16)
        q = qb.to(tl.float32)
        # 1. log-sum-exp of the pthfa attention over the staged rows (same rows, same causal rule)
        m_i = tl.full([MT], -1.0e30, tl.float32)
        l_i = tl.zeros([MT], dtype=tl.float32)
        lim = nv - ql + t
        nvl = tl.where(sparse, nv, 0)
        for j0 in range(0, nvl, BT):
            j = j0 + tl.arange(0, BT)
            jok = j < nvl
            sblk = tl.load(sbt_ptr + r * SBT0 + j // BS, mask=jok, other=0).to(tl.int64)
            rowp = stg_ptr + sblk[:, None] * G0 + h * G1 + (j % BS)[:, None] * G2
            k = tl.load(rowp + d[None, :], mask=jok[:, None], other=0).to(tl.bfloat16)  # int8 exact in bf16
            ks = tl.load((rowp + 256).to(tl.pointer_type(tl.float32)), mask=jok[:, None], other=0.0)  # [BT, 1]
            s = tl.dot(qb, tl.trans(k)) * (tl.trans(ks) * scale)  # bf16 tensor cores, fp32 accumulate (= pthfa)
            s = tl.where((j[None, :] <= lim[:, None]) & jok[None, :], s, -1.0e30)
            mn = tl.maximum(m_i, tl.max(s, 1))
            l_i = l_i * tl.exp(m_i - mn) + tl.sum(tl.exp(s - mn[:, None]), 1)
            m_i = mn
        lse = m_i + tl.log(tl.maximum(l_i, 1e-30))
        # 2. summary rows of the unpicked tokens of every eligible block (and workspace cleanup)
        ms = tl.full([MT], -1.0e30, tl.float32)
        lsum = tl.zeros([MT], dtype=tl.float32)
        acc = tl.zeros([MT, 256], dtype=tl.float32)
        nel = tl.where(sparse, tl.maximum(sl - WIN, 0) // BS, 0)
        q2b = (q * q).to(tl.bfloat16)
        for b0 in range(0, nzero, BB):
            b = b0 + tl.arange(0, BB)
            bin_ = b < nzero
            wp = ws_ptr + r * W0 + h * W1 + b.to(tl.int64)[:, None] * W2 + d[None, :]
            pk = tl.load(wp, mask=bin_[:, None], other=0.0)
            pv = tl.load(wp + 256, mask=bin_[:, None], other=0.0)
            p2 = tl.load(wp + 512, mask=bin_[:, None], other=0.0)
            cp = cnt_ptr + r * CN0 + h * CN1 + b
            cnt = tl.load(cp, mask=bin_, other=0.0)
            if CLEAN:
                tl.store(wp, tl.zeros([BB, 256], dtype=tl.float32), mask=bin_[:, None])
                tl.store(wp + 256, tl.zeros([BB, 256], dtype=tl.float32), mask=bin_[:, None])
                tl.store(wp + 512, tl.zeros([BB, 256], dtype=tl.float32), mask=bin_[:, None])
                tl.store(cp, tl.zeros([BB], dtype=tl.float32), mask=bin_)
            hb = tl.load(hbt_ptr + r * HBT0 + b, mask=bin_ & (b < HBTW), other=-1).to(tl.int64)
            mcnt = BS - cnt
            el = (b >= 1) & (b < nel) & (hb >= 0) & (mcnt > 0.5)
            sp = st_ptr + hb[:, None] * ST0 + h * ST1 + d[None, :]
            mk = tl.load(sp, mask=el[:, None], other=0.0).to(tl.float32)
            mv = tl.load(sp + 256, mask=el[:, None], other=0.0).to(tl.float32)
            m2 = tl.load(sp + 512, mask=el[:, None], other=0.0).to(tl.float32)
            inv = 1.0 / tl.maximum(mcnt, 1.0)
            uk = (BS * mk - pk) * inv[:, None]
            uv = (BS * mv - pv) * inv[:, None]
            var = tl.maximum((BS * m2 - p2) * inv[:, None] - uk * uk, 0.0)
            s = (tl.dot(qb, tl.trans(uk.to(tl.bfloat16))) * scale
                 + tl.log(tl.maximum(mcnt, 1.0))[None, :]
                 + 0.5 * scale * scale * tl.dot(q2b, tl.trans(var.to(tl.bfloat16))))
            s = tl.where(el[None, :], s, -1.0e30)
            mn = tl.maximum(ms, tl.max(s, 1))
            a = tl.exp(ms - mn)
            p = tl.exp(s - mn[:, None])
            p = tl.where(el[None, :], p, 0.0)
            lsum = lsum * a + tl.sum(p, 1)
            acc = acc * a[:, None] + tl.dot(p.to(tl.bfloat16), uv.to(tl.bfloat16))
            ms = mn
        # 3. merge with pthfa's output
        M = tl.maximum(lse, ms)
        wm = tl.exp(lse - M)
        wsum = lsum * tl.exp(ms - M)
        op = out_ptr + (q0 + t).to(tl.int64)[:, None] * O0 + (h * G + g)[:, None] * O1 + d[None, :]
        wr = row_ok & sparse & (lsum > 0)
        o = tl.load(op, mask=wr[:, None], other=0.0).to(tl.float32)
        res = (o * wm[:, None] + acc * tl.exp(ms - M)[:, None]) / (wm + wsum)[:, None]
        tl.store(op, res.to(out_ptr.dtype.element_ty), mask=wr[:, None])


if triton is not None:  # KVSHRINK-FAST

    @triton.jit
    def _summ_part_kernel(q_ptr, Q0, Q1, qsl_ptr, nv_ptr, sl_ptr, hbt_ptr, HBT0, HBTW,
                          st_ptr, ST0, ST1, ws_ptr, W0, W1, W2, cnt_ptr, CN0, CN1, scale, WIN,
                          part_ptr, P0, P1, P2, NCB,
                          BS: tl.constexpr, G: tl.constexpr, MT: tl.constexpr, BB: tl.constexpr, TT: tl.constexpr):
        r = tl.program_id(0)
        h = tl.program_id(1)
        c = tl.program_id(2)
        nv = tl.load(nv_ptr + r)
        sl = tl.load(sl_ptr + r)
        q0 = tl.load(qsl_ptr + r)
        ql = tl.load(qsl_ptr + r + 1) - q0
        mrow = tl.arange(0, MT)
        t = mrow // G
        g = mrow % G
        row_ok = (mrow < TT * G) & (t < ql)
        d = tl.arange(0, 256)
        sparse = nv < sl
        nzero = tl.where(sparse, tl.cdiv(tl.maximum(sl - WIN, 0), BS), 0)
        nel = tl.where(sparse, tl.maximum(sl - WIN, 0) // BS, 0)
        qp = q_ptr + (q0 + t).to(tl.int64)[:, None] * Q0 + (h * G + g)[:, None] * Q1 + d[None, :]
        qb = tl.load(qp, mask=row_ok[:, None] & sparse, other=0.0).to(tl.bfloat16)
        q = qb.to(tl.float32)
        q2b = (q * q).to(tl.bfloat16)
        ms = tl.full([MT], -1.0e30, tl.float32)
        lsum = tl.zeros([MT], dtype=tl.float32)
        acc = tl.zeros([MT, 256], dtype=tl.float32)
        bstart = c * NCB
        bend = tl.minimum(bstart + NCB, nzero)
        for b0 in range(bstart, bend, BB):
            b = b0 + tl.arange(0, BB)
            bin_ = b < bend
            cp = cnt_ptr + r * CN0 + h * CN1 + b
            cnt = tl.load(cp, mask=bin_, other=0.0)
            hasp = bin_ & (cnt > 0.5)  # only blocks with picks carry workspace sums (and need cleaning)
            wp = ws_ptr + r * W0 + h * W1 + b.to(tl.int64)[:, None] * W2 + d[None, :]
            pk = tl.load(wp, mask=hasp[:, None], other=0.0)
            pv = tl.load(wp + 256, mask=hasp[:, None], other=0.0)
            tl.store(wp, tl.zeros([BB, 256], dtype=tl.float32), mask=hasp[:, None])
            tl.store(wp + 256, tl.zeros([BB, 256], dtype=tl.float32), mask=hasp[:, None])
            tl.store(cp, tl.zeros([BB], dtype=tl.float32), mask=hasp)
            hb = tl.load(hbt_ptr + r * HBT0 + b, mask=bin_ & (b < HBTW), other=-1).to(tl.int64)
            mcnt = BS - cnt
            el = (b >= 1) & (b < nel) & (hb >= 0) & (mcnt > 0.5) & bin_
            sp = st_ptr + hb[:, None] * ST0 + h * ST1 + d[None, :]
            mk = tl.load(sp, mask=el[:, None], other=0.0).to(tl.float32)
            mv = tl.load(sp + 256, mask=el[:, None], other=0.0).to(tl.float32)
            m2 = tl.load(sp + 512, mask=el[:, None], other=0.0).to(tl.float32)
            inv = 1.0 / tl.maximum(mcnt, 1.0)
            uk = (BS * mk - pk) * inv[:, None]
            uv = (BS * mv - pv) * inv[:, None]
            var = tl.maximum(m2 - mk * mk, 0.0)  # KVSHRINK-FV: full-block variance
            s = (tl.dot(qb, tl.trans(uk.to(tl.bfloat16))) * scale
                 + tl.log(tl.maximum(mcnt, 1.0))[None, :]
                 + 0.5 * scale * scale * tl.dot(q2b, tl.trans(var.to(tl.bfloat16))))
            s = tl.where(el[None, :], s, -1.0e30)
            mn = tl.maximum(ms, tl.max(s, 1))
            a = tl.exp(ms - mn)
            pr = tl.exp(s - mn[:, None])
            pr = tl.where(el[None, :], pr, 0.0)
            lsum = lsum * a + tl.sum(pr, 1)
            acc = acc * a[:, None] + tl.dot(pr.to(tl.bfloat16), uv.to(tl.bfloat16))
            ms = mn
        pb = part_ptr + r * P0 + h * P1 + c * P2 + mrow[:, None] * 258
        tl.store(pb + d[None, :], acc)
        tl.store(part_ptr + r * P0 + h * P1 + c * P2 + mrow * 258 + 256, ms)
        tl.store(part_ptr + r * P0 + h * P1 + c * P2 + mrow * 258 + 257, lsum)

    @triton.jit
    def _summ_combine_kernel(q_ptr, Q0, Q1, out_ptr, O0, O1, qsl_ptr, nv_ptr, sl_ptr,
                             stg_ptr, G0, G1, G2, sbt_ptr, SBT0, scale,
                             part_ptr, P0, P1, P2, NC, lse_ptr, LS0, LS1, NS,
                             BS: tl.constexpr, G: tl.constexpr, MT: tl.constexpr, BT: tl.constexpr,
                             TT: tl.constexpr, WSLSE: tl.constexpr):
        r = tl.program_id(0)
        h = tl.program_id(1)
        nv = tl.load(nv_ptr + r)
        sl = tl.load(sl_ptr + r)
        q0 = tl.load(qsl_ptr + r)
        ql = tl.load(qsl_ptr + r + 1) - q0
        mrow = tl.arange(0, MT)
        t = mrow // G
        g = mrow % G
        row_ok = (mrow < TT * G) & (t < ql)
        d = tl.arange(0, 256)
        sparse = nv < sl
        if WSLSE:  # pthfa's split partials: lse_s = log2-sum-exp2 of the split's scores; empty split = -inf
            lp = lse_ptr + (q0 + t).to(tl.int64) * LS1 + h * G + g
            mx = tl.full([MT], -1.0e30, tl.float32)
            for si in range(0, NS):
                v = tl.load(lp + si * LS0, mask=row_ok, other=-1.0e30)
                mx = tl.maximum(mx, tl.where(v > -1.0e30, v, -1.0e30))
            sm = tl.zeros([MT], dtype=tl.float32)
            for si in range(0, NS):
                v = tl.load(lp + si * LS0, mask=row_ok, other=-1.0e30)
                sm += tl.where(v > -1.0e30, tl.exp2(v - mx), 0.0)
            lse = 0.6931471805599453 * (mx + tl.log2(tl.maximum(sm, 1e-30)))
        else:
            qp = q_ptr + (q0 + t).to(tl.int64)[:, None] * Q0 + (h * G + g)[:, None] * Q1 + d[None, :]
            qb = tl.load(qp, mask=row_ok[:, None] & sparse, other=0.0).to(tl.bfloat16)
            m_i = tl.full([MT], -1.0e30, tl.float32)
            l_i = tl.zeros([MT], dtype=tl.float32)
            lim = nv - ql + t
            nvl = tl.where(sparse, nv, 0)
            for j0 in range(0, nvl, BT):
                j = j0 + tl.arange(0, BT)
                jok = j < nvl
                sblk = tl.load(sbt_ptr + r * SBT0 + j // BS, mask=jok, other=0).to(tl.int64)
                rowp = stg_ptr + sblk[:, None] * G0 + h * G1 + (j % BS)[:, None] * G2
                k = tl.load(rowp + d[None, :], mask=jok[:, None], other=0).to(tl.bfloat16)
                ks = tl.load((rowp + 256).to(tl.pointer_type(tl.float32)), mask=jok[:, None], other=0.0)
                s = tl.dot(qb, tl.trans(k)) * (tl.trans(ks) * scale)
                s = tl.where((j[None, :] <= lim[:, None]) & jok[None, :], s, -1.0e30)
                mn = tl.maximum(m_i, tl.max(s, 1))
                l_i = l_i * tl.exp(m_i - mn) + tl.sum(tl.exp(s - mn[:, None]), 1)
                m_i = mn
            lse = m_i + tl.log(tl.maximum(l_i, 1e-30))
        ms = tl.full([MT], -1.0e30, tl.float32)
        lsum = tl.zeros([MT], dtype=tl.float32)
        acc = tl.zeros([MT, 256], dtype=tl.float32)
        for c in range(0, NC):
            pb = part_ptr + r * P0 + h * P1 + c * P2 + mrow * 258
            mc = tl.load(pb + 256)
            lc = tl.load(pb + 257)
            ac = tl.load(pb[:, None] + d[None, :])
            mn = tl.maximum(ms, mc)
            a = tl.exp(ms - mn)
            b = tl.exp(mc - mn)
            lsum = lsum * a + lc * b
            acc = acc * a[:, None] + ac * b[:, None]
            ms = mn
        M = tl.maximum(lse, ms)
        wm = tl.exp(lse - M)
        wsum = lsum * tl.exp(ms - M)
        op = out_ptr + (q0 + t).to(tl.int64)[:, None] * O0 + (h * G + g)[:, None] * O1 + d[None, :]
        wr = row_ok & sparse & (lsum > 0)
        o = tl.load(op, mask=wr[:, None], other=0.0).to(tl.float32)
        res = (o * wm[:, None] + acc * tl.exp(ms - M)[:, None]) / (wm + wsum)[:, None]
        tl.store(op, res.to(out_ptr.dtype.element_ty), mask=wr[:, None])


def block_stats(kv, src_ids, stats, dst_ids):
    """stats[dst_ids[i]] = (mean K, mean V, mean K^2) of kv[src_ids[i]] per head. kv [NB, Hkv, BS, 520] int8,
    stats [HB, Hkv, 3, 256] fp16."""
    n = src_ids.numel()
    if n == 0:
        return
    _, HKV, BS, W = kv.shape
    assert W == 520 and stats.stride(3) == 1 and stats.stride(2) == 256
    _block_stats_kernel[(n, HKV)](kv, kv.stride(0), kv.stride(1), kv.stride(2), src_ids,
                                  stats, stats.stride(0), stats.stride(1), dst_ids, BS=BS, TB=32, num_warps=4)


class SummaryWorkspace:
    def __init__(self, max_reqs, hkv, maxblk, device):
        self.ws = torch.zeros(max_reqs + 1, hkv, maxblk, 3, 256, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(max_reqs + 1, hkv, maxblk, dtype=torch.float32, device=device)

    @property
    def nbytes(self):
        return self.ws.numel() * 4 + self.cnt.numel() * 4

    def part(self, nreq, hkv, nc, mt):  # KVSHRINK-FAST: per-chunk partials [R, Hkv, NC, MT, 258] fp32
        need = (nreq, hkv, nc, mt)
        p = getattr(self, "_part", None)
        if p is None or p.shape[0] < nreq or p.shape[2] < nc or p.shape[3] < mt:
            p = torch.empty(self.ws.shape[0], hkv, max(nc, 8), max(mt, 64), 258, dtype=torch.float32,
                            device=self.ws.device)
            self._part = p
        return p[:, :, :nc, :mt]


def summ_merge(query, output, qsl, idx, n_valid, seq_lens, st_kv, st_bt, host_bt, stats, wsp: SummaryWorkspace,
               scale, ksel, win, qmax=8, lse=None):
    """Merge one summary row per unpicked eligible block into `output` (decode slice, rows rebased: qsl[0] = 0)."""
    nreq, C = idx.shape
    _, HKV, BS, W = st_kv.shape
    Hq = query.shape[1]
    G = Hq // HKV
    assert idx.is_contiguous() and query.stride(2) == 1 and output.stride(2) == 1 and host_bt.stride(1) == 1
    ws, cnt = wsp.ws, wsp.cnt
    assert host_bt.shape[1] <= ws.shape[2]
    TB = 64
    _pick_sums_kernel[(nreq, HKV, triton.cdiv(min(ksel, C), TB))](
        idx, n_valid, seq_lens, C, st_kv, st_kv.stride(0), st_kv.stride(1), st_kv.stride(2), st_bt, st_bt.stride(0),
        ws, ws.stride(0), ws.stride(1), ws.stride(2), cnt, cnt.stride(0), cnt.stride(1), ksel,
        BS=BS, TB=TB, num_warps=4)
    MT = triton.next_power_of_2(max(16, qmax * G))
    if os.environ.get("SPARSE_SUMMARY_FAST", "1") == "1":  # KVSHRINK-FAST
        NC = 8
        maxb = host_bt.shape[1]
        NCB = triton.cdiv(triton.cdiv(maxb, NC), 16) * 16
        NC = triton.cdiv(maxb, NCB)
        part = wsp.part(nreq, HKV, NC, MT)
        _summ_part_kernel[(nreq, HKV, NC)](
            query, query.stride(0), query.stride(1), qsl, n_valid, seq_lens, host_bt, host_bt.stride(0),
            host_bt.shape[1], stats, stats.stride(0), stats.stride(1), ws, ws.stride(0), ws.stride(1), ws.stride(2),
            cnt, cnt.stride(0), cnt.stride(1), float(scale), win, part, part.stride(0), part.stride(1),
            part.stride(2), NCB, BS=BS, G=G, MT=MT, BB=16, TT=MT // G, num_warps=8, num_stages=1)
        use = lse is not None and lse[1] > 1
        lt = lse[0] if use else part
        _summ_combine_kernel[(nreq, HKV)](
            query, query.stride(0), query.stride(1), output, output.stride(0), output.stride(1), qsl, n_valid,
            seq_lens, st_kv, st_kv.stride(0), st_kv.stride(1), st_kv.stride(2), st_bt, st_bt.stride(0), float(scale),
            part, part.stride(0), part.stride(1), part.stride(2), NC, lt, lt.stride(0) if use else 0,
            lt.stride(1) if use else 0, lse[1] if use else 1,
            BS=BS, G=G, MT=MT, BT=32, TT=MT // G, WSLSE=use, num_warps=8, num_stages=1)
        return
    _summ_merge_kernel[(nreq, HKV, 1)](
        query, query.stride(0), query.stride(1), output, output.stride(0), output.stride(1), qsl, n_valid, seq_lens,
        st_kv, st_kv.stride(0), st_kv.stride(1), st_kv.stride(2), st_bt, st_bt.stride(0),
        host_bt, host_bt.stride(0), host_bt.shape[1], stats, stats.stride(0), stats.stride(1),
        ws, ws.stride(0), ws.stride(1), ws.stride(2), cnt, cnt.stride(0), cnt.stride(1), float(scale),
        win, BS=BS, G=G, MT=MT, BT=32, BB=16, TT=MT // G, num_warps=8, num_stages=1)


def local_merge(query, output, qsl, n_valid, seq_lens, kv, cbt, host_bt_drop, stats, wsp: SummaryWorkspace, scale,
                max_q: int):
    """KVSHRINK-LOCAL: window layer (sink block + tail; dropped blocks removed by window_part). One summary row per
    DROPPED block (host_bt_drop = host id where the block was dropped, else -1) merged into `output`; the LSE is
    recomputed over the kept rows (kv cache + compacted block table cbt, n_valid = compacted lengths). Decode and
    prefill slices (row tiles of 8 tokens); every dropped block precedes every query row."""
    nreq = n_valid.shape[0]
    _, HKV, BS, W = kv.shape
    G = query.shape[1] // HKV
    TT = 8
    MT = triton.next_power_of_2(TT * G)
    ws, cnt = wsp.ws, wsp.cnt
    _summ_merge_kernel[(nreq, HKV, triton.cdiv(max(1, int(max_q)), TT))](
        query, query.stride(0), query.stride(1), output, output.stride(0), output.stride(1), qsl, n_valid, seq_lens,
        kv, kv.stride(0), kv.stride(1), kv.stride(2), cbt, cbt.stride(0),
        host_bt_drop, host_bt_drop.stride(0), host_bt_drop.shape[1], stats, stats.stride(0), stats.stride(1),
        ws, ws.stride(0), ws.stride(1), ws.stride(2), cnt, cnt.stride(0), cnt.stride(1), float(scale),
        0, BS=BS, G=G, MT=MT, BT=32, BB=16, TT=TT, CLEAN=False, num_warps=8, num_stages=1)
# KVSHRINK-LOCAL
# KVSHRINK-FAST
# KVSHRINK-FV
