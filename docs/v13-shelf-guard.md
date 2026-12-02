# v1.3: NVMe session shelf, retained contexts, host-pool guard

All new behaviour is opt-in (environment) except the host-pool guard, which only acts when the host pool would
otherwise be exhausted (it was a crash before).

## What is new
- **NVMe session shelf** (`sparsekv/disk_tier.py`, `SPARSE_TIER_DISK_*`): finished requests write their host KV blocks
  (+ sketch rows) and GDN/MTP checkpoints to a local disk archive keyed by the prefix-cache block hash; a returning
  request whose prefix fell out of host RAM is restored from disk instead of recomputed. Writes are atomic and
  checksummed; a mismatching engine fingerprint is never read. Knobs: `SPARSE_TIER_DISK_DIR`, `_PEER_DIR` (read a
  second server's archive), `_REVISION` (required), `_GB`, `_WRITE=finish|gdn|off`, `_PENDING_WRITES`,
  `_MIN_TOKENS`, `_FSYNC`, `_PROMPT_ONLY` (shelve prompt blocks only), `_RETAIN_GB`, `_HOLD_S`.
- **Retained contexts** (leases): a client-declared long-lived context is never evicted from the shelf while its lease
  lives (`<archive>/leases/`), within `SPARSE_TIER_DISK_RETAIN_GB`.
- **Host-pool guard** (`SPARSE_TIER_HOST_GUARD=1`, default on; needs `SPARSE_SCHEDULER_CLS=1` for the admission part):
  - admission: waiting requests are held, in queue order, while their context plus a growth reserve
    (`SPARSE_TIER_HOST_GUARD_RESERVE`, default 8192 tokens) would not fit the host pool next to what running requests
    still need; idle contexts stay prefix-cached / shelved meanwhile;
  - safety net: when the host pool is exhausted anyway, mirroring stops instead of raising
    `MemoryError: host KV pool exhausted` (which killed the engine); pressure moves to the GPU pool and ends in an
    ordinary preemption; a preempted request returns its host blocks;
  - an admitted request's host prefix hits are pinned at admission, so a disk restore later in the same scheduling
    pass cannot evict blocks the scheduler already counted as computed (was: `copy of a null block` assertion).
- Tests: `sparsekv/test_disk_parking_cpu.py`, `sparsekv/test_host_guard_cpu.py` (reproduces the exhaustion crash and the
  eviction race; both now wait instead).

## Results (Qwen3.8-27B W4A16, two 24 GB cards, one server per card, 262K max context, real agent sessions replayed
with each agent's own output fed back; 20-min windows unless noted)
| configuration | agents | decode tok/s (all busy) | returning first-token wait p50 / p90 | returning prompt reused |
|---|---|---|---|---|
| v1.2, 4 slots, no shelf | 8 / card | 221 | 209 / 289 s | 0.31 |
| v1.2, 4 slots, no shelf | 11 / card | 258 | 425 / 515 s | 0.05 |
| + shelf, 4 slots | 8 / card | 237 | 229 / 306 s | 0.57 |
| + shelf, 8 slots | 8 / card | 282 | 12.5 / 33.5 s | 0.80 |
| + shelf, 8 slots, 12 GB host pool | 8 / card | 279 | 13.3 / 24.4 s | 0.78 |
| same, both cards | 16 | 593 | 13.5 / 46.3 s | 0.77 |

Deep agents (115-208K tokens each, both cards, 16 agents, contexts warmed and shelved first, 40 min):
| configuration | turns | output tokens | decode tok/s (all busy) | returning wait p50 / p90 | return after idle p50 | engine crashes |
|---|---|---|---|---|---|---|
| 8 slots, 12 GB host, guard (before the pin fix) | 38 | 216K | 270 | 347 / 716 s | 97 s | 1 (null-block race, fixed) |
| 4 slots, 17.8 GB host, guard | 142 | 600K | 264 | 163 / 236 s | 29 s | 0 |
| 4 slots, 15 GB host, guard | 88 | 402K | 147 | 365 / 715 s | 22 s | 0 |
| v1.2 without the guard, 8 slots, 12 GB host (cold) | - | - | - | - | - | host pool exhausted -> engine died |

Shelf restores: p50 2.8-5 s per returning deep context (150-260 blocks), max 9 s, 0 failed.
Quality (220 recorded agent decisions, greedy): next-action agreement with the recorded answer 89.1-90.0% vs 89.1%
for v1.2 on the same card (paired difference within +-4 points), tool-call validity 100%, 0 request errors; the
200K-deep recall/decision set matched v1.2.

Guidance: more slots than the host pool can hold at full depth gain nothing for deep agents (the guard serializes
them); size `SPARSE_TIER_HOST_GB` to slots x typical context, and use 8 slots for agents that stay below ~100K.

## Deep-prefix selected prefill (off by default)
For a returning turn whose cached prefix is at least `SPARSE_TIER_SUFFIX_MIN_PREFIX` tokens deep, every prefill chunk
attends only to the top-K prefix blocks picked by the sketches (plus sinks and a dense recent window) instead of the
whole context. Knobs (shipped set): `SPARSE_TIER_SUFFIX_SPARSE=1 SPARSE_TIER_SUFFIX_MIN_PREFIX=100000
SPARSE_TIER_SUFFIX_UMAX=65536 SPARSE_TIER_SUFFIX_KSEL=32768 SPARSE_TIER_SUFFIX_SEG=1024 SPARSE_TIER_SUFFIX_SEG_LAST=128
SPARSE_TIER_SUFFIX_SEG_Q=64 SPARSE_TIER_SUFFIX_WIN=1024 SPARSE_TIER_SUFFIX_QSUB=8`; it applies up to the 262,144-token
context limit. With `SPARSE_TIER_SUFFIX_MIN_PREFIX=0` (default) the v1.2 short-follow-up rule is unchanged.
CPU test: `sparsekv/test_sparsepf_cpu.py`.

| measurement (4-bit host tier, shelf + guard build) | dense | selected prefill |
|---|---|---|
| returning turn, 4K new tokens at 235K context | 10.5 s | 5.4 s (1.95x) |
| returning turn, 16K new tokens at 235K context | 37.1 s | 17.9 s (2.07x) |
| 200K-deep decision set, chained turns (8 items) | 7/8 actions | 8/8 actions, recall 100% |
| 220-decision gate | 89.1% | 87.3% (paired -1.8 [-5.9, +2.3]), 0 errors |

## Packed host tier (off by default)
`SPARSE_TIER_HOST_PACK=1` stores the 4-bit host KV mirror Huffman-coded (lossless, static tables shipped in
`sparsekv/pack_tables.npz`) in fixed-size pages instead of fixed 4-bit blocks. Decoded rows are bit-identical to the
unpacked tier, so outputs do not change (decision gate: 40/40 identical tokens and logprobs). The same host RAM holds
about 19% more blocks (958 vs 805 at 12 GB, packed ratio 0.816). Deep prefills fetch packed pages on a side stream
into a GPU landing buffer and decode from device memory. Shelf files written with packing on carry a different
fingerprint, so shelves written without packing are not read (cold start after turning it on). The GPU sketch rows
grow with the host pool, which costs about 13 GPU blocks; lower `GPU_UTIL` by about 0.01 to keep driver-free memory
headroom. Pages are reserved per block: when one layer runs short of pages, the least recently used host blocks are evicted until the block fits, so a page shortage never raises (tested after a full deep run: 0 crashes, every shortage resolved by eviction). `SPARSE_TIER_HOST_PACK_PAGE` (8192) and `SPARSE_TIER_HOST_PACK_MARGIN` (0.03) are the defaults; leave them
unset. Tests: `TRITON_INTERPRET=1 python -m sparsekv.test_packkv_cpu <dump layer dir> 2` (CPU, bit-exact against the
reference encoder/decoder, shelf-file round trip) and `python -m sparsekv.test_packkv_gpu <dump dir> <tables> 64` on a
card.

Same card, 8 deep agents, 8 slots, 12 GB host pool, guard + shelf, 14 min measured, both orders:

| card | arm | decode tok/s (all busy) | returning wait p50 / p90 | returning prompt reused (of best) |
|---|---|---|---|---|
| RTX 3090 (x4) | unpacked | 187.6 | 32.3 / 267 s | 0.77 |
| RTX 3090 (x4) | packed | 259.5 (+38%) | 8.4 / 34 s | 0.96 |
| RTX 3090 Ti (x16) | unpacked | 173.1 | 77.3 / 339 s | 0.67 |
| RTX 3090 Ti (x16) | packed | 248.8 (+44%) | 16.4 / 44 s | 0.96 |
