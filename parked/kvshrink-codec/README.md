# Parked: compressed host KV codec (k3v2g128r) + 2-bit sketches + summary rows + local layers

Status: parked, not integrated into v1.3. `kvshrink.patch` is the experimental patch as developed, against the v1.2
dev runtime with the session shelf (paths `sparsekv/` and `pth_flash_attn/` = the installed packages, not this repo's
`pthfa/` patch form). It does not apply to `main` as is; porting means a 3-way merge and a codec path for the shared
global hot pool (`SPARSE_TIER_HOT_GLOBAL=1` has none: `gather_rows_tiered_global` reads int4/int8 host rows only).

Knobs: `SPARSE_TIER_HOST_CODEC=k3v2g128r` (3-bit K / 2-bit V, group 128, rotated), `SPARSE_SKETCH_BITS=2`,
`SPARSE_SUMMARY=1` (one summary row per unselected block), `SPARSE_TIER_HOST_CODEC_LAYERS` (per-layer override), and a
basis file that turns two layers into local (window) attention.

Measured (same model and cards as v1.3):
- host KV 17.4 -> 9.85 KB/token (the host pool holds ~1.7x the tokens in the same RAM);
- 8 slots/card, 8 agents: decode 240 vs 282 tok/s without the codec (-15%), returning wait about equal (12.8 s);
  4 agents: 208 vs 219 tok/s;
- quality: 220-decision gate same class as v1.2 (next-action agreement 88.6% vs 89.1%, 0 errors); 200K-deep set
  same recorded-action rate, one decision differed; 400K experimental (one runaway in 8 items).
Also: `summary.py` (full file at the patch head; the patch's summary.py hunk is relative to an earlier draft of it).
