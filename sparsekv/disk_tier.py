# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sparsekv-hyperqwen contributors
"""sparsekv/disk_tier.py -- S6 item 1: L3 session tier on local disk (persist + resume evicted agents).

Default OFF. On with SPARSE_TIER_DISK_DIR=<dir> (+ SPARSE_TIER_SPILL=1, int4 or int8 host tier, UniProc engine).

What is stored (one file per host block, keyed by the SAME key as the host prefix cache: the vLLM block hash of the
block's last hash-block, G-18a):
  <dir>/<fp16>/kv/<k[:2]>/<key>.kvb   header (4 KiB JSON) + payload:
        16 layers x host KV block [HKV, BS, WH] (int4: 272 B/token-head; int8: 520)  = the pinned host mirror bytes
      + 16 layers x sketch rows  [BS, HKV, r/2 or r] int8 + [BS, HKV] fp16 scales  = the host-indexed sketch region
    -> 15.04 MB KV + 1.88 MB sketch = 16.9 MB per 864-token block at int4 (4.80 GB per 244K agent)
  <dir>/<fp16>/gdn/<k[:2]>/<key>.gdn  GDN/MTP recurrent checkpoint at the boundary that ENDS with block <key>
        (= one MambaHostStore slot: every state tensor of every mamba group, ~85 MB)
<fp16> = first 16 hex of sha256(fingerprint JSON): model, config.json hash, quantisation, dtypes, block size,
prefix-hash algorithm + NONE_HASH seed, basis sha256, sparse layer ids, KV/sketch/host layout, GDN state shapes,
FORMAT_VERSION. A mismatching tree is never read (and is evictable). The header repeats key, parent key, depth,
payload length and a CRC32 per part: partial / torn / foreign files are detected and deleted on read.

Writes are atomic (write <name>.tmp.<pid>, optional fsync, rename). Stray *.tmp.* files are removed at scan.
Eviction: total bytes <= SPARSE_TIER_DISK_GB. LRU by last use, where a chain touch stamps block d with
now - d * 1e-6, so among blocks of one document the DEEPEST goes first (the cached prefix shrinks from its tail,
same reasoning as G-25 for the host LRU). A GDN file is deleted with the KV block it ends on.

Retained contexts (leases). LRU alone loses exactly the context that matters most: a long-lived agent that is idle
while many short ones pass through (observed: after two hours of other traffic the shelf still held only ~40K tokens
of each of two ~170K-token long-lived contexts; recomputing the rest cut that server's decode rate ~10x for minutes).
A client that declares a context long-lived gets a lease: <dir>/<fp16>/leases/<context>.json lists the block keys of
its prompt chain. Eviction never takes a KV block of a live lease, nor the GDN checkpoints at the deepest boundaries
of its chain (the ones a return resumes from). A lease is renewed by every finished request of its context, ends when
its file is deleted (the gateway does that when the client says the context is over) or when it expires, and all
leases together may hold at most SPARSE_TIER_DISK_RETAIN_GB (default: half the shelf). When a lease does not fit, the
leases renewed longest ago give way (a context that is alive renews with every request; one that never returns is
the oldest); a chain that alone is larger than the budget is refused and that context is not retained at all. Both
are counted and logged. A lease protects this shelf only, so a retained context's blocks that so far exist on the
peer's shelf are written here as well. Who asks: the gateway writes <dir>/<fp16>/leases/wanted/<request id>.json
for a request whose class is retained; the connector reads it when that request finishes.

This module has no CUDA dependency: it moves bytes between files and CPU tensors (the pinned host mirror, a pageable
sketch buffer, the pinned MambaHostStore slots). Ordering against the GPU is the caller's job (TierRuntime fences).
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import dataclasses
import fcntl
import hashlib
import json
import os
import threading
import time
import zlib

import torch

FORMAT_VERSION = 1
MAGIC = "sparsekv-disk-tier"
HDR = 4096


def enabled() -> bool:
    return bool(os.environ.get("SPARSE_TIER_DISK_DIR"))


def cfg() -> dict:
    e = os.environ.get
    return {"peer_dir": e("SPARSE_TIER_DISK_PEER_DIR"), "dir": e("SPARSE_TIER_DISK_DIR", ""), "gb": float(e("SPARSE_TIER_DISK_GB", "50")),
            "min_tokens": int(e("SPARSE_TIER_DISK_MIN_TOKENS", "16384")),
            "reserve_blocks": max(0, int(e("SPARSE_TIER_DISK_RESERVE_BLOCKS", "16"))),
            "threads": int(e("SPARSE_TIER_DISK_IO_THREADS", "4")),
            "fsync": e("SPARSE_TIER_DISK_FSYNC", "0") == "1",
            "write": e("SPARSE_TIER_DISK_WRITE", "finish"),  # finish | gdn | off
            "retain_gb": _retain_gb(e("SPARSE_TIER_DISK_RETAIN_GB"), float(e("SPARSE_TIER_DISK_GB", "50"))),
            "hold_s": float(e("SPARSE_TIER_DISK_HOLD_S", "120"))}


def _retain_gb(text, shelf_gb: float) -> float:
    """SPARSE_TIER_DISK_RETAIN_GB: what all leases together may hold. Unset, zero or unreadable: half the shelf."""
    try:
        gb = float(text or 0)
    except ValueError:
        gb = 0.0
    return gb if 0 < gb <= shelf_gb else shelf_gb / 2


def key_hex(h) -> str:
    """vLLM BlockHash (bytes for sha256 / sha256_cbor) -> file key."""
    if isinstance(h, (bytes, bytearray)):
        return bytes(h).hex()
    if hasattr(h, "hash_value"):  # older BlockHashType namedtuple
        return key_hex(h.hash_value)
    return hashlib.sha256(repr(h).encode()).hexdigest()


def fingerprint(fields: dict) -> tuple[str, str]:
    js = json.dumps(dict(fields, format_version=FORMAT_VERSION, magic=MAGIC), sort_keys=True, default=str)
    return hashlib.sha256(js.encode()).hexdigest()[:16], js


def _bytes_view(t: torch.Tensor) -> memoryview:
    assert t.device.type == "cpu" and t.is_contiguous(), (t.device, t.is_contiguous())
    return memoryview(t.view(torch.uint8).numpy()).cast("B")


@dataclasses.dataclass
class Entry:
    size: int
    depth: int
    parent: str | None
    last: float
    kind: str  # "kv" | "gdn"


class DiskStore:
    """File-level store + index + LRU budget. Thread-safe for concurrent readers/writers of DIFFERENT keys (the
    connector never reads a key that is being written: a key is visible in the index only after its rename)."""

    KEEP_GDN = 3  # checkpoints kept per lease: the deepest boundaries of its chain (a persist writes up to three)

    def __init__(self, root: str, max_bytes: int, fp_fields: dict, verify: bool = True, fsync: bool = False,
                 peer_root: str | None = None, retain_bytes: int | None = None):
        self.fp, self.fp_json = fingerprint(fp_fields)
        self.dir = os.path.join(root, self.fp)
        self.peer = os.path.join(peer_root, self.fp) if peer_root else None
        if self.peer and os.path.realpath(self.peer) == os.path.realpath(self.dir):
            self.peer = None
        self.peer_verified = False
        self.max_bytes = int(max_bytes)
        self.retain_bytes = int(self.max_bytes // 2 if retain_bytes is None else min(retain_bytes, self.max_bytes))
        self.leases: dict[str, dict] = {}  # context -> {"keys": [...], "expires": t, ...}; mirrors the lease files
        self.block_hint = 0  # bytes of one KV block file, if the owner knows it before the first is written (else the
        # first lease on an empty shelf counts its unwritten blocks as nothing, and is measured at its next renewal)
        self._leases_seen = None  # the lease files (name -> time, size) when last read: the gateway deletes a lease to end it
        self.verify, self.fsync = verify, fsync
        self.lock = threading.Lock()
        self.idx: dict[tuple[str, str], Entry] = {}
        self.bytes = 0
        self.stats = collections.Counter()
        os.makedirs(os.path.join(self.dir, "kv"), exist_ok=True)
        os.makedirs(os.path.join(self.dir, "gdn"), exist_ok=True)
        self.lease_dir = os.path.join(self.dir, "leases")
        os.makedirs(os.path.join(self.lease_dir, "wanted"), exist_ok=True)
        self._owner = open(os.path.join(self.dir, ".owner.lock"), "a")
        try:
            fcntl.flock(self._owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._owner.close()
            raise RuntimeError("parking directory already in use by another engine")
        fpf = os.path.join(self.dir, "FINGERPRINT.json")
        if not os.path.exists(fpf):
            with open(fpf + ".tmp", "w") as f:
                f.write(self.fp_json)
            os.replace(fpf + ".tmp", fpf)
        self.scan()

    # ---------------------------------------------------------------- paths / index
    def path(self, kind: str, key: str) -> str:
        return os.path.join(self.dir, kind, key[:2], f"{key}.{'kvb' if kind == 'kv' else 'gdn'}")

    def peer_path(self, kind: str, key: str) -> str | None:
        # A peer owns its index and eviction. Probe immutable final names only.
        if self.peer is None:
            return None
        if not self.peer_verified:
            try:
                with open(os.path.join(self.peer, "FINGERPRINT.json")) as f:
                    if f.read() != self.fp_json:
                        return None
            except OSError:
                return None
            self.peer_verified = True
        return os.path.join(self.peer, kind, key[:2], f"{key}.{'kvb' if kind == 'kv' else 'gdn'}")

    def has(self, kind: str, key: str) -> bool:
        if (kind, key) in self.idx:
            return True
        path = self.peer_path(kind, key)
        return path is not None and os.path.isfile(path)

    def scan(self) -> None:
        """Rebuild the index from headers (restart / another process wrote earlier). Deletes temp files and files
        whose header does not parse or belongs to another fingerprint."""
        n_bad = 0
        for kind in ("kv", "gdn"):
            base = os.path.join(self.dir, kind)
            for sub in os.listdir(base):
                d = os.path.join(base, sub)
                for fn in os.listdir(d) if os.path.isdir(d) else ():
                    p = os.path.join(d, fn)
                    if ".tmp." in fn:
                        _unlink(p)
                        continue
                    h = self._read_header(p)
                    if (h is None or h.get("fp") != self.fp or h.get("kind") != kind
                            or not isinstance(h.get("key"), str) or len(h["key"]) != 64
                            or any(c not in "0123456789abcdef" for c in h["key"])
                            or p != self.path(kind, h["key"]) or type(h.get("depth")) is not int
                            or h["depth"] < 0 or type(h.get("payload")) is not int or h["payload"] <= 0
                            or not isinstance(h.get("parts"), list) or not h["parts"]
                            or any(type(n) is not int or n < 0 for n in h["parts"])
                            or sum(h["parts"]) != h["payload"] or self.verify and
                            (not isinstance(h.get("crc32"), list) or len(h["crc32"]) != len(h["parts"])
                             or any(type(n) is not int or not 0 <= n <= 0xffffffff for n in h["crc32"]))):
                        _unlink(p)
                        n_bad += 1
                        continue
                    sz = os.path.getsize(p)
                    if sz != HDR + int(h["payload"]):
                        _unlink(p)  # torn file
                        n_bad += 1
                        continue
                    self.idx[(kind, h["key"])] = Entry(sz, int(h.get("depth", 0)), h.get("parent"),
                                                       os.path.getmtime(p) - int(h.get("depth", 0)) * 1e-6, kind)
                    self.bytes += sz
        self.stats["scan_bad"] += n_bad
        with self.lock:
            self._read_leases()
            self.stats["retain_leases"], self.stats["retain_bytes"] = len(self.leases), self._held_bytes(self.leases)
        self.evict_to(self.max_bytes)

    @staticmethod
    def _read_header(p: str):
        try:
            with open(p, "rb") as f:
                raw = f.read(HDR)
            h = json.loads(raw.rstrip(b"\0").decode())
            return h if h.get("magic") == MAGIC and int(h.get("version", -1)) == FORMAT_VERSION else None
        except Exception:  # noqa: BLE001
            return None

    def touch_chain(self, keys: list[str]) -> None:
        now = time.time()
        with self.lock:
            for d, k in enumerate(keys):
                for kind in ("kv", "gdn"):
                    e = self.idx.get((kind, k))
                    if e is not None:
                        e.last = now - d * 1e-6

    # ---------------------------------------------------------------- retained contexts
    def _lease_path(self, context: str) -> str:
        return os.path.join(self.lease_dir, context + ".json")

    def _read_leases(self) -> None:
        """Bring self.leases in line with the lease files, if they changed (lock held). Expired leases go. The files
        are compared by name, time and size: the directory's own time is too coarse to show a delete made in the same
        clock tick as this store's last write. A lease directory that is gone holds no leases (and is made again)."""
        try:
            with os.scandir(self.lease_dir) as it:
                seen = {e.name: (e.stat().st_mtime_ns, e.stat().st_size) for e in it if e.name.endswith(".json")}
        except FileNotFoundError:
            seen = {}
            try:
                os.makedirs(os.path.join(self.lease_dir, "wanted"), exist_ok=True)
            except OSError:
                pass
        except OSError:
            seen = None                                        # cannot look now: keep what is known, still expire it
        now = time.time()
        if seen is not None and seen != self._leases_seen:
            self._leases_seen, found = seen, {}
            for fn in seen:
                context = fn[:-5]
                try:
                    with open(os.path.join(self.lease_dir, fn)) as f:
                        lease = json.load(f)
                except FileNotFoundError:                      # ended between the listing and the read
                    continue
                except OSError:                                # could not be read this time: the lease stands
                    if context in self.leases:
                        found[context] = self.leases[context]
                    self._leases_seen = None
                    continue
                except ValueError:
                    lease = None
                if (isinstance(lease, dict) and isinstance(lease.get("keys"), list) and lease["keys"]
                        and all(isinstance(k, str) and len(k) == 64 for k in lease["keys"])
                        and isinstance(lease.get("expires"), (int, float))):
                    found[context] = lease
                else:
                    _unlink(os.path.join(self.lease_dir, fn))
            self.stats["retain_released"] += sum(c not in found for c in self.leases)
            self.leases = found
        for context in [c for c, lease in self.leases.items() if lease["expires"] <= now]:
            del self.leases[context]
            _unlink(self._lease_path(context))
            self.stats["retain_expired"] += 1
        # The budget holds for leases read from files too (a restart with a smaller shelf): the oldest give way.
        while self.leases and self._held_bytes(self.leases) > self.retain_bytes:
            oldest = min(self.leases, key=lambda c: self.leases[c].get("renewed", 0))
            del self.leases[oldest]
            _unlink(self._lease_path(oldest))
            self.stats["retain_displaced"] += 1
        if len(self.leases) != self.stats["retain_leases"]:
            self.stats["retain_leases"], self.stats["retain_bytes"] = len(self.leases), self._held_bytes(self.leases)
        # Old requests of a wanted lease that never finished here (cancelled, routed elsewhere) leave their file behind.
        if now - getattr(self, "_wanted_swept", 0) > 600:
            self._wanted_swept = now
            wanted = os.path.join(self.lease_dir, "wanted")
            try:
                for fn in os.listdir(wanted):
                    try:
                        if now - os.path.getmtime(os.path.join(wanted, fn)) > 6 * 3600:
                            _unlink(os.path.join(wanted, fn))
                    except OSError:
                        pass
            except OSError:
                pass

    def _kept(self, leases=None) -> tuple[set, set]:
        """(KV keys, GDN keys) no eviction may take: the chains of the live leases (lock held)."""
        kv, gdn = set(), set()
        for lease in (self.leases if leases is None else leases).values():
            kv.update(lease["keys"])
            deepest = [k for k in reversed(lease["keys"]) if ("gdn", k) in self.idx][:self.KEEP_GDN]
            gdn.update(deepest)
        return kv, gdn

    def _held_bytes(self, leases) -> int:
        """What these leases hold or will hold. A block or checkpoint that is not written yet counts as one of the
        usual size (the largest written so far, else what the caller said a block weighs)."""
        kv, gdn = self._kept(leases)
        usual = {"kv": self.block_hint, "gdn": 0}
        for (kind, _), e in self.idx.items():
            if e.size > usual[kind]:
                usual[kind] = e.size
        total = sum(self.idx[("kv", k)].size if ("kv", k) in self.idx else usual["kv"] for k in kv)
        for lease in leases.values():
            have = [self.idx[("gdn", k)].size for k in lease["keys"] if k in gdn and ("gdn", k) in self.idx]
            total += sum(have) + max(0, min(self.KEEP_GDN, len(lease["keys"])) - len(have)) * usual["gdn"]
        return total

    def wanted(self, request_id: str) -> dict | None:
        """The lease asked for with this request (written by the gateway), once: the file is consumed."""
        if not request_id or "/" in request_id or request_id.startswith("."):
            return None
        p = os.path.join(self.lease_dir, "wanted", request_id + ".json")
        try:
            with open(p) as f:
                want = json.load(f)
        except (OSError, ValueError):
            return None
        _unlink(p)
        context = want.get("context") if isinstance(want, dict) else None
        if not (isinstance(context, str) and 8 <= len(context) <= 64 and all(c in "0123456789abcdef" for c in context)):
            return None
        ttl = want.get("ttl_s")
        want["ttl_s"] = float(ttl) if isinstance(ttl, (int, float)) and 0 < ttl < 1e9 else 86400.0
        return want

    def retain(self, context: str, keys: list[str], ttl_s: float, **about) -> bool:
        """Hold this chain for `context` until the lease ends: replaces the context's earlier lease (its chain grew).
        All leases together stay within the retain budget: the ones renewed longest ago give way to this one. A chain
        that alone is larger than the budget is refused, and the context is then not retained at all (its earlier
        lease ends too: a lease that can never be renewed would hold the shelf until it expires)."""
        now = time.time()
        lease = {"context": context, "keys": list(keys), "expires": now + max(60.0, float(ttl_s)), "renewed": now, **about}
        with self.lock:
            self._read_leases()
            after, gone = {**self.leases, context: lease}, []
            while (held := self._held_bytes(after)) > self.retain_bytes and len(after) > 1:
                gone.append(min((c for c in after if c != context), key=lambda c: after[c].get("renewed", 0)))
                del after[gone[-1]]
            if held > self.retain_bytes:
                self.stats["retain_refused"] += 1
                if self.leases.pop(context, None) is not None:
                    _unlink(self._lease_path(context))
                    self._leases_seen = None
                self.stats["retain_leases"] = len(self.leases)
                return False
            tmp = f"{self._lease_path(context)}.tmp.{os.getpid()}"
            try:
                with open(tmp, "w") as f:
                    json.dump(lease, f)
                os.replace(tmp, self._lease_path(context))
            except OSError:                                    # nothing changed: the leases that would have given way stand
                _unlink(tmp)
                self.stats["retain_failed"] += 1
                return False
            for other in gone:
                _unlink(self._lease_path(other))
                self.stats["retain_displaced"] += 1
            self.leases = after
            self._leases_seen = None                           # read again at the next eviction: cheap, and never stale
            # The context was just used: its blocks are the newest on the shelf again. A chain that later loses its
            # lease must not be the first to go because it still carries the time it was written.
            for d, k in enumerate(lease["keys"]):
                for kind in ("kv", "gdn"):
                    e = self.idx.get((kind, k))
                    if e is not None:
                        e.last = now - d * 1e-6
            self.stats["retain_set"] += 1
            self.stats["retain_leases"], self.stats["retain_bytes"] = len(after), held
        return True

    def release(self, context: str) -> None:
        with self.lock:
            if self.leases.pop(context, None) is not None:
                self.stats["retain_released"] += 1
            _unlink(self._lease_path(context))
            self.stats["retain_leases"] = len(self.leases)

    def evict_to(self, budget: int, protect: set | None = None) -> int:
        freed = 0
        with self.lock:
            if self.bytes <= budget:
                return 0
            self._read_leases()
            keep_kv, keep_gdn = self._kept()
            order = sorted(self.idx.items(), key=lambda kv: kv[1].last)
            spared = False
            for (kind, key), e in order:
                if self.bytes <= budget:
                    break
                if protect and key in protect:
                    continue
                if key in (keep_kv if kind == "kv" else keep_gdn):
                    spared = True                              # older than what goes now, and kept: the point of a lease
                    continue
                for kd in ((kind,) if kind == "gdn" else ("kv", "gdn")):  # a KV block takes its GDN checkpoint along
                    e2 = self.idx.pop((kd, key), None)
                    if e2 is not None:
                        _unlink(self.path(kd, key))
                        self.bytes -= e2.size
                        freed += e2.size
                        self.stats["evicted_" + kd] += 1
            self.stats["evict_skipped_retained"] += spared     # evictions that passed over a retained context
        return freed

    # ---------------------------------------------------------------- write
    def write(self, kind: str, key: str, parts: list[torch.Tensor], parent: str | None = None, depth: int = 0,
              meta: dict | None = None) -> int:
        """Write parts (contiguous CPU tensors, pinned or not) as one file. Returns bytes written (0 if present).
        meta: optional JSON-able extras stored in the header (packed tier: per-layer byte lengths)."""
        if (kind, key) in self.idx:
            return 0
        views = [_bytes_view(t) for t in parts]
        sizes = [len(v) for v in views]
        crcs = [zlib.crc32(v) for v in views] if self.verify else []
        hdr = {"magic": MAGIC, "version": FORMAT_VERSION, "fp": self.fp, "kind": kind, "key": key, "parent": parent,
               "depth": depth, "payload": sum(sizes), "parts": sizes, "crc32": crcs, "created": time.time()}
        if meta is not None:
            hdr["meta"] = meta
        raw = json.dumps(hdr).encode()
        assert len(raw) < HDR, "disk tier header overflow"
        p = self.path(kind, key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        need = HDR + sum(sizes)
        if need > self.max_bytes:
            return 0
        self.evict_to(self.max_bytes - need)
        if self.bytes + need > self.max_bytes:                 # everything else on the shelf is retained
            self.stats["write_skipped_full"] += 1
            return 0
        tmp = f"{p}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(tmp, "wb", buffering=0) as f:
                _write_all(f, raw + b"\0" * (HDR - len(raw)))
                for v in views:
                    _write_all(f, v)
                if self.fsync:
                    os.fsync(f.fileno())
            with self.lock:
                os.replace(tmp, p)
                self.idx[(kind, key)] = Entry(need, depth, parent, time.time() - depth * 1e-6, kind)
                self.bytes += need
        except OSError:
            _unlink(tmp)
            self.stats["write_err"] += 1
            raise
        self.stats["write_" + kind] += 1
        self.stats["write_bytes"] += need
        _fadvise_dontneed(p)
        return need

    # ---------------------------------------------------------------- read
    def read_into(self, kind: str, key: str, dsts) -> bool:
        """Read a file straight into the given CPU tensors (sizes must match the parts). False (and the file is
        deleted) on a missing, torn, foreign or corrupt file -- the caller falls back to recompute.
        dsts may be a callable(header) -> list of tensors (packed tier: sizes come from the header)."""
        peer = self.peer_path(kind, key) if (kind, key) not in self.idx else None
        p = peer or self.path(kind, key)
        opened = None
        try:
            with open(p, "rb", buffering=0) as f:
                opened = os.fstat(f.fileno())
                h = json.loads(f.read(HDR).rstrip(b"\0").decode())
                if callable(dsts):
                    if not isinstance(h, dict) or h.get("magic") != MAGIC or h.get("fp") != self.fp or h.get("key") != key:
                        raise ValueError("header mismatch")
                    dsts = dsts(h)
                if (not isinstance(h, dict) or h.get("magic") != MAGIC or h.get("fp") != self.fp or h.get("key") != key
                        or h.get("version") != FORMAT_VERSION
                        or self.verify and len(h.get("crc32", [])) != len(dsts)
                        or h.get("kind") != kind or list(h["parts"]) != [t.numel() * t.element_size() for t in dsts]):
                    raise ValueError("header mismatch")
                for i, t in enumerate(dsts):
                    v = _bytes_view(t)
                    n = 0
                    while n < len(v):
                        r = f.readinto(v[n:])
                        if not r:
                            raise ValueError("short read")
                        n += r
                    if self.verify and zlib.crc32(v) != h["crc32"][i]:
                        raise ValueError(f"crc mismatch part {i}")
                if f.read(1):
                    raise ValueError("trailing data")
            _fadvise_dontneed(p)
            size = HDR + sum(int(x) for x in h["parts"])
            with self.lock:
                self.stats["read_" + kind] += 1
                self.stats["read_bytes"] += size
                if peer:
                    self.stats["peer_read_" + kind] += 1
                    self.stats["peer_read_bytes"] += size
            return True
        except (OSError, ValueError, KeyError, TypeError) as ex:
            self.stats["read_bad"] += 1
            if peer:
                self.stats["peer_read_failed"] += 1
            elif opened is not None:
                self.drop(kind, key, opened)
            elif isinstance(ex, FileNotFoundError):
                with self.lock:
                    if not os.path.exists(p):
                        stale = self.idx.pop((kind, key), None)
                        if stale is not None:
                            self.bytes -= stale.size
            self.last_error = f"{kind}/{key[:12]}: {ex!r}"
            return False

    def drop(self, kind: str, key: str, opened=None) -> None:
        path = self.path(kind, key)
        with self.lock:
            if opened is not None:
                try:
                    if not os.path.samestat(opened, os.stat(path)):
                        return
                except FileNotFoundError:
                    pass
            _unlink(path)
            e = self.idx.pop((kind, key), None)
            if e is not None:
                self.bytes -= e.size


def _write_all(stream, data):
    remaining = memoryview(data)
    while remaining:
        count = stream.write(remaining)
        if not count:
            raise OSError("incomplete parking file write")
        remaining = remaining[count:]


def _unlink(p: str) -> None:
    try:
        os.unlink(p)
    except OSError:
        pass


def _fadvise_dontneed(p: str) -> None:
    """Persisted / restored blocks must not squat in the page cache (MemAvailable is the VM's binding limit)."""
    try:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


# ------------------------------------------------------------------------------------------------ resume planning
def plan_resume(keys: list[str | None], local_blocks: int, in_ram, on_disk, gdn_at, max_blocks: int,
                min_blocks: int) -> tuple[int, list[int]] | None:
    """Pure function (unit-tested). Blocks b = 0.. of a prompt, key keys[b].
      local_blocks : blocks already hit by vLLM's own lookup (GPU + host prefix cache, incl. a GDN checkpoint)
      in_ram(b)    : block b's host copy is in the host prefix cache
      on_disk(b)   : block b has a .kvb file
      gdn_at(b)    : a GDN checkpoint exists (RAM store or disk) for the boundary that ends with block b
      max_blocks   : never resume past this many blocks (prompt_len - 1 tokens: one token must be computed)
      min_blocks   : minimum gain (blocks) that makes a disk load worth it
    Returns (resume_blocks, blocks_to_load_from_disk) or None. resume_blocks = d: blocks [0, d) will be a prefix hit
    after the load, ending exactly at a GDN checkpoint (the hybrid model needs the recurrent state there)."""
    end = local_blocks
    while end < min(len(keys), max_blocks) and keys[end] is not None and (in_ram(end) or on_disk(end)):
        end += 1
    for d in range(end, local_blocks, -1):
        if d - local_blocks < min_blocks:
            return None
        if gdn_at(d - 1):
            load = [b for b in range(local_blocks, d) if not in_ram(b)]
            return d, load
    return None


# ------------------------------------------------------------------------------------------------ IO executor
class DiskIO:
    """Thread pool for reads (parallel streams: the VM's virtio disk gave ~100-190 MB/s per cold sequential stream,
    ~1.1 GB/s with >= 4 concurrent streams) and one writer thread (persist never competes with more than one
    reader stream's worth of bandwidth)."""

    def __init__(self, threads: int = 4):
        self.rpool = cf.ThreadPoolExecutor(max_workers=max(1, threads), thread_name_prefix="sk-disk-r")
        self.wpool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="sk-disk-w")
        self.cpool = cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="sk-disk-c")  # resume coordinators

    def coord(self, fn, *a) -> cf.Future:
        return self.cpool.submit(fn, *a)

    def read_many(self, fns) -> list[cf.Future]:
        return [self.rpool.submit(f) for f in fns]

    def write(self, fn) -> cf.Future:
        return self.wpool.submit(fn)

    def shutdown(self):
        self.rpool.shutdown(wait=False, cancel_futures=True)
        self.cpool.shutdown(wait=False, cancel_futures=True)
        self.wpool.shutdown(wait=True)
