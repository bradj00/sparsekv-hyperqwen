# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sparsekv-hyperqwen contributors
"""CPU regression for the S13 experimental connector. Run with the isolated checkout on PYTHONPATH."""
import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sparsekv import disk_tier, tier_connector


class ParkingReaders(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = disk_tier.DiskStore(self.tmp.name, 1048576, {})
        self.addCleanup(self.store._owner.close)
        self.io = disk_tier.DiskIO(2)
        self.addCleanup(self.io.shutdown)
        self.connector = SimpleNamespace(disk_io=self.io, disk=self.store)
        self.keys = [hashlib.sha256(bytes([n])).hexdigest() for n in range(2)]
        self.job = dict(hbs=[0, 1], kx=self.keys, gslot=0, gx=self.keys[-1])
        with torch.inference_mode():
            self.host = torch.zeros((2, 8), dtype=torch.uint8)
            self.sketch = torch.zeros_like(self.host)
            self.gdn = torch.zeros((3, 8), dtype=torch.uint8)
        self.rt = SimpleNamespace(
            wait_fence=lambda _: True,
            sketch_part_templates=lambda: [torch.empty_like(self.sketch[0])],
            block_kv_parts=lambda b: [self.host[b]],
            write_sketch_rows=lambda b, parts: self.sketch[b].copy_(parts[0]),
            mamba_slot_parts=lambda slot: list(self.gdn.unbind()),
        )
        self.expected_kv = torch.arange(16, dtype=torch.uint8).reshape(2, 8)
        self.expected_sketch = self.expected_kv + 21
        self.expected_gdn = torch.arange(24, dtype=torch.uint8).reshape(3, 8) + 40
        for i, key in enumerate(self.keys):
            self.store.write("kv", key, [self.expected_kv[i], self.expected_sketch[i]])
        self.store.write("gdn", self.keys[-1], list(self.expected_gdn.unbind()))

    def load(self):
        return self.io.coord(tier_connector.HostTierConnector._disk_load_job, self.connector, self.job, SimpleNamespace(synchronize=lambda: None))

    def test_peer_live_writer_immutable_read_and_failure(self):
        with tempfile.TemporaryDirectory() as root:
            reader = disk_tier.DiskStore(root, 1048576, {}, peer_root=self.tmp.name)
            self.addCleanup(reader._owner.close)
            foreign = disk_tier.DiskStore(root, 1048576, {"revision": "different"}, peer_root=self.tmp.name)
            self.addCleanup(foreign._owner.close)
            key = self.keys[0]
            self.assertFalse(foreign.has("kv", key))
            target = [torch.empty_like(self.expected_kv[0]), torch.empty_like(self.expected_sketch[0])]
            self.assertTrue(reader.has("kv", key))
            self.assertTrue(reader.read_into("kv", key, target))
            self.assertTrue(torch.equal(target[0], self.expected_kv[0]))
            self.assertTrue(torch.equal(target[1], self.expected_sketch[0]))
            self.assertEqual(reader.stats["peer_read_kv"], 1)
            self.assertEqual(reader.bytes, 0)
            path = self.store.path("kv", key)
            with open(path, "r+b") as f:
                f.seek(-1, 2)
                f.write(b"z")
            self.assertFalse(reader.read_into("kv", key, target))
            self.assertTrue(reader.has("kv", key))
            self.store.drop("kv", key)
            self.assertFalse(reader.has("kv", key))
            self.store.write("kv", key, self.expected_kv.unbind())
            self.assertTrue(reader.read_into("kv", key, target))
            self.assertTrue(torch.equal(target[1], self.expected_kv[1]))

    def test_reader_restores_inference_tensors_and_boundary_state(self):
        with patch.object(tier_connector, "_RT", self.rt):
            self.assertTrue(self.load().result(timeout=5))
        for actual, expected in ((self.host, self.expected_kv), (self.sketch, self.expected_sketch),
                                 (self.gdn, self.expected_gdn)):
            self.assertTrue(torch.equal(actual, expected))

    def test_scheduler_persist_restart_resume_and_corrupt_gdn_fallback(self):
        # Exercise actual scheduler match/poll and writer/reader threads. Only the
        # CUDA event and physical host/sketch/GDN pages are replaced on CPU.
        tc = tier_connector
        scheduler = object.__new__(tc.HostTierConnector)
        scheduler.disk_cfg = {"min_tokens": 4, "hold_s": 60, "write": "finish", "reserve_blocks": 0}
        scheduler.bs, scheduler.hash_k = 4, 1
        scheduler.req_obj = {}
        scheduler._dwrites, scheduler._fin_pending, scheduler._dloads = [], [], {}
        scheduler._disk_parked = set()
        scheduler.disk_io, scheduler.disk = self.io, self.store
        hashes = [bytes.fromhex(k) for k in self.keys]
        req = SimpleNamespace(request_id="returning", num_prompt_tokens=9, block_hashes=hashes)
        scheduler.req_obj[req.request_id] = req
        step = SimpleNamespace(scheduled_new_reqs=[])
        completed = SimpleNamespace(record=lambda stream: None, synchronize=lambda: None)
        self.rt.dev = "cpu"
        self.rt.read_sketch_rows = lambda hb: [self.sketch[hb]]
        with (patch.object(tc, "_RT", self.rt), patch.object(torch.cuda, "Event", return_value=completed),
              patch.object(torch.cuda, "current_stream", return_value=None)):
            for k in self.keys:
                self.store.drop("kv", k)
            self.store.drop("gdn", self.keys[-1])
            with torch.inference_mode():
                self.host.copy_(self.expected_kv)
                self.sketch.copy_(self.expected_sketch)
                self.gdn.copy_(self.expected_gdn)
            scheduler.hc = tc.HostCache(2)
            scheduler.sreq = {req.request_id: {"host": {i: scheduler.hc.alloc(h) for i, h in enumerate(hashes)}}}
            ms = tc.MambaHostStore(1)
            ms.save(hashes[-1], {0: 1})
            ms.pending_saves.clear()
            with patch.object(tc, "_MAMBA_HOST", ms):
                scheduler._disk_persist(req)
                self.assertTrue(scheduler.has_pending_push_work())
                scheduler._disk_poll(step)
                scheduler._dwrites[0][0].result(timeout=5)
                scheduler._disk_poll(step)
                self.assertFalse(ms.pinned)
                self.assertFalse(scheduler.has_pending_push_work())
            self.store._owner.close()
            restored = disk_tier.DiskStore(self.tmp.name, 1048576, {})
            self.addCleanup(restored._owner.close)
            scheduler.disk = restored
            self.assertEqual(len(restored.idx), 3)
            for corrupt in (False, True):
                if corrupt:
                    with open(restored.path("gdn", self.keys[-1]), "r+b") as f:
                        f.seek(-1, 2)
                        f.write(bytes([0]))
                with torch.inference_mode():
                    self.host.zero_()
                    self.sketch.zero_()
                    self.gdn.zero_()
                scheduler._dloads.clear()
                scheduler.hc = tc.HostCache(2)
                ms = tc.MambaHostStore(1)
                with patch.object(tc, "_MAMBA_HOST", ms):
                    self.assertEqual(scheduler.get_num_new_matched_tokens(req, 0), (None, False))
                    if not corrupt:
                        twin = SimpleNamespace(request_id="twin", num_prompt_tokens=9, block_hashes=hashes)
                        self.assertEqual(scheduler.get_num_new_matched_tokens(twin, 0), (None, False))
                        self.assertNotIn("twin", scheduler._dloads)
                    job = scheduler._dloads[req.request_id]
                    self.assertEqual(job["fut"].result(timeout=5), not corrupt)
                    scheduler._disk_poll(step)
                    if corrupt:
                        self.assertEqual(job["state"], "failed")
                        self.assertFalse(scheduler.hc.h2b)
                        self.assertFalse(ms.h2s)
                        self.assertEqual(ms.free, [0])
                        self.assertEqual(scheduler.hc.ref, [0, 0])
                    else:
                        self.assertEqual(job["state"], "done")
                        self.assertEqual(set(scheduler.hc.h2b), set(hashes))
                        self.assertEqual(ms.lookup(hashes[-1]), 0)
                        self.assertTrue(torch.equal(self.host, self.expected_kv))
                        self.assertTrue(torch.equal(self.sketch, self.expected_sketch))
                        self.assertTrue(torch.equal(self.gdn, self.expected_gdn))
                        scheduler._disk_poll(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id=req.request_id)]))
                        self.assertFalse(ms.pinned)
                        self.assertEqual(scheduler.hc.ref, [0, 0])

    def test_writer_handles_short_writes_and_restart_rejects_bad_headers(self):
        class ShortWriter(io.BytesIO):
            def write(self, data):
                return super().write(data[:7])

        writer = ShortWriter()
        disk_tier._write_all(writer, b"short writes need retry")
        self.assertEqual(writer.getvalue(), b"short writes need retry")
        with self.assertRaises(OSError):
            disk_tier._write_all(SimpleNamespace(write=lambda data: 0), b"abc")

        path = self.store.path("kv", self.keys[0])
        with open(path, "r+b") as f:
            header = json.loads(f.read(disk_tier.HDR).rstrip(bytes([0])))
            del header["depth"]
            f.seek(0)
            f.write(json.dumps(header).encode().ljust(disk_tier.HDR, bytes([0])))
        with open(self.store.path("kv", self.keys[1]), "r+b") as f:
            f.seek(0)
            f.write(b"[]".ljust(disk_tier.HDR, bytes([0])))
        self.assertFalse(self.store.read_into("kv", self.keys[1], [self.host[1], self.sketch[1]]))
        self.store._owner.close()
        reopened = disk_tier.DiskStore(self.tmp.name, 1048576, {})
        self.addCleanup(reopened._owner.close)
        self.assertFalse(reopened.has("kv", self.keys[0]))
        self.assertFalse(os.path.exists(path))
        self.assertTrue(reopened.has("gdn", self.keys[-1]))

    def test_init_retries_after_lazy_sketch_registration(self):
        tc = tier_connector
        scheduler = object.__new__(tc.HostTierConnector)
        scheduler.hc = tc.HostCache(4)
        scheduler.req_obj = {}
        scheduler.hash_k = 1
        scheduler.bs = 864
        fake_runtime = SimpleNamespace(sketch={}, L=1, disk_stream=True, mamba_host={0: [1]}, disk_layout=lambda: {})
        mc = SimpleNamespace(model=self.tmp.name, dtype="bf16")
        scheduler._vllm_config = SimpleNamespace(model_config=mc, cache_config=SimpleNamespace(cache_dtype="int8"))
        config = os.path.join(self.tmp.name, "config.json")
        with open(config, "w") as f:
            f.write("{}")
        env = {"SPARSE_TIER_DISK_DIR": self.tmp.name, "SPARSE_TIER_DISK_REVISION": "test", "SPARSE_BASIS": config}
        with (patch.object(tc, "_RT", fake_runtime), patch.object(tc, "_MAMBA_HOST", tc.MambaHostStore(2)),
              patch.dict(os.environ, env), patch.object(tc, "sparse_layer_ids", return_value=[0])):
            scheduler._disk_init()
            self.assertTrue(scheduler._disk_waiting_for_runtime)
            fake_runtime.sketch[0] = (0, 0)
            with patch.object(tc.HostTierConnector, "_disk_match", return_value=(0, False)):
                scheduler.get_num_new_matched_tokens(SimpleNamespace(request_id="first"), 0)
            self.assertFalse(scheduler._disk_waiting_for_runtime)
            self.assertIsNotNone(scheduler.disk)
            self.assertFalse(scheduler.has_pending_push_work())
            scheduler.disk_io.shutdown()
            scheduler.disk._owner.close()

    def test_background_persist_preserves_active_host_headroom(self):
        tc = tier_connector
        scheduler = object.__new__(tc.HostTierConnector)
        scheduler.disk_cfg = {"write": "finish", "reserve_blocks": 1}
        scheduler.disk = self.store
        scheduler._dwrites = []
        scheduler.bs, scheduler.hash_k = 4, 1
        scheduler._vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=16))
        scheduler.hc = tc.HostCache(4)
        hashes = [bytes.fromhex(k) for k in self.keys]
        req = SimpleNamespace(request_id="finish", num_prompt_tokens=9, block_hashes=hashes)
        active = SimpleNamespace(request_id="active", num_prompt_tokens=12, sampling_params=SimpleNamespace(max_tokens=4))
        scheduler.req_obj = {"finish": req, "active": active}
        scheduler.sreq = {"finish": {"host": {i: scheduler.hc.alloc(h) for i, h in enumerate(hashes)}},
                          "active": {"host": {0: scheduler.hc.alloc(None)}}}
        for key in self.keys:
            self.store.drop("kv", key)
        with patch.object(tc, "_MAMBA_HOST", tc.MambaHostStore(1)):
            scheduler._disk_persist(req)
            self.assertEqual(self.store.stats["persist_skipped_pressure"], 1)
            self.assertFalse(scheduler.has_pending_push_work())
            del scheduler.sreq["active"]
            scheduler._disk_persist(req)
            self.assertTrue(scheduler.has_pending_push_work())
            scheduler._disk_persist(req)
            self.assertEqual(len(scheduler._dpending), 1)
            self.assertEqual(self.store.stats["persist_skipped_busy"], 1)

    def test_retained_context_survives_eviction_until_released(self):
        """A leased chain is never taken by the LRU, whatever passes through; released or expired, it goes like the rest."""
        store, block = self.store, torch.zeros(60000, dtype=torch.uint8)
        key = lambda n: hashlib.sha256(b"k%d" % n).hexdigest()
        chain = [key(n) for n in range(4)]                   # the long-lived context: 4 blocks, checkpoints at the last two
        for d, k in enumerate(chain):
            store.write("kv", k, [block], chain[d - 1] if d else None, d)
        for k in chain[-2:]:
            store.write("gdn", k, [block[:1000]])
        os.makedirs(os.path.join(store.lease_dir, "wanted"), exist_ok=True)
        with open(os.path.join(store.lease_dir, "wanted", "bc-1.json"), "w") as f:
            json.dump({"context": "ab" * 8, "ttl_s": 3600, "class": "investigator", "session": "inv-0"}, f)
        want = store.wanted("bc-1")
        self.assertEqual(want["context"], "ab" * 8)
        self.assertIsNone(store.wanted("bc-1"))                # asked once
        self.assertTrue(store.retain(want["context"], chain, want["ttl_s"], session=want["session"]))
        for n in range(100, 140):                              # forty other blocks: far more than the shelf holds
            store.write("kv", key(n), [block])
        self.assertLessEqual(store.bytes, store.max_bytes)
        self.assertTrue(all(store.has("kv", k) for k in chain))
        self.assertTrue(all(store.has("gdn", k) for k in chain[-2:]))
        self.assertGreater(store.stats["evict_skipped_retained"], 0)
        # a lease request or a lease file that is not what it should be is ignored, never an error
        for name, text in (("bad-1", "[1, 2]"), ("bad-2", "{not json"), ("bad-3", json.dumps({"context": "../../x"}))):
            with open(os.path.join(store.lease_dir, "wanted", name + ".json"), "w") as f:
                f.write(text)
            self.assertIsNone(store.wanted(name))
        with open(os.path.join(store.lease_dir, "ff" * 8 + ".json"), "w") as f:
            f.write("[]")
        store.write("kv", key(150), [block])
        self.assertEqual(list(store.leases), ["ab" * 8])
        self.assertFalse(os.path.exists(os.path.join(store.lease_dir, "ff" * 8 + ".json")))
        # a restart reads the lease from its file and keeps holding the chain
        store._owner.close()
        again = disk_tier.DiskStore(self.tmp.name, 1048576, {})
        self.addCleanup(again._owner.close)
        self.assertEqual(list(again.leases), ["ab" * 8])
        for n in range(200, 240):
            again.write("kv", key(n), [block])
        self.assertTrue(all(again.has("kv", k) for k in chain))
        # a context that alone is larger than the retain budget is refused; the first stays held
        big = [key(n) for n in range(300, 312)]
        self.assertFalse(again.retain("cd" * 8, big, 3600))
        self.assertEqual(again.stats["retain_refused"], 1)
        self.assertEqual(list(again.leases), ["ab" * 8])
        # two more that fit one at a time: the lease renewed longest ago gives way, the newest are held
        for name, first in (("0a" * 8, 500), ("0b" * 8, 600)):
            other = [key(n) for n in range(first, first + 4)]
            for d, k in enumerate(other):
                again.write("kv", k, [block], other[d - 1] if d else None, d)
            self.assertTrue(again.retain(name, other, 3600))
        self.assertEqual(sorted(again.leases), ["0a" * 8, "0b" * 8])
        self.assertEqual(again.stats["retain_displaced"], 1)
        self.assertFalse(os.path.exists(again._lease_path("ab" * 8)))
        self.assertTrue(again.retain("ab" * 8, chain, 3600))   # it returns and renews: now the oldest of the others goes
        self.assertEqual(sorted(again.leases), ["0b" * 8, "ab" * 8])
        again.release("0b" * 8)
        # the gateway ends the context by deleting its lease file: the chain is ordinary LRU data again
        os.unlink(again._lease_path("ab" * 8))
        for n in range(400, 440):
            again.write("kv", key(n), [block])
        self.assertFalse(any(again.has("kv", k) for k in chain))
        self.assertEqual(again.leases, {})

    def test_leases_survive_trouble_around_them(self):
        """Missing directories, unreadable files, a failed lease write and a smaller budget after a restart."""
        import shutil
        store, block = self.store, torch.zeros(60000, dtype=torch.uint8)
        key = lambda n: hashlib.sha256(b"t%d" % n).hexdigest()
        chains = {name: [key(first + n) for n in range(3)] for name, first in (("1a" * 8, 0), ("2b" * 8, 10))}
        for chain in chains.values():
            for d, k in enumerate(chain):
                store.write("kv", k, [block], chain[d - 1] if d else None, d)
        self.assertTrue(store.retain("1a" * 8, chains["1a" * 8], 3600))
        # a lease file that cannot be read this once: the lease stands and is read again later
        real_open = open
        def broken(path, *a, **k):
            if str(path).endswith("1a" * 8 + ".json") and not a and not k:
                raise OSError(24, "Too many open files")
            return real_open(path, *a, **k)
        with patch("builtins.open", broken):
            for n in range(100, 120):
                store.write("kv", key(n), [block])
        self.assertEqual(list(store.leases), ["1a" * 8])
        self.assertTrue(os.path.exists(store._lease_path("1a" * 8)))
        self.assertTrue(all(store.has("kv", k) for k in chains["1a" * 8]))
        # the directory of lease requests is gone: writing goes on, nothing raises
        shutil.rmtree(os.path.join(store.lease_dir, "wanted"))
        store._wanted_swept = 0
        store.write("kv", key(200), [block])
        self.assertIsNone(store.wanted("bc-x"))
        # a lease that would displace another cannot be written: nothing changes, the other is still held
        store.retain_bytes = 4 * 64096
        with patch("os.replace", side_effect=OSError(28, "No space left on device")):
            self.assertFalse(store.retain("2b" * 8, chains["2b" * 8], 3600))
        self.assertEqual(list(store.leases), ["1a" * 8])
        self.assertTrue(os.path.exists(store._lease_path("1a" * 8)))
        self.assertEqual((store.stats["retain_failed"], store.stats["retain_displaced"]), (1, 0))
        # all leases gone with their directory: none is held any longer, and the directory is made again
        shutil.rmtree(store.lease_dir)
        for n in range(300, 340):
            store.write("kv", key(n), [block])
        self.assertEqual(store.leases, {})
        self.assertFalse(any(store.has("kv", k) for k in chains["1a" * 8]))
        self.assertTrue(os.path.isdir(os.path.join(store.lease_dir, "wanted")))
        # a restart with a budget the leases on file no longer fit in: the oldest give way, writes go on
        store.retain_bytes = store.max_bytes
        for name, first in (("3c" * 8, 400), ("4d" * 8, 410)):
            chain = [key(first + n) for n in range(4)]
            for d, k in enumerate(chain):
                store.write("kv", k, [block], chain[d - 1] if d else None, d)
            self.assertTrue(store.retain(name, chain, 3600))
        store._owner.close()
        small = disk_tier.DiskStore(self.tmp.name, 1048576, {}, retain_bytes=5 * 64096)
        self.addCleanup(small._owner.close)
        self.assertEqual(list(small.leases), ["4d" * 8])
        self.assertEqual(small.write("kv", key(500), [block]), 64096)
        # a context that has outgrown the budget is not retained at all: its earlier lease ends
        grown = [key(410 + n) for n in range(4)] + [key(600 + n) for n in range(4)]
        self.assertFalse(small.retain("4d" * 8, grown, 3600))
        self.assertEqual(small.leases, {})
        self.assertFalse(os.path.exists(small._lease_path("4d" * 8)))

    def test_a_renewed_lease_makes_its_chain_the_newest(self):
        store, block = self.store, torch.zeros(60000, dtype=torch.uint8)
        key = lambda n: hashlib.sha256(b"n%d" % n).hexdigest()
        chain = [key(n) for n in range(3)]
        for d, k in enumerate(chain):
            store.write("kv", k, [block], chain[d - 1] if d else None, d)
        for n in range(100, 106):
            store.write("kv", key(n), [block])                 # written after the chain: newer than it
        self.assertTrue(store.retain("5e" * 8, chain, 3600))
        store.release("5e" * 8)                                # no lease any more, but it was used last
        for n in range(200, 211):                              # more than fits: the oldest five go
            store.write("kv", key(n), [block])
        self.assertTrue(all(store.has("kv", k) for k in chain))
        self.assertFalse(any(store.has("kv", key(n)) for n in range(100, 104)))

    def test_expired_lease_and_full_shelf(self):
        store, block = self.store, torch.zeros(60000, dtype=torch.uint8)
        key = lambda n: hashlib.sha256(b"e%d" % n).hexdigest()
        chain = [key(n) for n in range(3)]
        for d, k in enumerate(chain):
            store.write("kv", k, [block], chain[d - 1] if d else None, d)
        self.assertTrue(store.retain("ef" * 8, chain, 3600))
        with open(store._lease_path("ef" * 8)) as f:           # its time is over (the file is what counts)
            lease = dict(json.load(f), expires=1.0)
        with open(store._lease_path("ef" * 8), "w") as f:
            json.dump(lease, f)
        for n in range(100, 140):
            store.write("kv", key(n), [block])
        self.assertFalse(any(store.has("kv", k) for k in chain))
        self.assertEqual(store.stats["retain_expired"], 1)
        self.assertFalse(os.path.exists(store._lease_path("ef" * 8)))
        # everything on the shelf is retained: a further write is skipped, not an error, and nothing retained goes
        full = [key(n) for n in range(500, 508)]
        for d, k in enumerate(full):
            store.write("kv", k, [block], full[d - 1] if d else None, d)
        store.retain_bytes = store.max_bytes
        self.assertTrue(store.retain("f0" * 8, full, 3600))
        for n in range(600, 640):
            store.write("kv", key(n), [block])
        self.assertTrue(all(store.has("kv", k) for k in full))
        store.max_bytes = store.bytes                          # the shelf shrinks to what is held
        self.assertEqual(store.write("kv", key(700), [torch.zeros(900000, dtype=torch.uint8)]), 0)
        self.assertGreater(store.stats["write_skipped_full"], 0)
        self.assertTrue(all(store.has("kv", k) for k in full))

    def test_finished_request_of_a_retained_class_takes_a_lease_even_when_writers_are_busy(self):
        tc = tier_connector
        scheduler = object.__new__(tc.HostTierConnector)
        scheduler.disk_cfg = {"write": "finish", "reserve_blocks": 0}
        scheduler.disk = self.store
        scheduler._dwrites = [object()]                        # one writer allowed, and it is busy
        scheduler.bs, scheduler.hash_k = 4, 1
        scheduler._vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=16))
        scheduler.hc = tc.HostCache(4)
        hashes = [bytes.fromhex(k) for k in self.keys]
        rid = "chatcmpl-bc-" + "0" * 32 + "-970fa2c2"
        req = SimpleNamespace(request_id=rid, num_prompt_tokens=9, block_hashes=hashes)
        scheduler.req_obj = {rid: req}
        scheduler.sreq = {rid: {"host": {i: scheduler.hc.alloc(h) for i, h in enumerate(hashes)}}}
        for key in self.keys:
            self.store.drop("kv", key)
        with patch.object(tc, "_MAMBA_HOST", tc.MambaHostStore(1)), patch.dict(os.environ, {"SPARSE_TIER_DISK_PENDING_WRITES": "1"}):
            scheduler._disk_persist(req)                       # not retained: skipped, no lease
            self.assertEqual(self.store.stats["persist_skipped_busy"], 1)
            self.assertEqual(self.store.leases, {})
            with open(os.path.join(self.store.lease_dir, "wanted", "bc-" + "0" * 32 + ".json"), "w") as f:
                json.dump({"context": "12" * 16, "ttl_s": 86400, "class": "investigator", "session": "sess/agent-0/x"}, f)
            scheduler._disk_persist(req)                       # retained: written although the writer is busy
            self.assertEqual(self.store.stats["persist_skipped_busy"], 1)
            self.assertEqual(len(scheduler._dpending), 1)
            lease = self.store.leases["12" * 16]
            self.assertEqual(lease["keys"], self.keys)
            self.assertEqual([k for k, *_ in scheduler._dpending[0][0]], self.keys)
            # blocks the peer's shelf holds are written here too for a retained context (a lease protects one shelf)
            scheduler._dpending.clear()
            with patch.object(self.store, "has", return_value=True):
                scheduler._disk_persist(req)                   # not retained: the peer has them, nothing to write
                self.assertEqual(len(scheduler._dpending), 0)
                with open(os.path.join(self.store.lease_dir, "wanted", "bc-" + "0" * 32 + ".json"), "w") as f:
                    json.dump({"context": "12" * 16, "ttl_s": 86400}, f)
                scheduler._disk_persist(req)
                self.assertEqual([k for k, *_ in scheduler._dpending[0][0]], self.keys)
            self.assertEqual((lease["class"], lease["session"], lease["tokens"]), ("investigator", "sess/agent-0/x", 8))

    def test_coincident_turns_enqueue_latest_completed_decode_state(self):
        tc = tier_connector
        sched = object.__new__(tc.HostTierConnector)
        sched.bs = 4
        sched.hash_k = 1
        sched.disk_cfg = {"write":"finish", "reserve_blocks":0}
        sched.disk = self.store
        sched._dwrites = []
        sched.hc = tc.HostCache(12)
        sched.sreq, sched.req_obj, sched._dec = {}, {}, {}
        sched._vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=8))
        ms = tc.MambaHostStore(4)
        with patch.dict(os.environ, SPARSE_TIER_DISK_PENDING_WRITES="4"), patch.object(tc, "_MAMBA_HOST", ms):
            for i in range(2):
                rid = str(i)
                hashes = [hashlib.sha256(f"{i}/{n}".encode()).digest() for n in range(2)]
                req = SimpleNamespace(request_id=rid, block_hashes=hashes, num_prompt_tokens=4,
                                      sampling_params=SimpleNamespace(max_tokens=4))
                sched.req_obj[rid] = req
                sched.sreq[rid] = {"host":{b:sched.hc.alloc(h) for b,h in enumerate(hashes)}}
                ms.save(hashes[-1], {0:1})
                ms.pending_saves.clear()
                slot = ms.h2s[hashes[-1]]
                sched._dec[rid] = {"done":[(hashes[-1],slot,8)],"pending":{}}
                sched._disk_persist(req)
                self.assertEqual(len(sched._dpending), i+1)
                self.assertEqual(sched._dpending[-1][1], [(hashes[-1].hex(),slot)])

    def test_checkpoint_only_write_and_resume_requires_contiguous_host_kv(self):
        tc = tier_connector
        for k in self.keys:
            self.store.drop("kv", k)
        self.store.drop("gdn", self.keys[-1])
        scheduler = object.__new__(tc.HostTierConnector)
        scheduler.disk_cfg = {"write": "gdn", "min_tokens": 1, "reserve_blocks": 0, "hold_s": 60}
        scheduler.bs, scheduler.hash_k = 4, 1
        scheduler._dwrites, scheduler._fin_pending, scheduler._dloads = [], [], {}
        scheduler._disk_parked = set()
        scheduler.disk_io, scheduler.disk = self.io, self.store
        hashes = [bytes.fromhex(k) for k in self.keys]
        req = SimpleNamespace(request_id="return", num_prompt_tokens=9, block_hashes=hashes)
        scheduler.req_obj, scheduler.sreq = {req.request_id: req}, {}
        scheduler.hc = tc.HostCache(2)
        step = SimpleNamespace(scheduled_new_reqs=[])
        event = SimpleNamespace(record=lambda stream: None, synchronize=lambda: None)
        self.rt.dev = "cpu"
        with (patch.object(tc, "_RT", self.rt), patch.object(torch.cuda, "Event", return_value=event),
              patch.object(torch.cuda, "current_stream", return_value=None)):
            ms = tc.MambaHostStore(1)
            ms.save(hashes[-1], {0: 1})
            ms.pending_saves.clear()
            with torch.inference_mode():
                self.gdn.copy_(self.expected_gdn)
            with patch.object(tc, "_MAMBA_HOST", ms):
                scheduler._disk_persist(req)
                self.assertEqual(scheduler.hc.ref, [0, 0])
                scheduler._disk_poll(step)
                scheduler._dwrites[0][0].result(timeout=3)
                scheduler._disk_poll(step)
            self.store._owner.close()
            reopened = disk_tier.DiskStore(self.tmp.name, 1048576, {})
            self.addCleanup(reopened._owner.close)
            scheduler.disk = reopened
            self.assertEqual(set(reopened.idx), {("gdn", self.keys[-1])})
            self.assertFalse(any(reopened.has("kv", k) for k in self.keys))
            with torch.inference_mode():
                self.gdn.zero_()
            ms = tc.MambaHostStore(1)
            with patch.object(tc, "_MAMBA_HOST", ms):
                scheduler.hc.release(scheduler.hc.alloc(hashes[-1]))
                for local_tokens in (0, 4):
                    scheduler._dloads.clear()
                    self.assertEqual(scheduler.get_num_new_matched_tokens(req, local_tokens), (0, False))
                    self.assertEqual(scheduler._dloads[req.request_id]["state"], "declined")
                    self.assertFalse(ms.h2s)
                scheduler.hc.release(scheduler.hc.alloc(hashes[0]))
                scheduler._dloads.clear()
                self.assertEqual(scheduler.get_num_new_matched_tokens(req, 0), (None, False))
                job = scheduler._dloads[req.request_id]
                self.assertEqual(job["hbs"], [])
                self.assertEqual(len(job["holds"]), 2)
                self.assertTrue(job["fut"].result(timeout=3))
                scheduler._disk_poll(step)
                self.assertEqual(job["state"], "done")
                self.assertTrue(torch.equal(self.gdn, self.expected_gdn))
                self.assertIn(hashes[-1], ms.h2s)
                scheduler._disk_poll(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id=req.request_id)]))
                self.assertEqual(scheduler.hc.ref, [0, 0])
                self.assertFalse(ms.pinned)

    def test_failed_reader_waits_for_sibling_before_releasing_slots(self):
        started, failed, finish = (threading.Event() for _ in range(3))

        def write(block, parts):
            if block == 0:
                self.assertTrue(started.wait(3))
                failed.set()
                raise RuntimeError("reader failed")
            started.set()
            self.assertTrue(finish.wait(3))

        with patch.object(tier_connector, "_RT", self.rt), patch.object(self.rt, "write_sketch_rows", write):
            result = self.load()
            try:
                self.assertTrue(failed.wait(3))
                with self.assertRaises(TimeoutError):
                    result.result(timeout=0.15)
            finally:
                finish.set()
            with self.assertRaisesRegex(RuntimeError, "reader failed"):
                result.result(timeout=3)


if __name__ == "__main__":
    unittest.main()
