# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sparsekv-hyperqwen contributors
"""Host-pool guard CPU tests (no GPU).

PYTHONPATH=<tree> CUDA_VISIBLE_DEVICES= venv/bin/python sparsekv/test_host_guard_cpu.py

Reproduces the deep-stress crash ("tier: host KV pool exhausted (all host blocks referenced)" raised from
_plan_req inside build_connector_meta -> EngineDeadError) and shows that the request now waits instead:
A. HostCache full of referenced blocks: alloc still raises (the old crash path), _plan_req no longer does; it stops
   mirroring at the first block it cannot place and counts it; after a preempted request gives its blocks back
   (_release_preempted) the starved request mirrors the rest.
B. host_gate (scheduler side) holds waiting requests, from the first that does not fit, in queue order; restores them
   in order (FCFS and priority queues); lets the head through when nothing runs (progress).
C. SparseSchedulerMixin.schedule applies the gate around the base schedule and restores the queue even if schedule
   raises.
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from sparsekv import tier_connector as tc  # noqa: E402
from sparsekv import sched as sk  # noqa: E402
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, PriorityRequestQueue  # noqa: E402

NS = types.SimpleNamespace
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def conn_with(nblocks, bs=4):
    c = tc.HostTierConnector.__new__(tc.HostTierConnector)
    c.hc, c.sreq, c.req_obj, c.bs, c.margin, c.hash_k = tc.HostCache(nblocks), {}, {}, bs, 0, 1
    c.freed, c.freed_dirty, c.safe = {}, set(), {}
    return c


def meta():
    return NS(maps={}, copies={}, nhit=0)


def req(rid, nblocks, tag):
    return NS(request_id=rid, block_hashes=[f"{tag}{i}" for i in range(nblocks)])


# ---- A: the crash path and the safety net
c = conn_with(4)
c.req_obj["A"], c.req_obj["B"] = req("A", 4, "a"), req("B", 3, "b")
c._plan_req(meta(), "A", 16, True)                     # A mirrors 4 blocks: pool full, all referenced
check(c.hc.avail() == 0 and len(c.sreq["A"]["host"]) == 4, "A holds the whole pool (4 referenced blocks)")
try:
    c.hc.alloc("x")
    check(False, "HostCache.alloc on a full pool raises (the old crash)")
except MemoryError as e:
    check("host KV pool exhausted" in str(e), "HostCache.alloc on a full pool still raises: " + str(e)[:60])
try:
    m = meta()
    c._plan_req(m, "B", 12, True)
    check(True, "_plan_req for B on a full pool does NOT raise (was: MemoryError -> EngineDeadError)")
except MemoryError:
    check(False, "_plan_req for B on a full pool does NOT raise")
check(c.sreq["B"]["mirrored"] == 0 and c.sreq["B"]["host"] == {}, "B mirrored nothing, stopped at block 0")
check(getattr(c, "host_starved", 0) == 1, "starvation counted once")
check(not m.copies.get("B"), "no host copy planned for B")
c._release_preempted("A")                               # vLLM preempted A: its host blocks come back
check("A" not in c.sreq and c.hc.avail() == 4, "preempted A released 4 blocks (LRU, still prefix-cached)")
check(c.hc.lookup("a0") is not None, "A's prefix stays cached for its resume")
c._plan_req(meta(), "B", 12, False)
check(c.sreq["B"]["mirrored"] == 3 and len(c.sreq["B"]["host"]) == 3, "B mirrors its 3 blocks once room exists")
os.environ["SPARSE_TIER_HOST_GUARD"] = "0"
c2 = conn_with(2); c2.req_obj["Z"] = req("Z", 2, "z"); c2._plan_req(meta(), "Z", 8, True)
c2._release_preempted("Z")
check("Z" in c2.sreq, "SPARSE_TIER_HOST_GUARD=0: preemption keeps host refs (old behaviour)")
os.environ.pop("SPARSE_TIER_HOST_GUARD")


# ---- B: scheduler-side gate
class Req:  # hashable like vllm Request (identity hash)
    def __init__(self, **kw):
        self.__dict__.update(kw)


def R(rid, ntok, prio=0, arrival=0.0, out=0, maxt=0):
    return Req(request_id=rid, num_tokens=ntok, num_output_tokens=out, max_tokens=maxt, priority=prio,
               arrival_time=arrival)


class PR:  # minimal comparable request for the priority heap
    def __init__(self, rid, ntok, prio, arrival):
        self.request_id, self.num_tokens, self.num_output_tokens, self.max_tokens = rid, ntok, 0, 0
        self.priority, self.arrival_time = prio, arrival

    def __lt__(self, o):
        return (self.priority, self.arrival_time) < (o.priority, o.arrival_time)


def sched_with(conn, queue, running=()):
    return NS(connector=conn, waiting=queue, running=list(running), kv_holding_waiting=FCFSRequestQueue(),
              max_model_len=10000)


os.environ["SPARSE_TIER_HOST_GUARD_RESERVE"] = "0"
c = conn_with(10)
c.sreq["r1"] = {"host": {0: 0, 1: 1}, "mirrored": 2}
q = FCFSRequestQueue()
w1, w2, w3 = R("w1", 16), R("w2", 20), R("w3", 4)        # need 4, 5, 1 blocks; r1 needs 3 more (20 tokens, 2 held)
for w in (w1, w2, w3):
    q.add_request(w)
s = sched_with(c, q, [R("r1", 20)])
held = sk.host_gate(s)
check([r.request_id for r in s.waiting] == ["w1"], "gate keeps w1 (fits 10-3=7), holds w2 (5>3) and w3 behind it")
check([r.request_id for r in held] == ["w2", "w3"], "held in queue order")
sk.host_gate_restore(s, held)
check([r.request_id for r in s.waiting] == ["w1", "w2", "w3"], "FCFS order restored")
c = conn_with(3)
q = FCFSRequestQueue(); q.add_request(R("big", 40))
s = sched_with(c, q, [])
held = sk.host_gate(s)
check(not held and len(s.waiting) == 1, "nothing running: the head goes even if larger than the pool (progress)")
c = conn_with(10)
pq = PriorityRequestQueue()
for p in (PR("p1", 16, 0, 1.0), PR("p2", 40, 1, 2.0), PR("p3", 4, 1, 3.0)):
    pq.add_request(p)
s = sched_with(c, pq, [R("r1", 4)])
c.sreq["r1"] = {"host": {0: 0}, "mirrored": 1}
held = sk.host_gate(s)
check([r.request_id for r in held] == ["p2", "p3"], "priority queue: p2 (10 > 10-4) and p3 held")
sk.host_gate_restore(s, held)
check([r.request_id for r in s.waiting] == ["p1", "p2", "p3"], "priority order restored")
os.environ["SPARSE_TIER_HOST_GUARD_RESERVE"] = "8"
c = conn_with(10); c.sreq["r1"] = {"host": {0: 0}, "mirrored": 1}
q = FCFSRequestQueue(); q.add_request(R("w", 28, maxt=100))
s = sched_with(c, q, [R("r1", 4, maxt=100)])             # r1: (4+8)/4 - 1 held = 2 -> 8 left; w: (28+8)/4 = 9 > 8
check([r.request_id for r in sk.host_gate(s)] == ["w"], "growth reserve counted for running and waiting")
os.environ.pop("SPARSE_TIER_HOST_GUARD_RESERVE")


# ---- C: the scheduler class applies the gate and always restores
class Base:
    seen = None
    boom = False

    def schedule(self, throttle_prefills=False):
        Base.seen = [r.request_id for r in self.waiting]
        if Base.boom:
            raise RuntimeError("boom")
        return "out"


class Fake(sk.SparseSchedulerMixin, Base):
    pass


f = Fake.__new__(Fake)
c = conn_with(5); c.sreq["r1"] = {"host": {}, "mirrored": 0}
q = FCFSRequestQueue()
for w in (R("w1", 8), R("w2", 40)):
    q.add_request(w)
f.connector, f.waiting, f.running, f.kv_holding_waiting, f.max_model_len = c, q, [R("r1", 4)], FCFSRequestQueue(), 10000
f._sparse_prefill_yield = None
os.environ["SPARSE_TIER_HOST_GUARD_RESERVE"] = "0"
check(f.schedule() == "out" and Base.seen == ["w1"], "schedule() sees only what fits (w1)")
check([r.request_id for r in f.waiting] == ["w1", "w2"], "queue restored after schedule()")
Base.boom = True
try:
    f.schedule()
except RuntimeError:
    pass
check([r.request_id for r in f.waiting] == ["w1", "w2"], "queue restored even when schedule() raises")
# ---- D: guard fix 2: admission pins host hits; restores in flight are never held
c = conn_with(6)
c.req_obj["A"] = req("A", 3, "a"); c._plan_req(meta(), "A", 12, True); c._release_preempted("A")   # a0..a2 cached, LRU
check(c.hc.avail() == 6 and c.hc.lookup("a0") is not None, "A's 3 blocks cached and evictable")
ra = Req(request_id="A2", block_hashes=["a0", "a1", "a2"], num_tokens=12)
c.update_state_after_alloc(ra, None, 0)                       # vLLM admitted A2 with a 3-block host hit
for i in range(3):
    c.hc.alloc(f"x{i}")                                       # a disk restore later in the same pass takes 3 blocks
try:
    c.hc.alloc("y")
    check(False, "pinned hits are not evictable (alloc must fail, not evict a0..a2)")
except MemoryError:
    check(True, "pinned hits are not evictable: the 4th alloc fails instead of evicting A2's counted hits")
check(all(c.hc.lookup(k) is not None for k in ("a0", "a1", "a2")), "A2's hits still cached")
c.req_obj["A2"] = ra
m = meta(); c._plan_req(m, "A2", 12, True)
check(len(m.maps["A2"]) == 3 and not m.copies.get("A2"), "A2 maps its 3 hits, plans no copy (no null-block copy)")
check(not getattr(c, "_prehold", {}).get("A2"), "admission hold dropped once _plan_req holds its own refs")
check(all(c.hc.ref[c.hc.lookup(k)] == 1 for k in ("a0", "a1", "a2")), "refcounts back to exactly one owner")
os.environ["SPARSE_TIER_HOST_GUARD_RESERVE"] = "0"
c = conn_with(4); c.sreq["r1"] = {"host": {}, "mirrored": 0}
c._dloads = {"w2": {"state": "done"}}
q = FCFSRequestQueue()
for w in (R("w1", 40), R("w2", 40), R("w3", 4)):
    q.add_request(w)
s = sched_with(c, q, [R("r1", 4)])
held = sk.host_gate(s)
check([r.request_id for r in held] == ["w1", "w3"], "a request whose disk restore is done is never held")
sk.host_gate_restore(s, held)
os.environ.pop("SPARSE_TIER_HOST_GUARD_RESERVE")
print("ALL OK" if not fails else f"FAILED: {len(fails)}")
sys.exit(1 if fails else 0)
