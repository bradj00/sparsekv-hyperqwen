# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sparsekv-hyperqwen contributors
"""s14: the sparsekv scheduler policy as a vLLM scheduler class instead of a monkeypatch.

    vllm serve ... --scheduler-cls sparsekv.sched.SparseScheduler        (serve-sparse.sh: SPARSE_SCHEDULER_CLS=1)

schedule() applies the same PrefillYield policy object the monkeypatch path uses (tier_connector.PrefillYield.step:
one implementation, two ways to reach it). The policy is still built by the scheduler-side HostTierConnector from the
SPARSE_PREFILL_* environment and only when the tier spills, exactly as before; with this class in use
install_prefill_yield leaves Scheduler.schedule alone, so the policy is never applied twice.

SparseScheduler follows the server's async-scheduling setting: vLLM takes a custom class as given, and a plain
Scheduler subclass under --async-scheduling would run without AsyncScheduler's output placeholders. So constructing
SparseScheduler with async scheduling on returns a SparseAsyncScheduler (an AsyncScheduler subclass).

Still a vLLM patch, not this class: the short-request bypass hook inside Scheduler.schedule's two deferral points
(patches/sparse-prefill-yield-bypass.patch, Scheduler._sparse_yield_bypass).
"""
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

import os

from sparsekv import tier_connector as _tc


def _guard_need(req, held_blocks, bs, max_len, reserve):
    """Host blocks a request still needs: its tokens now plus up to `reserve` more output tokens, minus held."""
    out = int(getattr(req, "num_output_tokens", 0) or 0)
    grow = max(0, min(reserve, int(getattr(req, "max_tokens", 0) or 0) - out))
    tgt = min(int(req.num_tokens) + grow, int(max_len))
    return max(0, -(-tgt // bs) - held_blocks)


def host_gate(sched):
    """host-pool guard (SPARSE_TIER_HOST_GUARD=1, default on): before vLLM's schedule(), hold back waiting requests
    (in queue order, from the first that does not fit) whose context + growth reserve would not fit the host pool
    next to what the running requests still need. Held requests wait in the queue (their idle context stays prefix-
    cached / on the NVMe shelf); they are put back after schedule(). Nothing running: the head always goes (progress).
    Returns the held list for host_gate_restore."""
    if os.environ.get("SPARSE_TIER_HOST_GUARD", "1") != "1":
        return []
    conn = getattr(sched, "connector", None)
    hc = getattr(conn, "hc", None)
    if hc is None or not hasattr(hc, "avail") or not sched.waiting:
        return []
    bs, max_len = conn.bs, sched.max_model_len
    reserve = int(os.environ.get("SPARSE_TIER_HOST_GUARD_RESERVE", "8192"))
    avail = hc.avail()
    busy = list(sched.running) + list(getattr(sched, "kv_holding_waiting", ()) or ())
    for r in busy:
        st = conn.sreq.get(r.request_id)
        avail -= _guard_need(r, len(st["host"]) if st else 0, bs, max_len, reserve)
    held, admitted = [], 0
    dl = getattr(conn, "_dloads", None) or {}
    for w in list(sched.waiting):
        job = dl.get(w.request_id)
        if job is not None and job.get("state") in ("loading", "done") and not job.get("released"):
            continue  # guard fix 2: its restore already owns host blocks; holding it would let them time out
        if held:
            held.append(w)
            continue
        n = _guard_need(w, 0, bs, max_len, reserve)
        if n <= avail or (not busy and admitted == 0):
            avail -= n
            admitted += 1
        else:
            held.append(w)
    if held:
        sched.waiting.remove_requests(held)
        st = getattr(sched, "_host_gate_stats", None) or {"steps_held": 0, "max_held": 0}
        st["steps_held"] += 1
        st["max_held"] = max(st["max_held"], len(held))
        sched._host_gate_stats = st
        if st["steps_held"] <= 5 or st["steps_held"] % 500 == 0:
            _tc._log("sched: host-pool guard holds %d waiting request(s) (pool avail %d blocks after running needs; "
                     "held-steps %d)", len(held), avail, st["steps_held"])
    return held


def host_gate_restore(sched, held):
    for r in held:  # held were the queue's tail, in order: append back (FCFS) / re-push (priority heap)
        sched.waiting.add_request(r)


class SparseSchedulerMixin:
    """schedule() under the PrefillYield policy of this scheduler's HostTierConnector (none: plain vLLM schedule)."""

    _sparse_prefill_yield = None

    def __init__(self, *args, **kwargs):
        # before super().__init__: vLLM builds the KV connector there, and the connector builds the policy
        _tc._SCHED_CLS_ACTIVE = True
        super().__init__(*args, **kwargs)
        pol = getattr(getattr(self, "connector", None), "prefill_yield", None)
        patched = getattr(super().schedule, "_sparse_prefill_yield", None)
        if patched is not None:
            # the base schedule already carries the monkeypatch (installed earlier in this process): leave it to it
            _tc._log("sched: %s: Scheduler.schedule is already wrapped by install_prefill_yield; the scheduler class "
                     "adds nothing", type(self).__name__)
            pol = None
        self._sparse_prefill_yield = pol
        _tc._log("sched: %s in use (--scheduler-cls); prefill yield %s", type(self).__name__,
                 "applied by the scheduler class" if pol is not None
                 else ("applied by the monkeypatch" if patched is not None else "off (no spilling tier / knob 0)"))

    def schedule(self, throttle_prefills: bool = False):
        held = host_gate(self)
        try:
            pol = self._sparse_prefill_yield
            if pol is None:
                return super().schedule(throttle_prefills)
            return pol.step(self, _base_schedule, throttle_prefills)
        finally:
            host_gate_restore(self, held)


def _base_schedule(sched, throttle_prefills):
    return super(SparseSchedulerMixin, sched).schedule(throttle_prefills)


class SparseAsyncScheduler(SparseSchedulerMixin, AsyncScheduler):
    """--async-scheduling (production)."""


class SparseScheduler(SparseSchedulerMixin, Scheduler):
    """The --scheduler-cls entry point. Synchronous scheduling: this class; async scheduling: SparseAsyncScheduler."""

    def __new__(cls, *args, **kwargs):
        if cls is SparseScheduler:
            cfg = kwargs.get("vllm_config", args[0] if args else None)
            if getattr(getattr(cfg, "scheduler_config", None), "async_scheduling", False):
                # not a SparseScheduler instance, so Python does not run __init__ a second time
                return SparseAsyncScheduler(*args, **kwargs)
        return super().__new__(cls)
