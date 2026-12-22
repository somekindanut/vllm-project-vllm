# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import mmap
import threading
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.tiering.fs.utils import (
    make_fs_tier,
    make_offloading_spec,
    page_aligned_zero_tensor,
    run_in_background,
)
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering.base import ParentContext
from vllm.v1.kv_offload.tiering.fs import manager as fs_manager
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.fs.thread_pool import (
    BatchingDualQueueThreadPool,
    DualQueueThreadPool,
)
from vllm.v1.kv_offload.tiering.manager import JobKind, TieringTransferJob

_TIMEOUT = 5.0
_CTX = ReqContext(req_id="thread-pool-test")
_NUM_BLOCKS = 8
_BLOCK_ELEMENTS = 128 * mmap.PAGESIZE
_MOCK_OFFLOADING_SPEC = make_offloading_spec(enable_kv_cache_events=False)


class _JobSpec(NamedTuple):
    keys: tuple[int, ...]
    expected_batches: tuple[tuple[int, ...], ...] | None
    is_promotion: bool = False
    failed_key_ids: tuple[int, ...] = ()

    @property
    def chunk_ids(self) -> tuple[int, ...] | None:
        # same as keys for simplicity
        if self.expected_batches is None:
            return None
        return tuple(chain.from_iterable(self.expected_batches))


def key(n: int) -> OffloadKey:
    return make_offload_key(n.to_bytes(8, "big"), 0)


def make_job(
    job_id: int,
    keys: list[OffloadKey],
    chunk_ids: Sequence[int] | None,
    *,
    is_promotion: bool = False,
) -> TieringTransferJob:
    if is_promotion:
        slots = np.array(chunk_ids, dtype=np.int32) if chunk_ids is not None else None

        def allocate(keys, _positions, _ctx):
            return (list(keys), slots) if slots is not None else None

        return TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=job_id,
            req_context=_CTX,
            keys=keys,
            alloc_fn=allocate,
        )
    assert chunk_ids is not None
    return TieringTransferJob(
        kind=JobKind.STORE,
        job_id=job_id,
        req_context=_CTX,
        keys=keys,
        chunk_ids=np.array(chunk_ids, dtype=np.int64),
    )


def _wait_for(condition: Callable[[], bool], failure: str) -> None:
    deadline = time.monotonic() + _TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, failure
        time.sleep(0.01)


class _Gate:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def wait(self) -> None:
        self.entered.set()
        assert self.release.wait(2 * _TIMEOUT), "Worker gate was not released"


def _seed_block(tier: FileSystemTierManager, block_key: OffloadKey, value: int) -> None:
    path = Path(tier.file_mapper.get_file_name(block_key))
    path.parent.mkdir(parents=True, exist_ok=True)
    element = np.float32(value)
    path.write_bytes(element.tobytes() * (tier.block_size_bytes // element.itemsize))


@pytest.fixture
def fs_tier(tmp_path, request):
    n_read_threads, n_write_threads, num_blocks = getattr(
        request, "param", (1, 0, _NUM_BLOCKS)
    )
    blocks = page_aligned_zero_tensor(num_blocks, _BLOCK_ELEMENTS)
    parent_ctx = ParentContext(threading.Lock(), memoryview(blocks.numpy()))
    tier = make_fs_tier(
        tmp_path,
        parent_ctx,
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        n_read_threads=n_read_threads,
        n_write_threads=n_write_threads,
    )
    try:
        yield tier, blocks
    finally:
        run_in_background(tier.shutdown).result(timeout=_TIMEOUT)


@pytest.mark.parametrize("fs_tier", [(3, 3, 32)], indirect=True)
@pytest.mark.parametrize(
    "jobs",
    [
        pytest.param(
            (
                # Split a five-key load across three batches of sizes 2, 2, 1.
                _JobSpec((0, 1, 2, 3, 4), ((0, 1), (2, 3), (4,)), is_promotion=True),
                # Store two new keys in separate batches.
                _JobSpec((5, 6), ((5,), (6,))),
                # Refuse the load's CPU allocation without issuing any I/O.
                _JobSpec((7, 8, 9), None, is_promotion=True),
                # Split a four-key load across three batches of sizes 2, 1, 1.
                _JobSpec((10, 11, 12, 13), ((10, 11), (12,), (13,)), is_promotion=True),
                # Key 15 is missing. Keep the successful reads from all three batches.
                _JobSpec(
                    (14, 15, 16, 17, 18),
                    ((14, 15), (16, 17), (18,)),
                    is_promotion=True,
                    failed_key_ids=(15,),
                ),
                # Split a five-key store across three batches of sizes 2, 2, 1.
                _JobSpec((19, 20, 21, 22, 23), ((19, 20), (21, 22), (23,))),
                # Read three keys in one batch per key.
                _JobSpec((24, 25, 26), ((24,), (25,), (26,)), is_promotion=True),
                # Store a single new key in a one-block batch.
                _JobSpec((27,), ((28,),)),
            ),
            id="mixed-transfers",
        ),
    ],
)
def test_mixed_jobs_complete(fs_tier, jobs: tuple[_JobSpec, ...], monkeypatch):
    """Check I/O batches, transfer results, and data for interleaved jobs."""
    tier, blocks = fs_tier
    for chunk_id in range(len(blocks)):
        blocks[chunk_id].fill_(chunk_id)

    # Store keys to files so they can be used in promotion tests.
    seed_keys = []
    seed_chunks = []
    for j in jobs:
        if not j.is_promotion or j.expected_batches is None:
            continue
        assert j.chunk_ids is not None
        keys_chunks = zip(j.keys, j.chunk_ids)
        keys_chunks = [(k, c) for k, c in keys_chunks if k not in j.failed_key_ids]
        seed_keys.extend([key(k) for k, _ in keys_chunks])
        seed_chunks.extend([c for _, c in keys_chunks])
    tier.submit_store(make_job(0, seed_keys, seed_chunks))
    tier._pool.wait_idle()
    assert [(r.job_id, r.success) for r in tier.get_finished_jobs()] == [(0, True)]
    blocks[seed_chunks] = -1

    load_batches: list[tuple[str, ...]] = []
    store_batches: list[tuple[str, ...]] = []

    def record_batches(transfer, batches):
        def run(paths, view, offsets, block_size, use_o_direct):
            batches.append(tuple(offset // block_size for offset in offsets))
            return transfer(paths, view, offsets, block_size, use_o_direct)

        return run

    monkeypatch.setattr(
        fs_manager,
        "batch_load_block",
        record_batches(fs_manager.batch_load_block, load_batches),
    )
    monkeypatch.setattr(
        fs_manager,
        "batch_store_block",
        record_batches(fs_manager.batch_store_block, store_batches),
    )

    for job_id, spec in enumerate(jobs, start=1):
        job = make_job(
            job_id,
            [key(n) for n in spec.keys],
            spec.chunk_ids,
            is_promotion=spec.is_promotion,
        )
        submit = tier.submit_load if spec.is_promotion else tier.submit_store
        submit(job)

    tier._pool.wait_idle()

    expected_load_batches = list(
        chain.from_iterable([j.expected_batches or () for j in jobs if j.is_promotion])
    )
    assert sorted(expected_load_batches) == sorted(load_batches)
    expected_store_batches = list(
        chain.from_iterable(
            [j.expected_batches or () for j in jobs if not j.is_promotion]
        )
    )
    assert sorted(expected_store_batches) == sorted(store_batches)

    results = sorted(tier.get_finished_jobs(), key=lambda result: result.job_id)
    assert [result.job_id for result in results] == list(range(1, len(jobs) + 1))
    for spec, result in zip(jobs, results, strict=True):
        assert result.success == (not spec.failed_key_ids)
        chunk_ids = spec.chunk_ids
        if chunk_ids is None:
            assert result.transfer_bytes is None
            continue

        transferred_blocks = len(chunk_ids) - len(spec.failed_key_ids)
        assert result.transfer_bytes == transferred_blocks * tier.block_size_bytes
        if spec.failed_key_ids:
            assert set(result.successful_keys or ()) == {
                key(i) for i in spec.keys if i not in spec.failed_key_ids
            }
        if spec.is_promotion:
            for key_id, chunk_id in zip(spec.keys, chunk_ids, strict=True):
                if key_id not in spec.failed_key_ids:
                    assert torch.all(blocks[chunk_id] == key_id)


@pytest.mark.parametrize("is_load", [True, False], ids=["load", "store"])
def test_work_pop_refills_queue(monkeypatch, is_load):
    """Verify that a worker pop wakes the preparer to stage the second job."""
    io_worker_gate = _Gate()
    real_io_worker = DualQueueThreadPool._worker

    def gated_worker(work_pool, load_priority):
        io_worker_gate.wait()
        real_io_worker(work_pool, load_priority)

    populate_worker_gate = _Gate()
    real_populate_worker = BatchingDualQueueThreadPool._populate_work

    def gated_populate_worker(pool, is_load):
        populate_worker_gate.wait()
        real_populate_worker(pool, is_load)

    def run_batch():
        pass

    with monkeypatch.context() as patcher:
        patcher.setattr(DualQueueThreadPool, "_worker", gated_worker)
        patcher.setattr(
            BatchingDualQueueThreadPool, "_populate_work", gated_populate_worker
        )
        pool = BatchingDualQueueThreadPool(
            n_read_threads=int(is_load),
            n_write_threads=int(not is_load),
            prepare_batches_fn=lambda _job, _n_batches: [run_batch],
        )

    try:
        waker = pool._load_waker if is_load else pool._store_waker
        wait_mock = MagicMock(wraps=waker.wait)
        monkeypatch.setattr(waker, "wait", wait_mock)
        # Release populate_worker_gate and wait until waker.wait is
        # called to make sure that the worker is initialized.
        populate_worker_gate.release.set()
        _wait_for(
            lambda: wait_mock.call_count == 1,
            "populate worker hasn't reached its first wait",
        )

        work_pool = pool._work_pool
        job_q = pool._load_job_q if is_load else pool._store_job_q
        work_q = work_pool._load_q if is_load else work_pool._store_q
        staged = (1, 0) if is_load else (0, 1)
        job1 = make_job(1, [key(1)], [0], is_promotion=is_load)
        job2 = make_job(2, [key(2)], [1], is_promotion=is_load)

        pool.enqueue(job1.job_id, job1, job1.is_promotion)
        _wait_for(
            lambda: (
                pool._work_pool.num_pending_work() == staged
                and wait_mock.call_count == 2
            ),
            "populate worker hasn't reached wait for job1",
        )
        pool.enqueue(job2.job_id, job2, job2.is_promotion)
        # populate worker wakes up, sees that the work_q is full and goes
        # back to wait.
        _wait_for(
            lambda: wait_mock.call_count == 3,
            "populate worker hasn't reached wait for job2",
        )
        assert len(job_q) == 1 and len(work_q) == 1

        io_worker_gate.release.set()

        run_in_background(pool.wait_idle).result(timeout=_TIMEOUT)
        results = pool.get_finished()
        assert [(r.job_id, r.success) for r in results] == [(1, True), (2, True)]
    finally:
        populate_worker_gate.release.set()
        io_worker_gate.release.set()
        run_in_background(pool.shutdown).result(timeout=_TIMEOUT)


@contextmanager
def _gate_allocate(chunk_ids: list) -> Generator[tuple[_Gate, Callable]]:
    gate = _Gate()

    def allocate(keys, _positions, _ctx):
        gate.wait()
        return list(keys), chunk_ids

    try:
        yield gate, allocate
    finally:
        gate.release.set()


@contextmanager
def _gate_store(monkeypatch: pytest.MonkeyPatch, chunk_id: int) -> Generator[_Gate]:
    gate = _Gate()
    real_store = fs_manager.batch_store_block

    def gated_store(paths, view, offsets, block_size, use_o_direct):
        assert len(offsets) == 1
        if offsets[0] // block_size == chunk_id:
            gate.wait()
        return real_store(paths, view, offsets, block_size, use_o_direct)

    monkeypatch.setattr(fs_manager, "batch_store_block", gated_store)
    try:
        yield gate
    finally:
        gate.release.set()


def test_wait_idle_waits_for_preparation_and_io(fs_tier, monkeypatch):
    """Hold load materialization and store I/O until wait_idle reaches each stage."""
    tier, _ = fs_tier
    pool = tier._pool

    populate_wait_mock = MagicMock(wraps=pool._idle.wait)
    monkeypatch.setattr(pool._idle, "wait", populate_wait_mock)

    wait_idle_finished = False
    real_wait_idle = pool.wait_idle

    def wait_idle_with_epilogue():
        nonlocal wait_idle_finished
        real_wait_idle()
        wait_idle_finished = True

    monkeypatch.setattr(pool, "wait_idle", wait_idle_with_epilogue)

    work_pool = pool._work_pool
    io_wait_mock = MagicMock(wraps=work_pool._idle.wait)
    monkeypatch.setattr(work_pool._idle, "wait", io_wait_mock)

    store_chunk_id = 0
    load_chunk_id = 1

    with (
        _gate_store(monkeypatch, store_chunk_id) as store_gate,
        _gate_allocate([load_chunk_id]) as (alloc_gate, alloc_fn),
    ):
        tier.submit_store(make_job(1, [key(1)], [store_chunk_id]))
        assert store_gate.entered.wait(_TIMEOUT), "The store did not start"

        _seed_block(tier, key(2), 0)
        tier.submit_load(
            TieringTransferJob(2, _CTX, [key(2)], JobKind.PROMOTION, alloc_fn)
        )
        assert alloc_gate.entered.wait(_TIMEOUT), "The alloc did not start"

        idle = run_in_background(pool.wait_idle)
        _wait_for(
            lambda: populate_wait_mock.call_count >= 1, "wait_idle did not trigger wait"
        )
        # wait_idle must be stuck waiting for the ongoing load-allocation
        assert io_wait_mock.call_count == 0
        assert not wait_idle_finished

        alloc_gate.release.set()

        # With the alloc gate released, populate should have submitted
        # the load job to the work_pool and should now be waiting on
        # the work_pool.
        _wait_for(lambda: len(work_pool._load_q) == 1, "work did not reach work_pool")
        _wait_for(
            lambda: io_wait_mock.call_count == 1, "did not enter worker wait idle"
        )
        assert not wait_idle_finished

        store_gate.release.set()

        # All jobs should finish.
        idle.result(timeout=_TIMEOUT)

    results = sorted(tier.get_finished_jobs(), key=lambda result: result.job_id)
    assert [(r.job_id, r.success) for r in results] == [(1, True), (2, True)]


def test_shutdown_stops_preparation_and_io(fs_tier, monkeypatch):
    """Check shutdown while both preparation and I/O are active.

    Both sets of threads must exit, the active store must finish, and queued
    jobs must be discarded.
    """
    tier, _ = fs_tier
    pool = tier._pool
    work_pool = pool._work_pool

    shutdown_finished = False
    real_shutdown = pool.shutdown

    def shutdown_with_epilogue(wait: bool = True):
        nonlocal shutdown_finished
        real_shutdown(wait)
        shutdown_finished = True

    monkeypatch.setattr(pool, "shutdown", shutdown_with_epilogue)

    store_chunk_id = 0
    load_chunk_id = 2
    with (
        _gate_store(monkeypatch, store_chunk_id) as store_gate,
        _gate_allocate([load_chunk_id]) as (alloc_gate, gated_alloc_fn),
    ):
        # Gated store
        tier.submit_store(make_job(1, [key(1)], [store_chunk_id]))
        # Store queued in work pool
        tier.submit_store(make_job(2, [key(2)], [1]))
        # Gated load in materialization
        _seed_block(tier, key(3), 0)
        tier.submit_load(
            TieringTransferJob(3, _CTX, [key(3)], JobKind.PROMOTION, gated_alloc_fn)
        )

        assert store_gate.entered.wait(_TIMEOUT), "The first store did not start"
        _wait_for(lambda: bool(work_pool._store_q), "The second store was not staged")
        assert alloc_gate.entered.wait(_TIMEOUT), "Did not reach load alloc"

        assert (
            not pool._load_job_q
            and not pool._store_job_q
            and not work_pool._load_q
            and bool(work_pool._store_q)
        )

        stopped = run_in_background(tier.shutdown)
        _wait_for(lambda: pool._stop, "Shutdown did not stop job pool")
        assert not shutdown_finished
        alloc_gate.release.set()

        _wait_for(
            lambda: all(not thread.is_alive() for thread in pool._threads),
            "shutdown didn't kill pool threads",
        )
        assert not shutdown_finished

        _wait_for(lambda: work_pool._stop, "Shutdown did not stop the I/O pool")
        assert not shutdown_finished
        store_gate.release.set()

        stopped.result(timeout=_TIMEOUT)
    assert all(not thread.is_alive() for thread in pool._threads + work_pool._threads)
    assert not pool._load_job_q and not pool._store_job_q
    assert work_pool.num_pending_work() == (0, 0)
    assert [(r.job_id, r.success) for r in tier.get_finished_jobs()] == [(1, True)]
