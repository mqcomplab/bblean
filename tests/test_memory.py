import os
import sys
from multiprocessing import shared_memory

import numpy as np
import psutil
import pytest

from bblean._memory import resolve_mem_metric, _process_mem_bytes


def test_resolve_mem_metric_default() -> None:
    expect = "rss-anon+swap" if sys.platform == "linux" else "rss"
    assert resolve_mem_metric(None) == expect
    assert resolve_mem_metric("rss") == "rss"


def test_resolve_mem_metric_invalid() -> None:
    with pytest.raises(ValueError):
        resolve_mem_metric("pss")


@pytest.mark.skipif(sys.platform == "linux", reason="Non-linux only")
def test_resolve_mem_metric_anon_not_linux() -> None:
    with pytest.raises(ValueError):
        resolve_mem_metric("rss-anon+swap")


@pytest.mark.skipif(sys.platform != "linux", reason="Requires /proc")
def test_process_mem_bytes_linux() -> None:
    pid = os.getpid()
    anon_before = _process_mem_bytes(pid, "rss-anon+swap", is_main=True)
    arr = np.ones(64 * 1024**2, dtype=np.uint8)
    anon_after = _process_mem_bytes(pid, "rss-anon+swap", is_main=True)
    assert anon_after - anon_before >= 32 * 1024**2
    with_shmem = _process_mem_bytes(pid, "rss-anon+swap+shmem", is_main=True)
    worker_shmem = _process_mem_bytes(pid, "rss-anon+swap+shmem", is_main=False)
    assert with_shmem >= worker_shmem
    rss = _process_mem_bytes(pid, "rss", is_main=True)
    assert rss == pytest.approx(psutil.Process(pid).memory_info().rss, rel=0.1)
    del arr


@pytest.mark.skipif(sys.platform != "linux", reason="Requires /proc")
def test_process_mem_bytes_counts_shmem_in_main_only() -> None:
    pid = os.getpid()
    main_before = _process_mem_bytes(pid, "rss-anon+swap+shmem", is_main=True)
    worker_before = _process_mem_bytes(pid, "rss-anon+swap+shmem", is_main=False)
    nbytes = 64 * 1024**2
    segment = shared_memory.SharedMemory(create=True, size=nbytes)
    try:
        np.ndarray((nbytes,), dtype=np.uint8, buffer=segment.buf)[:] = 1
        main_after = _process_mem_bytes(pid, "rss-anon+swap+shmem", is_main=True)
        worker_after = _process_mem_bytes(pid, "rss-anon+swap+shmem", is_main=False)
    finally:
        segment.close()
        segment.unlink()
    assert main_after - main_before >= nbytes // 2
    assert worker_after - worker_before < nbytes // 2
