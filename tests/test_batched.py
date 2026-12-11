import functools
import hashlib
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import bblean._cpp_tree
from bblean.bitbirch import BitBirch
from bblean.cli import app
from bblean.fingerprints import (
    make_fake_fingerprints,
    pack_fingerprints,
    unpack_fingerprints,
)
from bblean.merges import DiameterMerge
from bblean.similarity import centroid_from_sum
from bblean.utils import _env_var_is_on

_HAS_CPP_TREE = bblean._cpp_tree._cpp_bitbirch is not None
if not _HAS_CPP_TREE and _env_var_is_on("BITBIRCH_CANT_SKIP_CPP_TESTS"):
    raise ImportError("The C++ BitBirch tree is not available")
pytestmark = pytest.mark.skipif(
    not _HAS_CPP_TREE, reason="C++ BitBirch tree not available"
)

_SEED = 12620509540149709235

# sha256 of the labels that nvmolkit.clustering.bitbirch gives to _fps(20000), as
# int64, with clusters numbered by their first member. Keys: (threshold,
# branching_factor, batch_size)
_NVMOLKIT_LABELS_SHA256 = {
    (0.3, 50, 1024): "006d996db793e9966c93bae4fd3dd54bd57c26682b1fa4884aefb90264026b79",
    (0.3, 7, 256): "e34dfc6d6a11a3365c33b80af0d07bdff4aaeef681e6d3e745516c32b7a69af7",
    (0.5, 50, 777): "79ed11ce306109474b6f288ac8dd49d204e9a586b3238d72cb770fa5b2bd310b",
    (
        0.3,
        254,
        4096,
    ): "3decbcea45365b79fc2025c67a44d97c0230616b5992898b9f6ae97843aba758",
}


@functools.cache
def _fps(n: int) -> np.ndarray:
    return make_fake_fingerprints(n, n_features=2048, seed=_SEED, pack=True)


def _labels_by_first_member(tree: BitBirch, n: int) -> np.ndarray:
    # Label of each fingerprint, with clusters numbered in the order of their
    # smallest member, so that the labels do not depend on the order of the clusters
    labels = np.empty(n, dtype=np.int64)
    for c, members in enumerate(tree.get_cluster_mol_ids()):
        labels[members] = c
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse].astype(np.int64)


# 20000 fingerprints are more than the rows after which the fingerprints of a batch
# that chose the same subcluster are merged together, so this also checks that those
# merges do not depend on the number of threads
@pytest.mark.parametrize("num_threads", [1, 2, 4])
@pytest.mark.parametrize("params", list(_NVMOLKIT_LABELS_SHA256))
def test_batched_fit_equals_nvmolkit(
    params: tuple[float, int, int], num_threads: int
) -> None:
    threshold, branching_factor, batch_size = params
    fps = _fps(20000)
    tree = BitBirch(
        threshold=threshold,
        branching_factor=branching_factor,
        batch_size=batch_size,
        num_threads=num_threads,
    ).fit(fps)
    labels = _labels_by_first_member(tree, len(fps))
    assert hashlib.sha256(labels.tobytes()).hexdigest() == (
        _NVMOLKIT_LABELS_SHA256[params]
    )


@pytest.mark.parametrize("n_features", [8, 1024, 1032, 2048])
def test_batched_fit_leaf_subclusters(n_features: int) -> None:
    fps = make_fake_fingerprints(2000, n_features=n_features, seed=_SEED, pack=True)
    trees = [
        BitBirch(threshold=0.4, branching_factor=10, batch_size=64, num_threads=t).fit(
            fps, n_features=n_features
        )
        for t in (1, 4)
    ]
    ids = trees[0].get_cluster_mol_ids()
    assert trees[1].get_cluster_mol_ids() == ids
    assert sorted(i for c in ids for i in c) == list(range(len(fps)))
    unpacked = unpack_fingerprints(fps, n_features)
    for bf, members in zip(trees[0]._get_leaf_bfs(), ids):
        linear_sum = unpacked[members].sum(axis=0, dtype=np.uint64)
        assert bf.mol_indices == members
        assert bf.n_samples == len(members)
        assert np.array_equal(bf.linear_sum, linear_sum)
        assert np.array_equal(
            bf.packed_centroid, centroid_from_sum(linear_sum, len(members), pack=True)
        )


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_batched_fit_tied_split(batch_size: int) -> None:
    # 4 fingerprints without common bits, so all similarities are 0 and each is its
    # own cluster. The 4th overflows the only leaf. The expected split, worked out
    # by hand: the seeds are the first least similar pair, 0 and 1; 2 is as similar
    # to both, and goes to the first of two halves of the same size; 3 goes to the
    # smaller half
    fps = np.zeros((4, 4), dtype=np.uint8)
    fps[np.arange(4), np.arange(4)] = 255
    tree = BitBirch(
        threshold=0.5, branching_factor=3, batch_size=batch_size, num_threads=2
    ).fit(fps)
    assert tree.get_cluster_mol_ids(sort=False) == [[0], [2], [1], [3]]


@pytest.mark.parametrize("num_threads", [1, 2])
def test_batched_fit_group_merge(num_threads: int) -> None:
    # Fingerprints that chose the same subcluster are merged together, or one by
    # one if the merge test fails for them together. This starts after 16384
    # fingerprints: here A, then 16383 copies of Z, which shares no bits with the
    # rest. Then B and C in the same batch. Each has 4 bits in common with A and 8
    # in total: similarity 0.5, so both choose the cluster of A.
    # A, B and C together: 2 bits are on in 3 of them, 4 bits in 2 and 4 bits in
    # 1, which gives 2 * 3 + 4 * 1 = 10 pairs of common bits and 4 * 2 + 4 * 2 =
    # 16 pairs of mismatched bits. The merge test value is 10 / 26 = 0.385
    bits = {
        "A": [0, 1, 2, 3, 4, 5],
        "B": [0, 1, 2, 3, 6, 7],
        "C": [0, 1, 4, 5, 8, 9],
        "Z": [16, 17, 18, 19, 20, 21],
    }
    fps = np.zeros((16386, 64), dtype=np.uint8)
    for row, name in ((0, "A"), (slice(1, 16384), "Z"), (16384, "B"), (16385, "C")):
        fps[row, bits[name]] = 1
    fps = pack_fingerprints(fps)
    zs = list(range(1, 16384))

    def clusters(threshold: float) -> list[list[int]]:
        tree = BitBirch(
            threshold=threshold,
            branching_factor=50,
            batch_size=4096,
            num_threads=num_threads,
        ).fit(fps)
        return sorted(sorted(c) for c in tree.get_cluster_mol_ids())

    # 0.385 >= 0.38: B and C are merged with A together
    assert clusters(0.38) == [[0, 16384, 16385], zs]
    # 0.385 < 0.45: one by one. B is merged (0.5 >= 0.45), then C is tested with A
    # and B, which is the same test as before: C starts a new cluster
    assert clusters(0.45) == [[0, 16384], zs, [16385]]


def test_batched_fit_inputs(tmp_path: Path) -> None:
    def new_tree() -> BitBirch:
        return BitBirch(
            threshold=0.3, branching_factor=20, batch_size=128, num_threads=2
        )

    fps = _fps(3000)
    expect = new_tree().fit(fps).get_cluster_mol_ids()
    tree = new_tree().fit(unpack_fingerprints(fps), input_is_packed=False)
    assert tree.get_cluster_mol_ids() == expect
    assert new_tree().fit(list(fps)).get_cluster_mol_ids() == expect
    np.save(tmp_path / "fps.npy", fps)
    assert new_tree().fit(tmp_path / "fps.npy").get_cluster_mol_ids() == expect
    tree = new_tree().fit(fps, reinsert_indices=range(10, 3010))
    assert tree.get_cluster_mol_ids() == [[i + 10 for i in c] for c in expect]
    # Like serial fits, only as many fingerprints as indices are fitted
    tree = new_tree().fit(fps, reinsert_indices=range(1000))
    assert tree.num_fitted_fps == 1000
    assert (
        tree.get_cluster_mol_ids() == new_tree().fit(fps[:1000]).get_cluster_mol_ids()
    )
    # Like serial fits, an empty list of indices fits nothing, and the tree can
    # still be fitted
    tree = new_tree().fit(fps, reinsert_indices=[])
    assert tree.num_fitted_fps == 0
    assert tree.fit(fps).get_cluster_mol_ids() == expect
    # Batches and threads beyond the number of fingerprints have no effect
    tree = BitBirch(
        threshold=0.3, branching_factor=20, batch_size=2**40, num_threads=10**6
    ).fit(fps[:200])
    assert tree.get_cluster_mol_ids() == (
        BitBirch(threshold=0.3, branching_factor=20, batch_size=200, num_threads=1)
        .fit(fps[:200])
        .get_cluster_mol_ids()
    )


@pytest.mark.filterwarnings("ignore:(Saving|Loading) large BitBIRCH")
def test_batched_fit_then_serial_methods(tmp_path: Path) -> None:
    fps = _fps(5000)
    tree = BitBirch(threshold=0.3, branching_factor=20, batch_size=256, num_threads=2)
    tree.fit(fps[:4000])
    ids = tree.get_cluster_mol_ids()
    assert tree.num_fitted_fps == 4000
    for k, c in enumerate(ids, 1):
        assert (tree.get_assignments()[c] == k).all()
    tree.save(tmp_path / "tree.pkl")
    copy = BitBirch.load(tmp_path / "tree.pkl")
    assert copy.get_cluster_mol_ids() == ids
    with pytest.raises(ValueError, match="unfitted tree"):
        tree.fit(fps)
    tree.batch_size = None
    copy.batch_size = None
    tree.fit(fps[4000:])
    copy.fit(fps[4000:])
    assert tree.num_fitted_fps == 5000
    assert tree.get_cluster_mol_ids() == copy.get_cluster_mol_ids()
    tree.refine_inplace(fps)
    tree.recluster_inplace(iterations=1)
    assert sorted(i for c in tree.get_cluster_mol_ids() for i in c) == list(range(5000))
    tree.reset()
    tree.batch_size = 256
    assert tree.fit(fps[:4000]).get_cluster_mol_ids() == ids


class _CustomMerge(DiameterMerge):
    pass


def test_batched_fit_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    fps = _fps(100)
    with pytest.raises(ValueError, match="batch_size"):
        BitBirch(batch_size=0)
    with pytest.raises(ValueError, match="num_threads"):
        BitBirch(batch_size=16, num_threads=0)
    with pytest.raises(ValueError, match="batch_size"):
        BitBirch(batch_size=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_threads"):
        BitBirch(batch_size=16, num_threads="2")  # type: ignore[arg-type]
    assert BitBirch(batch_size=np.int64(16)).batch_size == 16  # type: ignore[arg-type]
    # The attributes are checked again by fit
    tree = BitBirch(batch_size=16)
    tree.batch_size = 0
    with pytest.raises(ValueError, match="batch_size"):
        tree.fit(fps)
    tree.batch_size = 16
    tree.num_threads = -1
    with pytest.raises(ValueError, match="num_threads"):
        tree.fit(fps)
    assert not tree.is_init
    with pytest.raises(ValueError, match="'diameter'"):
        BitBirch(batch_size=16, merge_criterion="radius").fit(fps)
    with pytest.raises(ValueError, match="'diameter'"):
        BitBirch(batch_size=16, merge_criterion=_CustomMerge()).fit(fps)
    with pytest.raises(ValueError, match="branching_factor"):
        BitBirch(batch_size=16, branching_factor=2).fit(fps)
    with pytest.raises(ValueError, match="weights"):
        BitBirch(batch_size=16).fit(fps, weights=[2] * len(fps))
    with pytest.raises(ValueError, match="only contain 0 and 1"):
        BitBirch(batch_size=16).fit(unpack_fingerprints(fps) * 2, input_is_packed=False)
    assert "batch_size=16" in repr(BitBirch(batch_size=16))
    monkeypatch.setattr(bblean._cpp_tree, "_cpp_bitbirch", None)
    with pytest.raises(ValueError, match="C\\+\\+ extensions"):
        BitBirch(batch_size=16).fit(fps)


def test_batched_fit_releases_gil() -> None:
    fps = _fps(60000)
    tree = BitBirch(threshold=0.5, branching_factor=50, batch_size=777, num_threads=1)
    ticks = 0
    done = threading.Event()

    def tick() -> None:
        nonlocal ticks
        while not done.wait(0.001):
            ticks += 1

    thread = threading.Thread(target=tick)
    thread.start()
    try:
        before = ticks
        tree.fit(fps)
        during = ticks - before
    finally:
        done.set()
        thread.join()
    # The fit takes hundreds of ms. With the GIL held the other thread would run at
    # most once or twice
    assert during >= 10


class _Interrupt(Exception):
    pass


@pytest.mark.skipif(
    not hasattr(signal, "setitimer"), reason="requires signal.setitimer"
)
def test_batched_fit_handles_signals() -> None:
    def handler(signum: int, frame: object) -> None:
        raise _Interrupt

    fps = _fps(60000)
    tree = BitBirch(threshold=0.5, branching_factor=50, batch_size=777, num_threads=1)
    previous = signal.signal(signal.SIGALRM, handler)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.02)
        start = time.perf_counter()
        with pytest.raises(_Interrupt):
            tree.fit(fps)
        interrupted_after = time.perf_counter() - start
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert not tree.is_init
    # The interrupted fit leaves nothing behind
    start = time.perf_counter()
    ids = tree.fit(fps).get_cluster_mol_ids()
    assert interrupted_after < time.perf_counter() - start
    assert sorted(i for c in ids for i in c) == list(range(len(fps)))


_THREADS_FAIL_SCRIPT = r"""
import resource
from bblean.bitbirch import BitBirch
from bblean.fingerprints import make_fake_fingerprints

fps = make_fake_fingerprints(3000, n_features=2048, seed=1, pack=True)
kwargs = dict(threshold=0.3, branching_factor=20, batch_size=128)
expect = BitBirch(num_threads=2, **kwargs).fit(fps).get_cluster_mol_ids()
with open("/proc/self/statm") as f:
    size = int(f.read().split()[0]) * resource.getpagesize()
# Not enough address space for the stacks of 3000 threads
resource.setrlimit(resource.RLIMIT_AS, (size + 64 * 2**20, resource.RLIM_INFINITY))
tree = BitBirch(num_threads=3000, **kwargs)
try:
    tree.fit(fps)
except Exception as e:
    print("raised", type(e).__name__)
assert not tree.is_init
tree.num_threads = 2
assert tree.fit(fps).get_cluster_mol_ids() == expect
print("fitted")
"""


@pytest.mark.skipif(sys.platform != "linux", reason="uses /proc and RLIMIT_AS")
def test_batched_fit_raises_if_threads_cant_start(tmp_path: Path) -> None:
    # Import the same bblean as this process, not one found in the working dir
    bblean_parent = str(Path(bblean._cpp_tree.__file__).parents[1])
    result = subprocess.run(
        [sys.executable, "-c", _THREADS_FAIL_SCRIPT],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": bblean_parent},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split("\n")[:2] == ["raised RuntimeError", "fitted"]


def test_batched_cli(tmp_path: Path) -> None:
    fps = _fps(3000)
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    np.save(one / "fingerprints.npy", fps)
    np.save(two / "a.npy", fps[:1000])
    np.save(two / "b.npy", fps[1000:])
    expect = (
        BitBirch(threshold=0.3, branching_factor=50, batch_size=256, num_threads=2)
        .fit(fps)
        .get_cluster_mol_ids()
    )
    runner = CliRunner()
    for d in (one, two):
        out = d / "out"
        args = ["run", str(d), "-o", str(out), "-b", "50", "-t", "0.3"]
        args += ["--batch-size", "256", "--threads", "2", "--no-monitor-mem"]
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        with open(out / "clusters.pkl", "rb") as f:
            assert pickle.load(f) == expect
    out = one / "out-refine"
    args = ["run", str(one), "-o", str(out), "-b", "50", "-t", "0.3"]
    args += ["--batch-size", "256", "--refine-rounds", "1", "--no-monitor-mem"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    with open(out / "clusters.pkl", "rb") as f:
        ids = pickle.load(f)
    assert sorted(i for c in ids for i in c) == list(range(len(fps)))
