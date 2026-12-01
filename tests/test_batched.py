import functools
import hashlib
import pickle
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import bblean._cpp_tree
from bblean.bitbirch import BitBirch
from bblean.cli import app
from bblean.fingerprints import make_fake_fingerprints, unpack_fingerprints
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
    labels = np.empty(n, dtype=np.int64)
    for c, members in enumerate(tree.get_cluster_mol_ids()):
        labels[members] = c
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse].astype(np.int64)


@pytest.mark.parametrize("params", list(_NVMOLKIT_LABELS_SHA256))
def test_batched_fit_equals_nvmolkit(params: tuple[float, int, int]) -> None:
    threshold, branching_factor, batch_size = params
    fps = _fps(20000)
    tree = BitBirch(
        threshold=threshold,
        branching_factor=branching_factor,
        batch_size=batch_size,
        num_threads=2,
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
