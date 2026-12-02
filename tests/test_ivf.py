from pathlib import Path

import numpy as np
import pytest

from bblean.ivf import _py_calc_coarse_cluster_summary_scores


def test_cpp_coarse_cluster_summary_scores_match_python() -> None:
    _cpp_ivf = pytest.importorskip("bblean._cpp_ivf")
    rng = np.random.default_rng(0)
    num_summaries = 5000
    bit_freqs = rng.integers(0, 256, size=(2048, num_summaries), dtype=np.uint8)
    sizes = rng.integers(0, 40, size=num_summaries).astype(np.int64)
    mean_popcounts = rng.uniform(0, 100, size=num_summaries).astype(np.float32)
    # Includes coarse clusters with no summaries
    cuts = np.sort(rng.integers(0, num_summaries, size=70))
    offsets = np.concatenate([[0], cuts, [num_summaries]]).astype(np.int64)
    for _ in range(10):
        query = np.packbits(rng.random(2048) < 0.03)
        expect = _py_calc_coarse_cluster_summary_scores(
            query, bit_freqs, sizes, mean_popcounts, offsets, 2.0, 0.75
        )
        actual = _cpp_ivf.calc_coarse_cluster_summary_scores(
            query, bit_freqs, sizes, mean_popcounts, offsets, 2.0, 0.75
        )
        np.testing.assert_allclose(actual, expect, rtol=1e-12)


def test_cpp_query_candidates_and_sims_match_python() -> None:
    _cpp_ivf = pytest.importorskip("bblean._cpp_ivf")
    from bblean.ivf import _py_calc_query_candidates_and_sims

    rng = np.random.default_rng(0)
    num_fps = 3000
    fps = np.packbits(rng.random((num_fps, 2048)) < 0.05, axis=1)
    original_fp_idxs = rng.permutation(num_fps).astype(np.int64)
    # Includes empty coarse clusters
    cuts = np.sort(rng.integers(0, num_fps, size=40))
    offsets = np.concatenate([[0], cuts, [num_fps]]).astype(np.int64)
    for n_probe in (1, 5, 41):
        selected = rng.choice(len(offsets) - 1, size=n_probe, replace=False)
        query = np.packbits(rng.random(2048) < 0.05)
        expect = _py_calc_query_candidates_and_sims(
            fps, original_fp_idxs, offsets, selected, query
        )
        actual = _cpp_ivf.calc_query_candidates_and_sims(
            fps, original_fp_idxs, offsets, selected, query
        )
        np.testing.assert_array_equal(actual[0], expect[0])
        np.testing.assert_array_equal(actual[1], expect[1])


@pytest.mark.parametrize("compact_index", [True, False])
@pytest.mark.parametrize(
    "coarse_central_kind, summaries_per_coarse_cluster, fps_per_fine_summary",
    [
        ("centroid", 0, 0),
        ("medoid", 0, 0),
        ("centroid", 1, 0),
        ("centroid", 3, 0),
        ("centroid", 64, 0),
        ("centroid", 0, 1),
        ("centroid", 0, 4),
        ("centroid", 0, 32),
    ],
)
def test_cpp_write_coarse_cluster_files_match_python(
    tmp_path: Path,
    compact_index: bool,
    coarse_central_kind: str,
    summaries_per_coarse_cluster: int,
    fps_per_fine_summary: int,
) -> None:
    _cpp_ivf = pytest.importorskip("bblean._cpp_ivf")
    from bblean.ivf import _py_write_coarse_cluster_files

    rng = np.random.default_rng(0)
    num_fps = 3000
    # Sparse rows give gaps that need escapes, and some rows are empty
    fps = np.packbits(rng.random((num_fps, 2048)) < 0.02, axis=1)
    fps[::97] = 0
    coarse_idxs = rng.permutation(num_fps).astype(np.int64)
    # Coarse clusters of 1 and 2 fps, and more coarse clusters than fit in a batch
    # of the C++ writer
    cuts = np.unique(rng.integers(8, num_fps, size=40))
    offsets = np.concatenate([[0, 1, 3, 8], cuts, [num_fps]])
    if coarse_central_kind != "medoid":
        # Empty coarse cluster, medoids are undefined for them
        offsets = np.concatenate([offsets[:5], offsets[4:]])
    offsets = offsets.astype(np.int64)
    if fps_per_fine_summary:
        # Units of 1 fp, and units larger than fps_per_fine_summary
        unit_cuts = rng.integers(0, num_fps, size=300)
        unit_offsets = np.unique(np.concatenate([offsets, unit_cuts, [2, 4, 5]]))
    else:
        unit_offsets = offsets
    args = (
        fps,
        coarse_idxs,
        offsets,
        compact_index,
        coarse_central_kind,
        unit_offsets.astype(np.int64),
        summaries_per_coarse_cluster,
        fps_per_fine_summary,
        64,
        2,
    )
    expect_dir = tmp_path / "python"
    expect_dir.mkdir()
    _py_write_coarse_cluster_files(expect_dir, *args, 1)
    for num_io_threads in (1, 3):
        actual_dir = tmp_path / f"cpp-{num_io_threads}"
        actual_dir.mkdir()
        _cpp_ivf.write_coarse_cluster_files(actual_dir, *args, num_io_threads)
        expect_names = sorted(f.name for f in expect_dir.iterdir())
        assert sorted(f.name for f in actual_dir.iterdir()) == expect_names
        for name in expect_names:
            expect = np.load(expect_dir / name)
            actual = np.load(actual_dir / name)
            assert actual.dtype == expect.dtype
            np.testing.assert_array_equal(actual, expect, strict=True)


def test_greedy_heuristic_similarity_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    import bblean.greedy_heuristic_clustering as ghc
    from bblean.fingerprints import make_fake_fingerprints

    rng = np.random.default_rng(0)
    num_fps = 3000
    fps = make_fake_fingerprints(num_fps, seed=12345, pack=True)
    member_idxs = rng.permutation(num_fps).astype(np.int64)
    cuts = np.unique(rng.integers(1, num_fps, size=400))
    member_offsets = np.concatenate([[0], cuts, [num_fps]]).astype(np.int64)
    centrals = fps[member_idxs[member_offsets[:-1]]]
    expect = ghc.compact_greedy_heuristic_clustering(
        member_idxs, member_offsets, centrals, 20
    )
    # Chunks of 7 fine clusters, and several threads
    monkeypatch.setattr(ghc, "_SIMS_CHUNK_BYTES", 7 * 8 * 20)
    actual = ghc.compact_greedy_heuristic_clustering(
        member_idxs, member_offsets, centrals, 20, num_threads=3
    )
    np.testing.assert_array_equal(actual[0], expect[0])
    np.testing.assert_array_equal(actual[1], expect[1])


def test_compact_query_candidates_and_sims_match_packed() -> None:
    from bblean.ivf import (
        _encode_fps_as_gaps,
        _py_calc_query_candidates_and_sims,
        _py_calc_query_candidates_and_sims_compact,
    )

    rng = np.random.default_rng(0)
    num_fps = 3000
    # Sparse rows give gaps that need escapes, and some rows are empty
    fps = np.packbits(rng.random((num_fps, 2048)) < 0.01, axis=1)
    fps[::97] = 0
    original_fp_idxs = rng.permutation(num_fps).astype(np.int64)
    cuts = np.sort(rng.integers(0, num_fps, size=40))
    offsets = np.concatenate([[0], cuts, [num_fps]]).astype(np.int64)
    gap_chunks = []
    escape_chunks = []
    popcount_chunks = []
    for start, end in zip(offsets[:-1], offsets[1:]):
        gaps, escapes, popcounts = _encode_fps_as_gaps(fps[start:end])
        gap_chunks.append(gaps)
        escape_chunks.append(escapes)
        popcount_chunks.append(popcounts)
    gap_offsets = np.cumsum([0] + [len(c) for c in gap_chunks]).astype(np.int64)
    escape_offsets = np.cumsum([0] + [len(c) for c in escape_chunks]).astype(np.int64)
    compact_arrays = (
        np.concatenate(gap_chunks),
        np.concatenate(escape_chunks),
        np.concatenate(popcount_chunks),
        gap_offsets,
        escape_offsets,
    )
    assert len(compact_arrays[1]) > 0
    fns = [_py_calc_query_candidates_and_sims_compact]
    try:
        from bblean._cpp_ivf import calc_query_candidates_and_sims_compact

        fns.append(calc_query_candidates_and_sims_compact)
    except ImportError:
        pass
    for n_probe in (1, 5, 41):
        selected = rng.choice(len(offsets) - 1, size=n_probe, replace=False)
        query = np.packbits(rng.random(2048) < 0.03)
        expect = _py_calc_query_candidates_and_sims(
            fps, original_fp_idxs, offsets, selected, query
        )
        for fn in fns:
            actual = fn(*compact_arrays, original_fp_idxs, offsets, selected, query)
            np.testing.assert_array_equal(actual[0], expect[0])
            np.testing.assert_array_equal(actual[1], expect[1])


def test_compact_index_search_matches_packed(tmp_path: Path) -> None:
    from bblean.ivf import IVFIndex, build_index_dir

    rng = np.random.default_rng(0)
    num_fps = 2000
    fps = np.packbits(rng.random((num_fps, 2048)) < 0.03, axis=1)
    member_idxs = rng.permutation(num_fps).astype(np.int64)
    member_offsets = np.arange(0, num_fps + 1, 10, dtype=np.int64)
    centrals = fps[member_idxs[member_offsets[:-1]]]
    for routing in ("coarse-cluster-medoid", "sublinear-coarse-2", "linear-fine-4fp"):
        results = []
        for compact_index in (True, False):
            idx_dir = tmp_path / f"{routing}-{compact_index}"
            build_index_dir(
                idx_dir,
                member_idxs,
                member_offsets,
                centrals,
                fps,
                search_routing_method=routing,
                compact_index=compact_index,
            )
            idx = IVFIndex(idx_dir)
            results.append([idx.search(fp, k=5, n_probe=3) for fp in fps[:20]])
        for compact_res, packed_res in zip(*results):
            assert [r.index for r in compact_res] == [r.index for r in packed_res]
            assert [r.similarity for r in compact_res] == [
                r.similarity for r in packed_res
            ]


def test_resolve_idx_dir(tmp_path: Path) -> None:
    from bblean.ivf import _resolve_idx_dir, CONFIG_FILE_NAME

    for name in ("build-idx-aaa111", "build-idx-bbb222"):
        (tmp_path / name).mkdir()
        (tmp_path / name / CONFIG_FILE_NAME).write_text("{}")
    # Dirs without a config are not index dirs
    (tmp_path / "build-idx-ccc333").mkdir()

    assert _resolve_idx_dir(tmp_path, "a") == tmp_path / "build-idx-aaa111"
    assert _resolve_idx_dir(tmp_path, "bbb") == tmp_path / "build-idx-bbb222"
    idx_dir = tmp_path / "build-idx-aaa111"
    assert _resolve_idx_dir(idx_dir, None) == idx_dir
    assert _resolve_idx_dir(idx_dir, "aa") == idx_dir
    with pytest.raises(ValueError, match="Several index dirs"):
        _resolve_idx_dir(tmp_path, None)
    with pytest.raises(ValueError, match="No index dir"):
        _resolve_idx_dir(tmp_path, "ccc")
    with pytest.raises(ValueError, match="doesn't match"):
        _resolve_idx_dir(idx_dir, "b")


@pytest.mark.parametrize(
    "method, routing, split_large_clusters",
    [
        ("greedy-heuristic", "sublinear-coarse-64", False),
        ("greedy-heuristic", "coarse-cluster-centroid", True),
        ("kmeans", "coarse-cluster-medoid", False),
        ("kmeans-weighted-normalized", "sublinear-coarse-4", True),
        ("greedy-heuristic", "linear-fine-32fp", True),
        ("kmeans-weighted", "linear-fine-4fp", False),
    ],
)
def test_build_index_dir_exhaustive_search_finds_queries(
    tmp_path: Path, method: str, routing: str, split_large_clusters: bool
) -> None:
    import json

    from bblean.fingerprints import make_fake_fingerprints
    from bblean.ivf import IVFIndex, build_index_dir, CONFIG_FILE_NAME

    rng = np.random.default_rng(0)
    num_fps = 400
    fps = make_fake_fingerprints(num_fps, n_features=512, seed=12345, pack=True)
    member_idxs = rng.permutation(num_fps).astype(np.int64)
    member_offsets = np.concatenate([[0, 50], np.arange(60, num_fps + 1, 10)])
    member_offsets = member_offsets.astype(np.int64)
    centrals = fps[member_idxs[member_offsets[:-1]]]
    build_index_dir(
        tmp_path,
        member_idxs,
        member_offsets,
        centrals,
        fps,
        method=method,
        search_routing_method=routing,
        split_large_clusters=split_large_clusters,
        n_clusters=6,
        extra_config={"has_smiles": False},
    )
    with open(tmp_path / CONFIG_FILE_NAME, mode="rt", encoding="utf-8") as f:
        config = json.load(f)
    assert config["method"] == method
    assert config["search_routing_method"] == routing
    assert config["split_large_clusters"] == split_large_clusters
    assert config["n_clusters"] == 6
    assert config["has_smiles"] is False
    coarse_offsets = np.load(tmp_path / "global-cluster-offsets.npy")
    assert coarse_offsets[-1] == num_fps
    assert np.array_equal(
        np.sort(np.load(tmp_path / "global-cluster-idxs.npy")), np.arange(num_fps)
    )

    idx = IVFIndex(tmp_path)
    num_coarse_clusters = len(coarse_offsets) - 1
    for i in range(0, num_fps, 40):
        results = idx.search(fps[i], k=1, n_probe=num_coarse_clusters)
        assert results[0].similarity == 1.0


def test_calc_unit_offsets() -> None:
    from bblean.ivf import _calc_unit_offsets

    # Fine clusters {0, 3}, {1, 4, 5}, {2}. Coarse cluster 0 holds all of fine
    # cluster 0 and part of fine cluster 1, coarse cluster 1 is empty, and coarse
    # cluster 2 holds the rest of fine cluster 1, and fine cluster 2
    member_idxs = np.array([0, 3, 1, 4, 5, 2], dtype=np.int64)
    member_offsets = np.array([0, 2, 5, 6], dtype=np.int64)
    coarse_idxs = np.array([3, 0, 1, 4, 5, 2], dtype=np.int64)
    coarse_offsets = np.array([0, 4, 4, 6], dtype=np.int64)
    unit_offsets = _calc_unit_offsets(
        member_idxs, member_offsets, coarse_idxs, coarse_offsets
    )
    np.testing.assert_array_equal(unit_offsets, [0, 2, 4, 5, 6])


def test_linear_fine_num_summaries(tmp_path: Path) -> None:
    from bblean.fingerprints import make_fake_fingerprints
    from bblean.ivf import build_index_dir, _calc_unit_offsets

    rng = np.random.default_rng(0)
    num_fps = 600
    fps = make_fake_fingerprints(num_fps, n_features=512, seed=12345, pack=True)
    member_idxs = rng.permutation(num_fps).astype(np.int64)
    member_offsets = np.concatenate([[0, 100], np.arange(105, num_fps + 1, 5)])
    member_offsets = member_offsets.astype(np.int64)
    centrals = fps[member_idxs[member_offsets[:-1]]]
    build_index_dir(
        tmp_path,
        member_idxs,
        member_offsets,
        centrals,
        fps,
        search_routing_method="linear-fine-32fp",
        split_large_clusters=False,
        n_clusters=6,
    )
    coarse_idxs = np.load(tmp_path / "global-cluster-idxs.npy")
    coarse_offsets = np.load(tmp_path / "global-cluster-offsets.npy")
    unit_offsets = _calc_unit_offsets(
        member_idxs, member_offsets, coarse_idxs, coarse_offsets
    )
    unit_sizes = np.diff(unit_offsets)
    summary_sizes = np.load(tmp_path / "global-cluster-summary-sizes.npy")
    summary_offsets = np.load(tmp_path / "global-cluster-summary-offsets.npy")
    assert len(summary_sizes) == np.sum(-(-unit_sizes // 32))
    assert summary_sizes.sum() == num_fps
    np.testing.assert_array_equal(
        np.add.reduceat(summary_sizes, summary_offsets[:-1]), np.diff(coarse_offsets)
    )


def test_linear_fine_rejects_direct_reassignment(tmp_path: Path) -> None:
    from bblean.ivf import build_index_dir

    fps = np.zeros((4, 64), dtype=np.uint8)
    member_idxs = np.arange(4, dtype=np.int64)
    member_offsets = np.array([0, 2, 4], dtype=np.int64)
    with pytest.raises(ValueError, match="direct_reassignment"):
        build_index_dir(
            tmp_path,
            member_idxs,
            member_offsets,
            fps[[0, 2]],
            fps,
            method="kmeans",
            direct_reassignment=True,
            search_routing_method="linear-fine-32fp",
        )


@pytest.mark.parametrize(
    "routing, expect_routing",
    [
        ("medoid", "coarse-cluster-medoid"),
        ("sublinear", "sublinear-coarse-64"),
        ("sublinear-coarse", "sublinear-coarse-64"),
        ("linear", "linear-fine-32fp"),
        ("linear-fine", "linear-fine-32fp"),
    ],
)
def test_build_index_dir_resolves_routing_aliases(
    tmp_path: Path, routing: str, expect_routing: str
) -> None:
    import json

    from bblean.ivf import IVFIndex, build_index_dir, CONFIG_FILE_NAME

    rng = np.random.default_rng(0)
    num_fps = 100
    fps = np.packbits(rng.random((num_fps, 512)) < 0.1, axis=1)
    member_idxs = rng.permutation(num_fps).astype(np.int64)
    member_offsets = np.arange(0, num_fps + 1, 10, dtype=np.int64)
    centrals = fps[member_idxs[member_offsets[:-1]]]
    build_index_dir(
        tmp_path,
        member_idxs,
        member_offsets,
        centrals,
        fps,
        search_routing_method=routing,
        n_clusters=3,
    )
    with open(tmp_path / CONFIG_FILE_NAME, mode="rt", encoding="utf-8") as f:
        config = json.load(f)
    assert config["search_routing_method"] == expect_routing
    assert IVFIndex(tmp_path).search_routing_method == expect_routing


@pytest.mark.parametrize(
    "routing, legacy_routing",
    [
        ("sublinear-coarse-4", "coarse-summary-4"),
        ("linear-fine-8fp", "fine-summary-div8"),
    ],
)
def test_ivf_index_reads_legacy_routing_names(
    tmp_path: Path, routing: str, legacy_routing: str
) -> None:
    import json

    from bblean.ivf import IVFIndex, build_index_dir, CONFIG_FILE_NAME

    rng = np.random.default_rng(0)
    num_fps = 100
    fps = np.packbits(rng.random((num_fps, 512)) < 0.1, axis=1)
    member_idxs = rng.permutation(num_fps).astype(np.int64)
    member_offsets = np.arange(0, num_fps + 1, 10, dtype=np.int64)
    centrals = fps[member_idxs[member_offsets[:-1]]]
    build_index_dir(
        tmp_path,
        member_idxs,
        member_offsets,
        centrals,
        fps,
        search_routing_method=routing,
        n_clusters=3,
    )
    expect_results = IVFIndex(tmp_path).search(fps[0], k=5, n_probe=2)
    config_path = tmp_path / CONFIG_FILE_NAME
    config = json.loads(config_path.read_text())
    config["search_routing_method"] = legacy_routing
    config_path.write_text(json.dumps(config))
    idx = IVFIndex(tmp_path)
    assert idx.search_routing_method == routing
    results = idx.search(fps[0], k=5, n_probe=2)
    assert [r.index for r in results] == [r.index for r in expect_results]


def test_unsupported_routing_method_raises() -> None:
    from bblean.ivf import _summary_params_from_routing_method

    for routing in ("linear-fine-32", "linear-fine-0fp", "sublinear-coarse-x"):
        with pytest.raises(ValueError, match="Unsupported search routing method"):
            _summary_params_from_routing_method(routing)
