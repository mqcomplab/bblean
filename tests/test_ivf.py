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
            actual = fn(
                *compact_arrays, original_fp_idxs, offsets, selected, query
            )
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
    for routing in ("coarse-cluster-medoid", "coarse-summary-2"):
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
