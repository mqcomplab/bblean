r"""IVF (Inverted File) search index implementation using BitBIRCH clustering.

.. warning::

    The API for the IVF index is experimental and subject to change. If you are
    using the IVF index, it is recommended to do so from the CLI and not rely on any
    function in this module directly

IVF is efficient search index for chemical fingerprints that uses BitBIRCH to partition
the cluster space. Searches in this space use approximate nearest neighbors.
"""

import json
import itertools
import warnings
from pathlib import Path
import dataclasses
import math
import typing as tp
import numpy as np
from numpy.typing import NDArray

from bblean.bitbirch import BitBirch
from bblean.greedy_heuristic_clustering import compact_greedy_heuristic_clustering
from bblean.smiles import iter_smiles_from_paths
from bblean.utils import _NpyStreamWriter, _env_var_is_on, _num_avail_cpus
from bblean.similarity import jt_sim_packed, jt_isim_medoid, centroid_from_sum
from bblean.fingerprints import pack_fingerprints, unpack_fingerprints

# Fingerprints are unpacked in chunks of this many rows for direct reassignment
_PREDICT_BATCH_SIZE = 16384

IDX_DIR_PREFIX = "build-idx-"
CONFIG_FILE_NAME = "build-idx-config.json"
_SEARCH_ROUTING_METHODS = ("coarse-cluster-medoid", "coarse-cluster-centroid")
_SUBLINEAR_ROUTING_PREFIX = "sublinear-coarse-"
_LINEAR_ROUTING_PREFIX = "linear-fine-"
_LINEAR_ROUTING_SUFFIX = "fp"
_ROUTING_METHOD_ALIASES = {
    "medoid": "coarse-cluster-medoid",
    "sublinear": "sublinear-coarse-64",
    "sublinear-coarse": "sublinear-coarse-64",
    "linear": "linear-fine-32fp",
    "linear-fine": "linear-fine-32fp",
}
# Routing method names written to build-idx-config.json by older versions, mapped
# to the (prefix, suffix) of their current names
_LEGACY_ROUTING_PREFIXES = {
    "coarse-summary-": (_SUBLINEAR_ROUTING_PREFIX, ""),
    "fine-summary-div": (_LINEAR_ROUTING_PREFIX, _LINEAR_ROUTING_SUFFIX),
}
_SUMMARY_SAMPLE_SIZE_FACTOR = 64
_SUMMARY_NUM_PASSES = 2
_DEFAULT_SUMMARY_ROUTING_KWARGS = {
    "margin_std_devs_num": 2.0,
    "extra_margin_weight": 0.75,
}


def _py_calc_coarse_cluster_summary_scores(
    query_fp_packed: NDArray[np.uint8],
    summary_bit_freqs: NDArray[np.uint8],
    summary_sizes: NDArray[np.int64],
    summary_mean_popcounts: NDArray[np.float32],
    summary_offsets: NDArray[np.int64],
    margin_std_devs_num: float,
    extra_margin_weight: float,
) -> NDArray[np.float64]:
    r"""Score of each coarse cluster, the max score of its summaries

    The score of a summary estimates the Tanimoto similarity between the query and
    the summary fps most similar to it: the expected intersection (sum of the
    frequencies of the query on bits) plus a margin that grows with its standard
    deviation and with the summary size, divided by the resulting union
    """
    query_on_bits = np.flatnonzero(np.unpackbits(query_fp_packed))
    query_popcount = len(query_on_bits)
    # Quantized frequencies (255 = 1.0), summed as integers
    freqs = summary_bit_freqs[query_on_bits].astype(np.uint32)
    intersection_mean = freqs.sum(axis=0) / 255
    intersection_var = (freqs * (255 - freqs)).sum(axis=0) / (255 * 255)
    # sqrt(2 ln n) approximates the expected max of n standard normal samples, the
    # 2 is part of that approximation
    log_term = np.sqrt(2 * np.log(np.maximum(summary_sizes, 1)))
    margin = margin_std_devs_num + extra_margin_weight * log_term
    intersection = np.minimum(
        intersection_mean + margin * np.sqrt(intersection_var),
        query_popcount,
    )
    union = query_popcount + summary_mean_popcounts.astype(np.float64) - intersection
    summary_scores = np.divide(
        intersection, union, out=np.zeros(len(union)), where=union > 0
    )
    coarse_cluster_scores = np.full(len(summary_offsets) - 1, -np.inf)
    has_summaries = np.diff(summary_offsets) > 0
    coarse_cluster_scores[has_summaries] = np.maximum.reduceat(
        summary_scores, summary_offsets[:-1][has_summaries]
    )
    return coarse_cluster_scores


def _py_calc_query_candidates_and_sims(
    coarse_cluster_ordered_fps: NDArray[np.uint8],
    original_fp_idxs: NDArray[np.int64],
    coarse_cluster_offsets: NDArray[np.int64],
    selected_coarse_clusters: NDArray[np.int64],
    query_fp_packed: NDArray[np.uint8],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    r"""Candidates (original fp indices) and their similarities to the query

    Over the selected coarse clusters, in the order they are selected
    """
    sim_chunks = []
    id_chunks = []
    for j in selected_coarse_clusters:
        lo = coarse_cluster_offsets[j]
        hi = coarse_cluster_offsets[j + 1]
        sim_chunks.append(
            jt_sim_packed(coarse_cluster_ordered_fps[lo:hi], query_fp_packed)
        )
        id_chunks.append(original_fp_idxs[lo:hi])
    return np.concatenate(id_chunks), np.concatenate(sim_chunks)


def _py_calc_query_candidates_and_sims_compact(
    fp_gaps: NDArray[np.uint8],
    fp_gap_escapes: NDArray[np.uint16],
    fp_popcounts: NDArray[np.uint16],
    fp_gap_offsets: NDArray[np.int64],
    fp_gap_escape_offsets: NDArray[np.int64],
    original_fp_idxs: NDArray[np.int64],
    coarse_cluster_offsets: NDArray[np.int64],
    selected_coarse_clusters: NDArray[np.int64],
    query_fp_packed: NDArray[np.uint8],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    r"""Same as _py_calc_query_candidates_and_sims, for fps in compact format

    See ``_encode_fps_as_gaps`` for the format
    """
    query_bits = np.unpackbits(query_fp_packed)
    query_popcount = int(query_bits.sum())
    sim_chunks = []
    id_chunks = []
    for j in selected_coarse_clusters:
        lo = coarse_cluster_offsets[j]
        hi = coarse_cluster_offsets[j + 1]
        gaps = fp_gaps[fp_gap_offsets[j] : fp_gap_offsets[j + 1]].astype(np.int64)
        gaps[gaps == 0] = fp_gap_escapes[
            fp_gap_escape_offsets[j] : fp_gap_escape_offsets[j + 1]
        ]
        popcounts = fp_popcounts[lo:hi].astype(np.int64)
        gaps_cumsum = np.concatenate([[0], np.cumsum(gaps)])
        row_starts = np.cumsum(popcounts) - popcounts
        # Positions are the cumsum of the gaps since the start of each row, minus 1
        positions = gaps_cumsum[1:] - np.repeat(gaps_cumsum[row_starts], popcounts) - 1
        row_of_each_position = np.repeat(np.arange(hi - lo), popcounts)
        intersections = np.bincount(
            row_of_each_position, weights=query_bits[positions], minlength=hi - lo
        )
        unions = popcounts + query_popcount - intersections
        sim_chunks.append(intersections / np.maximum(unions, 1))
        id_chunks.append(original_fp_idxs[lo:hi])
    return np.concatenate(id_chunks), np.concatenate(sim_chunks)


_calc_coarse_cluster_summary_scores: tp.Callable[..., NDArray[np.float64]]
_calc_query_candidates_and_sims: tp.Callable[
    ..., tuple[NDArray[np.int64], NDArray[np.float64]]
]
_calc_query_candidates_and_sims_compact: tp.Callable[
    ..., tuple[NDArray[np.int64], NDArray[np.float64]]
]
if _env_var_is_on("BITBIRCH_NO_EXTENSIONS"):
    _calc_coarse_cluster_summary_scores = _py_calc_coarse_cluster_summary_scores
    _calc_query_candidates_and_sims = _py_calc_query_candidates_and_sims
    _calc_query_candidates_and_sims_compact = _py_calc_query_candidates_and_sims_compact
else:
    try:
        from bblean._cpp_ivf import (  # type: ignore
            calc_coarse_cluster_summary_scores as _calc_coarse_cluster_summary_scores,
            calc_query_candidates_and_sims as _calc_query_candidates_and_sims,
            calc_query_candidates_and_sims_compact as _calc_query_candidates_and_sims_compact,  # noqa:E501
        )
    except ImportError:
        _calc_coarse_cluster_summary_scores = _py_calc_coarse_cluster_summary_scores
        _calc_query_candidates_and_sims = _py_calc_query_candidates_and_sims
        _calc_query_candidates_and_sims_compact = (
            _py_calc_query_candidates_and_sims_compact
        )


def _summary_params_from_routing_method(
    search_routing_method: str,
) -> tuple[int, int]:
    r"""(summaries_per_coarse_cluster, fps_per_fine_summary) of a routing method

    'sublinear-coarse-<num>' gives (num, 0), 'linear-fine-<num>fp' gives (0, num),
    and methods that don't use summaries give (0, 0). Raises if the method is not
    supported
    """
    if search_routing_method in _SEARCH_ROUTING_METHODS:
        return 0, 0
    num_str = search_routing_method.removeprefix(_SUBLINEAR_ROUTING_PREFIX)
    if (
        search_routing_method.startswith(_SUBLINEAR_ROUTING_PREFIX)
        and num_str.isdigit()
        and int(num_str) > 0
    ):
        return int(num_str), 0
    num_str = search_routing_method.removeprefix(_LINEAR_ROUTING_PREFIX)
    num_str = num_str.removesuffix(_LINEAR_ROUTING_SUFFIX)
    if (
        search_routing_method.startswith(_LINEAR_ROUTING_PREFIX)
        and search_routing_method.endswith(_LINEAR_ROUTING_SUFFIX)
        and num_str.isdigit()
        and int(num_str) > 0
    ):
        return 0, int(num_str)
    raise ValueError(
        f"Unsupported search routing method '{search_routing_method}', supported:"
        " 'medoid', 'linear' or 'sublinear'"
    )


def _resolve_routing_method(search_routing_method: str) -> str:
    r"""Full name of a routing method, given its full name or an alias"""
    return _ROUTING_METHOD_ALIASES.get(search_routing_method, search_routing_method)


def _routing_method_from_saved_name(search_routing_method: str) -> str:
    r"""Current name of a routing method read from build-idx-config.json, which may
    have been written by an older version with a legacy name
    """
    for legacy_prefix, (prefix, suffix) in _LEGACY_ROUTING_PREFIXES.items():
        if search_routing_method.startswith(legacy_prefix):
            num_str = search_routing_method.removeprefix(legacy_prefix)
            return f"{prefix}{num_str}{suffix}"
    return search_routing_method


def _calc_unit_offsets(
    member_idxs: NDArray[np.int64],
    member_offsets: NDArray[np.int64],
    coarse_idxs: NDArray[np.int64],
    coarse_offsets: NDArray[np.int64],
) -> NDArray[np.int64]:
    r"""Offsets (into coarse_idxs) of the units, the pieces of the fine clusters
    that are in each coarse cluster

    The members of each piece must be contiguous in ``coarse_idxs``
    """
    fine_labels = np.empty(len(member_idxs), dtype=np.int64)
    fine_labels[member_idxs] = np.repeat(
        np.arange(len(member_offsets) - 1), np.diff(member_offsets)
    )
    coarse_fine_labels = fine_labels[coarse_idxs]
    del fine_labels
    is_unit_start = np.ones(len(coarse_idxs), dtype=bool)
    is_unit_start[1:] = coarse_fine_labels[1:] != coarse_fine_labels[:-1]
    del coarse_fine_labels
    is_nonempty = np.diff(coarse_offsets) > 0
    is_unit_start[coarse_offsets[:-1][is_nonempty]] = True
    return np.concatenate([np.flatnonzero(is_unit_start), [len(coarse_idxs)]]).astype(
        np.int64
    )


def _num_unit_summaries(
    unit_sizes: NDArray[np.int64],
    summaries_per_coarse_cluster: int,
    fps_per_fine_summary: int,
) -> NDArray[np.int64]:
    if fps_per_fine_summary:
        return -(-unit_sizes // fps_per_fine_summary)
    return np.minimum(unit_sizes, summaries_per_coarse_cluster)


def _split_to_capacity(
    fps: NDArray[np.uint8], rows: NDArray[np.int64], capacity: int
) -> list[NDArray[np.int64]]:
    parts = []
    pending = [rows]
    while pending:
        part = pending.pop()
        num_pieces = math.ceil(len(part) / capacity)
        if num_pieces == 1:
            parts.append(part)
            continue
        sample_idxs = np.linspace(0, len(part) - 1, min(128, len(part)), dtype=int)
        sample = fps[part[sample_idxs]]
        sample_sum = np.unpackbits(sample, axis=1).sum(axis=0)
        center = centroid_from_sum(sample_sum, len(sample))
        pivot_a = sample[np.argmin(jt_sim_packed(sample, center))]
        pivot_b = sample[np.argmin(jt_sim_packed(sample, pivot_a))]
        part_fps = fps[part]
        scores = jt_sim_packed(part_fps, pivot_a) - jt_sim_packed(part_fps, pivot_b)
        order = np.lexsort((part, -scores))
        cut = len(part) * (num_pieces // 2) // num_pieces
        pending.append(np.sort(part[order[cut:]]))
        pending.append(np.sort(part[order[:cut]]))
    return parts


def _calc_central(fps: NDArray[np.uint8], kind: str) -> NDArray[np.uint8]:
    r"""Packed centroid or medoid of a set of packed fingerprints"""
    if kind == "medoid":
        return jt_isim_medoid(fps)[1]
    fps_sum = np.unpackbits(fps, axis=1).sum(axis=0)
    return centroid_from_sum(fps_sum, len(fps))


def _split_large_clusters(
    packed_fps: NDArray[np.uint8],
    member_idxs: NDArray[np.int64],
    member_offsets: NDArray[np.int64],
    packed_centrals: NDArray[np.uint8],
    capacity: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.uint8]]:
    r"""Bisect clusters larger than capacity, the pieces get centroids as centrals

    ``fps`` and ``centrals`` must be packed. Clusters are given and returned as
    compact ``(member_idxs, member_offsets)``
    """
    new_idxs_chunks = []
    new_sizes = []
    new_centrals = []
    for i in range(len(member_offsets) - 1):
        cluster = member_idxs[member_offsets[i] : member_offsets[i + 1]]
        rows = np.sort(np.asarray(cluster, dtype=np.int64))
        if len(rows) <= capacity:
            new_idxs_chunks.append(rows)
            new_sizes.append(len(rows))
            new_centrals.append(packed_centrals[i])
            continue
        for part in _split_to_capacity(packed_fps, rows, capacity):
            new_idxs_chunks.append(part)
            new_sizes.append(len(part))
            new_centrals.append(_calc_central(packed_fps[part], "centroid"))
    new_offsets = np.concatenate([[0], np.cumsum(new_sizes)]).astype(np.int64)
    return np.concatenate(new_idxs_chunks), new_offsets, np.vstack(new_centrals)


def _split_into_summaries(
    fps: NDArray[np.uint8],
    num_summaries: int,
    sample_size_factor: int,
    num_passes: int,
) -> NDArray[np.int64]:
    r"""Label of the summary of each fp

    Farthest-first selection of the initial centers over a sample of
    ``num_summaries * sample_size_factor`` fps, followed by ``num_passes``
    passes of assignment and majority-vote centroid update. Some summaries may end
    up empty. This follows Miroslav Lzicar's summary splitting.
    """
    num_fps = len(fps)
    labels = np.zeros(num_fps, dtype=np.int64)
    if num_summaries == 1:
        return labels
    sample_size = min(num_fps, num_summaries * sample_size_factor)
    sample = fps[np.arange(sample_size) * max(1, num_fps // sample_size)]
    centers = np.empty((num_summaries, fps.shape[1]), dtype=np.uint8)
    centers[0] = fps[0]
    nearest_sims = np.full(sample_size, -1.0)
    for c in range(1, num_summaries):
        nearest_sims = np.maximum(nearest_sims, jt_sim_packed(sample, centers[c - 1]))
        centers[c] = sample[np.argmin(nearest_sims)]
    for _ in range(num_passes):
        best_sims = np.full(num_fps, -1.0)
        for c in range(num_summaries):
            sims = jt_sim_packed(fps, centers[c])
            is_better = sims > best_sims
            labels[is_better] = c
            best_sims[is_better] = sims[is_better]
        for c in range(num_summaries):
            members = fps[labels == c]
            if len(members):
                members_sum = np.unpackbits(members, axis=1).sum(axis=0)
                centers[c] = centroid_from_sum(members_sum, len(members))
    return labels


class _CoarseClusterSummariesWriter:
    r"""Split each unit of each coarse cluster into summaries

    The units of the coarse clusters are given by ``unit_offsets`` (into the
    coarse-cluster-ordered fps), which include the ``coarse_offsets``. Each unit is
    split into ``min(unit_size, summaries_per_coarse_cluster)`` summaries, or into
    ``ceil(unit_size / fps_per_fine_summary)`` if ``fps_per_fine_summary`` is nonzero.

    Coarse clusters are written one at a time, in order, with ``write``.

    Each summary is stored as its number of fps, the mean popcount of its fps, and
    the frequency of each bit among its fps, quantized to uint8 (255 = 1.0). Bit
    frequencies are stored with shape (num_bits, num_summaries), so the rows of the
    on bits of a query are contiguous. Summaries of coarse cluster ``j`` are
    ``summary_offsets[j]:summary_offsets[j + 1]``
    """

    def __init__(
        self,
        idx_dir: Path,
        coarse_offsets: NDArray[np.int64],
        unit_offsets: NDArray[np.int64],
        summaries_per_coarse_cluster: int,
        fps_per_fine_summary: int,
        num_bits: int,
        sample_size_factor: int,
        num_passes: int,
    ) -> None:
        self._idx_dir = idx_dir
        self._sample_size_factor = sample_size_factor
        self._num_passes = num_passes
        coarse_first_units = np.searchsorted(unit_offsets, coarse_offsets)
        if not np.array_equal(unit_offsets[coarse_first_units], coarse_offsets):
            raise ValueError("unit_offsets must include all coarse_offsets")
        self._unit_offsets = unit_offsets
        self._coarse_first_units = coarse_first_units
        self._unit_nums_summaries = _num_unit_summaries(
            np.diff(unit_offsets), summaries_per_coarse_cluster, fps_per_fine_summary
        )
        unit_summary_offsets = np.concatenate(
            [[0], np.cumsum(self._unit_nums_summaries)]
        ).astype(np.int64)
        self._summary_offsets = unit_summary_offsets[coarse_first_units]
        total_num_summaries = int(self._summary_offsets[-1])
        self._bit_freqs = np.lib.format.open_memmap(
            idx_dir / "global-cluster-summary-bit-freqs.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(num_bits, total_num_summaries),
        )
        self._summary_sizes = np.zeros(total_num_summaries, dtype=np.int64)
        self._summary_mean_popcounts = np.zeros(total_num_summaries, dtype=np.float32)
        self._num_coarse_written = 0

    def write(self, coarse_fps: NDArray[np.uint8]) -> None:
        j = self._num_coarse_written
        self._num_coarse_written += 1
        coarse_start = self._unit_offsets[self._coarse_first_units[j]]
        first = int(self._summary_offsets[j])
        for u in range(self._coarse_first_units[j], self._coarse_first_units[j + 1]):
            num_summaries = int(self._unit_nums_summaries[u])
            if num_summaries == 0:
                continue
            lo = self._unit_offsets[u] - coarse_start
            hi = self._unit_offsets[u + 1] - coarse_start
            unit_fps = coarse_fps[lo:hi]
            labels = _split_into_summaries(
                unit_fps,
                num_summaries,
                self._sample_size_factor,
                self._num_passes,
            )
            unit_bit_freqs = np.zeros(
                (self._bit_freqs.shape[0], num_summaries), dtype=np.uint8
            )
            for label in range(num_summaries):
                members = np.unpackbits(unit_fps[labels == label], axis=1)
                if not len(members):
                    continue
                self._summary_sizes[first + label] = len(members)
                self._summary_mean_popcounts[first + label] = members.sum() / len(
                    members
                )
                unit_bit_freqs[:, label] = np.round(members.mean(axis=0) * 255)
            self._bit_freqs[:, first : first + num_summaries] = unit_bit_freqs
            first += num_summaries

    def __enter__(self) -> "_CoarseClusterSummariesWriter":
        return self

    def __exit__(self, exc_type: tp.Any, *args: tp.Any) -> None:
        self._bit_freqs.flush()
        del self._bit_freqs
        if exc_type is not None:
            return
        idx_dir = self._idx_dir
        np.save(idx_dir / "global-cluster-summary-offsets.npy", self._summary_offsets)
        np.save(idx_dir / "global-cluster-summary-sizes.npy", self._summary_sizes)
        np.save(
            idx_dir / "global-cluster-summary-mean-popcounts.npy",
            self._summary_mean_popcounts,
        )


class _CoarseClusterCentralsWriter:
    r"""Write the central (centroid or medoid) of each coarse cluster

    Coarse clusters are written one at a time, in order, with ``write``
    """

    def __init__(self, idx_dir: Path, kind: str) -> None:
        self._idx_dir = idx_dir
        self._kind = kind
        self._centrals: list[NDArray[np.uint8]] = []

    def write(self, coarse_fps: NDArray[np.uint8]) -> None:
        self._centrals.append(_calc_central(coarse_fps, self._kind))

    def __enter__(self) -> "_CoarseClusterCentralsWriter":
        return self

    def __exit__(self, exc_type: tp.Any, *args: tp.Any) -> None:
        if exc_type is None:
            np.save(
                self._idx_dir / "global-cluster-centrals-packed.npy",
                np.vstack(self._centrals),
            )


@dataclasses.dataclass
class SearchResult:
    r"""Molecule found by ``IVFIndex.search``

    ``index`` is the position of the molecule in the indexed fps, ``similarity`` its
    Tanimoto similarity to the query, and ``smi`` its smiles, if the index has them

    .. warning:: Experimental, subject to change
    """

    index: int
    similarity: float
    smi: str | None

    def __repr__(self) -> str:
        sim = self.similarity
        if sim > 1e-4:
            sim_str = f"{sim:.4f}"
        elif sim > 0:
            sim_str = f"{sim:.4e}"
        elif sim == 0:
            sim_str = "0"
        else:
            raise RuntimeError("Negative similarity found")
        out = f"SearchResult(index={self.index}, similarity={sim_str}"
        if self.smi is not None:
            return f"{out}, smi='{self.smi}')"
        return f"{out})"


def _write_smiles_bytes_and_offsets_in_chunks(
    idx_dir: Path,
    smiles_files: tp.Sequence[Path],
    num_smiles: int,
    chunk_size: int = 65536,
) -> None:
    r"""Write smiles as utf-8 bytes plus offsets, without loading them all"""
    with (
        _NpyStreamWriter(idx_dir / "global-cluster-smiles.npy", np.uint8) as bytes_w,
        _NpyStreamWriter(
            idx_dir / "global-cluster-smiles-offsets.npy", np.int64
        ) as offsets_w,
    ):
        offsets_w.write(np.zeros(1, dtype=np.int64))
        position = 0
        encoded_chunk: list[bytes] = []
        ends_chunk: list[int] = []
        for smi in iter_smiles_from_paths(smiles_files):
            encoded = smi.strip().encode("utf-8")
            position += len(encoded)
            encoded_chunk.append(encoded)
            ends_chunk.append(position)
            if len(ends_chunk) == chunk_size:
                bytes_w.write(np.frombuffer(b"".join(encoded_chunk), dtype=np.uint8))
                offsets_w.write(np.array(ends_chunk, dtype=np.int64))
                encoded_chunk = []
                ends_chunk = []
        bytes_w.write(np.frombuffer(b"".join(encoded_chunk), dtype=np.uint8))
        offsets_w.write(np.array(ends_chunk, dtype=np.int64))
        if offsets_w.num_rows - 1 != num_smiles:
            raise ValueError(
                f"Num. smiles ({offsets_w.num_rows - 1}) differs from the num. "
                f" fingerprints ({num_smiles})"
            )


def _encode_fps_as_gaps(
    fps: NDArray[np.uint8],
) -> tuple[NDArray[np.uint8], NDArray[np.uint16], NDArray[np.uint16]]:
    r"""Encode packed fps as the gaps between their on bits

    Returns ``(gaps, gap_escapes, popcounts)``. The on bits (``np.unpackbits``
    positions) of each fp are stored in increasing order as the gap from the previous
    on bit of the same fp, the first gap is ``position + 1``. All gaps are >= 1, a gap
    that does not fit in a uint8 is stored as 0, and its value is stored in
    ``gap_escapes``. ``popcounts`` holds the number of gaps of each fp.
    """
    rows, positions = np.nonzero(np.unpackbits(fps, axis=1))
    popcounts = np.bincount(rows, minlength=len(fps)).astype(np.uint16)
    prev_positions = np.concatenate([[-1], positions[:-1]])
    position_is_row_first = np.diff(rows, prepend=-1) != 0
    prev_positions[position_is_row_first] = -1
    gaps = positions - prev_positions
    gap_is_escaped = gaps > np.iinfo(np.uint8).max
    gap_bytes = np.where(gap_is_escaped, 0, gaps).astype(np.uint8)
    return gap_bytes, gaps[gap_is_escaped].astype(np.uint16), popcounts


class _CoarseClusterGapsWriter:
    r"""Write fps so each coarse cluster is contiguous, in compact format

    Coarse clusters are written one at a time, in order, with ``write``. See
    ``_encode_fps_as_gaps`` for the format. The gaps (and gap escapes) of coarse
    cluster ``j`` are ``gaps[gap_offsets[j]:gap_offsets[j + 1]]``
    """

    def __init__(self, idx_dir: Path) -> None:
        self._idx_dir = idx_dir
        self._gaps_writer = _NpyStreamWriter(
            idx_dir / "global-cluster-fps-gaps.npy", np.uint8
        )
        self._escapes_writer = _NpyStreamWriter(
            idx_dir / "global-cluster-fps-gap-escapes.npy", np.uint16
        )
        self._popcounts_writer = _NpyStreamWriter(
            idx_dir / "global-cluster-fps-popcounts.npy", np.uint16
        )
        self._gap_offsets = [0]
        self._gap_escape_offsets = [0]

    def write(self, coarse_fps: NDArray[np.uint8]) -> None:
        gaps, gap_escapes, popcounts = _encode_fps_as_gaps(coarse_fps)
        self._gaps_writer.write(gaps)
        self._escapes_writer.write(gap_escapes)
        self._popcounts_writer.write(popcounts)
        self._gap_offsets.append(self._gaps_writer.num_rows)
        self._gap_escape_offsets.append(self._escapes_writer.num_rows)

    def __enter__(self) -> "_CoarseClusterGapsWriter":
        return self

    def __exit__(self, exc_type: tp.Any, *args: tp.Any) -> None:
        self._gaps_writer.__exit__(exc_type, *args)
        self._escapes_writer.__exit__(exc_type, *args)
        self._popcounts_writer.__exit__(exc_type, *args)
        if exc_type is not None:
            return
        np.save(
            self._idx_dir / "global-cluster-fps-gap-offsets.npy",
            np.array(self._gap_offsets, dtype=np.int64),
        )
        np.save(
            self._idx_dir / "global-cluster-fps-gap-escape-offsets.npy",
            np.array(self._gap_escape_offsets, dtype=np.int64),
        )


def _py_write_coarse_cluster_files(
    idx_dir: Path,
    fps: NDArray[np.uint8],
    coarse_idxs: NDArray[np.int64],
    coarse_offsets: NDArray[np.int64],
    compact_index: bool,
    coarse_central_kind: str,
    unit_offsets: NDArray[np.int64],
    summaries_per_coarse_cluster: int,
    fps_per_fine_summary: int,
    summary_sample_size_factor: int,
    summary_num_passes: int,
    num_io_threads: int,
) -> None:
    r"""Write the fps of the coarse clusters and their routing data to idx_dir

    The fps of coarse cluster ``j`` are
    ``fps[coarse_idxs[coarse_offsets[j]:coarse_offsets[j + 1]]]``. Queries are routed
    with the ``coarse_central_kind`` ('centroid' or 'medoid') central of each coarse
    cluster if ``summaries_per_coarse_cluster`` and ``fps_per_fine_summary`` are 0,
    otherwise with the summaries of its units (see ``_CoarseClusterSummariesWriter``).
    ``num_io_threads`` is only used by the C++ implementation, here the coarse
    clusters are processed serially
    """
    # Reading the fps of a coarse cluster is very expensive for large memory-mapped
    # inputs, so each is read only once, and passed to both writers
    fps_writer: _CoarseClusterGapsWriter | _NpyStreamWriter
    if compact_index:
        fps_writer = _CoarseClusterGapsWriter(idx_dir)
    else:
        fps_writer = _NpyStreamWriter(
            idx_dir / "global-cluster-fps-packed.npy", np.uint8, (fps.shape[1],)
        )
    routing_writer: _CoarseClusterCentralsWriter | _CoarseClusterSummariesWriter
    if summaries_per_coarse_cluster == 0 and fps_per_fine_summary == 0:
        routing_writer = _CoarseClusterCentralsWriter(idx_dir, coarse_central_kind)
    else:
        routing_writer = _CoarseClusterSummariesWriter(
            idx_dir,
            coarse_offsets,
            unit_offsets,
            summaries_per_coarse_cluster,
            fps_per_fine_summary,
            fps.shape[1] * 8,
            summary_sample_size_factor,
            summary_num_passes,
        )
    with fps_writer, routing_writer:
        for start, end in itertools.pairwise(coarse_offsets):
            coarse_fps = fps[coarse_idxs[start:end]]
            fps_writer.write(coarse_fps)
            routing_writer.write(coarse_fps)


_write_coarse_cluster_files: tp.Callable[..., None]
if _env_var_is_on("BITBIRCH_NO_EXTENSIONS"):
    _write_coarse_cluster_files = _py_write_coarse_cluster_files
else:
    try:
        from bblean._cpp_ivf import (  # type: ignore
            write_coarse_cluster_files as _write_coarse_cluster_files,
        )
    except ImportError:
        _write_coarse_cluster_files = _py_write_coarse_cluster_files


def build_index_dir(
    idx_dir: Path,
    member_idxs: NDArray[np.int64],
    member_offsets: NDArray[np.int64],
    fine_cluster_centrals: NDArray[np.uint8],
    fps: NDArray[np.uint8],
    smiles_files: tp.Sequence[Path] = (),
    n_clusters: int | None = None,
    input_is_packed: bool = True,
    n_features: int | None = None,
    sort: bool = True,
    direct_reassignment: bool = False,
    split_large_clusters: bool = True,
    search_routing_method: str = "sublinear",
    compact_index: bool = True,
    method: str = "greedy-heuristic",
    random_state: int | None = 42,
    extra_config: dict[str, tp.Any] | None = None,
    num_io_threads: int | None = None,
    num_threads: int | None = None,
    **method_kwargs: tp.Any,
) -> None:
    r"""Build an IVF index from bitbirch clusters into ``idx_dir``

    .. warning:: Experimental, subject to change

    Nothing is returned, open the index for searching with ``IVFIndex(idx_dir)``.
    ``fps`` may be memory-mapped, the coarse-cluster-ordered fps are written one
    coarse cluster at a time. ``smiles_files`` (``*.smi``, in the same order as
    ``fps``) are optional, if given search results include smiles.

    The fine clusters are given compactly (as saved in ``cluster-idxs.npy`` and
    ``cluster-offsets.npy``): the members of fine cluster ``i`` are
    ``member_idxs[member_offsets[i]:member_offsets[i + 1]]``.
    ``fine_cluster_centrals`` are the representatives of the fine clusters (e.g. the
    BitBirch centroids), one per fine cluster, in the same packing as ``fps``. If
    ``split_large_clusters`` is True, fine clusters with more than
    ``ceil(N / n_clusters)`` members are bisected before the coarse clustering.
    ``random_state`` is only used by the k-means methods. ``search_routing_method``
    selects how queries are routed to coarse clusters: 'medoid' compares the query
    with one representative per coarse cluster, 'linear' and 'sublinear' split the
    coarse clusters into summaries and score the query against all of them (this
    follows Miroslav Lzicar's summary routing). ``compact_index``: Encode index in
    a compact manner, around 4x smaller but 15-20% slower search. ``num_io_threads``
    is the number of coarse clusters whose fps are read (and processed) at the same
    time, concurrent reads of scattered rows of memory-mapped ``fps`` are much faster
    than serial ones. ``num_threads`` is the number of threads used to calculate the
    similarities of the fine clusters to the seeds in the 'greedy-heuristic' method.
    Both default to half of the available cpus, are only used if the C++ extensions
    are available, and do not affect the index.

    All parameters that affect the index, together with ``extra_config``, are saved
    to ``build-idx-config.json`` in ``idx_dir``.
    """
    idx_dir = Path(idx_dir)
    idx_dir.mkdir(parents=True, exist_ok=True)
    num_clustered = len(member_idxs)
    if member_offsets[0] != 0 or member_offsets[-1] != num_clustered:
        raise ValueError(
            f"member_offsets must start at 0 and end at len(member_idxs)"
            f" ({num_clustered}), got {member_offsets[0]} and {member_offsets[-1]}"
        )
    if len(fps) != num_clustered:
        raise ValueError(
            f"Number of fingerprints ({len(fps)}) differs from the number of"
            f" clustered molecules ({num_clustered})"
        )
    # Rough recall order:
    # kmeans-weighted-normalized > greedy-heuristic ~ kmeans-weighted
    #   > kmeans-normalized ~ agglomerative > kmeans
    # Agglomerative can't be weighted by fine cluster size (sklearn's
    # AgglomerativeClustering has no sample_weight), which makes it worse.
    # split_large_clusters partly compensates for the lack of weights in unweighted
    # methods, in weighted methods it mostly has no effect, or slightly worsens
    # results
    search_routing_method = _resolve_routing_method(search_routing_method)
    summaries_per_coarse_cluster, fps_per_fine_summary = (
        _summary_params_from_routing_method(search_routing_method)
    )
    if fps_per_fine_summary and direct_reassignment:
        raise ValueError("direct_reassignment is not supported by 'linear' routing")
    # Gap escapes and popcounts are uint16
    if compact_index and fps.shape[1] * 8 > np.iinfo(np.uint16).max:
        raise ValueError("compact_index supports fps of at most 65535 bits")
    n_samples = fps.shape[0]
    if n_clusters is None:
        n_clusters = max(math.ceil(math.sqrt(n_samples)), 1)
    if n_clusters is not None and n_clusters <= 0:
        raise ValueError("n_clusters must be a positive integer or None")
    if num_io_threads is None:
        num_io_threads = math.ceil(_num_avail_cpus() / 2)
    if num_io_threads <= 0:
        raise ValueError("num_io_threads must be a positive integer or None")
    if num_threads is None:
        num_threads = math.ceil(_num_avail_cpus() / 2)
    if num_threads <= 0:
        raise ValueError("num_threads must be a positive integer or None")
    config: dict[str, tp.Any] = {
        "method": method,
        "method_kwargs": method_kwargs.copy(),
        "random_state": random_state,
        "n_clusters": n_clusters,
        "split_large_clusters": split_large_clusters,
        "direct_reassignment": direct_reassignment,
        "sort": sort,
        "compact_index": compact_index,
        "search_routing_method": search_routing_method,
    }
    if summaries_per_coarse_cluster or fps_per_fine_summary:
        config["summary_build_params"] = {
            "sample_size_factor": _SUMMARY_SAMPLE_SIZE_FACTOR,
            "num_passes": _SUMMARY_NUM_PASSES,
        }
    if extra_config is not None:
        config.update(extra_config)
    # Smiles are written before the build, so a mismatch fails early
    if smiles_files:
        _write_smiles_bytes_and_offsets_in_chunks(idx_dir, smiles_files, n_samples)

    fps = fps.astype(np.uint8, copy=False)
    if not input_is_packed:
        n_features = fps.shape[1]
        fps = pack_fingerprints(fps)
        fine_cluster_centrals = pack_fingerprints(fine_cluster_centrals)

    if split_large_clusters:
        capacity = math.ceil(n_samples / n_clusters)
        member_idxs, member_offsets, fine_cluster_centrals = _split_large_clusters(
            fps, member_idxs, member_offsets, fine_cluster_centrals, capacity
        )
    # Coarse clusters are compact: members of coarse cluster j are
    # coarse_idxs[coarse_offsets[j]:coarse_offsets[j + 1]]
    if method == "greedy-heuristic":
        if direct_reassignment:
            raise ValueError(
                "direct_reassignment is not supported by 'greedy-heuristic'"
            )
        coarse_idxs, coarse_offsets = compact_greedy_heuristic_clustering(
            member_idxs,
            member_offsets,
            fine_cluster_centrals,
            n_clusters,
            num_threads=num_threads,
        )
    else:
        unpacked_fine_cluster_centrals = unpack_fingerprints(
            fine_cluster_centrals, n_features
        )
        method_is_weighted = method in (
            "kmeans-weighted",
            "kmeans-weighted-normalized",
        )
        base_method = method.replace("-weighted", "")
        if base_method.startswith("kmeans"):
            method_kwargs["random_state"] = random_state
        predictor = BitBirch._global_clustering_predictor(
            unpacked_fine_cluster_centrals,
            n_clusters,
            method=base_method,
            input_is_packed=False,
            **method_kwargs,
        )
        # This is the bottleneck for building this index
        # K-means is feasible, agglomerative is extremely expensive
        # In this case there is no need to add 1 either in either case
        fit_kwargs = {}
        if method_is_weighted:
            # Normalized k-means is a pipeline, the weights go to its kmeans step
            if base_method == "kmeans-normalized":
                weight_key = "kmeans__sample_weight"
            else:
                weight_key = "sample_weight"
            sizes = np.diff(member_offsets).astype(np.float64)
            fit_kwargs[weight_key] = sizes
        if direct_reassignment:
            if base_method == "agglomerative":
                raise ValueError(
                    "direct_reassignment is not supported by 'agglomerative'"
                )
            warnings.warn(
                "direct_reassignment is very expensive, it constitutes another full"
                " cluster assignment round over all fingerprints."
                " It should only be used for debugging",
                stacklevel=2,
            )
            # Direct reassignment reassigns the fingerprints directly using the
            # predictor instead of indirectly reassigning using the central labels
            predictor.fit(unpacked_fine_cluster_centrals, **fit_kwargs)
            label_chunks = []
            for start in range(0, n_samples, _PREDICT_BATCH_SIZE):
                fps_chunk = fps[start : start + _PREDICT_BATCH_SIZE]
                unpacked_chunk = unpack_fingerprints(fps_chunk, n_features)
                label_chunks.append(predictor.predict(unpacked_chunk))
            labels = np.concatenate(label_chunks)
            # Fingerprints grouped by label, in increasing index order within a label
            coarse_idxs = np.argsort(labels, kind="stable").astype(np.int64)
            label_counts = np.bincount(labels, minlength=n_clusters)
            coarse_offsets = np.concatenate([[0], np.cumsum(label_counts)])
        else:
            labels = predictor.fit_predict(unpacked_fine_cluster_centrals, **fit_kwargs)
            num_centrals = len(unpacked_fine_cluster_centrals)
            n_clusters = n_clusters if num_centrals > n_clusters else num_centrals
            # Each fine cluster goes whole to its label's coarse cluster. Molecules
            # get the label of their fine cluster, and a stable sort by label keeps
            # fine clusters (and their members) in their original order
            fine_sizes = np.diff(member_offsets)
            molecule_labels = np.repeat(labels, fine_sizes)
            coarse_idxs = np.asarray(member_idxs)[
                np.argsort(molecule_labels, kind="stable")
            ].astype(np.int64)
            label_counts = np.bincount(labels, weights=fine_sizes, minlength=n_clusters)
            coarse_offsets = np.concatenate([[0], np.cumsum(label_counts)])
    coarse_offsets = coarse_offsets.astype(np.int64)

    if sort:
        # Largest coarse clusters first, keeping the order of equally sized ones
        size_order = np.argsort(-np.diff(coarse_offsets), kind="stable")
        coarse_idxs = np.concatenate(
            [coarse_idxs[coarse_offsets[j] : coarse_offsets[j + 1]] for j in size_order]
        )
        sorted_sizes = np.diff(coarse_offsets)[size_order]
        coarse_offsets = np.concatenate([[0], np.cumsum(sorted_sizes)]).astype(np.int64)
    if search_routing_method == "coarse-cluster-medoid":
        coarse_central_kind = "medoid"
    else:
        coarse_central_kind = "centroid"
    if fps_per_fine_summary:
        unit_offsets = _calc_unit_offsets(
            member_idxs, member_offsets, coarse_idxs, coarse_offsets
        )
    else:
        unit_offsets = coarse_offsets
    _write_coarse_cluster_files(
        idx_dir,
        fps,
        coarse_idxs,
        coarse_offsets,
        compact_index,
        coarse_central_kind,
        unit_offsets,
        summaries_per_coarse_cluster,
        fps_per_fine_summary,
        _SUMMARY_SAMPLE_SIZE_FACTOR,
        _SUMMARY_NUM_PASSES,
        num_io_threads,
    )
    np.save(idx_dir / "global-cluster-offsets.npy", coarse_offsets)
    np.save(idx_dir / "global-cluster-idxs.npy", coarse_idxs)
    with open(idx_dir / CONFIG_FILE_NAME, mode="wt", encoding="utf-8") as f:
        json.dump(config, f, indent=4, sort_keys=True)


def _resolve_idx_dir(path: Path, hash_prefix: str | None) -> Path:
    r"""Index dir given either directly, or as the parent dir of build-idx-<hash> dirs

    If ``path`` holds several index dirs, ``hash_prefix`` (the start of the hash)
    selects one of them
    """
    name_prefix = IDX_DIR_PREFIX + (hash_prefix or "")
    if (path / CONFIG_FILE_NAME).is_file():
        if hash_prefix is not None and not path.name.startswith(name_prefix):
            raise ValueError(f"Index dir {path} doesn't match hash '{hash_prefix}'")
        return path
    candidates = sorted(
        d for d in path.glob(f"{name_prefix}*") if (d / CONFIG_FILE_NAME).is_file()
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"No index dir matching '{name_prefix}*' found in {path}")
    names = ", ".join(d.name for d in candidates)
    raise ValueError(
        f"Several index dirs found in {path} ({names}),"
        " pass the start of the hash to select one"
    )


class IVFIndex:
    r"""Inverted File (IVF) index for efficient similarity search of fingerprints

    .. warning:: Experimental, subject to change

    Opens an index dir written by ``build_index_dir``. ``idx_dir`` may also be a
    clusters dir holding ``build-idx-<hash>`` index dirs, if there are several of them
    ``hash_prefix`` (the start of the hash) selects one. The fps (packed or in compact
    format), their original indices, the smiles and the summary bit frequencies are
    memory-mapped.

    Fingerprints are stored **reordered** so each coarse cluster is a contiguous block
    (``coarse_cluster_offsets``), ``original_fp_idxs`` maps them back to their
    original indices.

    ``routing_kwargs`` are only supported by 'linear' and 'sublinear' routing:
    ``margin_std_devs_num`` (default 2.0, must be >= 0) is the margin added to the
    expected intersection of each summary, in standard deviations, and
    ``extra_margin_weight`` (default 0.75, must be >= 0) weighs an extra margin that
    grows with the summary size.
    """

    def __init__(
        self,
        idx_dir: Path,
        routing_kwargs: dict[str, tp.Any] | None = None,
        hash_prefix: str | None = None,
    ) -> None:
        idx_dir = _resolve_idx_dir(Path(idx_dir), hash_prefix)
        with open(idx_dir / CONFIG_FILE_NAME, mode="rt", encoding="utf-8") as f:
            saved_routing_method = json.load(f)["search_routing_method"]
        search_routing_method = _routing_method_from_saved_name(saved_routing_method)
        summaries_per_coarse_cluster, fps_per_fine_summary = (
            _summary_params_from_routing_method(search_routing_method)
        )
        uses_summaries = bool(summaries_per_coarse_cluster or fps_per_fine_summary)
        if not uses_summaries and routing_kwargs:
            raise ValueError(
                f"routing_kwargs are not supported by '{search_routing_method}'"
            )
        self._routing_kwargs = None
        if uses_summaries:
            self._routing_kwargs = _DEFAULT_SUMMARY_ROUTING_KWARGS.copy()
            routing_kwargs = routing_kwargs or {}
            unknown_keys = set(routing_kwargs) - set(self._routing_kwargs)
            if unknown_keys:
                raise ValueError(
                    f"Unknown routing_kwargs for '{search_routing_method}':"
                    f" {', '.join(sorted(unknown_keys))}, supported:"
                    f" {', '.join(self._routing_kwargs)}"
                )
            self._routing_kwargs.update(routing_kwargs)
            for key, value in self._routing_kwargs.items():
                if value < 0:
                    raise ValueError(f"{key} must be >= 0, got {value}")
        self._search_routing_method = search_routing_method
        self._centrals_packed = None
        self._summary_offsets = None
        self._summary_sizes = None
        self._summary_mean_popcounts = None
        self._summary_bit_freqs = None
        if not uses_summaries:
            self._centrals_packed = np.load(
                idx_dir / "global-cluster-centrals-packed.npy"
            )
        else:
            self._summary_offsets = np.load(
                idx_dir / "global-cluster-summary-offsets.npy"
            )
            self._summary_sizes = np.load(idx_dir / "global-cluster-summary-sizes.npy")
            self._summary_mean_popcounts = np.load(
                idx_dir / "global-cluster-summary-mean-popcounts.npy"
            )
            self._summary_bit_freqs = np.load(
                idx_dir / "global-cluster-summary-bit-freqs.npy", mmap_mode="r"
            )
        # Fps are stored either packed or in compact format (gaps between on bits)
        self._coarse_cluster_ordered_fps = None
        self._fp_gaps = None
        self._fp_gap_escapes = None
        self._fp_popcounts = None
        self._fp_gap_offsets = None
        self._fp_gap_escape_offsets = None
        packed_fps_path = idx_dir / "global-cluster-fps-packed.npy"
        fp_gaps_path = idx_dir / "global-cluster-fps-gaps.npy"
        if packed_fps_path.is_file() == fp_gaps_path.is_file():
            raise ValueError(
                f"{idx_dir} must have exactly one of {packed_fps_path.name}"
                f" and {fp_gaps_path.name}"
            )
        if packed_fps_path.is_file():
            self._coarse_cluster_ordered_fps = np.load(packed_fps_path, mmap_mode="r")
        else:
            self._fp_gaps = np.load(fp_gaps_path, mmap_mode="r")
            self._fp_gap_escapes = np.load(
                idx_dir / "global-cluster-fps-gap-escapes.npy", mmap_mode="r"
            )
            self._fp_popcounts = np.load(
                idx_dir / "global-cluster-fps-popcounts.npy", mmap_mode="r"
            )
            self._fp_gap_offsets = np.load(
                idx_dir / "global-cluster-fps-gap-offsets.npy"
            )
            self._fp_gap_escape_offsets = np.load(
                idx_dir / "global-cluster-fps-gap-escape-offsets.npy"
            )
        self._coarse_cluster_offsets = np.load(idx_dir / "global-cluster-offsets.npy")
        self._original_fp_idxs = np.load(
            idx_dir / "global-cluster-idxs.npy", mmap_mode="r"
        )
        # SMILES of fingerprint i: smiles_bytes[smiles_offsets[i]:smiles_offsets[i+1]]
        self._smiles_bytes = None
        self._smiles_offsets = None
        smiles_bytes_path = idx_dir / "global-cluster-smiles.npy"
        if smiles_bytes_path.is_file():
            self._smiles_bytes = np.load(smiles_bytes_path, mmap_mode="r")
            self._smiles_offsets = np.load(
                idx_dir / "global-cluster-smiles-offsets.npy", mmap_mode="r"
            )

    @property
    def search_routing_method(self) -> str:
        return self._search_routing_method

    def _select_coarse_clusters(
        self, query_fp_packed: NDArray[np.uint8], n_probe: int
    ) -> NDArray[np.int64]:
        r"""Indices of the n_probe coarse clusters with the highest routing scores"""
        if self._centrals_packed is not None:
            scores = jt_sim_packed(self._centrals_packed, query_fp_packed)
        else:
            assert self._summary_bit_freqs is not None
            assert self._summary_sizes is not None
            assert self._summary_mean_popcounts is not None
            assert self._summary_offsets is not None
            assert self._routing_kwargs is not None
            scores = _calc_coarse_cluster_summary_scores(
                query_fp_packed,
                self._summary_bit_freqs,
                self._summary_sizes,
                self._summary_mean_popcounts,
                self._summary_offsets,
                self._routing_kwargs["margin_std_devs_num"],
                self._routing_kwargs["extra_margin_weight"],
            )
        n_probe = min(n_probe, len(scores))
        return np.argpartition(scores, -n_probe)[-n_probe:]

    def search(
        self,
        query_fp: NDArray[np.uint8],
        k: int = 10,
        n_probe: int = 1,
        # For different methods, the same n_probe can scan different % of the dataset,
        # since coarse clusters can have different sizes
        threshold: float = 0.0,
        input_is_packed: bool = True,
        n_features: int | None = None,
    ) -> list[SearchResult]:
        """
        Search for the k most similar fingerprints to the query.

        Args:
            query_fp: Query fingerprint (numpy array or RDKit ExplicitBitVect)
            k: Number of results to return
            n_probe: Number of clusters to search
            threshold: Minimum similarity threshold (0.0 means no threshold)
            n_features: provided for API consistency only, does nothing.

        Returns:
            list of SearchResult, in sorted order, each with:
                - index: Index of the fingerprint
                - similarity: Tanimoto similarity to query
                - smi: SMILES string (if available, else None)
        """
        # Miroslav's original implementation has to run decompression on every step, but
        # this is extremely expensive, it is around 12x the cost of scoring.
        # For local data, the decompression doesn't buy anything at all
        if k <= 0:
            raise ValueError("k must be > 0")
        if n_probe <= 0:
            raise ValueError("n_probe must be > 0")

        if not input_is_packed:
            query_fp = pack_fingerprints(query_fp)

        # (1) select coarse clusters
        selected_coarse_clusters = self._select_coarse_clusters(query_fp, n_probe)

        # (2) candidates and similarities
        if self._coarse_cluster_ordered_fps is not None:
            candidates, similarities = _calc_query_candidates_and_sims(
                self._coarse_cluster_ordered_fps,
                self._original_fp_idxs,
                self._coarse_cluster_offsets,
                selected_coarse_clusters,
                query_fp,
            )
        else:
            candidates, similarities = _calc_query_candidates_and_sims_compact(
                self._fp_gaps,
                self._fp_gap_escapes,
                self._fp_popcounts,
                self._fp_gap_offsets,
                self._fp_gap_escape_offsets,
                self._original_fp_idxs,
                self._coarse_cluster_offsets,
                selected_coarse_clusters,
                query_fp,
            )

        # Apply threshold filter
        if threshold > 0.0:
            is_selected = similarities >= threshold
            similarities = similarities[is_selected]
            candidates = candidates[is_selected]

        # Partial sort, only the top k are fully sorted (descending)
        k = min(k, len(similarities))
        if k == 0:
            return []
        top_idxs = np.argpartition(similarities, -k)[-k:]
        top_idxs = top_idxs[np.argsort(similarities[top_idxs])[::-1]]
        results = []
        for idx in top_idxs:
            fp_idx = candidates[idx].item()
            smi = None
            if self._smiles_bytes is not None and self._smiles_offsets is not None:
                lo = self._smiles_offsets[fp_idx]
                hi = self._smiles_offsets[fp_idx + 1]
                smi = self._smiles_bytes[lo:hi].tobytes().decode("utf-8")
            results.append(SearchResult(fp_idx, similarities[idx].item(), smi))
        return results
