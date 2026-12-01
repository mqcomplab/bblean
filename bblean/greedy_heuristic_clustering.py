r"""Greedy, capacity-limited grouping of fine clusters into coarse lists

.. warning::

    The API for the heuristic coarse clustering is experimental and subject
    to change. If you are using this coarse clustering method, it is recommended
    to do so from the CLI and not rely on any function in this module directly


This implementation closely follows Miroslav Lzicar's (Deep MedChem) original code and
ideas, ported for `bblean`.

Fine clusters are grouped into ``n_clusters`` coarse lists:

1. Fine cluster seeds: one fine cluster per list is chosen by size-weighted
   farthest-first selection (Tanimoto distance between representatives, weight
   ``sqrt(size)``), among the ``4 * n_clusters`` largest fine clusters.
2. Assignment: the remaining fine clusters, largest first, are assigned whole to the
   most similar fine cluster seed whose list can take them, keeping every list
   between ``lower_bound_factor`` and ``upper_bound_factor`` (by default 0.5 and
   1.5) times the mean list size. A fine cluster that fits in no list is spread over
   the most similar lists.

Fine clusters are not split before seeding. A fine cluster seed larger than
``upper_bound_factor`` times the mean list size puts its list above the upper bound,
so large fine clusters should be split beforehand (``split_large_clusters=True`` in
``bblean.ivf.build_index_dir``).
"""

import math

import numpy as np
from numpy.typing import NDArray

from bblean.similarity import jt_sim_packed

__all__ = ["compact_greedy_heuristic_clustering"]

# Max size of the similarities of a chunk of fine clusters to the seeds
_SIMS_CHUNK_BYTES = 2**29


def _select_fine_cluster_seeds(
    fine_cluster_repres: NDArray[np.uint8],  # Repres of fine clusts, shape (FC, packD)
    fine_cluster_sizes: NDArray[np.int64],  # Sizes of fine clusts, shape (FC,)
    size_order: NDArray[np.int64],  # sorted fine clust idxs (big first), shape (FC,)
    num_fine_cluster_seeds: int,
) -> NDArray[np.int64]:
    # Filter to select seeds from the largest clusters only
    pool_idxs = size_order[: 4 * num_fine_cluster_seeds]
    pool_repres = fine_cluster_repres[pool_idxs]

    weights = np.sqrt(fine_cluster_sizes[pool_idxs])
    distances = np.ones(len(pool_idxs))
    is_available = np.ones(len(pool_idxs), dtype=bool)

    # Fill fine_cluster_seeds array iteratively
    fine_cluster_seeds = np.empty(num_fine_cluster_seeds, dtype=np.int64)
    for i in range(num_fine_cluster_seeds):
        chosen = int(np.argmax(np.where(is_available, distances * weights, -1)))
        fine_cluster_seeds[i] = pool_idxs[chosen]
        is_available[chosen] = False
        sims = jt_sim_packed(pool_repres, pool_repres[chosen])
        distances = np.minimum(distances, 1 - sims)
    return fine_cluster_seeds


# Although the original code defaults "splitting" in this case, seems like it may hurt a
# little bit
def compact_greedy_heuristic_clustering(
    member_idxs: NDArray[np.int64],
    member_offsets: NDArray[np.int64],
    centrals: NDArray[np.uint8],
    n_clusters: int,
    enforce_bounds: bool = False,
    lower_bound_factor: float = 0.5,
    upper_bound_factor: float = 1.5,
    num_threads: int = 1,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    r"""Group fine clusters into balanced coarse lists, in compact form

    Parameters
    ----------
    member_idxs : np.ndarray
        Row indices into ``fps`` of the members of all fine clusters, concatenated.
        Must be a permutation of ``range(N)`` (not checked)
    member_offsets : np.ndarray
        Members of fine cluster ``i`` are
        ``member_idxs[member_offsets[i]:member_offsets[i + 1]]``
    centrals : np.ndarray
        Packed representative of each fine cluster (e.g. BitBirch centroids),
        shape (num_fine_clusters, F_packed)
    n_clusters : int
        Number of coarse clusters (lists)
    enforce_bounds : bool
        Raise if any coarse list ends up with fewer than
        ``floor(lower_bound_factor * N / k)`` or more than
        ``ceil(upper_bound_factor * N / k)`` members
    lower_bound_factor : float
        Lower bound of the coarse list sizes, as a fraction of the mean list size.
        Must satisfy ``0 <= lower_bound_factor <= 1``
    upper_bound_factor : float
        Upper bound of the coarse list sizes, as a multiple of the mean list size.
        Must satisfy ``upper_bound_factor >= 1``
    num_threads : int
        Number of threads used to calculate the similarities of the fine clusters to
        the seeds (only used if the C++ extensions are available)

    Returns
    -------
    tuple of np.ndarray
        ``(coarse_idxs, coarse_offsets)``, the members of coarse list ``j`` are
        ``coarse_idxs[coarse_offsets[j]:coarse_offsets[j + 1]]``
    """
    n_samples = len(member_idxs)
    sizes = np.diff(member_offsets).astype(np.int64)
    if len(centrals) != len(sizes):
        raise ValueError("One central is required per fine cluster")
    if n_clusters <= 0:
        raise ValueError("n_clusters must be a positive integer")
    n_clusters = min(n_clusters, n_samples)
    if not 0 <= lower_bound_factor <= 1:
        raise ValueError("lower_bound_factor must satisfy 0 <= lower_bound_factor <= 1")
    if upper_bound_factor < 1:
        raise ValueError("upper_bound_factor must satisfy upper_bound_factor >= 1")

    repres = np.asarray(centrals)
    n_clusters = min(n_clusters, len(sizes))
    order = np.lexsort((np.arange(len(sizes)), -sizes))

    fine_cluster_seeds = _select_fine_cluster_seeds(repres, sizes, order, n_clusters)
    fine_cluster_seed_repres = repres[fine_cluster_seeds]

    lower_bound = math.floor(lower_bound_factor * n_samples / n_clusters)
    upper_bound = math.ceil(upper_bound_factor * n_samples / n_clusters)
    loads = np.zeros(n_clusters, dtype=np.int64)
    # Each assignment is a piece (fine cluster, start, count) placed in a coarse list,
    # the start and count refer to the sorted members of the fine cluster
    piece_units: list[int] = []
    piece_starts: list[int] = []
    piece_counts: list[int] = []
    piece_labels: list[int] = []
    for label, unit in enumerate(fine_cluster_seeds):
        piece_units.append(int(unit))
        piece_starts.append(0)
        piece_counts.append(int(sizes[unit]))
        piece_labels.append(label)
        loads[label] += sizes[unit]

    unit_is_fine_cluster_seed = np.zeros(len(sizes), dtype=bool)
    unit_is_fine_cluster_seed[fine_cluster_seeds] = True
    units_to_assign = order[~unit_is_fine_cluster_seed[order]]
    # The similarities to the seeds don't depend on the assignments, so they are
    # calculated for a chunk of fine clusters at a time (bounded memory)
    chunk_size = max(1, _SIMS_CHUNK_BYTES // (8 * n_clusters))
    for chunk_start in range(0, len(units_to_assign), chunk_size):
        chunk_units = units_to_assign[chunk_start : chunk_start + chunk_size]
        chunk_sims = jt_sim_packed(
            repres[chunk_units], fine_cluster_seed_repres, num_threads
        )
        for unit, sims in zip(chunk_units, chunk_sims):
            count = int(sizes[unit])
            remaining = n_samples - int(loads.sum())
            needs = np.maximum(lower_bound - loads, 0)
            min_needs_after = needs.sum() - np.minimum(count, needs)
            list_fits = (upper_bound - loads >= count) & (
                remaining - count >= min_needs_after
            )
            if list_fits.any():
                label = int(np.argmax(np.where(list_fits, sims, -1)))
                piece_units.append(int(unit))
                piece_starts.append(0)
                piece_counts.append(count)
                piece_labels.append(label)
                loads[label] += count
                continue
            # No single list can take the whole unit, spread it over the most similar
            num_used = 0
            for label in np.lexsort((np.arange(n_clusters), -sims)):
                needs = np.maximum(lower_bound - loads, 0)
                excess = n_samples - int(loads.sum()) - int(needs.sum())
                take = min(
                    count - num_used, upper_bound - loads[label], excess + needs[label]
                )
                if take > 0:
                    piece_units.append(int(unit))
                    piece_starts.append(num_used)
                    piece_counts.append(int(take))
                    piece_labels.append(int(label))
                    loads[label] += take
                    num_used += take
                if num_used == count:
                    break
            if num_used != count:
                raise RuntimeError("Coarse-list capacity assignment failed")

    # Fine cluster seeds are placed without checking the bounds, so lists may end up
    # outside them. The output is still a valid partition, but search over unbalanced
    # lists is more expensive. This is very likely unless large fine clusters are
    # split beforehand (split_large_clusters=True in ivf.build_index_dir)
    if enforce_bounds and (loads.min() < lower_bound or loads.max() > upper_bound):
        raise RuntimeError("Coarse-list sizes are outside of the bounds")

    # Pieces are grouped by coarse list, keeping the order in which they were placed
    coarse_idxs_chunks = []
    for piece in np.argsort(piece_labels, kind="stable"):
        unit = piece_units[piece]
        rows = np.sort(member_idxs[member_offsets[unit] : member_offsets[unit + 1]])
        start = piece_starts[piece]
        coarse_idxs_chunks.append(rows[start : start + piece_counts[piece]])
    coarse_idxs = np.concatenate(coarse_idxs_chunks).astype(np.int64)
    coarse_offsets = np.concatenate([[0], np.cumsum(loads)]).astype(np.int64)
    return coarse_idxs, coarse_offsets


# TODO: Implement a non-compact version (taking and returning lists of member
# indices) if it is ever needed
