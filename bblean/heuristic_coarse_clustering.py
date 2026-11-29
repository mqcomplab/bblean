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
``IVFIndex.from_bitbirch_clusters``).
"""

import math
import typing as tp

import numpy as np
from numpy.typing import NDArray

from bblean.similarity import jt_sim_packed

__all__ = ["heuristic_coarse_clustering"]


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
def heuristic_coarse_clustering(
    members: tp.Sequence[tp.Sequence[int]],
    centrals: NDArray[np.uint8],
    n_clusters: int,
    enforce_bounds: bool = False,
    lower_bound_factor: float = 0.5,
    upper_bound_factor: float = 1.5,
) -> list[list[int]]:
    r"""Group fine clusters into balanced coarse lists

    Parameters
    ----------
    members : sequence of sequences of int
        Fine clusters, as row indices into ``fps``. Must partition ``range(N)`` (not
        checked)
    centrals : np.ndarray
        Packed representative of each fine cluster (e.g. BitBirch centroids),
        shape (len(members), F_packed)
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

    Returns
    -------
    list of list of int
        Row indices of the fingerprints in each coarse list
    """
    n_samples = sum(len(m) for m in members)
    if len(centrals) != len(members):
        raise ValueError("One central is required per fine cluster")
    if n_clusters <= 0:
        raise ValueError("n_clusters must be a positive integer")
    n_clusters = min(n_clusters, n_samples)
    if not 0 <= lower_bound_factor <= 1:
        raise ValueError("lower_bound_factor must satisfy 0 <= lower_bound_factor <= 1")
    if upper_bound_factor < 1:
        raise ValueError("upper_bound_factor must satisfy upper_bound_factor >= 1")

    unit_rows = [np.sort(np.asarray(cluster, dtype=np.int64)) for cluster in members]
    repres = np.asarray(centrals)
    sizes = np.array([len(r) for r in unit_rows], dtype=np.int64)

    n_clusters = min(n_clusters, len(unit_rows))
    order = np.lexsort((np.arange(len(sizes)), -sizes))

    fine_cluster_seeds = _select_fine_cluster_seeds(repres, sizes, order, n_clusters)
    fine_cluster_seed_repres = repres[fine_cluster_seeds]

    lower_bound = math.floor(lower_bound_factor * n_samples / n_clusters)
    upper_bound = math.ceil(upper_bound_factor * n_samples / n_clusters)
    loads = np.zeros(n_clusters, dtype=np.int64)
    coarse_lists: list[list[int]] = [[] for _ in range(n_clusters)]
    for label, unit in enumerate(fine_cluster_seeds):
        coarse_lists[label].extend(unit_rows[unit].tolist())
        loads[label] += sizes[unit]

    unit_is_fine_cluster_seed = np.zeros(len(sizes), dtype=bool)
    unit_is_fine_cluster_seed[fine_cluster_seeds] = True
    for unit in order[~unit_is_fine_cluster_seed[order]]:
        rows = unit_rows[unit]
        count = len(rows)
        remaining = n_samples - int(loads.sum())
        sims = jt_sim_packed(fine_cluster_seed_repres, repres[unit])
        needs = np.maximum(lower_bound - loads, 0)
        min_needs_after = needs.sum() - np.minimum(count, needs)
        list_fits = (upper_bound - loads >= count) & (
            remaining - count >= min_needs_after
        )
        if list_fits.any():
            label = int(np.argmax(np.where(list_fits, sims, -1)))
            coarse_lists[label].extend(rows.tolist())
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
                coarse_lists[label].extend(rows[num_used : num_used + take].tolist())
                loads[label] += take
                num_used += take
            if num_used == count:
                break
        if num_used != count:
            raise RuntimeError("Coarse-list capacity assignment failed")

    # Fine cluster seeds are placed without checking the bounds, so lists may end up
    # outside them. The output is still a valid partition, but search over unbalanced
    # lists is more expensive. This is very likely unless large fine clusters are
    # split beforehand (split_large_clusters=True in IVFIndex.from_bitbirch_clusters)
    if enforce_bounds and (loads.min() < lower_bound or loads.max() > upper_bound):
        raise RuntimeError("Coarse-list sizes are outside of the bounds")
    return coarse_lists
