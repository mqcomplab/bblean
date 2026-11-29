r"""IVF (Inverted File) search index implementation using BitBIRCH clustering.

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
from bblean.utils import _NpyStreamWriter
from bblean.similarity import jt_sim_packed, jt_isim_medoid, centroid_from_sum
from bblean.fingerprints import pack_fingerprints, unpack_fingerprints

# Fingerprints are unpacked in chunks of this many rows for direct reassignment
_PREDICT_BATCH_SIZE = 16384

_SEARCH_ROUTING_METHODS = ("coarse-cluster-medoid", "coarse-cluster-centroid")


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


@dataclasses.dataclass
class SearchResult:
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


def _write_coarse_cluster_ordered_fps(
    fps: NDArray[np.uint8],
    coarse_idxs: NDArray[np.int64],
    coarse_offsets: NDArray[np.int64],
    path: Path,
) -> None:
    r"""Write fps reordered so each coarse cluster is contiguous, one at a time"""
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=fps.shape)
    for start, end in itertools.pairwise(coarse_offsets):
        out[start:end] = fps[coarse_idxs[start:end]]
    out.flush()
    del out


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
    split_large_clusters: bool = False,
    search_routing_method: str = "coarse-cluster-medoid",
    method: str = "greedy-heuristic",
    random_state: int | None = 42,
    **method_kwargs: tp.Any,
) -> None:
    r"""Build an IVF index from bitbirch clusters into ``idx_dir``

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
    selects the representative of each coarse cluster used to route queries,
    'coarse-cluster-medoid' or 'coarse-cluster-centroid'. It is saved to
    ``search-routing-method.json`` in ``idx_dir``.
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
    if search_routing_method not in _SEARCH_ROUTING_METHODS:
        raise ValueError(
            "search_routing_method must be 'coarse-cluster-medoid'"
            " or 'coarse-cluster-centroid'"
        )
    n_samples = fps.shape[0]
    if n_clusters is None:
        n_clusters = max(math.ceil(math.sqrt(n_samples)), 1)
    if n_clusters is not None and n_clusters <= 0:
        raise ValueError("n_clusters must be a positive integer or None")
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
            member_idxs, member_offsets, fine_cluster_centrals, n_clusters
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
    coarse_central_kind = search_routing_method.removeprefix("coarse-cluster-")
    coarse_cluster_centrals = np.vstack(
        [
            _calc_central(fps[coarse_idxs[start:end]], coarse_central_kind)
            for start, end in itertools.pairwise(coarse_offsets)
        ]
    )
    _write_coarse_cluster_ordered_fps(
        fps, coarse_idxs, coarse_offsets, idx_dir / "global-cluster-fps-packed.npy"
    )
    np.save(
        idx_dir / "global-cluster-centrals-packed.npy",
        coarse_cluster_centrals,
    )
    np.save(idx_dir / "global-cluster-offsets.npy", coarse_offsets)
    np.save(idx_dir / "global-cluster-idxs.npy", coarse_idxs)
    with open(idx_dir / "search-routing-method.json", mode="wt", encoding="utf-8") as f:
        json.dump({"search_routing_method": search_routing_method}, f)


class IVFIndex:
    r"""
    Inverted File (IVF) index for efficient similarity search of chemical fingerprints.

    Opens an index dir written by ``build_index_dir``, all arrays except the coarse
    cluster centrals and offsets are memory-mapped.

    Fingerprints are stored **reordered** so each coarse cluster is a contiguous block
    (``coarse_cluster_offsets``), ``original_fp_idxs`` maps them back to their
    original indices.
    """

    def __init__(self, idx_dir: Path) -> None:
        idx_dir = Path(idx_dir)
        routing_path = idx_dir / "search-routing-method.json"
        with open(routing_path, mode="rt", encoding="utf-8") as f:
            search_routing_method = json.load(f)["search_routing_method"]
        if search_routing_method not in _SEARCH_ROUTING_METHODS:
            raise ValueError(
                f"Unsupported search routing method '{search_routing_method}' in"
                f" {routing_path}, supported: {', '.join(_SEARCH_ROUTING_METHODS)}"
            )
        self._search_routing_method = search_routing_method
        self._centrals_packed = np.load(idx_dir / "global-cluster-centrals-packed.npy")
        self._coarse_cluster_ordered_fps = np.load(
            idx_dir / "global-cluster-fps-packed.npy", mmap_mode="r"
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
        r"""Indices of the n_probe coarse clusters whose centrals are most similar"""
        similarities = jt_sim_packed(self._centrals_packed, query_fp_packed)
        n_probe = min(n_probe, len(self._centrals_packed))
        return np.argpartition(similarities, -n_probe)[-n_probe:]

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
        if k <= 0:
            raise ValueError("k must be > 0")
        if n_probe <= 0:
            raise ValueError("n_probe must be > 0")

        if not input_is_packed:
            query_fp = pack_fingerprints(query_fp)

        offsets = self._coarse_cluster_offsets
        sim_chunks = []
        id_chunks = []
        for j in self._select_coarse_clusters(query_fp, n_probe):
            lo = offsets[j]
            hi = offsets[j + 1]
            sim_chunks.append(
                jt_sim_packed(self._coarse_cluster_ordered_fps[lo:hi], query_fp)
            )
            id_chunks.append(self._original_fp_idxs[lo:hi])
        similarities = np.concatenate(sim_chunks)
        candidates = np.concatenate(id_chunks)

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
