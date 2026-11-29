r"""IVF (Inverted File) search index implementation using BitBIRCH clustering.

IVF is efficient search index for chemical fingerprints that uses BitBIRCH to partition
the cluster space. Searches in this space use approximate nearest neighbors.
"""

import pickle
import warnings
from pathlib import Path
import typing_extensions as tpx
import dataclasses
import math
import typing as tp
import numpy as np
from numpy.typing import NDArray

from bblean.bitbirch import BitBirch
from bblean.heuristic_coarse_clustering import heuristic_coarse_clustering
from bblean.smiles import load_smiles
from bblean.similarity import jt_sim_packed, jt_isim_medoid, centroid_from_sum
from bblean.fingerprints import pack_fingerprints, unpack_fingerprints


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
    fps: NDArray[np.uint8],
    members: tp.Sequence[tp.Sequence[int]],
    centrals: NDArray[np.uint8],
    capacity: int,
    central_kind: str = "centroid",
) -> tuple[list[list[int]], NDArray[np.uint8]]:
    r"""Bisect clusters larger than capacity, recomputing centrals of the pieces

    ``fps`` and ``centrals`` must be packed. The centrals of the pieces are of
    ``central_kind`` ('centroid' or 'medoid').
    """
    new_members = []
    new_centrals = []
    for i, cluster in enumerate(members):
        rows = np.sort(np.asarray(cluster, dtype=np.int64))
        if len(rows) <= capacity:
            new_members.append(rows.tolist())
            new_centrals.append(centrals[i])
            continue
        for part in _split_to_capacity(fps, rows, capacity):
            new_members.append(part.tolist())
            new_centrals.append(_calc_central(fps[part], central_kind))
    return new_members, np.vstack(new_centrals)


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


class IVFIndex:
    r"""
    Inverted File (IVF) index for efficient similarity search of chemical fingerprints.

    The index uses BitBIRCH clustering to partition fingerprints into clusters,
    then at query time, only the most relevant clusters are searched, providing
    a significant speedup over exhaustive search.
    """

    def __init__(
        self,
        medoids_packed: NDArray[np.uint8],
        members: tp.Sequence[list[int]],
        fps: NDArray[np.uint8],
        smiles: tp.Sequence[str] | NDArray[np.str_] = (),
        input_is_packed: bool = True,
        n_features: int | None = None,
    ):
        # Build directly from global clusters
        self._medoids_packed = medoids_packed
        self._members = list(members)
        fps = fps.astype(np.uint8, copy=False)
        if not input_is_packed:
            fps = pack_fingerprints(fps)
        self._packed_fps = fps
        self._smiles = np.asarray(smiles, dtype=np.str_)

    @classmethod
    def from_dir(cls, idx_path: Path) -> tpx.Self:
        global_cluster_medoids_path = idx_path / "global-cluster-medoids-packed.npy"
        global_clusters_path = idx_path / "global-clusters.pkl"
        if (idx_path / "merged-fps").is_dir():
            fps_paths = sorted((idx_path / "merged-fps").glob("*.npy"))
        else:
            fps_paths = sorted((idx_path / "input-fps").glob("*.npy"))
        if len(fps_paths) > 1:
            raise ValueError("Currently only a single fp file is supported")
        fps_path = fps_paths[0]
        smiles_files = sorted((idx_path / "input-smiles").glob("*.smi"))
        with open(global_clusters_path, "rb") as f:
            members = pickle.load(f)
        medoids_packed = np.load(global_cluster_medoids_path)
        fps = np.load(fps_path)
        return cls(medoids_packed, members, fps, load_smiles(smiles_files))

    @classmethod
    def from_bitbirch_clusters(
        cls,
        members: tp.Sequence[list[int]],
        centrals: NDArray[np.uint8] | str,
        fps: NDArray[np.uint8],
        smiles: tp.Sequence[str] | NDArray[np.str_] = (),
        method: str = "kmeans-weighted-normalized",
        n_clusters: int | None = None,
        input_is_packed: bool = True,
        n_features: int | None = None,
        sort: bool = True,
        direct_reassignment: bool = False,
        split_large_clusters: bool = False,
        random_state: int | None = 42,
        **method_kwargs: tp.Any,
    ) -> tpx.Self:
        """Build the IVF index from bitbirch clusters

        ``centrals`` are the representatives of the fine clusters, either an array
        (e.g. the BitBirch centroids), or 'centroid' or 'medoid' to compute them from
        ``fps``. If ``split_large_clusters`` is True, fine clusters with more than
        ``ceil(N / n_clusters)`` members are bisected before the coarse clustering.
        ``random_state`` is only used by the k-means methods.
        """
        # Rough recall order:
        # kmeans-weighted-normalized > heuristic ~ kmeans-weighted
        #   > kmeans-normalized ~ agglomerative > kmeans
        # Agglomerative can't be weighted by fine cluster size (sklearn's
        # AgglomerativeClustering has no sample_weight), which makes it worse.
        # split_large_clusters partly compensates for the lack of weights in unweighted
        # methods, in weighted methods it mostly has no effect, or slightly worsens
        # results
        n_samples = fps.shape[0]
        if n_clusters is None:
            n_clusters = max(math.ceil(math.sqrt(n_samples)), 1)
        if n_clusters is not None and n_clusters <= 0:
            raise ValueError("n_clusters must be a positive integer or None")

        fps = fps.astype(np.uint8, copy=False)
        if not input_is_packed:
            n_features = fps.shape[1]
            fps = pack_fingerprints(fps)
            if not isinstance(centrals, str):
                centrals = pack_fingerprints(centrals)

        if isinstance(centrals, str):
            central_kind = centrals
            if central_kind not in ("centroid", "medoid"):
                raise ValueError("centrals must be an array, 'centroid' or 'medoid'")
            if central_kind == "medoid":
                warnings.warn(
                    "Using medoids as centrals can be very computationally costly,"
                    " and the gains in recall are small",
                    stacklevel=2,
                )
            centrals = np.vstack([_calc_central(fps[m], central_kind) for m in members])
        else:
            central_kind = "centroid"

        if split_large_clusters:
            capacity = math.ceil(n_samples / n_clusters)
            members, centrals = _split_large_clusters(
                fps, members, centrals, capacity, central_kind
            )

        unpacked_fps = unpack_fingerprints(fps, n_features)
        if method == "heuristic":
            if direct_reassignment:
                raise ValueError("direct_reassignment is not supported by 'heuristic'")
            mol_ids = heuristic_coarse_clustering(members, centrals, n_clusters)
        else:
            unpacked_centrals = unpack_fingerprints(centrals, n_features)
            method_is_weighted = method in (
                "kmeans-weighted",
                "kmeans-weighted-normalized",
            )
            base_method = method.replace("-weighted", "")
            if base_method.startswith("kmeans"):
                method_kwargs["random_state"] = random_state
            predictor = BitBirch._global_clustering_predictor(
                unpacked_centrals,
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
                sizes = np.array([len(m) for m in members], dtype=np.float64)
                fit_kwargs[weight_key] = sizes
            if direct_reassignment:
                if base_method == "agglomerative":
                    raise ValueError(
                        "direct_reassignment is not supported by 'agglomerative'"
                    )
                # Direct reassignment reassigns the fingerprints directly using the
                # predictor instead of indirectly reassigning using the central labels
                predictor.fit(unpacked_centrals, **fit_kwargs)
                labels = predictor.predict(unpacked_fps)
                mol_ids = [
                    (labels == i).nonzero()[0].tolist() for i in range(n_clusters)
                ]
            else:
                labels = predictor.fit_predict(unpacked_centrals, **fit_kwargs)
                num_centrals = len(unpacked_centrals)
                n_clusters = n_clusters if num_centrals > n_clusters else num_centrals
                mol_ids = BitBirch._new_ids_from_labels(members, labels, n_clusters)

        if sort:
            mol_ids.sort(key=lambda x: len(x), reverse=True)
        _, medoids = BitBirch._unpacked_medoids_from_members(
            unpacked_fps, mol_ids, input_is_packed=False
        )
        return cls(pack_fingerprints(medoids), mol_ids, fps, smiles)

    def _find_candidate_idxs(
        self, query_fp_packed: NDArray[np.uint8], n_probe: int
    ) -> NDArray[np.int64]:
        """
        Find the n_probe nearest clusters to the query fingerprint.

        Args:
            query_fp: Query fingerprint (numpy array or RDKit ExplicitBitVect)
            n_probe: Number of clusters to return

        Returns:
            list of cluster IDs, sorted by similarity to query
        """
        similarities = jt_sim_packed(self._medoids_packed, query_fp_packed)
        # Get indices of top n_probe most similar medoids, limiting to avail clusters
        n_probe = min(n_probe, len(self._medoids_packed))
        top_indices = np.argsort(similarities)[-n_probe:]
        candidates = []
        for idx in top_indices:
            candidates.extend(self._members[idx])
        return np.array(candidates)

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

        candidates = self._find_candidate_idxs(query_fp, n_probe)
        similarities = jt_sim_packed(self._packed_fps[candidates], query_fp)

        # Apply threshold filter
        if threshold > 0.0:
            is_selected = similarities >= threshold
            similarities = similarities[is_selected]
            candidates = candidates[is_selected]

        # Sort by similarity (descending) and prepare results
        sorted_indices = np.argsort(similarities)[::-1][:k]
        results = []
        for idx in sorted_indices:
            fp_idx = candidates[idx].item()
            smi = self._smiles[fp_idx].strip() if self._smiles.size > 0 else None
            results.append(SearchResult(fp_idx, similarities[idx].item(), smi))
        return results
