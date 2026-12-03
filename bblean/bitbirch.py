# BitBIRCH-Lean Python Package: An open-source clustering module based on iSIM.
#
# If you find this software useful please cite the following articles:
# - BitBIRCH-Lean: TO-BE-ADDED
# - BitBIRCH: efficient clustering of large molecular libraries:
#   https://doi.org/10.1039/D5DD00030K
# - BitBIRCH Clustering Refinement Strategies:
#   https://doi.org/10.1021/acs.jcim.5c00627
#
# Copyright (C) 2025  The Miranda-Quintana Lab and other BitBirch developers, comprised
# exclusively by:
# - Ramon Alain Miranda Quintana <ramirandaq@gmail.com>, <quintana@chem.ufl.edu>
# - Krisztina Zsigmond <kzsigmond@ufl.edu>
# - Ignacio Pickering <ipickering@chem.ufl.edu>
# - Kenneth Lopez Perez <klopezperez@chem.ufl.edu>
# - Miroslav Lzicar <miroslav.lzicar@deepmedchem.com>
#
# Authors of ./bblean/multiround.py are:
# - Ramon Alain Miranda Quintana <ramirandaq@gmail.com>, <quintana@chem.ufl.edu>
# - Ignacio Pickering <ipickering@chem.ufl.edu>
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# version 3 (SPDX-License-Identifier: GPL-3.0-only).
#
# Portions of this file are licensed under the BSD 3-Clause License
# Copyright (c) 2007-2024 The scikit-learn developers. All rights reserved.
# (SPDX-License-Identifier: BSD-3-Clause). Copies or reproductions of code in this
# file must in addition adhere to the BSD-3-Clause license terms. A
# copy of the BSD-3-Clause license can be located at the root of this repository, under
# ./LICENSES/BSD-3-Clause.txt.
#
# Portions of this file were previously licensed under the LGPL 3.0
# license (SPDX-License-Identifier: LGPL-3.0-only), they are relicensed in this program
# as GPL-3.0, with permission of all original copyright holders:
# - Ramon Alain Miranda Quintana <ramirandaq@gmail.com>, <quintana@chem.ufl.edu>
# - Vicky (Vic) Jung <jungvicky@ufl.edu>
# - Kenneth Lopez Perez <klopezperez@chem.ufl.edu>
# - Kate Huddleston <kdavis2@chem.ufl.edu>
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with this
# program. This copy can be located at the root of this repository, under
# ./LICENSES/GPL-3.0-only.txt.  If not, see <http://www.gnu.org/licenses/gpl-3.0.html>.
r"""BitBirch 'Lean' class for fast, memory-efficient O(N) clustering"""
from __future__ import annotations  # Stringize type annotations for no runtime overhead
import itertools
import pickle
import sys
import typing_extensions as tpx
import random
from pathlib import Path
import warnings
import typing as tp
from typing import cast
from collections import defaultdict
from weakref import WeakSet

import numpy as np
from numpy.typing import NDArray, DTypeLike

from bblean._memory import _mmap_file_and_madvise_sequential, _ArrayMemPagesManager
from bblean._cpp_tree import (
    _CppTree,
    _cpp_tree_supports_input,
    _cpp_tree_supports,
)
from bblean.merges import (
    MergeAcceptFunction,
    _get_merge_accept_fn,
    _BUILTIN_MERGES,
    DiscardSubcluster,
)
from bblean.utils import min_safe_uint, _env_var_is_on
from bblean.fingerprints import (
    pack_fingerprints,
    _get_fingerprints_from_file_seq,
)
from bblean.similarity import (
    _jt_sim_arr_vec_packed,
    jt_most_dissimilar_packed,
    jt_isim_medoid,
    centroid_from_sum,
    estimate_jt_std,
    jt_isim,
)

if _env_var_is_on("BITBIRCH_NO_EXTENSIONS"):
    from bblean.fingerprints import unpack_fingerprints as _unpack_fingerprints
else:
    try:
        # NOTE: There are small gains from using this fn but only ~3%, so don't warn for
        # now if this fails, and don't expose it
        from bblean._cpp_similarity import unpack_fingerprints as _unpack_fingerprints  # type: ignore # noqa
    except ImportError:
        from bblean.fingerprints import unpack_fingerprints as _unpack_fingerprints

__all__ = ["BitBirch"]


@tp.overload
def guess_threshold(
    fps: NDArray[np.uint8],
    input_is_packed: bool = True,
    n_features: int | None = None,
    max_samples: int = 1_000_000,
    factor: float = 3.0,
    return_mean_std: tp.Literal[False] = False,
) -> float:
    pass


@tp.overload
def guess_threshold(
    fps: NDArray[np.uint8],
    input_is_packed: bool = True,
    n_features: int | None = None,
    max_samples: int = 1_000_000,
    factor: float = 3.0,
    return_mean_std: tp.Literal[True] = True,
) -> tuple[float, float, float]:
    pass


def guess_threshold(
    fps: NDArray[np.uint8],
    input_is_packed: bool = True,
    n_features: int | None = None,
    max_samples: int = 1_000_000,
    factor: float = 3.0,
    return_mean_std: bool = False,
) -> float | tuple[float, float, float]:
    r""":meta private:

    Guess the optimal bitbirch threshold

    Uses the heuristic mean_tanimoto + 3.0 * std_tanimoto
    """
    num_fps = len(fps)
    if num_fps > max_samples:
        rng = np.random.default_rng(42)
        random_choices = rng.choice(num_fps, size=max_samples, replace=False)
        fps = fps[random_choices]
        num_fps = len(fps)
    mean = jt_isim(fps, input_is_packed, n_features)
    if num_fps <= 50:
        n_samples = num_fps
    else:
        n_samples = max(5 * np.sqrt(num_fps), 50)
    std = estimate_jt_std(
        fps, input_is_packed=input_is_packed, n_features=n_features, n_samples=n_samples
    )
    thresh = mean + factor * std
    if return_mean_std:
        return thresh, mean, std
    return thresh


# For backwards compatibility with the global "set_merge", keep weak references to all
# the BitBirch instances and update them when set_merge is called
_BITBIRCH_INSTANCES: WeakSet["BitBirch"] = WeakSet()


# For backwards compatibility: global function used to accept merges
_global_merge_accept: MergeAcceptFunction | None = None

_Input = tp.Union[NDArray[np.integer], list[NDArray[np.integer]]]


# For backwards compatibility: set the global merge_accept function
def set_merge(merge_criterion: str, tolerance: float = 0.05) -> None:
    r"""Sets the global criteria for merging subclusters in any BitBirch tree

    For usage see `BitBirch.set_merge`

    ..  warning::

        Use of this function is highly discouraged, instead use either:
        ``bb_tree = BitBirch(...)``
        ``bb_tree.set_merge(merge_criterion=..., tolerance=...)``
        or directly: ``bb_tree = BitBirch(..., merge_criterion=..., tolerance=...)``"

    """
    msg = (
        "Use of the global `set_merge` function is highly discouraged,\n"
        " instead use either: "
        " bb_tree = BitBirch(...)\n"
        " bb_tree.set_merge(merge_criterion=..., tolerance=...)\n"
        " or directly: `bb_tree = BitBirch(..., merge_criterion=..., tolerance=...)`."
    )
    warnings.warn(msg, UserWarning)
    # Set the global merge_accept function
    global _global_merge_accept
    _global_merge_accept = _get_merge_accept_fn(merge_criterion, tolerance)
    for bbirch in _BITBIRCH_INSTANCES:
        bbirch._merge_accept_fn = _global_merge_accept


# Utility function to validate the n_features argument for packed inputs
def _validate_n_features(
    X: _Input, input_is_packed: bool, n_features: int | None = None
) -> int:
    if len(X) == 0:
        raise ValueError("Input must have at least 1 fingerprint")
    if input_is_packed:
        _padded_n_features = len(X[0]) * 8 if isinstance(X, list) else X.shape[1] * 8
        if n_features is None:
            # Assume multiple of 8
            return _padded_n_features
        if _padded_n_features < n_features:
            raise ValueError(
                "n_features is larger than the padded length, which is inconsistent"
            )
        return n_features

    x_n_features = len(X[0]) if isinstance(X, list) else X.shape[1]
    if n_features is not None:
        if n_features != x_n_features:
            raise ValueError(
                "n_features is redundant for non-packed inputs"
                " if passed, it must be equal to X.shape[1] (or len(X[0]))."
                f" For passed X the inferred n_features was {x_n_features}."
                " If this value is not what you expected,"
                " make sure the passed X is actually unpacked."
            )
    return x_n_features


def _split_node(node: "_BFNode") -> tuple["_BFSubcluster", "_BFSubcluster"]:
    """The node has to be split if there is no place for a new subcluster
    in the node.
    1. An extra empty node and two empty subclusters are initialized.
    2. The pair of distant subclusters are found.
    3. The properties of the empty subclusters and nodes are updated
       according to the nearest distance between the subclusters to the
       pair of distant subclusters.
    4. The two nodes are set as children to the two subclusters.
    """
    n_features = node.n_features
    branching_factor = node.branching_factor
    new_subcluster1 = _BFSubcluster.empty(n_features)
    new_subcluster2 = _BFSubcluster.empty(n_features)

    node1 = _BFNode(branching_factor, n_features)
    node2 = node  # Rename for clarity
    new_subcluster1.child = node1
    new_subcluster2.child = node2

    if node2.is_leaf:
        # If is_leaf, _prev_leaf is guaranteed to be not None
        # NOTE: cast seems to have a small overhead here for some reason
        node1._prev_leaf = node2._prev_leaf
        node2._prev_leaf._next_leaf = node1  # type: ignore
        node1._next_leaf = node2
        node2._prev_leaf = node1

    # O(N) approximation to obtain "most dissimilar fingerprints" within an array
    node1_idx, _, node1_sim, node2_sim = jt_most_dissimilar_packed(
        node2.packed_centroids, n_features
    )
    node1_closer = node1_sim > node2_sim
    # Make sure node1 and node2 are closest to themselves, even if all sims are equal.
    # This can only happen when all node.packed_centroids are duplicates leading to all
    # distances between centroids being zero.

    # TODO: Currently this behavior is buggy (?), seems like in some cases one of the
    # subclusters may *never* get updated, double check this logic
    node1_closer[node1_idx] = True
    subclusters = node2._subclusters.copy()  # Shallow copy
    node2._subclusters = []  # Reset the node
    for idx, subcluster in enumerate(subclusters):
        if node1_closer[idx]:
            node1.append_subcluster(subcluster)
            new_subcluster1.update(subcluster)
        else:
            node2.append_subcluster(subcluster)
            new_subcluster2.update(subcluster)
    return new_subcluster1, new_subcluster2


class _Assignment(tp.NamedTuple):
    cluster_label: int
    similarity: float
    is_mergeable: bool


class _BFNode:
    """Each node in a BitBirch tree is a _BFNode.

    The _BFNode holds a maximum of branching_factor _BFSubclusters.

    Parameters
    ----------
    branching_factor : int
        Maximum number of _BFSubcluster in the node.

    n_features : int
        The number of features.

    Attributes
    ----------
    _subclusters : list
        List of _BFSubcluster for thre _BFNode.

    _prev_leaf : _BFNode
        Only useful for leaf nodes, otherwise None

    _next_leaf : _BFNode
        Only useful for leaf nodes, otherwise None

    _packed_centroids_buf : NDArray[np.uint8]
        Packed array of shape (branching_factor + 1, (n_features + 7) // 8) The code
        internally manipulates this buf rather than packed_centroids, which is just a
        view of this buf.

    packed_centroids : ndarray of shape (branching_factor, n_features)
        Packed array of shape (len(_subclusters), (n_features + 7) // 8)
        View of the valid section of ``_packed_centroids_buf``.
    """

    # NOTE: Slots deactivates __dict__, and thus reduces memory usage of python objects
    __slots__ = (
        "n_features",
        "_subclusters",
        "_packed_centroids_buf",
        "_prev_leaf",
        "_next_leaf",
    )

    def __init__(self, branching_factor: int, n_features: int):
        self.n_features = n_features
        # The list of subclusters, centroids and squared norms
        # to manipulate throughout.
        self._subclusters: list["_BFSubcluster"] = []
        # Centroids are stored packed. All centroids up to branching_factor are
        # allocated in a contiguous array
        self._packed_centroids_buf = np.empty(
            (branching_factor + 1, (n_features + 7) // 8), dtype=np.uint8
        )
        # Nodes that are leaves have a non-null _prev_leaf
        self._prev_leaf: tp.Optional["_BFNode"] = None
        self._next_leaf: tp.Optional["_BFNode"] = None

    @property
    def is_leaf(self) -> bool:
        return self._prev_leaf is not None

    @property
    def branching_factor(self) -> int:
        return self._packed_centroids_buf.shape[0] - 1

    @property
    def packed_centroids(self) -> NDArray[np.uint8]:
        # packed_centroids returns a view of the valid part of _packed_centroids_buf.
        return self._packed_centroids_buf[: len(self._subclusters), :]

    def append_subcluster(self, subcluster: "_BFSubcluster") -> None:
        n_samples = len(self._subclusters)
        self._subclusters.append(subcluster)
        self._packed_centroids_buf[n_samples] = subcluster.packed_centroid

    def update_split_subclusters(
        self,
        subcluster: "_BFSubcluster",
        new_subcluster1: "_BFSubcluster",
        new_subcluster2: "_BFSubcluster",
    ) -> None:
        """Remove a subcluster from a node and update it with the
        split subclusters.
        """
        # Replace subcluster with new_subcluster1
        idx = self._subclusters.index(subcluster)
        self._subclusters[idx] = new_subcluster1
        self._packed_centroids_buf[idx] = new_subcluster1.packed_centroid
        # Append new_subcluster2
        self.append_subcluster(new_subcluster2)

    def insert_bf_subcluster(
        self,
        subcluster: "_BFSubcluster",
        merge_accept_fn: MergeAcceptFunction,
        threshold: float,
    ) -> bool:
        """Insert a new subcluster into the node."""
        if not self._subclusters:
            self.append_subcluster(subcluster)
            return False

        # Within this node, find the closest subcluster to the one to-be-inserted
        sim_matrix = _jt_sim_arr_vec_packed(
            self.packed_centroids, subcluster.packed_centroid
        )
        closest_idx = np.argmax(sim_matrix)
        closest_subcluster = self._subclusters[closest_idx]
        closest_node = closest_subcluster.child
        if closest_node is None:
            # The subcluster doesn't have a child node (this is a leaf node)
            # attempt direct merge
            merge_was_successful = closest_subcluster.merge_subcluster(
                subcluster, threshold, merge_accept_fn
            )
            if not merge_was_successful:
                # Could not merge due to criteria
                # Append subcluster, and check if splitting *this node* is needed
                self.append_subcluster(subcluster)
                return len(self._subclusters) > self.branching_factor
            # Merge success, update the centroid
            self._packed_centroids_buf[closest_idx] = closest_subcluster.packed_centroid
            return False

        # Hard case: the closest subcluster has a child (is 'tracking'), use recursion
        child_must_be_split = closest_node.insert_bf_subcluster(
            subcluster, merge_accept_fn, threshold
        )
        if child_must_be_split:
            # Split the child node and redistribute subclusters. Update
            # this node with the 'tracking' subclusters of the two new children.
            # Then, check if *this node* needs splitting too
            new_subcluster1, new_subcluster2 = _split_node(closest_node)
            self.update_split_subclusters(
                closest_subcluster, new_subcluster1, new_subcluster2
            )
            return len(self._subclusters) > self.branching_factor

        # Child need not be split, update the *tracking* closest subcluster
        closest_subcluster.update(subcluster)
        self._packed_centroids_buf[closest_idx] = self._subclusters[
            closest_idx
        ].packed_centroid
        return False

    def find_highest_similarity_subcluster(
        self,
        fp: NDArray[np.uint8],
        merge_accept_fn: MergeAcceptFunction,
        threshold: float,
        packed_fp: tp.Optional[NDArray[np.uint8]] = None,
        use_medoids: bool = False,
        unpacked_fitted_fps: tp.Optional[NDArray[np.uint8]] = None,
        k_search_idx: int = 0,
        k_search: int = 1,
    ) -> _Assignment:
        """Find the highest similarity subcluster to a given fingerprint.
        Return a 3-tuple [subcluster index, similarity, is_mergeable]"""
        # In this case the node *must have* subclusters always
        # Within this node, find the closest subcluster to the one to-be-inserted
        if packed_fp is None:
            packed_fp = pack_fingerprints(fp)

        is_leaf_node = next(iter(self._subclusters)).child

        if use_medoids and is_leaf_node:
            # Only use medoids for the leafs
            if unpacked_fitted_fps is None:
                raise ValueError("Unpacked fitted fps required if using medoids")
            members = [s.mol_indices for s in self._subclusters]
            unpacked_medoids = _unpacked_medoids_from_cluster_members(
                unpacked_fitted_fps, members
            )
            packed_centrals = pack_fingerprints(unpacked_medoids)
        else:
            packed_centrals = self.packed_centroids

        sim_matrix = _jt_sim_arr_vec_packed(packed_centrals, packed_fp)

        # Previous method (recall ~30%)
        if k_search_idx == 0:
            closest_idx = np.argmax(sim_matrix)
        else:
            # Get the kth-closer
            closest_idx = np.argsort(sim_matrix)[::-1][k_search_idx]

        closest_subclust = self._subclusters[closest_idx]
        closest_node = closest_subclust.child
        # Return a 3-tuple <closest subcluster index>, <similarity>, <can be inserted>
        if closest_node is None:
            return _Assignment(
                closest_subclust._index,
                sim_matrix[closest_idx],
                closest_subclust.fp_is_mergeable(fp, threshold, merge_accept_fn),
            )
        # Recurse the naive version is bounded by an exponential increase, with tree
        # depth k^D. If using k_search - 1 it is bounded by a factorial, which is a bit
        # better, since the max number of searches decreases with tree depth
        assignment = _Assignment(-1, 0.0, False)
        k_search = max(1, k_search - 1)
        _range = min(len(closest_node._subclusters), k_search)
        for k_search_idx in range(_range):
            _assignment = closest_node.find_highest_similarity_subcluster(
                fp,
                merge_accept_fn,
                threshold,
                use_medoids=use_medoids,
                unpacked_fitted_fps=unpacked_fitted_fps,
                k_search_idx=k_search_idx,
                k_search=k_search,
            )
            if _assignment.similarity >= assignment.similarity:
                assignment = _assignment
        return assignment


class _BFSubcluster:
    r"""Each subcluster in a BFNode is called a BFSubcluster.

    A BFSubcluster can have a BFNode as its child.

    Parameters
    ----------
    linear_sum : ndarray of shape (n_features,), default=None
        Sample. This is kept optional to allow initialization of empty
        subclusters.

    Attributes
    ----------
    n_samples : int
        Number of samples that belong to each subcluster.

    linear_sum : ndarray
        Linear sum of all the samples in a subcluster. Prevents holding
        all sample data in memory.

    packed_centroid : ndarray of shape (branching_factor + 1, n_features)
        Centroid of the subcluster. Prevent recomputing of centroids when
        ``BFNode.packed_centroids`` is called.

    mol_indices : list, default=[]
        List of indices of molecules included in the given cluster.

    child : _BFNode
        Child Node of the subcluster. Once a given _BFNode is set as the child
        of the _BFNode, it is set to ``self.child``.
    """

    # NOTE: Slots deactivates __dict__, and thus reduces memory usage of python objects
    __slots__ = ("_buffer", "packed_centroid", "child", "mol_indices", "_index")

    def __init__(
        self,
        buffer: NDArray[np.integer],
        mol_indices: tp.Sequence[int],
        packed_centroid: NDArray[np.uint8] | None = None,
        check_indices: bool = True,
    ) -> None:
        # If packed centroid is passed, it must be equal to the packed centroid
        # of the linear sum (this is not checked)
        if mol_indices and check_indices and buffer[-1] != len(mol_indices):
            raise ValueError("len mol_indices must be equal to buffer[-1] if specified")
        # NOTE: Internally, _buffer holds both "linear_sum" and "n_samples" It is
        # guaranteed to always have the minimum required uint dtype It should not be
        # accessed by external classes, only used internally. The individual parts can
        # be accessed in a read-only way using the linear_sum and n_samples
        # properties.
        #
        # IMPORTANT: To mutate instances of this class, *always* use the public API
        # given by replace|add_to_n_samples_and_linear_sum(...)
        self._buffer = buffer
        self.mol_indices = list(mol_indices)
        if packed_centroid is not None:
            self.packed_centroid = packed_centroid
        else:
            self.packed_centroid = centroid_from_sum(buffer[:-1], buffer[-1], pack=True)
        self.child: tp.Optional["_BFNode"] = None
        self._index: int = -1

    @classmethod
    def empty(cls, n_features: int) -> tpx.Self:
        packed_centroid = np.empty(0, dtype=np.uint8)  # Will be overwritten
        return cls(
            np.zeros((n_features + 1,), dtype=np.uint8),
            [],
            packed_centroid,
            check_indices=False,
        )

    @classmethod
    def from_fingerprint(
        cls, fp: NDArray[np.uint8], index: int, weight: int | None = None
    ) -> tpx.Self:
        if weight is not None:
            buffer = np.empty((len(fp) + 1,), dtype=min_safe_uint(weight))
            buffer[:-1] = fp
            buffer[-1] = 1
            # This inplace multiplication is actually safe, since we initialized
            # buffer with min_safe_uint, so it can be done without issue
            np.multiply(buffer, weight, out=buffer, casting="unsafe")
        else:
            buffer = np.empty((len(fp) + 1,), dtype=np.uint8)
            buffer[:-1] = fp
            buffer[-1] = 1
        packed_centroid = pack_fingerprints(fp)
        return cls(buffer, [index], packed_centroid, check_indices=False)

    @property
    def unpacked_centroid(self) -> NDArray[np.uint8]:
        return _unpack_fingerprints(self.packed_centroid, self.n_features)

    @property
    def n_features(self) -> int:
        return len(self._buffer) - 1

    @property
    def dtype_name(self) -> str:
        return self._buffer.dtype.name

    @property
    def linear_sum(self) -> NDArray[np.integer]:
        read_only_view = self._buffer[:-1]
        read_only_view.flags.writeable = False
        return read_only_view

    @property
    def n_samples(self) -> int:
        # Returns a python int, which is guaranteed to never overflow in sums, so
        # n_samples can always be safely added when accessed through this property
        return self._buffer.item(-1)

    # NOTE: Part of the contract is that all elements of linear sum must always be
    # less or equal to n_samples. This function does not check this
    def replace_n_samples_and_linear_sum(
        self, n_samples: int, linear_sum: NDArray[np.integer]
    ) -> None:
        # Cast to the minimum uint that can hold the inputs
        self._buffer = self._buffer.astype(min_safe_uint(n_samples), copy=False)
        # NOTE: Assignments are safe and do not recast the buffer
        self._buffer[:-1] = linear_sum
        self._buffer[-1] = n_samples
        self.packed_centroid = centroid_from_sum(linear_sum, n_samples, pack=True)

    # NOTE: Part of the contract is that all elements of linear sum must always be
    # less or equal to n_samples. This function does not check this
    def add_to_n_samples_and_linear_sum(
        self, n_samples: int, linear_sum: NDArray[np.integer]
    ) -> None:
        # Cast to the minimum uint that can hold the inputs
        new_n_samples = self.n_samples + n_samples
        self._buffer = self._buffer.astype(min_safe_uint(new_n_samples), copy=False)
        # NOTE: Assignment and inplace add are safe and do not recast the buffer
        self._buffer[:-1] += linear_sum
        self._buffer[-1] = new_n_samples
        self.packed_centroid = centroid_from_sum(
            self._buffer[:-1], new_n_samples, pack=True
        )

    def update(self, subcluster: "_BFSubcluster") -> None:
        self.add_to_n_samples_and_linear_sum(
            subcluster.n_samples, subcluster.linear_sum
        )
        self.mol_indices.extend(subcluster.mol_indices)

    def merge_subcluster(
        self,
        nominee_cluster: "_BFSubcluster",
        threshold: float,
        merge_accept_fn: MergeAcceptFunction,
    ) -> bool:
        """Check if a cluster is worthy enough to be merged. If yes, merge."""
        old_n = self.n_samples
        nom_n = nominee_cluster.n_samples
        new_n = old_n + nom_n
        old_ls = self.linear_sum
        nom_ls = nominee_cluster.linear_sum
        # np.add with explicit dtype is safe from overflows, e.g. :
        # np.add(np.uint8(255), np.uint8(255), dtype=np.uint16) = np.uint16(510)
        new_ls = np.add(old_ls, nom_ls, dtype=min_safe_uint(new_n))
        if merge_accept_fn(
            threshold,
            new_ls,
            new_n,
            old_ls,
            nom_ls,
            old_n,
            nom_n,
            self.mol_indices,
            nominee_cluster.mol_indices,
        ):
            self.replace_n_samples_and_linear_sum(new_n, new_ls)
            self.mol_indices.extend(nominee_cluster.mol_indices)
            return True
        return False

    def fp_is_mergeable(
        self,
        fp: NDArray[np.uint8],
        threshold: float,
        merge_accept_fn: MergeAcceptFunction,
    ) -> bool:
        """Check if a cluster is worthy enough to be merged"""
        old_n = self.n_samples
        new_n = old_n + 1
        old_ls = self.linear_sum
        # np.add with explicit dtype is safe from overflows, e.g. :
        # np.add(np.uint8(255), np.uint8(255), dtype=np.uint16) = np.uint16(510)
        new_ls = np.add(old_ls, fp, dtype=min_safe_uint(new_n))
        return merge_accept_fn(threshold, new_ls, new_n, old_ls, fp, old_n, 1)


class _CentroidsMolIds(tp.TypedDict):
    centroids: list[NDArray[np.uint8]]
    mol_ids: list[list[int]]


class _MedoidsMolIds(tp.TypedDict):
    medoid_idxs: NDArray[np.int64]
    medoids: NDArray[np.uint8]
    mol_ids: list[list[int]]


class _FitParams(tp.NamedTuple):
    merge_accept_fn: MergeAcceptFunction
    threshold: float
    branching_factor: int


class _PyTree:
    r"""BitBirch tree of python nodes (`_BFNode`) and subclusters (`_BFSubcluster`)"""

    def __init__(self, branching_factor: int, n_features: int) -> None:
        self.n_features = n_features
        self.num_fitted_fps = 0
        self.has_discarded = False
        self._root: _BFNode | None = _BFNode(branching_factor, n_features)
        # Dummy node to get back the leaves (and the subclusters)
        self._dummy_leaf = _BFNode(branching_factor=2, n_features=0)
        self._dummy_leaf._next_leaf = self._root
        self._root._prev_leaf = self._dummy_leaf

    @property
    def _only_has_leaves(self) -> bool:
        return self._root is None

    def fit(
        self,
        X: _Input,
        n_features: int,
        input_is_packed: bool,
        reinsert_indices: tp.Iterable[int] | None,
        weights: tp.Iterable[int] | None,
        mmanager: _ArrayMemPagesManager,
        params: _FitParams,
    ) -> None:
        # The array iterator either copies, un-sparsifies, or does nothing
        # with the array rows, depending on the kind of X passed
        arr_iterable = _get_array_iterable(X, input_is_packed, n_features)
        arr_iterable = cast(tp.Iterable[NDArray[np.uint8]], arr_iterable)
        iterable: tp.Iterable[tuple[int, NDArray[np.uint8]]]
        if reinsert_indices is None:
            iterable = enumerate(arr_iterable, self.num_fitted_fps)
        else:
            iterable = zip(reinsert_indices, arr_iterable)

        it_weights: tp.Iterator[int | None]
        if weights is None:
            it_weights = itertools.repeat(None)
        else:
            it_weights = iter(weights)

        threshold = params.threshold
        branching_factor = params.branching_factor
        merge_accept_fn = params.merge_accept_fn
        self._root = cast("_BFNode", self._root)

        arr_idx = 0
        for idx, fp in iterable:
            subcluster = _BFSubcluster.from_fingerprint(fp, idx, next(it_weights))
            try:
                split = self._root.insert_bf_subcluster(
                    subcluster, merge_accept_fn, threshold
                )
            except DiscardSubcluster:
                self.has_discarded = True
                self.num_fitted_fps += 1
                arr_idx += 1
                continue

            if split:
                new_subcluster1, new_subcluster2 = _split_node(self._root)
                self._root = _BFNode(branching_factor, n_features)
                self._root.append_subcluster(new_subcluster1)
                self._root.append_subcluster(new_subcluster2)

            self.num_fitted_fps += 1
            arr_idx += 1
            if mmanager.can_release and mmanager.should_release_curr_page(arr_idx):
                mmanager.release_curr_page_and_update_addr()

    def fit_buffers(
        self,
        X: _Input,
        n_features: int,
        reinsert_index_seqs: tp.Iterable[tp.Sequence[int]] | None,
        check_indices: bool,
        mmanager: _ArrayMemPagesManager,
        params: _FitParams,
    ) -> None:
        # The array iterator either copies, un-sparsifies, or does nothing with the
        # array rows, depending on the kind of X passed
        arr_iterable = _get_array_iterable(X, input_is_packed=False, dtype=X[0].dtype)
        merge_accept_fn = params.merge_accept_fn
        threshold = params.threshold
        branching_factor = params.branching_factor
        self._root = cast("_BFNode", self._root)
        idx_provider: tp.Iterable[tp.Sequence[int]]
        arr_idx = 0
        if reinsert_index_seqs is None:
            idx_provider = itertools.repeat(())
        else:
            idx_provider = reinsert_index_seqs

        for idxs, buf in zip(idx_provider, arr_iterable):
            subcluster = _BFSubcluster(buf, idxs, check_indices=check_indices)
            try:
                split = self._root.insert_bf_subcluster(
                    subcluster, merge_accept_fn, threshold
                )
            except DiscardSubcluster:
                self.has_discarded = True
                self.num_fitted_fps += len(idxs)
                arr_idx += 1
                continue

            if split:
                new_subcluster1, new_subcluster2 = _split_node(self._root)
                self._root = _BFNode(branching_factor, n_features)
                self._root.append_subcluster(new_subcluster1)
                self._root.append_subcluster(new_subcluster2)

            self.num_fitted_fps += len(idxs)
            arr_idx += 1
            if mmanager.can_release and mmanager.should_release_curr_page(arr_idx):
                mmanager.release_curr_page_and_update_addr()

    def delete_internal_nodes(self) -> None:
        if self._root is not None and not self._root.is_leaf:
            # release all nodes that are not leaves,
            # they are kept alive by references from dummy_leaf
            self._root = None

    def _get_leaves(self) -> tp.Iterator[_BFNode]:
        leaf = self._dummy_leaf._next_leaf
        while leaf is not None:
            yield leaf
            leaf = leaf._next_leaf

    def _get_leaf_bfs(self, sort: bool = True) -> list[_BFSubcluster]:
        bfs = [s for leaf in self._get_leaves() for s in leaf._subclusters]
        if sort:
            # Sort the BitFeatures by the number of samples in the cluster
            bfs.sort(key=lambda x: x.n_samples, reverse=True)
        return bfs

    def get_cluster_mol_ids(self, sort: bool = True) -> list[list[int]]:
        return [s.mol_indices for s in self._get_leaf_bfs(sort=sort)]

    def get_centroids(
        self, sort: bool = True, packed: bool = True
    ) -> list[NDArray[np.uint8]]:
        attr = "packed_centroid" if packed else "unpacked_centroid"
        return [getattr(s, attr) for s in self._get_leaf_bfs(sort=sort)]

    def get_assignments(self, sort: bool = True) -> NDArray[np.uint64]:
        assignments = np.zeros(self.num_fitted_fps, dtype=np.uint64)
        for i, mol_ids in enumerate(self.get_cluster_mol_ids(sort), 1):
            assignments[mol_ids] = i
        return assignments


def _new_tree(
    n_features: int, params: _FitParams, cpp_supports_input: bool
) -> _PyTree | _CppTree:
    if cpp_supports_input and _cpp_tree_supports(params, n_features):
        return _CppTree(n_features)
    return _PyTree(params.branching_factor, n_features)


class BitBirch:
    r"""Implements the BitBIRCH clustering algorithm, 'Lean' version

    Memory and time efficient, online-learning algorithm. It constructs a tree data
    structure with the cluster centroids being read off the leaf.

    If you find this software useful please cite the following articles:

    - BitBIRCH-Lean: TO-BE-ADDED
    - BitBIRCH: efficient clustering of large molecular libraries:
      https://doi.org/10.1039/D5DD00030K
    - BitBIRCH Clustering Refinement Strategies:
      https://doi.org/10.1021/acs.jcim.5c00627

    Parameters
    ----------

    threshold : float = 0.65
        The similarity radius of the subcluster obtained by merging a new sample and the
        closest subcluster should be greater than the threshold. Otherwise a new
        subcluster is started. Setting this value to be very low promotes splitting and
        vice-versa.

    branching_factor : int = 50
        Maximum number of 'BitFeatures' subclusters in each node. If a new sample enters
        such that the number of subclusters exceed the branching_factor then that node
        is split into two nodes with the subclusters redistributed in each. The parent
        subcluster of that node is removed and two new subclusters are added as parents
        of the 2 split nodes.

    merge_criterion: str
        radius, diameter or tolerance. *radius*: merge subcluster based on comparison to
        centroid of the cluster. *diameter*: merge subcluster based on instant Tanimoto
        similarity of cluster. *tolerance*: applies tolerance threshold to diameter
        merge criteria, which will merge subcluster with stricter threshold for newly
        added molecules.

    tolerance: float
        Penalty value for similarity threshold of the 'tolerance' merge criteria.

    Notes
    -----

    The tree data structure consists of nodes with each node holdint a number of
    subclusters (``BitFeatures``). The maximum number of subclusters in a node is
    determined by the branching factor. Each subcluster maintains a linear sum,
    mol_indices and the number of samples in that subcluster. In addition, each
    subcluster can also have a node as its child, if the subcluster is not a member of a
    leaf node.

    Each time a new fingerprint is fitted, it is merged with the subcluster closest to
    it and the linear sum, mol_indices and the number of samples int the corresponding
    subcluster are updated. This is done recursively untils the properties of a leaf
    node are updated.

    """

    def __init__(
        self,
        *,
        threshold: float = 0.65,
        branching_factor: int = 50,
        merge_criterion: str | MergeAcceptFunction | None = None,
        tolerance: float | None = None,
    ):
        # Criterion for merges
        self.threshold = threshold
        self.branching_factor = branching_factor
        if _global_merge_accept is not None:
            # Backwards compat
            if tolerance is not None:
                raise ValueError(
                    "tolerance can only be passed if "
                    "the *global* set_merge function has *not* been used"
                )
            if merge_criterion is not None:
                raise ValueError(
                    "merge_criterion can only be passed if "
                    "the *global* set_merge function has *not* been used"
                )
            self._merge_accept_fn = _global_merge_accept
        else:
            merge_criterion = "diameter" if merge_criterion is None else merge_criterion
            if isinstance(merge_criterion, MergeAcceptFunction):
                if tolerance is not None:
                    raise ValueError(
                        "'tolerance' arg is disregarded for custom merge functions"
                    )
                self._merge_accept_fn = merge_criterion
            else:
                tolerance = 0.05 if tolerance is None else tolerance
                self._merge_accept_fn = _get_merge_accept_fn(merge_criterion, tolerance)

        # Tree state
        self._tree: _PyTree | _CppTree | None = None
        # TODO: Type correctly
        self._global_clustering_centroid_labels: NDArray[np.int64] | None = None
        self._n_global_clusters = 0

        # For backwards compatibility, weak-register in global state This is used to
        # update the merge_accept function if the global set_merge() is called
        # (discouraged)
        _BITBIRCH_INSTANCES.add(self)

    @property
    def merge_criterion(self) -> str:
        return self._merge_accept_fn.name

    @merge_criterion.setter
    def merge_criterion(self, value: str) -> None:
        self.set_merge(merge_criterion=value)

    @property
    def tolerance(self) -> float | None:
        fn = self._merge_accept_fn
        if hasattr(fn, "tolerance"):
            return fn.tolerance
        return None

    @tolerance.setter
    def tolerance(self, value: float) -> None:
        self.set_merge(tolerance=value)

    @property
    def is_init(self) -> bool:
        r"""Whether the tree has been initialized (True after first call to `fit()`)"""
        return self._tree is not None

    @property
    def _fitted_tree(self) -> _PyTree | _CppTree:
        if self._tree is None:
            raise ValueError("The model has not been fitted yet.")
        return self._tree

    def _fit_params(self) -> _FitParams:
        return _FitParams(self._merge_accept_fn, self.threshold, self.branching_factor)

    @property
    def num_fitted_fps(self) -> int:
        r"""Total number of fitted fingerprints"""
        return 0 if self._tree is None else self._tree.num_fitted_fps

    @property
    def _has_discarded(self) -> bool:
        return self._tree is not None and self._tree.has_discarded

    def set_merge(
        self,
        merge_criterion: str | MergeAcceptFunction | None = None,
        *,
        tolerance: float | None = None,
        threshold: float | None = None,
        branching_factor: int | None = None,
    ) -> None:
        r"""Changes the criteria for merging subclusters in this BitBirch tree

        For an explanation of the parameters see the `BitBirch` class docstring.
        """
        if _global_merge_accept is not None:
            raise ValueError(
                "BitBirch.set_merge() can only called if "
                "the global set_merge() function has *not* been used"
            )
        _tolerance = 0.05 if tolerance is None else tolerance
        if isinstance(merge_criterion, MergeAcceptFunction):
            self._merge_accept_fn = merge_criterion
        elif isinstance(merge_criterion, str):
            self._merge_accept_fn = _get_merge_accept_fn(merge_criterion, _tolerance)
        if hasattr(self._merge_accept_fn, "tolerance"):
            self._merge_accept_fn.tolerance = _tolerance
        elif tolerance is not None:
            raise ValueError(f"Can't set tolerance for {self._merge_accept_fn}")
        if threshold is not None:
            self.threshold = threshold
        if branching_factor is not None:
            self.branching_factor = branching_factor

    def assign(
        self,
        X: _Input | Path | str,
        /,
        input_is_packed: bool = True,
        n_features: int | None = None,
        max_fps: int | None = None,
        sorted_subclusters_order: bool = True,
        kind: str = "tree",
        unpacked_fitted_fps: tp.Optional[NDArray[np.uint8]] = None,
        use_medoids: bool = False,
        k_search: int = 1,
    ) -> tp.Any:
        r""":meta private:"""
        # Returns a pandas dataframe, but pandas import is triggered by this function
        # to avoid memory usage if this function is unused, so the return value is
        # untyped
        import pandas as pd

        if kind not in ("tree", "flat"):
            raise ValueError("Assignment must be one of tree|flat")

        if isinstance(X, (Path, str)):
            X = _mmap_file_and_madvise_sequential(Path(X), max_fps=max_fps)
            mmanager = _ArrayMemPagesManager.from_bb_input(X)
        else:
            X = X[:max_fps]
            mmanager = _ArrayMemPagesManager.from_bb_input(X, can_release=False)

        n_features = _validate_n_features(X, input_is_packed, n_features)
        # Start a new tree the first time this function is called
        if not self.is_init:
            raise ValueError("Create a tree before attempting assignments")
        self._root = cast("_BFNode", self._root)  # After init, this is not None

        # The array iterator either copies, un-sparsifies, or does nothing
        # with the array rows, depending on the kind of X passed
        arr_iterable = _get_array_iterable(X, input_is_packed, n_features)
        arr_iterable = cast(tp.Iterable[NDArray[np.uint8]], arr_iterable)

        threshold = self.threshold
        merge_accept_fn = self._merge_accept_fn

        assignments = []
        arr_idx = 0

        bfs = self._get_leaf_bfs(sorted_subclusters_order)

        if kind == "flat":
            if use_medoids:
                if unpacked_fitted_fps is None:
                    raise ValueError("Unpacked fitted fps required if using medoids")

                all_packed_centrals = self.get_medoids(
                    fps=unpacked_fitted_fps,
                    input_is_packed=False,
                    sort=sorted_subclusters_order,
                    pack=True,
                )
            else:
                all_packed_centrals = np.stack([bf.packed_centroid for bf in bfs])
            for fp in arr_iterable:
                packed_fp = pack_fingerprints(fp)
                sim_matrix = _jt_sim_arr_vec_packed(all_packed_centrals, packed_fp)
                closest_idx = np.argmax(sim_matrix)
                sim = sim_matrix[closest_idx]
                is_mergeable = bfs[closest_idx].fp_is_mergeable(
                    fp, threshold, merge_accept_fn
                )
                assignments.append(
                    _Assignment(closest_idx.item() + 1, sim, is_mergeable)
                )
                arr_idx += 1
                if mmanager.can_release and mmanager.should_release_curr_page(arr_idx):
                    mmanager.release_curr_page_and_update_addr()
            return pd.DataFrame(assignments)

        if self._only_has_leaves:
            raise ValueError(
                "Internal nodes were released, assignments can't use 'tree' method"
            )

        # 'tree' branch
        # Assign the leaf bf indices
        for i, bf in enumerate(bfs, 1):
            bf._index = i

        for fp in arr_iterable:
            # NOTE: In this case we never need to split the root
            assignment = _Assignment(-1, 0.0, False)
            # TODO: Parallelizing this is pretty hard since it requires pickling the
            # whole tree
            _range = min(len(self._root._subclusters), k_search)
            for k_search_idx in range(_range):
                _assignment = self._root.find_highest_similarity_subcluster(
                    fp,
                    merge_accept_fn,
                    threshold,
                    use_medoids=use_medoids,
                    unpacked_fitted_fps=unpacked_fitted_fps,
                    k_search_idx=k_search_idx,
                    k_search=k_search,
                )
                if _assignment.similarity >= assignment.similarity:
                    assignment = _assignment
            assignments.append(assignment)
            arr_idx += 1
            if mmanager.can_release and mmanager.should_release_curr_page(arr_idx):
                mmanager.release_curr_page_and_update_addr()

        # Reset the leaf bf indices
        for bf in bfs:
            bf._index = -1
        return pd.DataFrame(assignments)

    def fit(
        self,
        X: _Input | Path | str,
        /,
        reinsert_indices: tp.Iterable[int] | None = None,
        input_is_packed: bool = True,
        n_features: int | None = None,
        max_fps: int | None = None,
        weights: tp.Iterable[int] | None = None,
    ) -> tpx.Self:
        r"""Build a BF Tree for the input data.

        Parameters
        ----------

        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            Input data.

        reinsert_indices: Iterable[int]
            if ``reinsert_indices`` is passed, ``X`` corresponds only to the molecules
            that will be reinserted into the tree, and ``reinsert_indices`` are the
            indices associated with these molecules.

        input_is_packed: bool
            Whether the input fingerprints are packed

        n_features: int
            Number of featurs of input fingerprints. Only required for packed inputs if
            it is not a multiple of 8, otherwise it is redundant.

        Returns
        -------

        self
            Fitted estimator.
        """
        if isinstance(X, (Path, str)):
            X = _mmap_file_and_madvise_sequential(Path(X), max_fps=max_fps)
            mmanager = _ArrayMemPagesManager.from_bb_input(X)
        else:
            X = X[:max_fps]
            mmanager = _ArrayMemPagesManager.from_bb_input(X, can_release=False)

        n_features = _validate_n_features(X, input_is_packed, n_features)
        # Start a new tree the first time this function is called
        if self._only_has_leaves:
            raise ValueError("Internal nodes were released, call reset() before fit()")
        params = self._fit_params()
        if self._tree is None:
            self._tree = _new_tree(
                n_features,
                params,
                _cpp_tree_supports_input(X, input_is_packed),
            )
        self._tree.fit(
            X,
            n_features,
            input_is_packed,
            reinsert_indices,
            weights,
            mmanager,
            params,
        )
        return self

    def _fit_buffers(
        self,
        X: _Input | Path | str,
        reinsert_index_seqs: tp.Iterable[tp.Sequence[int]] | None,
        check_indices: bool = True,
    ) -> tpx.Self:
        r"""Build a BF Tree starting from buffers

        Buffers are arrays of the form:
            - buffer[0:-1] = linear_sum
            - buffer[-1] = n_samples
        X is either an array or a list of such buffers

        If `reinsert_index_seqs` is passed, X corresponds only to the buffers to be
        reinserted into the tree, and `reinsert_index_seqs` are the sequences
        of indices associated with such buffers.

        If `reinsert_index_seqs` is None, then no indices are collected in the tree.
        Num samples is mutually exclusive with reinsert_index_seqs.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples + 1, n_features)
            Input data.

        Returns
        -------
        self
            Fitted estimator.
        """
        if isinstance(X, (Path, str)):
            X = _mmap_file_and_madvise_sequential(Path(X))
            mmanager = _ArrayMemPagesManager.from_bb_input(X)
        else:
            mmanager = _ArrayMemPagesManager.from_bb_input(X, can_release=False)

        n_features = _validate_n_features(X, input_is_packed=False) - 1
        # Start a new tree the first time this function is called
        if self._only_has_leaves:
            raise ValueError("Internal nodes were released, call reset() before fit()")
        params = self._fit_params()
        if self._tree is None:
            self._tree = _new_tree(n_features, params, cpp_supports_input=True)
        self._tree.fit_buffers(
            X,
            n_features,
            reinsert_index_seqs,
            check_indices,
            mmanager,
            params,
        )
        return self

    # Provided for backwards compatibility
    def fit_reinsert(
        self,
        X: _Input | Path | str,
        reinsert_indices: tp.Iterable[int],
        input_is_packed: bool = True,
        n_features: int | None = None,
        max_fps: int | None = None,
    ) -> tpx.Self:
        r""":meta private:"""
        return self.fit(X, reinsert_indices, input_is_packed, n_features, max_fps)

    def get_centroids_mol_ids(
        self, sort: bool = True, packed: bool = True
    ) -> _CentroidsMolIds:
        """Get a dict with centroids and mol indices of the leaves"""
        # NOTE: This is different from the original bitbirch, here outputs are sorted by
        # default
        return {
            "centroids": self._fitted_tree.get_centroids(sort, packed),
            "mol_ids": self._fitted_tree.get_cluster_mol_ids(sort),
        }

    def get_centroids(
        self,
        sort: bool = True,
        packed: bool = True,
    ) -> list[NDArray[np.uint8]]:
        r"""Get a list of arrays with the centroids' fingerprints"""
        # NOTE: This is different from the original bitbirch, here outputs are sorted by
        # default
        return self._fitted_tree.get_centroids(sort, packed)

    def get_medoids_mol_ids(
        self,
        fps: NDArray[np.uint8],
        sort: bool = True,
        pack: bool = True,
        global_clusters: bool = False,
        input_is_packed: bool = True,
        n_features: int | None = None,
        iterative_unpacking: bool = False,
    ) -> _MedoidsMolIds:
        r"""Get a dict with medoid idxs, medoids and mol indices of the leaves

        The medoid indices are indices into the cluster mol ids, not into the fps array
        """
        cluster_members = self.get_cluster_mol_ids(
            sort=sort, global_clusters=global_clusters
        )

        if input_is_packed and not iterative_unpacking:
            fps = _unpack_fingerprints(fps, n_features=n_features)
            input_is_packed = False
        cluster_medoid_idxs, cluster_medoids = self._unpacked_medoids_from_members(
            fps, cluster_members, input_is_packed, n_features
        )
        if pack:
            cluster_medoids = pack_fingerprints(cluster_medoids)
        return {
            "medoid_idxs": cluster_medoid_idxs,
            "medoids": cluster_medoids,
            "mol_ids": cluster_members,
        }

    @staticmethod
    def _unpacked_medoids_from_members(
        fps: NDArray[np.uint8],
        cluster_members: tp.Sequence[list[int]],
        input_is_packed: bool = True,
        n_features: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.uint8]]:
        if not input_is_packed:
            feats_num = fps.shape[1]
            n_features = None
        elif n_features is None:
            feats_num = fps.shape[1] * 8
        else:
            feats_num = n_features

        cluster_medoids = np.zeros((len(cluster_members), feats_num), dtype=np.uint8)
        cluster_medoid_idxs = np.zeros((len(cluster_members),), dtype=np.int64)
        for idx, members in enumerate(cluster_members):
            cluster_medoid_idxs[idx], cluster_medoids[idx, :] = jt_isim_medoid(
                fps[members],
                input_is_packed=input_is_packed,
                n_features=n_features,
                pack=False,
            )
        return cluster_medoid_idxs, cluster_medoids

    def get_medoids(
        self,
        fps: NDArray[np.uint8],
        sort: bool = True,
        pack: bool = True,
        global_clusters: bool = False,
        input_is_packed: bool = True,
        n_features: int | None = None,
    ) -> NDArray[np.uint8]:
        return self.get_medoids_mol_ids(
            fps, sort, pack, global_clusters, input_is_packed, n_features
        )["medoids"]

    def get_cluster_mol_ids(
        self, sort: bool = True, global_clusters: bool = False
    ) -> list[list[int]]:
        r"""Get the indices of the molecules in each cluster"""
        if global_clusters:
            if self._global_clustering_centroid_labels is None:
                raise ValueError(
                    "Must perform global clustering before fetching global labels"
                )
            bf_labels = (
                self._global_clustering_centroid_labels - 1
            )  # sub 1 to use as idxs

            # Collect the members of all clusters
            return self._new_ids_from_labels(
                self._fitted_tree.get_cluster_mol_ids(sort),
                bf_labels,
                self._n_global_clusters,
            )
        return self._fitted_tree.get_cluster_mol_ids(sort)

    @staticmethod
    def _new_ids_from_labels(
        members: tp.Iterable[list[int]],
        labels: NDArray[np.int64],
        n_labels: int | None = None,
    ) -> list[list[int]]:
        r"""Get the indices of the molecules in each cluster"""
        if n_labels is None:
            n_labels = len(np.unique(labels))
        new_members: list[list[int]] = [[] for _ in range(n_labels)]
        for i, idxs in enumerate(members):
            new_members[labels[i]].extend(idxs)
        return new_members

    def get_assignments(
        self,
        n_mols: int | None = None,
        sort: bool = True,
        check_valid: bool = True,
        global_clusters: bool = False,
    ) -> NDArray[np.uint64]:
        r"""Get an array with the cluster labels associated with each fingerprint idx"""
        if n_mols is not None:
            warnings.warn("The n_mols argument is redundant", DeprecationWarning)
        if n_mols is not None and n_mols != self.num_fitted_fps:
            raise ValueError(
                f"Provided n_mols {n_mols} is different"
                f" from the number of fitted fingerprints {self.num_fitted_fps}"
            )
        if global_clusters:
            if self._global_clustering_centroid_labels is None:
                raise ValueError(
                    "Must perform global clustering before fetching global labels"
                )
            # Assign according to global clustering labels
            assignments = np.zeros(self.num_fitted_fps, dtype=np.uint64)
            final_labels = self._global_clustering_centroid_labels
            iterator = self._fitted_tree.get_cluster_mol_ids(sort)
            for mol_ids, label in zip(iterator, final_labels):
                assignments[mol_ids] = label
        else:
            # Assign according to mol_ids from the subclusters
            assignments = self._fitted_tree.get_assignments(sort)

        # Check that there are no unassigned molecules
        if not self._has_discarded and check_valid and (assignments == 0).any():
            raise ValueError("There are unasigned molecules")
        return assignments

    def dump_assignments(
        self,
        path: Path | str,
        smiles: tp.Iterable[str] = (),
        sort: bool = True,
        global_clusters: bool = False,
        check_valid: bool = True,
    ) -> None:
        r"""Dump the cluster assignments to a ``*.csv`` file"""
        import pandas as pd  # Hide pandas import since it is heavy

        path = Path(path)
        if isinstance(smiles, str):
            smiles = [smiles]
        smiles = np.asarray(smiles, dtype=np.str_)
        # Dump cluster assignments to *.csv
        assignments = self.get_assignments(
            sort=sort, check_valid=check_valid, global_clusters=global_clusters
        )
        if smiles.size and (len(assignments) != len(smiles)):
            raise ValueError(
                f"Len of the provided smiles {len(smiles)}"
                f" must match the number of fitted fingerprints {self.num_fitted_fps}"
            )
        df = pd.DataFrame({"assignments": assignments})
        if smiles.size:
            df["smiles"] = smiles
        df.to_csv(path, index=False)

    def reset(self) -> None:
        r"""Reset the tree state

        Delete *all internal nodes and leafs*, does not reset the merge criterion or
        other merge parameters.
        """
        # Reset the whole tree
        self._tree = None

    def delete_internal_nodes(self) -> None:
        r"""Delete all nodes in the tree that are not leaves

        This function is for advanced usage only. It should be called if there is need
        to use the BitBirch leaf clusters, but you need to release the memory held by
        the internal nodes. After calling this function, no more fingerprints can be fit
        into the tree, unless a call to `BitBirch.reset` afterwards releases the
        *whole tree*, including the leaf clusters.
        """
        self._fitted_tree.delete_internal_nodes()

    @property
    def _only_has_leaves(self) -> bool:
        return self._tree is not None and self._tree._only_has_leaves

    def recluster_inplace(
        self,
        iterations: int = 1,
        extra_threshold: float = 0.0,
        shuffle: bool = False,
        seed: int | None = None,
        verbose: bool = False,
        stop_early: bool = False,
    ) -> tpx.Self:
        r"""Refine singleton clusters by re-inserting them into the tree

        Parameters
        ----------
        extra_threshold : float, default=0.0
            The amount to increase the current threshold in each iteration.

        iterations : int, default=1
            The maximum number of refinement iterations to perform.

        Returns
        -------
        self : BitBirch
            The fitted estimator with refined clusters.

        Raises
        ------
        ValueError
            If the model has not been fitted.
        """
        if not self.is_init:
            raise ValueError("The model has not been fitted yet.")

        singletons_before = 0
        for _ in range(iterations):
            # Get the BFs
            bfs = self._get_leaf_bfs(sort=True)

            # Count the number of clusters and singletons
            singleton_bfs = sum(1 for bf in bfs if bf.n_samples == 1)

            # Check stopping criteria
            if stop_early:
                if singleton_bfs == 0 or singleton_bfs == singletons_before:
                    # No more singletons to refine
                    break
            singletons_before = singleton_bfs

            # Print progress
            if verbose:
                print(f"Current number of clusters: {len(bfs)}")
                print(f"Current number of singletons: {singleton_bfs}")

            if shuffle:
                random.seed(seed)
                random.shuffle(bfs)

            # Prepare the buffers for refitting
            fps_bfs, mols_bfs = self._prepare_bf_to_buffer_dicts(bfs)

            # Reset the tree
            self.reset()

            # Change the threshold
            self.threshold += extra_threshold

            # Refit the subsclusters
            for bufs, mol_idxs in zip(fps_bfs.values(), mols_bfs.values()):
                self._fit_buffers(bufs, reinsert_index_seqs=mol_idxs)

        # Print final stats
        if verbose:
            bfs = self._get_leaf_bfs(sort=True)
            singleton_bfs = sum(1 for bf in bfs if bf.n_samples == 1)
            print(f"Final number of clusters: {len(bfs)}")
            print(f"Final number of singletons: {singleton_bfs}")
        return self

    def refine_inplace(
        self,
        X: _Input | Path | str | tp.Sequence[Path],
        initial_mol: int = 0,
        input_is_packed: bool = True,
        n_largest: int = 1,
    ) -> tpx.Self:
        r"""Refine the tree: break the largest clusters in singletons and re-fit"""
        if not self.is_init:
            raise ValueError("The model has not been fitted yet.")
        # Release the memory held by non-leaf nodes
        self.delete_internal_nodes()

        # Extract the BitFeatures of the leaves, breaking the largest cluster apart into
        # singleton subclusters
        fps_bfs, mols_bfs = self._bf_to_np_refine(  # This function takes a bunch of mem
            X,
            initial_mol=initial_mol,
            input_is_packed=input_is_packed,
            n_largest=n_largest,
        )
        # Reset the tree
        self.reset()

        # Rebuild the tree again from scratch, reinserting all the subclusters
        for bufs, mol_idxs in zip(fps_bfs.values(), mols_bfs.values()):
            self._fit_buffers(bufs, reinsert_index_seqs=mol_idxs)
        return self

    def _get_leaf_bfs(self, sort: bool = True) -> list[_BFSubcluster]:
        r"""Get the BitFeatures of the leaves"""
        return self._fitted_tree._get_leaf_bfs(sort)

    def _bf_to_np_refine(
        self,
        X: _Input | Path | str | tp.Sequence[Path],
        initial_mol: int = 0,
        input_is_packed: bool = True,
        n_largest: int = 1,
    ) -> tuple[dict[str, list[NDArray[np.integer]]], dict[str, list[list[int]]]]:
        """Prepare numpy bufs ('np') for BitFeatures, splitting the biggest n clusters

        The largest clusters are split into singletons. In order to perform this split,
        the *original* fingerprint array used to fit the tree (X) has to be provided,
        together with the index associated with the first fingerprint.

        The split is only performed for the returned 'np' buffers, the clusters in the
        tree itself are not modified
        """
        if n_largest == 0:
            return self._bf_to_np()

        if n_largest < 1:
            raise ValueError("n_largest must be >= 1")

        bfs = self._get_leaf_bfs()
        largest = bfs[:n_largest]
        rest = bfs[n_largest:]
        n_features = largest[0].n_features

        dtypes_to_fp, dtypes_to_mols = self._prepare_bf_to_buffer_dicts(rest)
        # Add X and mol indices of the "big" cluster
        if input_is_packed:
            unpack_or_copy = lambda x: _unpack_fingerprints(
                cast(NDArray[np.uint8], x), n_features
            )
        else:
            unpack_or_copy = lambda x: x.copy()

        for big_bf in largest:
            full_arr_idxs = [(idx - initial_mol) for idx in big_bf.mol_indices]
            _X: _Input
            if isinstance(X, (Path, str)):
                # Only load the specific required mol idxs
                _X = cast(NDArray[np.integer], np.load(X, mmap_mode="r"))[full_arr_idxs]
                arr_idxs = list(range(len(_X)))
                mol_idxs = big_bf.mol_indices
            elif isinstance(X[0], Path):
                # Only load the specific required mol idxs
                sort_idxs = np.argsort(full_arr_idxs)
                _X = _get_fingerprints_from_file_seq(
                    cast(tp.Sequence[Path], X),
                    [full_arr_idxs[i] for i in sort_idxs],
                )
                arr_idxs = list(range(len(_X)))
                mol_idxs = big_bf.mol_indices
                mol_idxs = [mol_idxs[i] for i in sort_idxs]
            else:
                # Index the full array / list
                _X = cast(_Input, X)
                arr_idxs = full_arr_idxs
                mol_idxs = big_bf.mol_indices

            for mol_idx, arr_idx in zip(mol_idxs, arr_idxs):
                buffer = np.empty(n_features + 1, dtype=np.uint8)
                buffer[:-1] = unpack_or_copy(_X[arr_idx])
                buffer[-1] = 1
                dtypes_to_fp["uint8"].append(buffer)
                dtypes_to_mols["uint8"].append([mol_idx])
        return dtypes_to_fp, dtypes_to_mols

    def _bf_to_np(
        self,
    ) -> tuple[dict[str, list[NDArray[np.integer]]], dict[str, list[list[int]]]]:
        """Prepare numpy buffers ('np') for BitFeatures of all clusters"""
        return self._prepare_bf_to_buffer_dicts(self._get_leaf_bfs())

    @staticmethod
    def _prepare_bf_to_buffer_dicts(
        bfs: list["_BFSubcluster"],
    ) -> tuple[dict[str, list[NDArray[np.integer]]], dict[str, list[list[int]]]]:
        # Helper function used when returning lists of subclusters
        dtypes_to_fp = defaultdict(list)
        dtypes_to_mols = defaultdict(list)
        for bf in bfs:
            dtypes_to_fp[bf.dtype_name].append(bf._buffer)
            dtypes_to_mols[bf.dtype_name].append(bf.mol_indices)
        return dtypes_to_fp, dtypes_to_mols

    def __repr__(self) -> str:
        fn = self._merge_accept_fn
        parts = [
            f"threshold={self.threshold}",
            f"branching_factor={self.branching_factor}",
            f"merge_criterion='{fn.name if fn.name in _BUILTIN_MERGES else fn}'",
        ]
        if self.tolerance is not None:
            parts.append(f"tolerance={self.tolerance}")
        return f"{self.__class__.__name__}({', '.join(parts)})"

    def save(self, path: Path | str) -> None:
        r""":meta private:"""
        # TODO: BitBIRCH is highly recursive. pickling may crash python,
        # an alternative solution would be better
        msg = (
            "Saving large BitBIRCH trees may result in large memory peaks."
            " An alternative serialization method may be implemented in the future"
        )
        warnings.warn(msg)
        _old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(1_000_000_000)
        with open(path, mode="wb") as f:
            pickle.dump(self, f)
        sys.setrecursionlimit(_old_limit)

    @classmethod
    def load(cls, path: Path | str) -> tpx.Self:
        r""":meta private:"""
        # TODO: BitBIRCH is highly recursive. pickling may crash python,
        # an alternative solution would be better
        msg = (
            "Loading large BitBIRCH trees may result in large memory peaks."
            " An alternative serialization method may be implemented in the future"
        )
        warnings.warn(msg)
        _old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(1_000_000_000)
        try:
            with open(path, mode="rb") as f:
                tree = pickle.load(f)
        except ModuleNotFoundError as e:
            if e.name != "bblean._cpp_bitbirch":
                raise
            raise ValueError(
                f"{path} was saved with the C++ BitBirch tree, which needs the C++"
                " extensions of bblean, but they are not installed"
            ) from e
        finally:
            sys.setrecursionlimit(_old_limit)
        if not isinstance(tree, cls):
            raise ValueError("Path does not contain a bitbirch object")
        return tree

    def global_clustering(
        self,
        n_clusters: int,
        *,
        method: str = "kmeans",
        # TODO: Type correctly
        **method_kwargs: tp.Any,
    ) -> tpx.Self:
        r""":meta private:"""
        warnings.warn(
            "Global clustering is an experimental features"
            " it will be modified without warning, please do not use"
        )
        if not self.is_init:
            raise ValueError("The model has not been fitted yet.")
        centroids = np.vstack(self.get_centroids(packed=False))
        predictor = self._global_clustering_predictor(
            centroids, n_clusters, method=method, input_is_packed=False, **method_kwargs
        )
        # Add 1 to start labels from 1 instead of 0, so 0 can be used as sentinel
        # value
        labels = predictor.fit_predict(centroids) + 1
        num_centroids = len(centroids)
        self._n_global_clusters = (
            n_clusters if num_centroids > n_clusters else num_centroids
        )
        self._global_clustering_centroid_labels = labels
        return self

    @staticmethod
    def _global_clustering_predictor(
        centrals: NDArray[np.uint8],
        n_clusters: int,
        *,
        method: str = "kmeans",
        input_is_packed: bool = True,
        n_features: int | None = None,
        # TODO: Type correctly
        **method_kwargs: tp.Any,
    ) -> tp.Any:
        r""":meta private:"""
        if method not in {"agglomerative", "kmeans", "kmeans-normalized"}:
            raise ValueError(f"Unknown method {method}")
        # Returns the labels associated with global clustering
        # Lazy import because sklearn is very heavy
        from sklearn.cluster import KMeans, AgglomerativeClustering
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import Normalizer

        if input_is_packed:
            centrals = _unpack_fingerprints(centrals, n_features)

        num_centrals = len(centrals)
        if num_centrals < n_clusters:
            msg = (
                f"Number of subclusters found ({num_centrals}) by BitBIRCH is less "
                "than ({n_clusters}). Decrease k or the threshold."
            )
            warnings.warn(msg, ConvergenceWarning, stacklevel=2)
            n_clusters = num_centrals

        if method == "kmeans-normalized":
            predictor = make_pipeline(
                Normalizer(), KMeans(n_clusters=n_clusters, **method_kwargs)
            )
        elif method == "kmeans":
            predictor = KMeans(n_clusters=n_clusters, **method_kwargs)
        elif method == "agglomerative":
            predictor = AgglomerativeClustering(n_clusters=n_clusters, **method_kwargs)
        else:
            raise ValueError("method must be one of 'kmeans' or 'agglomerative'")

        return predictor


def _unpacked_medoids_from_cluster_members(
    unpacked_fps: NDArray[np.uint8], cluster_members: tp.Sequence[list[int]]
) -> NDArray[np.uint8]:
    cluster_medoids = np.zeros(
        (len(cluster_members), unpacked_fps.shape[1]), dtype=np.uint8
    )
    for idx, members in enumerate(cluster_members):
        cluster_medoids[idx, :] = jt_isim_medoid(
            unpacked_fps[members],
            input_is_packed=False,
            pack=False,
        )[1]
    return cluster_medoids


# There are 4 cases here:
# (1) The input is a scipy.sparse array
# (2) The input is a list of dense arrays (nothing required)
# (3) The input is a packed array or list of packed arrays (unpack required)
# (4) The input is a dense array (copy required)
# NOTE: Sparse iteration hack is taken from sklearn
# It returns a densified row when iterating over a sparse matrix, instead
# of constructing a sparse matrix for every row that is expensive.
#
# Output is *always* of dtype uint8, but input (if unpacked) can be of arbitrary dtype
# It is most efficient for input to be uint8 to prevent copies
def _get_array_iterable(
    X: _Input,
    input_is_packed: bool = True,
    n_features: int | None = None,
    dtype: DTypeLike = np.uint8,
) -> tp.Iterable[NDArray[np.integer]]:
    if input_is_packed:
        # Unpacking copies the fingerprints, so no extra copy required
        # NOTE: cast seems to have a very small overhead in this loop for some reason
        return (_unpack_fingerprints(a, n_features) for a in X)  # type: ignore
    if isinstance(X, list):
        # No copy is required here unless the dtype is not uint8
        return (a.astype(dtype, copy=False) for a in X)
    if isinstance(X, np.ndarray):
        # A copy is required here to avoid keeping a ref to the full array alive
        return (a.astype(dtype, copy=True) for a in X)
    return _iter_sparse(X)


# NOTE: In practice this branch is never used, it could probably safely be deleted
def _iter_sparse(X: tp.Any) -> tp.Iterator[NDArray[np.uint8]]:
    import scipy.sparse  # Hide this import since scipy is heavy

    if not scipy.sparse.issparse(X):
        raise ValueError(f"Input of type {type(X)} is not supported")
    n_samples, n_features = X.shape
    X_indices = X.indices
    X_data = X.data
    X_indptr = X.indptr
    for i in range(n_samples):
        a = np.zeros(n_features, dtype=np.uint8)
        startptr, endptr = X_indptr[i], X_indptr[i + 1]
        nonzero_indices = X_indices[startptr:endptr]
        a[nonzero_indices] = X_data[startptr:endptr].astype(np.uint8, copy=False)
        yield a
