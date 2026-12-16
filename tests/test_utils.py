from pathlib import Path

import pytest
import numpy as np

from bblean.utils import (
    min_safe_uint,
    load_cluster_members,
    load_cluster_members_from_dir,
)


def test_min_safe_uint() -> None:
    assert min_safe_uint(254) == "uint8"
    assert min_safe_uint(255) == "uint8"
    assert min_safe_uint(256) == "uint16"
    assert min_safe_uint(65534) == "uint16"
    assert min_safe_uint(65535) == "uint16"
    assert min_safe_uint(65536) == "uint32"
    assert min_safe_uint(4294967295) == "uint32"
    assert min_safe_uint(4294967296) == "uint64"
    assert min_safe_uint(18446744073709551615) == "uint64"
    with pytest.raises(ValueError):
        min_safe_uint(18446744073709551616)


def test_load_cluster_members(tmp_path: Path) -> None:
    idxs = np.array([4, 0, 2, 1, 3], dtype=np.int64)
    offsets = np.array([0, 2, 2, 5], dtype=np.int64)
    np.save(tmp_path / "cluster-idxs.npy", idxs)
    np.save(tmp_path / "cluster-offsets.npy", offsets)
    clusters = load_cluster_members(
        tmp_path / "cluster-idxs.npy", str(tmp_path / "cluster-offsets.npy")
    )
    assert clusters == [[4, 0], [], [2, 1, 3]]
    assert all(type(i) is int for c in clusters for i in c)
    assert load_cluster_members_from_dir(str(tmp_path)) == clusters
