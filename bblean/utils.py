r"""Misc. utility functions"""

import os
import math
import pickle
import struct
from pathlib import Path
import itertools
import typing as tp
import sys
import subprocess
import platform
import importlib

import psutil
import numpy as np
from numpy.typing import NDArray, DTypeLike

__all__ = [
    "batched",
    "min_safe_uint",
    "cpp_extensions_are_enabled",
    "cpp_extensions_are_installed",
    "load_cluster_members",
    "load_cluster_members_from_dir",
]

_T = tp.TypeVar("_T")

_ENV_VAR_OFF_VALUES = ("", "0", "OFF", "NO", "FALSE", "F")


def _env_var_is_on(name: str, default: str = "") -> bool:
    return os.getenv(name, default).upper() not in _ENV_VAR_OFF_VALUES


def min_safe_uint(nmax: int) -> np.dtype:
    r"""Returns the min uint dtype that holds a (positive) py int, excluding "object".

    Input must be a positive python integer.
    """
    out = np.min_scalar_type(nmax)
    # Check if the dtype is a pointer to a python bigint
    if out.hasobject:
        raise ValueError(f"n_samples: {nmax} is too large to hold in a uint64 array")
    return out


# Itertools recipe
def batched(iterable: tp.Iterable[_T], n: int) -> tp.Iterator[tuple[_T, ...]]:
    r"""Batch data into tuples of length n. The last batch may be shorter.

    This is equivalent to the batched receip from `itertools`.
    """
    # batched('ABCDEFG', 3) --> ('A', 'B', 'C') ('D', 'E', 'F') ('G',)
    if n < 1:
        raise ValueError("n must be at least one")
    it = iter(iterable)
    while batch := tuple(itertools.islice(it, n)):
        yield batch


def _import_bitbirch_variant(
    variant: str = "lean",
) -> tuple[tp.Any, tp.Callable[..., None]]:
    if variant not in ("lean", "int64", "uint8"):
        raise ValueError(f"Unknown variant {variant}")
    if variant == "lean":
        # Most up-to-date bb variant
        module = importlib.import_module("bblean.bitbirch")
    elif variant == "uint8":
        # Legacy variant of bb that uses uint8 and supports packing, but no extra optim
        module = importlib.import_module("bblean._legacy.bb_uint8")
    elif variant == "int64":
        # Legacy variant of bb that uses int64 fps (dense only)
        module = importlib.import_module("bblean._legacy.bb_int64")

    Cls = getattr(module, "BitBirch")
    fn = getattr(module, "set_merge")
    return Cls, fn


def _num_avail_cpus() -> int:
    if sys.platform == "darwin":
        # macOS doesn't expose cpu affinity, so assume all cpu's are available
        return os.cpu_count()
    return len(psutil.Process().cpu_affinity())


def _cpu_name() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except Exception:
            pass

    if sys.platform == "linux":
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()

    # Fallback for windows and all cases where it could not be found
    return platform.processor()


def _has_files_or_valid_symlinks(path: Path) -> bool:
    has_files = False
    for p in path.iterdir():
        if p.is_symlink() and not p.exists():
            return False

        if p.is_file():
            has_files = True
    return has_files


def cpp_extensions_are_enabled() -> bool:
    r"""Query whether the C++ BitBRICH extensions are currently enabled"""
    if _env_var_is_on("BITBIRCH_NO_EXTENSIONS"):
        return False
    try:
        from bblean._cpp_similarity import jt_isim_from_sum  # noqa

        return True
    except ImportError:
        return False


def cpp_extensions_are_installed() -> bool:
    r"""Query whether the C++ BitBRICH extensions are currently installed"""
    try:
        from bblean._cpp_similarity import jt_isim_from_sum  # noqa

        return True
    except ImportError:
        return False


class _NpyStreamWriter:
    r"""Write a ``.npy`` file chunk by chunk, without knowing its length beforehand

    The header is written with room for any number of rows, and rewritten with the
    actual shape on ``close()``. Chunks are concatenated along the first axis, each
    must hold a whole number of rows of shape ``row_shape``. If an exception occurs
    inside the ``with`` block the partial file is deleted.
    """

    def __init__(
        self, path: Path | str, dtype: DTypeLike, row_shape: tp.Sequence[int] = ()
    ) -> None:
        self._path = Path(path)
        self._dtype = np.dtype(dtype)
        self._row_shape = tuple(row_shape)
        self._row_size = math.prod(self._row_shape)
        self._num_rows = 0
        # Reserve space for the largest possible shape, padded like numpy (64 bytes)
        max_header_dict = self._header_dict(10**19)
        self._header_len = 64 * math.ceil((len(max_header_dict) + 11) / 64)
        self._file = open(self._path, mode="wb")
        self._file.write(self._header(0))

    @property
    def num_rows(self) -> int:
        return self._num_rows

    def _header_dict(self, num_rows: int) -> str:
        descr = np.lib.format.dtype_to_descr(self._dtype)
        shape = (num_rows,) + self._row_shape
        return f"{{'descr': {descr!r}, 'fortran_order': False, 'shape': {shape!r}, }}"

    def _header(self, num_rows: int) -> bytes:
        # NPY format 1.0: magic, version, uint16 header length, padded dict, newline
        body = self._header_dict(num_rows).ljust(self._header_len - 11) + "\n"
        body_len = struct.pack("<H", len(body))
        return np.lib.format.magic(1, 0) + body_len + body.encode("latin1")

    def write(self, chunk: NDArray[tp.Any]) -> None:
        arr = np.ascontiguousarray(chunk, dtype=self._dtype)
        if arr.size % self._row_size:
            raise ValueError(
                f"Chunk does not hold whole rows of shape {self._row_shape}"
            )
        arr.tofile(self._file)
        self._num_rows += arr.size // self._row_size

    def close(self) -> None:
        self._file.seek(0)
        self._file.write(self._header(self._num_rows))
        self._file.close()

    def __enter__(self) -> "_NpyStreamWriter":
        return self

    def __exit__(self, exc_type: tp.Any, *args: tp.Any) -> None:
        if exc_type is None:
            self.close()
            return
        self._file.close()
        self._path.unlink()


# Save a list of numpy arrays into a single array in a streaming fashion, avoiding
# stacking them in memory
def _numpy_streaming_save(
    fp_list: tp.Sequence[NDArray[np.integer]] | NDArray[np.integer], path: Path | str
) -> None:
    first_arr = np.asarray(fp_list[0])
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(".npy")
    with _NpyStreamWriter(path, first_arr.dtype, first_arr.shape) as writer:
        for arr in fp_list:
            writer.write(arr)


def _save_compact_clusters(
    members: tp.Sequence[tp.Sequence[int]], out_dir: Path, prefix: str
) -> None:
    r"""Save clusters as ``<prefix>-idxs.npy`` and ``<prefix>-offsets.npy``

    Members of cluster ``i`` are ``idxs[offsets[i]:offsets[i + 1]]``, both int64.
    """
    sizes = [len(m) for m in members]
    offsets = np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)]).astype(np.int64)
    np.save(out_dir / f"{prefix}-offsets.npy", offsets)
    with _NpyStreamWriter(out_dir / f"{prefix}-idxs.npy", np.int64) as writer:
        for m in members:
            writer.write(np.asarray(m, dtype=np.int64))


def _load_compact_clusters(
    in_dir: Path, prefix: str
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    r"""Memory-map the idxs and offsets saved by ``_save_compact_clusters``"""
    idxs = np.load(in_dir / f"{prefix}-idxs.npy", mmap_mode="r")
    offsets = np.load(in_dir / f"{prefix}-offsets.npy")
    return idxs, offsets


def load_cluster_members(
    idxs_path: Path | str, offsets_path: Path | str
) -> list[list[int]]:
    r"""Load clusters saved in compact format as lists of molecule indices

    ``idxs_path`` and ``offsets_path`` are the ``cluster-idxs.npy`` and
    ``cluster-offsets.npy`` files (or ``global-cluster-*.npy`` for global clusters)
    written by ``bb run`` or ``bb multiround`` with ``--compact-cluster-files``. The
    members of cluster ``i`` are ``idxs[offsets[i]:offsets[i + 1]]``
    """
    idxs = np.load(idxs_path, mmap_mode="r")
    offsets = np.load(offsets_path)
    return [idxs[offsets[i] : offsets[i + 1]].tolist() for i in range(len(offsets) - 1)]


def load_cluster_members_from_dir(
    path: Path | str, use_global: bool = False
) -> list[list[int]]:
    r"""Load clusters as lists of molecule indices, from a dir or a pickle file

    ``path`` is a dir written by ``bb run`` or ``bb multiround``, or a
    ``clusters.pkl`` file. In a dir, ``clusters.pkl`` or ``cluster-idxs.npy`` +
    ``cluster-offsets.npy`` are loaded (``global-*`` if ``use_global``). If both
    formats are present an error is raised
    """
    path = Path(path)
    if not path.is_dir():
        with open(path, mode="rb") as f:
            return pickle.load(f)
    pkl_path = path / ("global-clusters.pkl" if use_global else "clusters.pkl")
    prefix = "global-cluster" if use_global else "cluster"
    npy_path = path / f"{prefix}-idxs.npy"
    if pkl_path.is_file() and npy_path.is_file():
        raise ValueError(f"Both {pkl_path.name} and {npy_path.name} found in {path}")
    if pkl_path.is_file():
        with open(pkl_path, mode="rb") as f:
            return pickle.load(f)
    if not npy_path.is_file():
        raise FileNotFoundError(f"Neither {pkl_path.name} nor {npy_path.name} found")
    return load_cluster_members(npy_path, path / f"{prefix}-offsets.npy")
