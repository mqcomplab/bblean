# type: ignore
import gc
from pathlib import Path
import math
import os
import subprocess
import time
import sys
import pytest
import bblean.utils

try:
    import bblean._cpp_similarity as csim  # noqa

    CSIM_AVAIL = True
except ImportError:
    if bblean.utils._env_var_is_on("BITBIRCH_CANT_SKIP_CPP_TESTS"):
        raise
    CSIM_AVAIL = False

try:
    import memray  # noqa: F401
except Exception:
    # Not available in Windows
    pass

import bblean._cpp_tree
from bblean.fingerprints import fps_from_smiles, make_fake_fingerprints
from bblean.smiles import load_smiles


# Each measurement runs in a fresh process, since the allocations of the fit depend on
# the state of the heap left by previously run tests and imports
_MEMORY_REGRESSION_SCRIPT = """
import sys
from memray import Tracker, FileReader
import bblean
from bblean.fingerprints import make_fake_fingerprints

fps_num = int(sys.argv[1])
memray_path = sys.argv[2]
fps = make_fake_fingerprints(fps_num, seed=4068791011890883085)
tree = bblean.BitBirch(branching_factor=50, threshold=0.65)
with Tracker(memray_path):
    tree.fit(fps)
reader = FileReader(memray_path)
records = reader.get_high_watermark_allocation_records(merge_threads=True)
print(sum(record.size for record in records))
"""


# NOTE: Allocations can still vary by ~1 MiB (one pymalloc arena) between runs
def test_memory_regression(subtests, tmp_path) -> None:
    # The bounds are for the python tree (with the C++ similarity functions)
    env = {**os.environ, "BITBIRCH_NO_CPP_TREE": "1"}
    if "memray" not in sys.modules:
        pytest.skip(
            "memory regression tests require memray, only avaliable in Linux and macOS"
        )
    all_max_allowed_bytes = [45_000_000, 66_000_000, 89_000_000, 111_500_000]
    all_fps_nums = [10_000, 15_000, 20_000, 25_000]
    # Around 41.8 MB should be allocated for 10k fps
    # If memory usage scaled linearly it would take ~ 3.9 GiB for 1M molecules
    # Actual benchmarked allocations are 41_799_220, 62_911_315, 85_956_768 and
    # 108_420_195 (10k, 15k, 20k, 25k fps) for
    # - py3.11
    # - numpy 2.4
    # - ubuntu-26.04
    # - GLIBC 2.43
    for fps_num, max_allowed_bytes in zip(all_fps_nums, all_max_allowed_bytes):
        with subtests.test(fps_num=fps_num):
            memray_path = tmp_path / f"memray-{fps_num}.bin"
            output = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _MEMORY_REGRESSION_SCRIPT,
                    str(fps_num),
                    str(memray_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            total_alloc_bytes = int(output.stdout.strip().splitlines()[-1])
            print(
                f"Fps num: {fps_num}, Total alloc MB: {total_alloc_bytes / 1024**2},"
                f" Tot. alloc bytes: {total_alloc_bytes:_} (max: {max_allowed_bytes:_})"
            )
            assert total_alloc_bytes < max_allowed_bytes


# NOTE: This test is pretty fragile and may fail if CI machines change
def test_speed_regression(subtests, monkeypatch) -> None:
    # The bounds are for the python tree (with the C++ similarity functions); the
    # C++ tree is checked by test_cpp_tree_speed_regression
    monkeypatch.setattr(bblean._cpp_tree, "_cpp_bitbirch", None)
    all_fps_nums = [10_000, 15_000, 20_000]
    # Fitting 15_000 fps should take ~ 1.15-1.00s or less:
    # - py3.11
    # - numpy 2.3
    # - ubuntu-24.04
    # - GLIBC 2.39
    # - AMD Ryzen 5 7535HS
    # For this system the following values are sufficient:
    # all_max_allowed_ns = [1_200_000_000, 1_900_000_000, 2_500_000_000]
    # For the ubuntu-24.04 in gh CI the following are required:
    if CSIM_AVAIL:
        # Final value with a bit more slack to make test less flaky
        all_max_allowed_ns = [918_000_000, 1_530_000_000, 2_044_080_000]
    else:
        all_max_allowed_ns = [1_734_000_000, 2_652_000_000, 3_712_800_000]
    for fps_num, max_allowed_ns in zip(all_fps_nums, all_max_allowed_ns):
        with subtests.test(fps_num=fps_num):
            fps = make_fake_fingerprints(fps_num, seed=4068791011890883085)
            repeats = 3

            total_time_ns = 0
            tree = bblean.BitBirch(branching_factor=50, threshold=0.65)
            for _ in range(repeats):
                start_ns = time.process_time_ns()
                tree.fit(fps)
                total_time_ns += time.process_time_ns() - start_ns
                tree.reset()
                gc.collect()
            total_time_ns = math.ceil(total_time_ns / repeats)
            print(
                f"Fps num: {fps_num}, Total time ns: {total_time_ns:_} "
                f" (max: {max_allowed_ns:_})"
            )
            assert total_time_ns < max_allowed_ns


def test_cpp_tree_speed_regression(monkeypatch) -> None:
    # Real fingerprints, since fake ones are much denser and understate the speedup
    if bblean._cpp_tree._cpp_bitbirch is None:
        if bblean.utils._env_var_is_on("BITBIRCH_CANT_SKIP_CPP_TESTS"):
            raise ImportError("The C++ BitBirch tree is not available")
        pytest.skip("C++ BitBirch tree not available")
    smiles = load_smiles(Path(__file__).parent / "chembl-sample-3k.smi")
    fps = fps_from_smiles(smiles, kind="ecfp4", n_features=2048, pack=True)

    def min_fit_time_ns() -> int:
        times = []
        for _ in range(5):
            gc.collect()
            start_ns = time.process_time_ns()
            bblean.BitBirch(branching_factor=50, threshold=0.65).fit(fps)
            times.append(time.process_time_ns() - start_ns)
        return min(times)

    cpp_ns = min_fit_time_ns()
    monkeypatch.setattr(bblean._cpp_tree, "_cpp_bitbirch", None)
    python_ns = min_fit_time_ns()
    print(f"C++ tree: {cpp_ns:_} ns, python tree: {python_ns:_} ns")
    assert python_ns > 3 * cpp_ns
