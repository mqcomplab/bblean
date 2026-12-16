import numpy as np
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bblean.cli import app
from bblean.fingerprints import make_fake_fingerprints
from bblean.utils import load_cluster_members_from_dir


def test_umap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = CliRunner()
    dir = tmp_path.resolve()
    monkeypatch.chdir(dir)
    fps = make_fake_fingerprints(
        50, n_features=512, seed=12620509540149709235, pack=True
    )
    np.save(dir / "fingerprints.npy", fps)
    out_dir = dir / "output"
    result = runner.invoke(
        app,
        [
            "run",
            str(dir),
            "-o",
            str(out_dir),
            "-b",
            "50",
            "-t",
            "0.3",
            "--no-monitor-mem",
        ],
    )
    assert result.exit_code == 0
    result = runner.invoke(
        app,
        [
            "plot-umap",
            str(out_dir),
            "-f",
            str(dir / "fingerprints.npy"),
            "--no-show",
            "--top",
            "1",
            "--no-verbose",
        ],
    )
    assert result.exit_code == 0


def test_pops(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = CliRunner()
    dir = tmp_path.resolve()
    monkeypatch.chdir(dir)
    fps = make_fake_fingerprints(
        250, n_features=512, seed=12620509540149709235, pack=True
    )
    np.save(dir / "fingerprints.npy", fps)
    out_dir = dir / "output"
    result = runner.invoke(
        app,
        [
            "run",
            str(dir),
            "-o",
            str(out_dir),
            "-b",
            "50",
            "-t",
            "0.3",
            "--no-monitor-mem",
        ],
    )
    assert result.exit_code == 0
    result = runner.invoke(
        app,
        [
            "plot-pops",
            str(out_dir),
            "-f",
            str(dir / "fingerprints.npy"),
            "--min-size",
            "1",
            "--top",
            "2",
            "--no-show",
        ],
    )
    assert result.exit_code == 0


def test_pca(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = CliRunner()
    dir = tmp_path.resolve()
    monkeypatch.chdir(dir)
    fps = make_fake_fingerprints(
        250, n_features=512, seed=12620509540149709235, pack=True
    )
    np.save(dir / "fingerprints.npy", fps)
    out_dir = dir / "output"
    result = runner.invoke(
        app,
        [
            "run",
            str(dir),
            "-o",
            str(out_dir),
            "-b",
            "50",
            "-t",
            "0.3",
            "--no-monitor-mem",
        ],
    )
    assert result.exit_code == 0
    result = runner.invoke(
        app,
        [
            "plot-pca",
            str(out_dir),
            "-f",
            str(dir / "fingerprints.npy"),
            "--no-show",
            "--top",
            "5",
            "--no-verbose",
        ],
    )
    assert result.exit_code == 0


def test_tsne(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("openTSNE")
    runner = CliRunner()
    dir = tmp_path.resolve()
    monkeypatch.chdir(dir)
    fps = make_fake_fingerprints(
        250, n_features=512, seed=12620509540149709235, pack=True
    )
    np.save(dir / "fingerprints.npy", fps)
    out_dir = dir / "output"
    result = runner.invoke(
        app,
        [
            "run",
            str(dir),
            "-o",
            str(out_dir),
            "-b",
            "50",
            "-t",
            "0.3",
            "--no-monitor-mem",
        ],
    )
    assert result.exit_code == 0
    result = runner.invoke(
        app,
        [
            "plot-tsne",
            str(out_dir),
            "-f",
            str(dir / "fingerprints.npy"),
            "--no-show",
            "--top",
            "2",
            "--no-verbose",
        ],
    )
    assert result.exit_code == 0


def test_summary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = CliRunner()
    dir = tmp_path.resolve()
    monkeypatch.chdir(dir)
    fps = make_fake_fingerprints(
        500, n_features=2048, seed=12620509540149709235, pack=True
    )
    np.save(dir / "fingerprints.npy", fps)
    out_dir = dir / "output"
    result = runner.invoke(
        app,
        [
            "run",
            str(dir),
            "-o",
            str(out_dir),
            "-b",
            "50",
            "-t",
            "0.1",
            "--no-monitor-mem",
        ],
    )
    assert result.exit_code == 0
    result = runner.invoke(
        app,
        [
            "plot-summary",
            str(out_dir),
            "-f",
            str(dir / "fingerprints.npy"),
            "--no-show",
            "--no-verbose",
        ],
    )
    assert result.exit_code == 0


def test_fps_from_smiles(tmp_path: Path) -> None:
    runner = CliRunner()
    smiles_path = Path(__file__).parent / "chembl-sample-3k.smi"
    dir = tmp_path.resolve()
    out_dir = dir / "output"
    result = runner.invoke(
        app, ["fps-from-smiles", str(smiles_path), "-o", str(out_dir)]
    )
    assert result.exit_code == 0
    file = list(out_dir.glob("*.npy"))[0]
    fps_raw = np.load(file).reshape(-1)
    nonzero = fps_raw.nonzero()[0].reshape(-1)
    actual = fps_raw[nonzero][:19].tolist()
    expect = [4, 128, 2, 16, 8, 16, 4, 16, 128, 16, 1, 128, 1, 64, 1, 1, 128, 32, 32]
    assert actual == expect


# NOTE: This is an acceptance test only
def test_fps_from_smiles_invalid(tmp_path: Path) -> None:
    runner = CliRunner()
    smiles_path = Path(__file__).parent / "chembl-sample-bad.smi"
    dir = tmp_path.resolve()
    out_dir = dir / "output"
    result = runner.invoke(
        app,
        [
            "fps-from-smiles",
            str(smiles_path),
            "-o",
            str(out_dir),
            "--sanitize",
            "minimal",
            "--skip-invalid",
        ],
    )
    assert result.exit_code == 0
    file = list(out_dir.glob("*fps*.npy"))[0]
    fps_raw = np.load(file).reshape(-1)
    nonzero = fps_raw.nonzero()[0].reshape(-1)
    actual = fps_raw[nonzero][:19].tolist()
    expect = [2, 4, 32, 1, 2, 128, 4, 128, 32, 32, 80, 128, 64, 128, 1, 16, 64, 4, 16]
    assert actual == expect


def test_info(tmp_path: Path) -> None:
    runner = CliRunner()
    dir = tmp_path.resolve()
    fps = make_fake_fingerprints(
        3000, n_features=2048, seed=12620509540149709235, pack=True
    )
    np.save(dir / "fingerprints.npy", fps)
    result = runner.invoke(app, ["fps-info", str(dir)])
    if isinstance(result.output, bytes):
        out = result.output.decode("utf-8")
    else:
        out = result.output
    assert result.exit_code == 0
    assert "Valid fingerprint file" in out
    assert "256" in out
    assert "uint8" in out


def test_help() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "CLI tool for serial or parallel fast clustering" in result.output


def test_multiround(tmp_path: Path) -> None:
    runner = CliRunner()
    dir = tmp_path.resolve()
    for seed in range(1, 21, 2):
        fps = make_fake_fingerprints(100, seed=seed)
        np.save(dir / f"fps.{str(seed).zfill(4)}.npy", fps)
    out_dir = dir / "output"
    out_dir.mkdir()
    result = runner.invoke(
        app,
        [
            "multiround",
            str(dir),
            "-o",
            str(out_dir),
            "-t",
            "0.65",
            "--bin-size",
            "2",
            "--ps",
            "1",
            "--no-verbose",
            "--set-mid-merge",
            "tolerance-legacy",
            "--no-monitor-mem",
        ],
    )
    obj = load_cluster_members_from_dir(out_dir)
    assert result.exit_code == 0
    assert EXPECT_MULTIROUND_CLUSTERS == obj[: len(EXPECT_MULTIROUND_CLUSTERS)]


def test_run(tmp_path: Path) -> None:
    runner = CliRunner()
    ids_expect = [
        [2195, 2196, 2378, 2440, 2443, 2454, 2463, 2464, 2465, 2467, 2527, 2544],
        [199, 228, 255, 270, 273, 438, 457, 458, 461, 470, 477, 496],
        [700, 728, 773, 798, 825, 891, 919, 962, 963, 968, 998],
        [1448, 1567, 1590, 1606, 1612, 1637, 1640, 1648, 1686, 1694],
        [1059, 1065, 1072, 1077, 1154, 1194, 1301],
        [1779, 1802, 1807, 1828, 1856, 1864],
        [2826, 2896, 2970, 2973, 2975],
        [1986, 2107, 2139, 2141],
        [1933, 1949],
        [2233, 2294],
        [1551, 1552],
        [1219, 1226],
        [614, 637],
    ]
    dir = tmp_path.resolve()
    fps = make_fake_fingerprints(
        3000, n_features=2048, seed=12620509540149709235, pack=True
    )
    np.save(dir / "fingerprints.npy", fps)
    out_dir = dir / "output"
    result = runner.invoke(
        app,
        [
            "run",
            str(dir),
            "-o",
            str(out_dir),
            "-b",
            "50",
            "-t",
            "0.65",
            "--no-monitor-mem",
        ],
    )
    obj = load_cluster_members_from_dir(out_dir)
    assert result.exit_code == 0
    assert obj[:13] == ids_expect


EXPECT_MULTIROUND_CLUSTERS = [
    [
        368,
        414,
        422,
        423,
        520,
        549,
        581,
        609,
        625,
        683,
        622,
        709,
        761,
        770,
        789,
        813,
        831,
        989,
    ],
    [23, 285, 209, 213, 276, 294, 316, 319, 358],
    [1],
    [2],
    [3],
    [4],
    [5],
    [6],
    [7],
    [8],
    [9],
    [10],
    [11],
    [12],
    [13],
    [14],
    [15],
    [16],
    [17],
    [18],
    [19],
    [20],
    [21],
    [22],
    [24],
    [25],
    [26],
    [27],
    [28],
    [29],
    [30],
    [31],
    [32],
    [33],
    [34],
    [35],
    [36],
    [37],
    [38],
    [39],
    [40],
    [41],
    [42],
    [43],
    [44],
    [45],
    [46],
    [47],
    [48],
    [49],
    [50],
    [51],
    [52],
    [53],
    [54],
    [55],
    [56],
    [57],
    [58],
    [59],
    [60],
    [61],
    [62],
    [63],
    [64],
    [65],
    [66],
    [67],
    [68],
    [69],
    [70],
    [71],
    [72],
    [73],
    [74],
    [75],
    [76],
    [77],
    [78],
    [79],
    [80],
    [81],
    [82],
    [83],
    [84],
    [85],
    [86],
    [87],
    [88],
    [89],
    [90],
    [91],
    [92],
    [94],
    [95],
    [96],
    [97],
    [98],
    [99],
    [0],
    [101],
    [102],
    [103],
    [104],
    [105],
    [106],
    [107],
    [108],
    [109],
    [110],
    [111],
    [112],
    [113],
    [114],
    [115],
    [116],
    [117],
    [118],
    [119],
    [121],
    [122],
    [123],
    [124],
    [125],
    [126],
    [127],
    [128],
    [129],
    [130],
    [131],
]


def _write_fake_fps_and_smiles(dir: Path, num: int) -> None:
    fps = make_fake_fingerprints(num, n_features=2048, seed=4321, pack=True)
    np.save(dir / "fingerprints.npy", fps)
    lines = [f"{'C' * (i % 7 + 1)}\n" for i in range(num)]
    (dir / "molecules.smi").write_text("".join(lines))


@pytest.mark.filterwarnings(
    "ignore:Smiles won't be returned when searching index:UserWarning"
)
def test_build_idx_and_query_idx(tmp_path: Path) -> None:
    import hashlib
    import json

    runner = CliRunner()
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    _write_fake_fps_and_smiles(in_dir, 500)
    out_dir = tmp_path / "output"
    result = runner.invoke(
        app,
        [
            "run",
            str(in_dir / "fingerprints.npy"),
            "-o",
            str(out_dir),
            "--compact-cluster-files",
            "--no-monitor-mem",
        ],
    )
    assert result.exit_code == 0

    build_args = ["build-idx", str(out_dir), "--no-monitor-mem", "--no-verbose"]
    result = runner.invoke(app, build_args)
    assert result.exit_code == 0
    idx_dirs = sorted(out_dir.glob("build-idx-*"))
    assert len(idx_dirs) == 1
    first_idx_dir = idx_dirs[0]
    config_bytes = (first_idx_dir / "build-idx-config.json").read_bytes()
    config_hash = hashlib.sha256(config_bytes).hexdigest()[:12]
    assert first_idx_dir.name == f"build-idx-{config_hash}"
    config = json.loads(config_bytes)
    assert config["has_smiles"] is False
    assert config["search_routing_method"] == "sublinear-coarse-64"
    assert "total" in json.loads((first_idx_dir / "timings.json").read_text())
    assert not (first_idx_dir / "monitor-rss.csv").exists()

    # An identical config overwrites the existing index dir
    (first_idx_dir / "timings.json").unlink()
    result = runner.invoke(app, build_args)
    assert result.exit_code == 0
    assert sorted(out_dir.glob("build-idx-*")) == [first_idx_dir]
    assert (first_idx_dir / "timings.json").is_file()

    result = runner.invoke(
        app,
        [
            "build-idx",
            str(out_dir),
            "--method",
            "kmeans",
            "--search-routing-method",
            "medoid",
            "-s",
            str(in_dir / "molecules.smi"),
            "--monitor-mem-seconds",
            "0.01",
            "--no-verbose",
        ],
    )
    assert result.exit_code == 0
    idx_dirs = sorted(out_dir.glob("build-idx-*"))
    assert len(idx_dirs) == 2
    second_idx_dir = next(d for d in idx_dirs if d != first_idx_dir)
    config = json.loads((second_idx_dir / "build-idx-config.json").read_text())
    assert config["has_smiles"] is True
    assert config["method"] == "kmeans"
    assert config["search_routing_method"] == "coarse-cluster-medoid"
    assert not list(out_dir.glob("tmp*"))

    query_args = ["query-idx", "-s", "CCO", "-k", "2"]
    result = runner.invoke(app, query_args[:1] + [str(out_dir)] + query_args[1:])
    assert result.exit_code != 0
    assert "Several index dirs" in str(result.exception)
    second_hash = second_idx_dir.name.removeprefix("build-idx-")
    result = runner.invoke(
        app,
        query_args[:1] + [str(out_dir), "--hash", second_hash[:6]] + query_args[1:],
    )
    assert result.exit_code == 0
    assert "SearchResult" in result.output
    result = runner.invoke(app, query_args[:1] + [str(first_idx_dir)] + query_args[1:])
    assert result.exit_code == 0
    assert "SearchResult" in result.output

    # Several queries, from the command line and from a file, printed in order
    smiles_file = tmp_path / "queries.smi"
    smiles_file.write_text("c1ccccc1\nC[C@@H](O)CC\n")
    result = runner.invoke(
        app,
        [
            "query-idx",
            str(first_idx_dir),
            "-s",
            "CCO",
            "-s",
            "CCN",
            "--smiles-path",
            str(smiles_file),
            "-k",
            "2",
        ],
    )
    assert result.exit_code == 0
    blocks = result.output.strip().split("\n\n")
    assert [b.splitlines()[0] for b in blocks] == [
        "CCO",
        "CCN",
        "c1ccccc1",
        "C[C@@H](O)CC",
    ]
    assert all(len(b.splitlines()) == 3 for b in blocks)
    assert all("SearchResult" in line for b in blocks for line in b.splitlines()[1:])

    result = runner.invoke(app, ["query-idx", str(first_idx_dir)])
    assert result.exit_code != 0
    assert "At least one query" in str(result.exception)

    # Results written as a map of each query to its results, smiles if available
    query_out_dir = tmp_path / "query-results"
    result = runner.invoke(
        app,
        [
            "query-idx",
            str(second_idx_dir),
            "-s",
            "CCO",
            "--smiles-path",
            str(smiles_file),
            "-k",
            "2",
            "-o",
            str(query_out_dir),
        ],
    )
    assert result.exit_code == 0
    results_json = json.loads((query_out_dir / "query-idx-results.json").read_text())
    assert list(results_json) == ["CCO", "c1ccccc1", "C[C@@H](O)CC"]
    for query_results in results_json.values():
        # The probed coarse cluster may hold fewer than k fps
        assert 1 <= len(query_results) <= 2
        for r in query_results:
            assert set(r) == {"index", "similarity", "smi"}
            assert isinstance(r["index"], int)
            assert isinstance(r["similarity"], float)
            assert isinstance(r["smi"], str)

    result = runner.invoke(app, ["ls-idx", str(out_dir)])
    assert result.exit_code == 0
    lines = result.output.splitlines()
    assert first_idx_dir.name in lines
    assert second_idx_dir.name in lines
    assert "    method: kmeans" in lines
    assert "    has_smiles: True" in lines


@pytest.mark.filterwarnings(
    "ignore:Smiles won't be returned when searching index:UserWarning"
)
def test_run_build_idx_is_timed(tmp_path: Path) -> None:
    import json

    runner = CliRunner()
    fps = make_fake_fingerprints(300, n_features=2048, seed=4321, pack=True)
    np.save(tmp_path / "fingerprints.npy", fps)
    out_dir = tmp_path / "output"
    result = runner.invoke(
        app,
        [
            "run",
            str(tmp_path / "fingerprints.npy"),
            "-o",
            str(out_dir),
            "--build-idx",
            "--no-monitor-mem",
        ],
    )
    assert result.exit_code == 0
    timings = json.loads((out_dir / "timings.json").read_text())
    assert 0 < timings["build-ivf-idx"] < timings["total"]
    idx_dirs = list(out_dir.glob("build-idx-*"))
    assert len(idx_dirs) == 1
    # The run's own timer covers the build, build-idx doesn't time itself
    assert not (idx_dirs[0] / "timings.json").exists()


@pytest.mark.filterwarnings(
    "ignore:Smiles won't be returned when searching index:UserWarning"
)
def test_multiround_build_idx_is_timed(tmp_path: Path) -> None:
    import json

    runner = CliRunner()
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    for seed in range(1, 5):
        fps = make_fake_fingerprints(100, n_features=2048, seed=seed, pack=True)
        np.save(in_dir / f"fps.{seed}.npy", fps)
    out_dir = tmp_path / "output"
    result = runner.invoke(
        app,
        [
            "multiround",
            str(in_dir),
            "-o",
            str(out_dir),
            "--ps",
            "1",
            "--build-idx",
            "--no-monitor-mem",
            "--no-verbose",
        ],
    )
    assert result.exit_code == 0
    timings = json.loads((out_dir / "timings.json").read_text())
    expect_labels = {"total", "round-1", "round-2", "round-3", "build-ivf-idx"}
    assert set(timings) == expect_labels
    assert timings["build-ivf-idx"] < timings["total"]
    assert len(list(out_dir.glob("build-idx-*"))) == 1
