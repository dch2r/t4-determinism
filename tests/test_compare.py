from t4det.compare import compare_runs, main


def run(hashes, torch_version="2.14.1"):
    return {
        "env": {"gpu_name": "Tesla T4", "torch": torch_version},
        "invariance": [
            {"kernel": "k", "dtype": "fp16", "K": 8, "N": 8, "status": "ok", "row0_hashes": hashes},
            {"kernel": "k", "dtype": "fp32", "K": 8, "N": 8, "status": "error"},
        ],
    }


def test_identical_runs():
    r = compare_runs(run({"1": "aa", "2": "aa"}), run({"1": "aa", "2": "aa"}))
    assert len(r["same"]) == 1
    assert r["different"] == []
    assert r["env_changes"] == {}


def test_different_hash_is_reported():
    r = compare_runs(run({"1": "aa", "2": "aa"}), run({"1": "aa", "2": "bb"}, "2.15.0"))
    assert r["different"][0]["batch_sizes_differing"] == ["2"]
    assert r["env_changes"] == {"torch": ["2.14.1", "2.15.0"]}


def test_cli_exit_codes(tmp_path):
    import json

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run({"1": "aa"})))
    b.write_text(json.dumps(run({"1": "bb"})))
    assert main([str(a), str(a)]) == 0
    assert main([str(a), str(b)]) == 1
    assert main([str(a)]) == 2


def test_step1_result_matches_itself():
    import json
    from pathlib import Path

    path = Path(__file__).parent.parent / "results" / "step1_Tesla_T4_20261221-034012.json"
    data = json.loads(path.read_text())
    r = compare_runs(data, data)
    assert r["different"] == []
    assert len(r["same"]) > 0
