import json
from pathlib import Path

import pytest

from t4det.tiles import (SM75_FP16_LARGE_BATCH, SM75_FP16_SMALL_BATCH, config_regs_estimate, likely_to_spill,
                         regs_estimate)

STEP2 = Path(__file__).resolve().parents[1] / "results" / "step2_Tesla_T4_20261221-043341.json"


def test_default_fp16_config():
    # 128 x 256 x 64 with 8 warps: 128 for the accumulator alone
    assert regs_estimate(128, 256, 64, 8) == 128 + 48


def test_best_configs_do_not_spill():
    assert config_regs_estimate(SM75_FP16_SMALL_BATCH) == 14
    assert config_regs_estimate(SM75_FP16_LARGE_BATCH) == 24
    assert not likely_to_spill(SM75_FP16_SMALL_BATCH)
    assert not likely_to_spill(SM75_FP16_LARGE_BATCH)


@pytest.mark.skipif(not STEP2.exists(), reason="step 2 results not present")
def test_estimate_matches_all_84_measured_configs():
    sweep = [r for r in json.loads(STEP2.read_text())["sweep"] if r["status"] == "ok"]
    assert len(sweep) == 84
    for r in sweep:
        est = config_regs_estimate(r["config"])
        if est <= 48:
            assert r["n_regs"] >= 190, r
        elif est >= 64:
            assert r["n_regs"] == 64 and r["n_spills"] > 0, r
        else:
            assert r["n_regs"] == 128, r
        assert likely_to_spill(r["config"]) == (r["n_regs"] <= 128)
