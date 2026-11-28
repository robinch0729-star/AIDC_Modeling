import pytest

from aidc.common.io import dump
from aidc.coordination.aidc.economic_inputs import require_current_baseline_fx


def test_new_solve_requires_baseline_from_same_fx_policy(tmp_path):
    cfg = tmp_path / "economic.json"
    dump(cfg, {"wear": {"krw_per_usd": 1400}})
    require_current_baseline_fx({"krw_per_usd": 1400.0}, economic_config=cfg)
    for old in ({}, {"krw_per_usd": 1488.396}, {"krw_per_usd": "1400"}):
        with pytest.raises(ValueError, match="Regenerate the economic baseline"):
            require_current_baseline_fx(old, economic_config=cfg)
