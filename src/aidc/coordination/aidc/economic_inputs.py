"""Check the economic assumptions of a frozen baseline before a new solve."""

from aidc.common.io import read
from aidc.common.paths import PROJECT_ROOT


ECONOMIC_CONFIG = PROJECT_ROOT / "experiments/cooling_economic_dispatch_v1/config.json"


def require_current_baseline_fx(summary, *, economic_config=ECONOMIC_CONFIG):
    """Refuse legacy or mismatched FX metadata rather than silently mixing policies."""
    expected = read(economic_config)["wear"]["krw_per_usd"]
    actual = summary.get("krw_per_usd")
    if type(actual) not in (int, float) or actual != expected:
        raise ValueError(
            f"Baseline FX is missing or stale (recorded {actual!r}, expected "
            f"{expected} KRW/USD). Regenerate the economic baseline using the "
            "current FX policy before starting a new flexibility solve."
        )
