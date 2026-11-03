"""A frozen equivalent deployment, independent of scenario traffic.

This is not an inventory of physical servers or a throughput/SLO certificate.
Historical sizing is read, never rerun for a new demand scenario.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from aidc.common.io import read, sha


@dataclass(frozen=True)
class FixedDeployment:
    code_instances: int
    conversation_instances: int
    request_multiplier: int

    def __post_init__(self):
        for value in (self.code_instances, self.conversation_instances, self.request_multiplier):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Deployment counts and multiplier must be positive integers")

    @property
    def instance_counts(self):
        return {"code": self.code_instances, "conversation": self.conversation_instances}

    def as_dict(self):
        return {"instance_counts": self.instance_counts,
                "request_multiplier": self.request_multiplier,
                "allocation": "fixed provisioned equivalent instances; equal offered intensity",
                "resizing_per_scenario": False, "physical_inventory_verified": False}


def load_fixed_deployment(settings: dict, root: Path) -> FixedDeployment:
    cfg = settings["deployment"]
    path = Path(root) / cfg["design_source"]
    if sha(path) != cfg["design_sha256"]:
        raise ValueError("Frozen deployment source hash changed")
    design = read(path)
    counts = cfg["instance_counts"]
    if set(counts) != {"code", "conversation"}:
        raise ValueError("Exactly code and conversation services are required")
    deployment = FixedDeployment(counts["code"], counts["conversation"], cfg["request_multiplier"])
    if (design["instance_counts"] != deployment.instance_counts
            or design["request_multiplier"] != deployment.request_multiplier):
        raise ValueError("Configured deployment differs from the frozen design")
    return deployment
