"""Head registry. `build_head(family, ...)` is the single construction seam."""
from __future__ import annotations

from .base import GenerativeHead
from .consistency import ConsistencyHead
from .diffusion import DiffusionHead
from .flow import FlowHead
from .meanflow import MeanFlowHead
from .regression import RegressionHead

HEADS = {
    "regression": RegressionHead,
    "diffusion": DiffusionHead,
    "flow": FlowHead,
    "meanflow": MeanFlowHead,
    "consistency": ConsistencyHead,
}

# consistency is distilled from a flow teacher, so it is trained *after* flow.
# meanflow is from-scratch (no teacher), so it can train in any order.
TRAIN_ORDER = ["regression", "diffusion", "flow", "meanflow", "consistency"]


def build_head(family: str, dim_act: int, dim_obs: int, **kw) -> GenerativeHead:
    if family not in HEADS:
        raise KeyError(f"unknown head {family!r}; have {list(HEADS)}")
    return HEADS[family](dim_act, dim_obs, **kw)


__all__ = [
    "GenerativeHead", "RegressionHead", "DiffusionHead", "FlowHead",
    "MeanFlowHead", "ConsistencyHead", "HEADS", "TRAIN_ORDER", "build_head",
]
