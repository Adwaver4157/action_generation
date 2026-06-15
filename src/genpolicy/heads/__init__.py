"""Head registry. `build_head(family, ...)` is the single construction seam."""
from __future__ import annotations

from .base import GenerativeHead
from .consistency import ConsistencyHead
from .diffusion import DiffusionHead
from .flow import FlowHead
from .regression import RegressionHead

HEADS = {
    "regression": RegressionHead,
    "diffusion": DiffusionHead,
    "flow": FlowHead,
    "consistency": ConsistencyHead,
}

# consistency is distilled from a flow teacher, so it is trained *after* flow.
TRAIN_ORDER = ["regression", "diffusion", "flow", "consistency"]


def build_head(family: str, dim_act: int, dim_obs: int, **kw) -> GenerativeHead:
    if family not in HEADS:
        raise KeyError(f"unknown head {family!r}; have {list(HEADS)}")
    return HEADS[family](dim_act, dim_obs, **kw)


__all__ = [
    "GenerativeHead", "RegressionHead", "DiffusionHead", "FlowHead",
    "ConsistencyHead", "HEADS", "TRAIN_ORDER", "build_head",
]
