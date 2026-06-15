"""Back-compat shim: Lift is now one case of the general `robomimic` adapter.

The Lift-specific code moved to `robomimic.py` (`RobomimicTask`, which infers obs
keys / dims / env name from the hdf5 so Lift / Can / Square share one adapter).
This module keeps the old import paths (`make_lift_task`, `RobomimicLiftTask`)
working.  See `robomimic.py` + `SIMULATORS.md` for the version-faithfulness story.
"""
from __future__ import annotations

from .robomimic import RobomimicTask, make_robomimic_task

# legacy alias
RobomimicLiftTask = RobomimicTask


def make_lift_task(hdf5_path: str = "data/lift_ph_low_dim.hdf5", **kw) -> RobomimicTask:
    return make_robomimic_task("lift", hdf5_path=hdf5_path, **kw)
