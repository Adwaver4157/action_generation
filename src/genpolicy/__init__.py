"""genpolicy: a self-contained harness for the LT comparison.

"flow matching 方策は本当に diffusion より強いのか？"

The package implements a *single shared backbone* (observation encoder + action
representation) and swaps only the **generative head**:

    - regression  : deterministic MSE baseline (demonstrates "averaging collapse")
    - diffusion   : DDPM training, with DDPM/DDIM samplers (one model -> whole NFE curve)
    - flow        : rectified flow / conditional flow matching (ODE sampler, NFE sweep)
    - meanflow    : from-scratch few-step head via the average-velocity identity (NFE in {1,2,4})
    - consistency : few-step model distilled from the flow ODE teacher (NFE in {1,2,4})

meanflow and consistency are the two few-step recipes (from-scratch vs distilled); running
both lets the comparison test whether the NFE=1 conclusion is recipe-dependent.

Every from-scratch head (regression/diffusion/flow/meanflow) is trained under a *matched*
budget so the comparison is about the generative process, not engineering effort.
NOTE: `consistency` is a distillation stage on top of an already-trained flow
teacher, so its end-to-end cost is `flow_steps + distill_steps` (plus a frozen
teacher) -- inherent to few-step distillation, reported as such, not hidden under
"matched budget".
"""

__all__ = ["heads", "tasks", "nets", "train", "eval", "stats", "viz", "utils"]
