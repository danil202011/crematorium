# Constraints

Every `Param` can be wrapped in a constraint applied on the hot path.
`_step` asks for the parameters it needs as keyword-only arguments, and the
framework passes the constrained values:

```python
def _step(self, x, mem, *, beta, threshold): ...
```

Names are checked when the class is created: a keyword-only argument that is
not a declared `Param` or `Constant` raises `TypeError` at import time.
Constants (e.g. `dt`) are injected the same way, as their stored value.

`self.constrain(name)` returns a single constrained parameter outside
`_step`; `self.constrained_dict()` returns the whole mapping. There is
deliberately no positional accessor: a tuple in declaration order makes
inserting a Param silently shift every unpacking downstream of it.

## Policy: constraints apply to learnable params only

A **fixed** param is returned raw, without applying its constraint. A
**learnable** param is clamped (or otherwise projected) once per step - and
once per scan in `forward_sequence`, since parameters cannot change inside a
scan (one clamp and one autograd node instead of one per timestep). This is
deliberate: fixed params are set by the user to exact values and should be
used as given; learnable params are updated by an optimizer and need the
constraint enforced to stay in the valid region.

```python
from crematorium import clamp_positive, clamp_unit_interval
from crematorium.snn import SnnModule


class LIF(SnnModule):
    class Params:
        beta = SnnModule.Param(0.9, constraint=clamp_unit_interval)
        threshold = SnnModule.Param(1.0, constraint=clamp_positive)
```

- `LIF(beta=2.0)` -> fixed, `constrain("beta")` returns `2.0` (no clamping).
- `LIF(beta=2.0, learnable_beta=True)` -> learnable, clamped to `[0, 1]`
  on use.
- Resets that target a param also use its constrained value.

## Overriding learnability and constraints

Every `Param` gets three constructor kwargs:

| kwarg                 | effect                                   |
| --------------------- | ---------------------------------------- |
| `learnable_<name>=`   | force learnable `True`/`False`           |
| `force_learn_<name>=` | spec-level override; an explicit `True` wins even against `learnable_<name>=False` |
| `<name>_constraint=`  | replace the constraint (e.g. `identity`) |

```python
lif = LIF(
    beta=0.5,
    learnable_beta=True,  # train beta
    beta_constraint=clamp_unit_interval,  # keep it in [0, 1]
)
```

The constraint override applies only when the param is learnable; a fixed
param still bypasses it.

## Provided constraints

| constraint            | effect                            |
| --------------------- | --------------------------------- |
| `clamp_unit_interval` | clamp to `[0, 1]`                 |
| `clamp_positive`      | clamp to `[0, inf)`               |
| `identity`            | no-op (use to strip a constraint) |

`identity` is also the default when no constraint is declared.

## Hot path

The names `_step` requests, plus every reset target, are frozen per
instance at init. `_cr_resolve_params()` builds that mapping in one pass; a
sequence scan calls it once and hands the same mapping to every timestep and
to the reset code, so the step math and the reset math always see the same
constrained value. Parameters read through `self.constrain(name)` inside
`_step` are still resolved on every call.
