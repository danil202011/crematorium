"""Keyword-only ``_step`` parameters and once-per-scan parameter resolution."""

import pytest
import torch
import torch.nn as nn

from crematorium import CrModule, clamp_positive, clamp_unit_interval
from crematorium.nn import Sequential
from crematorium.snn import LIF, Reset, SnnModule

FAST = {"backend": "aot_eager"}


def _close(a, b):
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


class _Counter:
    """A constraint that counts how often it runs."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, t):
        self.calls += 1
        return self.fn(t)


class OldStyleLIF(SnnModule):
    class Params:
        beta = SnnModule.Param(0.9, constraint=clamp_unit_interval)
        threshold = SnnModule.Param(1.0, constraint=clamp_positive)

    class Specs:
        spk = SnnModule.OutputSpec(differentiable=False)
        mem = SnnModule.StateSpec(reset=Reset.subtract("threshold"))

    def _step(self, x, mem):
        beta = self.constrain("beta")
        threshold = self.constrain("threshold")
        mem = beta * mem + x
        return self.spike_grad(mem - threshold), mem


class NewStyleLIF(SnnModule):
    class Params:
        beta = SnnModule.Param(0.9, constraint=clamp_unit_interval)
        threshold = SnnModule.Param(1.0, constraint=clamp_positive)

    class Specs:
        spk = SnnModule.OutputSpec(differentiable=False)
        mem = SnnModule.StateSpec(reset=Reset.subtract("threshold"))

    def _step(self, x, mem, *, beta, threshold):
        mem = beta * mem + x
        return self.spike_grad(mem - threshold), mem


def test_kwonly_matches_constrain_style():
    torch.manual_seed(0)
    x = torch.randn(30, 3, 5)
    kwargs = dict(beta=0.8, threshold=0.7, learnable_beta=True)
    old, new = OldStyleLIF(**kwargs), NewStyleLIF(**kwargs)

    y_old, mem_old = old.forward_sequence(x)
    y_new, mem_new = new.forward_sequence(x)
    _close(y_new, y_old)
    _close(mem_new, mem_old)

    spk_old, m_old = old(x[0], *old.zero_state((3, 5)))
    spk_new, m_new = new(x[0], *new.zero_state((3, 5)))
    _close(spk_new, spk_old)
    _close(m_new, m_old)


def test_kwonly_gradients_match_constrain_style():
    torch.manual_seed(1)
    x = torch.randn(25, 2, 4)
    kwargs = dict(beta=0.8, learnable_beta=True, learnable_threshold=True)
    grads = []

    for cls in (OldStyleLIF, NewStyleLIF):
        m = cls(**kwargs)
        y, mem = m.forward_sequence(x)
        (y.sum() + mem.sum()).backward()
        grads.append((m.beta.grad.clone(), m.threshold.grad.clone()))

    _close(grads[1][0], grads[0][0])
    _close(grads[1][1], grads[0][1])


def test_unknown_kwonly_name_fails_at_class_creation():
    with pytest.raises(TypeError, match="not declared Params or Constants"):

        class Bad(CrModule):
            class Params:
                beta = CrModule.Param(0.9)

            class Specs:
                y = CrModule.OutputSpec()
                mem = CrModule.StateSpec()

            def _step(self, x, mem, *, betta):
                return x, mem


def test_positional_arity_fails_at_class_creation():
    with pytest.raises(TypeError, match="positional tensor argument"):

        class Bad(CrModule):
            class Specs:
                y = CrModule.OutputSpec()
                mem = CrModule.StateSpec()
                adapt = CrModule.StateSpec()

            def _step(self, x, mem):
                return x, mem, mem


def test_var_positional_step_is_not_arity_checked():
    class Ok(CrModule):
        class Specs:
            y = CrModule.OutputSpec()
            mem = CrModule.StateSpec()

        def _step(self, x, *state):
            return x, state[0] + x

    m = Ok()
    _, mem = m(torch.ones(2, 3), *m.zero_state((2, 3)))
    _close(mem, torch.ones(2, 3))


def test_constants_are_injected():
    class Leaky(CrModule):
        dt = CrModule.Constant(0.5, dtype=float)

        class Params:
            tau = CrModule.Param(2.0)

        class Specs:
            y = CrModule.OutputSpec()
            v = CrModule.StateSpec()

        def _step(self, x, v, *, tau, dt):
            assert isinstance(dt, float)
            v = v + (x - v) * dt / tau
            return v, v

    m = Leaky(dt=0.25)
    _, v = m(torch.ones(1, 2), *m.zero_state((1, 2)))
    _close(v, torch.full((1, 2), 0.125))


def test_constraints_run_once_per_scan():
    beta_c = _Counter(clamp_unit_interval)
    thr_c = _Counter(clamp_positive)
    m = NewStyleLIF(
        learnable_beta=True,
        learnable_threshold=True,
        beta_constraint=beta_c,
        threshold_constraint=thr_c,
    )
    x = torch.randn(40, 2, 3)

    m.forward_sequence(x)
    # threshold feeds both _step and the declarative reset: still one call.
    assert (beta_c.calls, thr_c.calls) == (1, 1)

    with torch.no_grad():
        m.forward_sequence(x)
    assert (beta_c.calls, thr_c.calls) == (2, 2)


def test_reset_only_param_is_resolved_once_per_scan():
    class SetReset(SnnModule):
        class Params:
            threshold = SnnModule.Param(1.0)
            v_reset = SnnModule.Param(0.1, constraint=clamp_positive)

        class Specs:
            spk = SnnModule.OutputSpec(differentiable=False)
            v = SnnModule.StateSpec(reset=Reset.set("v_reset"))

        def _step(self, x, v, *, threshold):
            v = v + x
            return self.spike_grad(v - threshold), v

    counter = _Counter(clamp_positive)
    m = SetReset(learnable_v_reset=True, v_reset_constraint=counter)
    x = torch.full((12, 1, 2), 0.6)
    y, v = m.forward_sequence(x)
    assert counter.calls == 1

    # Reference loop through the per-step entry point.
    ref = SetReset(learnable_v_reset=True)
    state = ref.zero_state((1, 2))
    outs = []
    for t in range(12):
        out, state = ref.step(x[t], state)
        outs.append(out)
    _close(y, torch.stack(outs))
    _close(v, state[0])


def test_sequential_timestep_walk_resolves_once_per_scan():
    counters = [_Counter(clamp_unit_interval), _Counter(clamp_unit_interval)]
    net = Sequential(
        nn.Linear(4, 4),
        LIF(learnable_beta=True, beta_constraint=counters[0]),
        nn.Linear(4, 3),
        LIF(learnable_beta=True, beta_constraint=counters[1]),
        layer_major=False,
    )
    ref = Sequential(*net, layer_major=True)
    x = torch.randn(20, 2, 4)

    # The first call also runs the cached shape probe (one extra step).
    net.forward_sequence(x)
    for c in counters:
        c.calls = 0

    y, *state = net.forward_sequence(x)
    assert [c.calls for c in counters] == [1, 1]

    y_ref, *state_ref = ref.forward_sequence(x)
    _close(y, y_ref)
    for a, b in zip(state, state_ref, strict=True):
        _close(a, b)


def test_block_compiled_scan_matches_eager_with_learnable_params():
    torch.manual_seed(2)
    x = torch.randn(37, 2, 4)
    kwargs = dict(beta=0.85, learnable_beta=True, learnable_threshold=True)
    ref = NewStyleLIF(**kwargs)
    blk = NewStyleLIF(**kwargs).compile_sequence_scan(block=8, **FAST)

    y_ref, mem_ref = ref.forward_sequence(x)
    y, mem = blk.forward_sequence(x)
    _close(y, y_ref)
    _close(mem, mem_ref)

    (y_ref.sum() + mem_ref.sum()).backward()
    (y.sum() + mem.sum()).backward()
    _close(blk.beta.grad, ref.beta.grad)
    _close(blk.threshold.grad, ref.threshold.grad)


def test_post_hook_may_take_resolved_params():
    seen = []

    class Hooked(NewStyleLIF):
        def _cr_hook_post__probe(self, out, params):
            seen.append(sorted(params))
            return out

    m = Hooked()
    m(torch.ones(1, 2), *m.zero_state((1, 2)))
    assert seen == [["beta", "threshold"]]
