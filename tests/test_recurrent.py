"""Recurrent wrapper and the LI readout neuron."""

import pytest
import torch
import torch.nn as nn

from crematorium.nn import Recurrent, Sequential
from crematorium.snn import ALIF, LI, LIF

FAST = {"backend": "aot_eager"}


def _close(a, b):
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def _reference(cell, feedback, x):
    """y[t] = cell(x[t] + feedback(y[t-1])) written out by hand."""
    prev = torch.zeros_like(x[0])
    state = cell.zero_state(tuple(x[0].shape))
    ys = []
    for t in range(x.shape[0]):
        out = cell(x[t] + feedback(prev), *state)
        prev, state = out[0], out[1:]
        ys.append(prev)
    return torch.stack(ys), prev, state


@pytest.mark.parametrize("cell_cls", [LIF, ALIF])
def test_recurrent_matches_hand_written_loop(cell_cls):
    torch.manual_seed(0)
    x = torch.randn(30, 3, 6)
    cell, fb = cell_cls(), nn.Linear(6, 6, bias=False)
    rnn = Recurrent(cell, fb)

    y, rec, *state = rnn.forward_sequence(x)
    y_ref, rec_ref, state_ref = _reference(cell, fb, x)

    _close(y, y_ref)
    _close(rec, rec_ref)
    for a, b in zip(state, state_ref, strict=True):
        _close(a, b)


def test_recurrent_feedback_gets_gradient():
    torch.manual_seed(1)
    x = torch.randn(20, 2, 5) * 2
    rnn = Recurrent(LIF(learnable_beta=True), nn.Linear(5, 5, bias=False))
    y, *_ = rnn.forward_sequence(x)
    y.sum().backward()
    assert rnn.feedback.weight.grad is not None
    assert rnn.feedback.weight.grad.abs().sum() > 0
    assert rnn.cell.beta.grad is not None


def test_recurrent_hidden_mode_and_chunked_state():
    torch.manual_seed(2)
    x = torch.randn(24, 2, 4)
    cell, fb = LIF(), nn.Linear(4, 4, bias=False)
    whole, *_ = Recurrent(cell, fb).forward_sequence(x)

    hidden = Recurrent(cell, fb, init_hidden=True)
    chunks = torch.cat(
        [hidden.forward_sequence(x[:10]), hidden.forward_sequence(x[10:])]
    )
    _close(chunks, whole)


def test_recurrent_inside_sequential_and_compiled():
    torch.manual_seed(3)
    x = torch.randn(37, 2, 8)

    def build():
        torch.manual_seed(4)
        return Sequential(
            nn.Linear(8, 16),
            Recurrent(ALIF(), nn.Linear(16, 16, bias=False)),
            nn.Linear(16, 3),
            LI(),
        )

    ref = build()
    y_ref, *state_ref = ref.forward_sequence(x)
    assert y_ref.shape == (37, 2, 3)
    assert not ((y_ref == 0) | (y_ref == 1)).all()  # real-valued readout

    for layer_major in (False, True):
        other = Sequential(*ref, layer_major=layer_major)
        y, *state = other.forward_sequence(x)
        _close(y, y_ref)

    fast = build().compile_sequence_scan(block=8, **FAST)
    y, *state = fast.forward_sequence(x)
    _close(y, y_ref)
    for a, b in zip(state, state_ref, strict=True):
        _close(a, b)


def test_li_is_a_leaky_integrator():
    li = LI(beta=0.5)
    y, mem = li.forward_sequence(torch.ones(4, 1, 1))
    _close(y.flatten(), torch.tensor([1.0, 1.5, 1.75, 1.875]))
    _close(mem, y[-1])


def test_recurrent_rejects_bad_arguments():
    with pytest.raises(ValueError, match=r"init_hidden=True"):
        Recurrent(LIF(init_hidden=True), nn.Identity())
    with pytest.raises(TypeError, match=r"stateless nn.Module"):
        Recurrent(LIF(), LIF())
    with pytest.raises(TypeError, match="must be a CrModule"):
        Recurrent(nn.Linear(2, 2), nn.Identity())
