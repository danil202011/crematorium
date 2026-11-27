# Sequential networks

`crematorium.nn.Sequential` stacks layers into a network: stateful neurons
(`CrModule` subclasses, e.g. `LIF`) and plain stateless `nn.Module`
layers (e.g. `nn.Linear`) in any order. It is a thin topology manager - it
moves data between layers and threads a flat state tuple through the
time-major scan, mirroring `torch.nn.Sequential`.

```python
import torch
from crematorium.nn import Sequential
from crematorium.snn import LIF

net = Sequential(nn.Linear(4, 8), LIF(), LIF())
```

## Shape rules

Each layer maps an input shape to an output shape. Stateful layers own their
state shapes; the container walks the whole stack once under
`FakeTensorMode` (each layer's `_step` runs on fake tensors, so no data is
computed and nothing is mutated; data-dependent Python branching on tensor
values fails with a `Sequential shape probe failed` hint) to learn the output
shape and the shape of every state tensor. The result is cached per input
shape.

- Stateful layers must be **single-input** and **single-output** (one tensor
  per step). A layer declaring multiple inputs (e.g. `MCN`) or multiple outputs
  raises at construction.
- Stateless layers must return a **single tensor** per step.
- Inputs are `(batch, features)` per step, `(time, batch, features)` for
  sequences.
- The feature dimension must match between consecutive layers: `nn.Linear`
  output features must equal the next neuron's input features, and so on.

## Running a network

### Hidden mode (the container owns the state)

```python
net = Sequential(nn.Linear(4, 8), LIF(), LIF(), init_hidden=True)

out = net(x)  # (batch, 8), buffers auto-allocated
spikes = net.forward_sequence(x_seq)  # (time, batch, 8)
net.reset()  # re-initialize buffers
```

The input shape must stay fixed in hidden mode; a different shape raises
`ValueError` (disable with `net.validate = False` or `fast_sequence_()`).

### Explicit mode (you own the state)

```python
net = Sequential(nn.Linear(4, 8), LIF(), LIF())

state = net.initial_state((batch, 4))
out, next_state = net.step(x, state)  # single step
spikes, final_state = net.forward_sequence(x_seq, state)  # time-major
```

State is a flat tuple, one tensor per stateful layer's state, in layer order.
`initial_state` / `zero_state` / `initial_state_like` / `initial_state_for_sequence`
fill the same defaults the layers themselves use.

## Compiling the whole stack

`fast_sequence_()` compiles the network's scan and disables validation on
the container and every stateful child. Stacks of `Linear`/element-wise
layers run layer by layer (each stateless layer once over the whole
sequence, each neuron as its own block-compiled scan); convolution/pooling
stacks run as one per-timestep scan over all layers.

```python
net.fast_sequence_()
spikes = net.forward_sequence(x_seq)
```

For more control, `compile_sequence_scan(**kwargs)` compiles the scan without
touching validation; `fast_sequence_(compile_scan=False)` only disables
validation. The same rules as [Sequence scans](sequence-scan.md) apply:
graph modes clone outputs, `state=None` allocates per call, provided state is
never mutated.

## Training

Parameters train exactly as with bare modules - the scan is differentiable.

```python
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
ys, *_ = net.forward_sequence(x_seq, net.initial_state((batch, 4)))
loss = torch.nn.functional.mse_loss(ys, target)
loss.backward()
opt.step()
```

`state_dict()` / `load_state_dict()` work as usual; in hidden mode the live
buffers are kept out of the state dict via `get_extra_state` /
`set_extra_state`.

## Recurrent layers

`crematorium.nn.Recurrent(cell, feedback)` feeds a layer's previous output
back into its input. Per timestep:

```
y[t] = cell(x[t] + feedback(y[t - 1])),   y[-1] = 0
```

- `cell` is a single-input, single-output `CrModule` whose output has the
  shape of its input (every neuron in `crematorium.snn`). It must be in
  explicit mode (`init_hidden=False`); `Recurrent` owns the state.
- `feedback` is any stateless `nn.Module` mapping that shape to itself:
  `nn.Linear(n, n)` gives a fully recurrent layer, `nn.Identity()` a plain
  self-loop.
- The wrapper is itself a `CrModule`: it scans, compiles, runs in hidden or
  explicit mode and stacks inside `Sequential` like any neuron. Its state is
  the previous output (`rec`) followed by the cell's states (`cell_<name>`);
  the cell's resets and constraints apply unchanged.

```python
from crematorium.nn import Recurrent, Sequential
from crematorium.snn import LI, LIF

net = Sequential(
    nn.Linear(16, 32),
    Recurrent(LIF(), nn.Linear(32, 32, bias=False)),
    nn.Linear(32, 4),
    LI(),  # non-spiking readout: returns the membrane potential
)
ys, *_ = net.forward_sequence(x_seq, net.initial_state((batch, 16)))
```

## `__repr__`

`repr(net)` lists each child layer with its own repr:

```
Sequential(
  Linear(in_features=4, out_features=8, bias=True),
  LIF(...),
  LIF(...)
)
```
