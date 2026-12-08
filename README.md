# crematorium

[![CI](https://github.com/theguywhoburns/crematorium/actions/workflows/test.yml/badge.svg)](https://github.com/theguywhoburns/crematorium/actions/workflows/test.yml)

A declarative spiking neural network library for PyTorch research. Neurons
are described by plain nested classes (`Params`, `Specs`) and a single
`_step`; the rest - parameter creation, constraints, resets, hidden state,
and sequence scans - is automatic.

Plain PyTorch only. No custom CUDA kernels; the speed comes from
`torch.compile` over pure Python math. Inference-mode sequence scans also
hold ~30% less memory than the snnTorch/Norse equivalents on identical
hardware; in training the gap to snnTorch is ~13% (see
[Benchmarks](#benchmarks)).

## Install

`crematorium` uses `torch>=2.13.0`, selected via an extra matching your
backend(example, currently the library is **NOT RELEASED** on PiPy):

```bash
pip install crematorium[cu130]   # NVIDIA / CUDA 13.0
pip install crematorium[cpu]     # CPU only
pip install crematorium[rocm]    # AMD / ROCm 7.2
```

The extras are mutually exclusive: pick exactly one. The `rocm` extra also
pulls the ROCm triton builds (`pytorch-triton-rocm`, `triton-rocm`) needed for
compiled scans on AMD.

> **Note:** the `[tool.uv.sources]` index selection for `torch` is `uv`-only;
> plain `pip` will resolve `torch` from the default PyPI index regardless of
> the extra. Use `uv` for the backend-pinned installs above.

## How it works

Subclass `SnnModule`, declare `Params` and `Specs`, implement `_step`:

```python
from crematorium import clamp_positive, clamp_unit_interval
from crematorium.snn import Reset, SnnModule


class MyLIF(SnnModule):
    class Params:
        beta = SnnModule.Param(0.9, constraint=clamp_unit_interval)
        threshold = SnnModule.Param(1.0, constraint=clamp_positive)

    class Specs:
        spk = SnnModule.OutputSpec(differentiable=False)
        mem = SnnModule.StateSpec(reset=Reset.subtract("threshold"))

    def _step(self, x, mem, *, beta, threshold):
        mem = beta * mem + x
        spk = self.spike_grad(mem - threshold)
        return spk, mem
```

From that declaration the framework derives everything else:

- `Params` entries become constructor kwargs and `nn.Parameter`s. Each has
  `learnable_<name>`, `force_learn_<name>`, and `<name>_constraint`
  overrides. `_step` reads them as **keyword-only arguments** named after
  the Params (or Constants) it needs; the framework injects the constrained
  values. A misspelled name, or a positional arity that does not match the
  declared inputs and states, fails when the class is created, not on the
  first forward call. (`self.constrain(name)` still works anywhere.)
  Constraints apply **only to learnable params**: a fixed param is used raw,
  a learnable one is clamped once per step, and once per scan inside
  `forward_sequence`.
- `Specs` entries are `OutputSpec` (returned, not recurrent) or `StateSpec`
  (recurrent state, threaded through `_step`). `StateSpec(shape=...)` can
  decouple a state shape from the input shape, and can follow any named
  input of a multi-input module.
- `_step(x, *state)` returns `(spike, *states)`; the first element is the
  spike output and declarative resets (`Reset.subtract` / `zero` /
  `hard_zero` / `set` / `add` / `custom`) are applied to the states
  afterwards, in both execution modes.
- `Constant` declares a non-learnable hyperparameter (e.g. `dt`), with an
  optional `validate=` callable.
- `forward`, `step_state`, the state factories (`initial_state`,
  `zero_state`, `allocate_like`, ...), and `forward_sequence` are derived;
  you don't write them.
- Multi-input modules declare a nested `Inputs` class and `_step` receives
  the inputs positionally (e.g. `MCN`'s basal and apical inputs — see
  `src/crematorium/snn/neurons/MCN.py`). Call sites accept a single tensor, a
  tuple/list, or a dict keyed by input name.

## Running it

Time-major sequences `(time, batch, features)`:

```python
import torch
from crematorium.snn import LIF

x = torch.randn(1000, 32, 64)

lif = LIF()
state = lif.initial_state_for_sequence(x)
spikes, mem = lif.forward_sequence(x, state)
```

Per-step with explicit state:

```python
spk, (mem,) = lif.step_state(x[0], lif.zero_state((32, 64)))
```

Hidden mode (the module owns its state buffers):

```python
lif = LIF(init_hidden=True)
spikes = lif.forward_sequence(x)  # state lives in module buffers
```

Compiled scan (compiles the whole sequence into one graph):

```python
lif.fast_sequence_()
spikes = lif.forward_sequence(x)
```

Multilayer stacks compose `nn.Module` layers and neurons; the whole stack
scans and compiles as one unit (see [docs/sequential.md](docs/sequential.md)):

```python
from crematorium.nn import Sequential
import torch.nn as nn

net = Sequential(nn.Linear(64, 64), LIF(), nn.Linear(64, 10), LIF())
```

Recurrent layers wrap a neuron with a feedback module, and `LI` gives a
real-valued readout:

```python
from crematorium.nn import Recurrent
from crematorium.snn import LI

net = Sequential(
    nn.Linear(16, 32),
    Recurrent(LIF(), nn.Linear(32, 32, bias=False)),
    nn.Linear(32, 4),
    LI(),
)
```

Note: `Sequential` threads a single tensor, so multi-input modules (like
`MCN`) cannot be stacked inside it — compose those manually or with a
branching container.

Training (explicit mode, backprop through time over `forward_sequence`):

```python
lif = LIF(init_hidden=False, learnable_beta=True, learnable_threshold=True)
opt = torch.optim.Adam(lif.parameters(), lr=1e-2)

for epoch in range(100):
    opt.zero_grad()

    x = torch.randn(T, B, F)
    spikes, _ = lif.forward_sequence(x, lif.zero_state((B, F)))
    rate = spikes.mean(dim=(0, 2))  # mean firing rate per sample

    target = torch.where(x.mean(dim=(0, 2)) > 0, 1.0, 0.0)
    loss = torch.nn.functional.mse_loss(rate, target)
    loss.backward()
    opt.step()
```

See [examples/sequence_training.ipynb](examples/sequence_training.ipynb) for a
complete worked example.

## Execution modes

- **Explicit** (`init_hidden=False`, default): the caller owns state. Each
  call is a pure function of `(x, *state)`. Use this for training.
- **Hidden** (`init_hidden=True`): the module owns state in internal
  buffers. Use this for inference and long-running generation.

Hidden-mode training needs one extra call: buffers retain the autograd
graph after `forward_sequence`, so for chunked BPTT call `net.detach()`
between chunks (carries state values forward, cuts the graph, ~1µs).
Without it the second `backward()` fails. Details in
[docs/execution-modes.md](docs/execution-modes.md).

## Configuration

- **Surrogate gradient** - `spike_grad=` at construction swaps the default
  straight-through estimator. Available: `sigmoid_surrogate(beta)`,
  `atan_surrogate(beta)`, `triangular_surrogate(beta)`,
  `fast_sigmoid_surrogate(beta)`, `straight_through_surrogate`. Params whose
  drift would invalidate a frozen surrogate are marked
  `frozen_surrogate=True` (e.g. `MCN`'s `tau_L`); with a marked param
  learnable, the constructor refuses an explicit `spike_grad` rather than
  train on silently frozen math — keep the param fixed, or pass a callable
  that reads the live value.
- **Validation** - `validate=True` (default) checks step arity and state
  shapes on each call; override per module, or globally with
  `set_validation()` / `no_validation()`. Cost is ~10-20% in eager mode
  and ~zero compiled. Disable it only for long-running, stable training
  runs, where you are sure NOTHING will change and everything will be stable.
- **Long sequences** - `fast_sequence_()` compiles the scan in 16-step
  blocks and threads the state between them, so compile cost does not grow
  with T and the same few graphs serve any sequence length. Only
  `fast_sequence_(block=None)` / `compile_sequence_scan()` build the fully
  unrolled T-step graph (fast up to ~T=1000, impractical past ~T=3000).
  Tune the eager scan with `set_sequence_scan_chunk(n)`.
- **CUDA graphs** - supported in explicit mode (`init_hidden=False`;
  outputs are cloned on return under `mode="reduce-overhead"` /
  `"max-autotune"`). Hidden mode refuses graph modes with a clear error:
  its buffers must not alias compiler-recycled graph memory. In hidden
  mode still call `allocate_like(x)` once before the first compiled call,
  so buffer allocation stays outside the traced region.

## Included neurons and utilities

- Neurons: `LIF`, `AdEx`, `ALIF`, `HH`, `Izhikevich`, `SRM0`,
  `TwoCompartment`, `MCN` (three-compartment basal/apical/soma), `LI`
  (non-spiking leaky integrator readout: returns the membrane potential, for
  real-valued outputs such as logits).
- `Recurrent` (`crematorium.nn.Recurrent`): feeds a neuron's previous output
  back into its input, `y[t] = cell(x[t] + feedback(y[t-1]))`.
- `SpikeTrain` (`crematorium.util.SpikeTrain`): quantile fractions to
  Poisson population spike trains via Gaussian receptive fields, plus
  Poisson and latency encoders and `.custom(...)`; dense or event-packed
  GPU form. See [examples/spike_train.py](examples/spike_train.py).

### Why Hodgkin-Huxley is here

For machine-learning tasks you do not need it. `LIF` and `ALIF` are the
defaults, every benchmark below uses `LIF`, and a network of them trains
faster and usually just as well. `HH` is in the library for three other
reasons:

- **Neuroscience use.** Simple models have no ion channels, so questions
  like "what happens to firing if the sodium conductance drops" cannot be
  asked of them. In `HH` the conductances and reversal potentials (`gNa`,
  `gK`, `gL`, `ENa`, `EK`, `EL`, `C`) are ordinary `Params`, so they can be
  made learnable and fitted to a recorded voltage trace by gradient descent
  on GPU, in batches.
- **A test of the declarative API.** `HH` has four coupled states, stiff
  dynamics that need `substeps`, rate functions with removable
  singularities, and no reset rule. If that fits into one `_step` without
  special cases in the framework, simpler neurons certainly do. `LIF` alone
  would not have shown where the abstraction breaks.
- **A heavy case for the compiler.** One `HH` step is dozens of elementwise
  operations against two or three for `LIF`, so it is the neuron on which
  compile time and block-wise compilation actually matter.

The ladder is there on purpose: `LIF` -> `ALIF` / `Izhikevich` / `AdEx` ->
`TwoCompartment` / `MCN` -> `HH`. Take the simplest one that reproduces the
behaviour you need.

## Docs

- [Execution modes: hidden vs explicit](docs/execution-modes.md)
- [Resets](docs/resets.md)
- [Constraints](docs/constraints.md)
- [Sequence scans](docs/sequence-scan.md)
- [Sequential networks](docs/sequential.md)
- [Publishing to PyPI](docs/publishing.md)

## Benchmarks

Measured on `NVIDIA GeForce RTX 3050 Laptop GPU 4G` (single consumer
laptop GPU, best-of steady-state numbers — one data point, not evidence).
Crematorium rows use `validate=False` (snnTorch/Norse have no equivalent
toggle). Tables below are LIF, T=1000, B=32, F=1024:

- Sequence mode uses ~30% less memory than the snnTorch/Norse equivalents
  here (254 vs ~378 MiB) — relevant on 4-8GB laptop GPUs.

| library         | mode          | compiled | ms      | steps/s | peak MiB | vs crematorium seq eager |
| --------------- | ------------- | -------- | ------- | ------- | -------- | ------------------------ |
| crematorium LIF | seq hidden    | eager    | 39.918  | 25,051  | 254.6    | 1.00x                    |
| crematorium LIF | seq hidden    | compile  | 3.451   | 289,810 | 252.5    | 0.09x                    |
| crematorium LIF | seq explicit  | eager    | 41.180  | 24,284  | 254.8    | 1.03x                    |
| crematorium LIF | seq explicit  | compile  | 3.420   | 292,401 | 252.4    | 0.09x                    |
| crematorium LIF | step hidden   | eager    | 45.254  | 22,098  | 126.8    | 1.13x                    |
| crematorium LIF | step hidden   | compile  | 38.433  | 26,020  | 126.5    | 0.96x                    |
| crematorium LIF | step explicit | eager    | 41.608  | 24,034  | 127.0    | 1.04x                    |
| crematorium LIF | step explicit | compile  | 36.418  | 27,459  | 126.8    | 0.91x                    |
| snntorch        | seq           | eager    | 101.685 | 9,834   | 377.5    | 2.55x                    |
| snntorch        | seq           | compile  | 39.432  | 25,360  | 378.0    | 0.99x                    |
| norse           | seq           | eager    | 100.005 | 9,999   | 378.3    | 2.51x                    |
| norse           | seq           | compile  | 4.332   | 230,829 | 376.6    | 0.11x                    |
| norse           | step          | eager    | 99.913  | 10,009  | 128.0    | 2.50x                    |
| norse           | step          | compile  | 37.215  | 26,871  | 127.3    | 0.93x                    |

Notes on reading this: the compiled scan fuses the unrolled T-step graph
into one call, which is where the speedup over the per-step loop comes
from (per-step Python dispatch dominates, so compiling the loop alone
barely moves it: 38.4 vs 45.3 ms). Sequence mode holds the full
`(T, B, F)` spike stack (~254 MiB here vs ~378 MiB); step-mode memory is
comparable across all three (~127 MiB). Compiled timings vary run-to-run
on laptop GPUs (typical single runs read ~3.3-3.8 ms here).

> **Ratio convention**: `bench_all_vs.py` prints `framework_time /
crematorium_seq_eager_time` as the trailing `(N.Nx)` factor. Below 1.0
> means faster than the first measured row (`seq hidden eager`).

Multilayer network (`Linear(512,512) -> LIF x4 -> Linear(512,10) -> LIF`,
T=1000, B=32, F=512):

| library                | mode      | compiled | ms      | steps/s | peak MiB | vs crematorium seq eager |
| ---------------------- | --------- | -------- | ------- | ------- | -------- | ------------------------ |
| crematorium Sequential | seq       | eager    | 217.549 | 4,597   | 74.4     | 1.00x                    |
| crematorium Sequential | seq       | compile  | 22.759  | 43,938  | 79.5     | 0.10x                    |
| crematorium Sequential | step      | eager    | 229.107 | 4,365   | 73.7     | 1.05x                    |
| snntorch               | step loop | eager    | 575.159 | 1,739   | 76.2     | 2.64x                    |
| snntorch               | step loop | compile  | 99.565  | 10,044  | 77.2     | 0.46x                    |
| norse                  | seq       | eager    | 514.664 | 1,943   | 263.2    | 2.37x                    |
| norse                  | seq       | compile  | 25.099  | 39,842  | 260.1    | 0.12x                    |

snnTorch has no sequence module, so it runs the canonical per-step loop
with explicit membrane state (the `step loop` rows); `torch.compile`
stalls on that Python loop, so the eager loop is the comparable row.

### Training (forward + backward)

The tables above time inference under `no_grad`. This one times BPTT:
`Linear(F,F) -> LIF` x2 `-> Linear(F,10) -> LIF`, loss = mean output spike
rate, learnable `beta`/`threshold` where the library supports it. Eager mode
only, `NVIDIA GeForce RTX 3060` under Windows, re-measured 2026-12-08 with
the GPU shared with other jobs, so absolute times are noisy and only the
ratios inside one column mean anything (one data point, not evidence; no
Triton on Windows, so neither crematorium's nor SpikingJelly's
compiled/kernel paths are measured here).

| library                       | T=500, B=32, F=512 ms | T=1000, B=32, F=512 ms | T=500, B=64, F=2048 ms | peak MiB (F=2048) |
| ----------------------------- | --------------------- | ---------------------- | ---------------------- | ----------------- |
| crematorium, learnable params | 678                   | 1868                   | 1368                   | 2051              |
| crematorium, fixed params     | 418                   | 1064                   | 855                    | 1301              |
| spikingjelly 2.0 multi-step   | 838                   | 2481                   | 1507                   | 2300              |
| snntorch per-step loop        | 1596                  | 4362                   | 2432                   | 2365              |
| norse                         | 1317                  | 6259                   | 8184                   | 2868              |

How to read it:

- snnTorch trains `beta`/`threshold` too, so its like-for-like row is
  `crematorium, learnable params`: 1.8-2.4x faster per training step, with
  ~13% less peak memory. The 2.8-4.1x you get by dividing snnTorch by the
  `fixed params` row compares different workloads; don't quote it.
- SpikingJelly's and Norse's rows train weights only (their LIF parameters
  are fixed), so their like-for-like row is `crematorium, fixed params`:
  1.8-2.3x faster than SpikingJelly eager.
- Learnable neuron parameters still cost +60-75% in eager BPTT.

```bash
uv run --group bench python benchmarks/bench_training.py --steps 500
```

### Before / after the scan rewrite

Same GPU and day, crematorium `8b05e67` (before `adde15f`) against current
master, eager BPTT, B=32, F=512, forward and backward timed separately.

Single `LIF` layer, fixed params, backward pass only:

| T    | before ms | after ms | speedup |
| ---- | --------- | -------- | ------- |
| 250  | 123       | 56       | 2.2x    |
| 500  | 422       | 107      | 3.9x    |
| 1000 | 2036      | 231      | 8.8x    |
| 2000 | 8076      | 522      | 15x     |
| 4000 | 32270     | 467      | 69x     |

The old scan wrote every step into a preallocated buffer while autograd was
recording, which made backward quadratic in T (4x time per doubling above).
Stacking the steps once makes it linear. Peak memory for the single layer
dropped 20% (fixed params) to 29% (learnable).

The three-layer network from the training table gains less, because the
`Linear` layers dominate and the old `Sequential` did not hit the quadratic
path: backward is 1.3-1.9x faster with fixed params and 1.1-2.3x with
learnable ones (whole step 1.2-2.2x), and peak memory went **up** by 45-60%
in this configuration. That is a regression to fix, not a result.

Compile time: `fast_sequence_()` on a `LIF` with T=10,000 takes ~17 s for
the first call on CPU (16-step blocks), against ~214 s for the fully
unrolled graph at T=1,000. Compile timings for `HH` were not re-measured.

Raw numbers: `benchmarks/results/bench_bptt_before_after_cuda_20261208.csv`.

Reproduce either inference table:

```bash
uv run --group bench python benchmarks/bench_all_vs.py --steps 1000
uv run --group bench python benchmarks/bench_multilayer_sequential_vs_all.py --steps 1000
```

Results print to the console and land as CSVs under `benchmarks/results/`.

## Development

```bash
uv run pytest            # run the test suite
uv run pyright src       # type-check (src/ only; tests/benchmarks excluded)
uv run ruff check        # lint (rules: E, F, B, RUF; see pyproject.toml)
```

- Tests: pytest. Type-checking: pyright covers `src/` only (the declarative
  `Param()` is `Any`-typed by design, so the tests/benchmarks surface
  produces ~300 noise diagnostics; see the `exclude` in `[tool.pyright]`).
- Formatting: `ruff format` (run `uv run ruff format .` before committing).
