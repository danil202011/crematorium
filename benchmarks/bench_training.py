"""Training benchmark: forward + backward (BPTT) through an MLP-SNN.

The other benchmarks time inference under ``no_grad``. This one times what
SNN libraries are actually used for: one optimization step's forward and
backward pass through time, with learnable neuron parameters.

Run from the repo root:

    uv run --group bench python benchmarks/bench_training.py [--steps 500]

Network (same for every library):

    Linear(F, F) -> LIF -> ... (x hidden) ... -> Linear(F, out) -> LIF

Loss is the mean of the output spike train. Every library uses its default
surrogate gradient, so this measures framework overhead, not identical
arithmetic.

Rows:
    crematorium     Sequential.forward_sequence, eager and fast_sequence_()
    spikingjelly    multi-step LIFNode (2.x picks its kernel backend itself)
    snntorch        canonical per-step loop
    norse           SequentialState

A library that is not installed is skipped. Results print to the console and
land in benchmarks/results/bench_train_*.csv.
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

BETA = 0.9


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--features", type=int, default=512)
    p.add_argument("--hidden", type=int, default=2, help="hidden Linear+LIF blocks")
    p.add_argument("--out", type=int, default=10)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--no-compile", action="store_true", help="skip torch.compile'd rows"
    )
    p.add_argument(
        "--outdir", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    return p.parse_args()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def timeit(fn, device: torch.device, warmup: int, reps: int):
    """Return (first-call seconds, best steady-state seconds, peak MiB)."""
    _sync(device)
    start = time.perf_counter()
    fn()
    _sync(device)
    first = time.perf_counter() - start

    for _ in range(max(0, warmup - 1)):
        fn()
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best = float("inf")
    for _ in range(reps):
        _sync(device)
        start = time.perf_counter()
        fn()
        _sync(device)
        best = min(best, time.perf_counter() - start)

    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
    return first, best, peak


def _train_step(params, forward):
    params = [p for p in params if p.requires_grad]

    def run():
        for p in params:
            p.grad = None
        loss = forward().mean()
        loss.backward()
        return loss

    return run


def _dims(args) -> list[tuple[int, int]]:
    f = args.features
    return [(f, f)] * args.hidden + [(f, args.out)]


# crematorium


def crematorium_run(x, device, args, compiled: bool, learnable: bool):
    from crematorium.nn import Sequential
    from crematorium.snn import LIF

    layers: list[nn.Module] = []
    for i, o in _dims(args):
        layers += [
            nn.Linear(i, o),
            LIF(beta=BETA, learnable_beta=learnable, learnable_threshold=learnable),
        ]
    net = Sequential(*layers, validate=False).to(device)
    if compiled:
        net.fast_sequence_()

    return _train_step(net.parameters(), lambda: net.forward_sequence(x)[0])


# SpikingJelly


def spikingjelly_run(x, device, args):
    from spikingjelly.activation_based import functional, layer, neuron

    tau = 1.0 / (1.0 - BETA)
    layers: list[nn.Module] = []
    for i, o in _dims(args):
        layers += [
            layer.Linear(i, o),
            neuron.LIFNode(tau=tau, detach_reset=False),
        ]
    net = nn.Sequential(*layers).to(device)
    functional.set_step_mode(net, "m")

    def forward():
        functional.reset_net(net)
        return net(x)

    return _train_step(net.parameters(), forward)


# snnTorch


def snntorch_run(x, device, args, compiled: bool):
    import snntorch as snn

    lins = nn.ModuleList(nn.Linear(i, o) for i, o in _dims(args)).to(device)
    lifs = nn.ModuleList(
        snn.Leaky(beta=BETA, learn_beta=True, learn_threshold=True) for _ in _dims(args)
    ).to(device)

    def step(x_t, mems):
        cur = x_t
        nxt = []
        for lin, lif, mem in zip(lins, lifs, mems, strict=True):
            cur, mem = lif(lin(cur), mem)
            nxt.append(mem)
        return cur, tuple(nxt)

    cell = torch.compile(step) if compiled else step
    steps, batch = x.shape[0], x.shape[1]

    def forward():
        mems = tuple(torch.zeros(batch, o, device=device) for _, o in _dims(args))
        spks = []
        for t in range(steps):
            spk, mems = cell(x[t], mems)
            spks.append(spk)
        return torch.stack(spks)

    return _train_step([*lins.parameters(), *lifs.parameters()], forward)


# Norse


def norse_run(x, device, args, compiled: bool):
    import norse.torch as nt

    layers: list[nn.Module] = []
    for i, o in _dims(args):
        layers += [nn.Linear(i, o), nt.LIF()]
    net = nt.SequentialState(*layers).to(device)
    call = torch.compile(net) if compiled else net

    return _train_step(net.parameters(), lambda: call(x)[0])


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    x = torch.randn(args.steps, args.batch, args.features, device=device)

    rows = [
        ("crematorium", "eager", lambda: crematorium_run(x, device, args, False, True)),
        (
            "crematorium",
            "eager fixed-params",
            lambda: crematorium_run(x, device, args, False, False),
        ),
        ("spikingjelly", "multi-step", lambda: spikingjelly_run(x, device, args)),
        ("snntorch", "eager loop", lambda: snntorch_run(x, device, args, False)),
        ("norse", "eager", lambda: norse_run(x, device, args, False)),
    ]
    if not args.no_compile:
        rows += [
            (
                "crematorium",
                "compiled",
                lambda: crematorium_run(x, device, args, True, True),
            ),
            ("snntorch", "compiled loop", lambda: snntorch_run(x, device, args, True)),
            ("norse", "compiled", lambda: norse_run(x, device, args, True)),
        ]

    print(
        f"device={device} torch={torch.__version__} steps={args.steps} "
        f"batch={args.batch} features={args.features} hidden={args.hidden}"
    )
    print(
        f"{'library':<14}{'variant':<20}{'first call s':>13}{'ms/iter':>11}"
        f"{'steps/s':>12}{'peak MiB':>10}{'vs first':>10}"
    )

    results = []
    base = None
    for name, variant, make in rows:
        torch._dynamo.reset()
        try:
            first, best, peak = timeit(make(), device, args.warmup, args.reps)
        except ImportError:
            print(f"{name:<14}{variant:<20}   not installed")
            continue
        except Exception as exc:  # a broken row must not hide the others
            print(f"{name:<14}{variant:<20}   ERROR {type(exc).__name__}: {exc}"[:160])
            continue
        if base is None:
            base = best
        print(
            f"{name:<14}{variant:<20}{first:>13.2f}{best * 1e3:>11.2f}"
            f"{args.steps / best:>12,.0f}{peak:>10.1f}{best / base:>9.2f}x"
        )
        results.append((name, variant, first, best * 1e3, args.steps / best, peak))

    args.outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    path = args.outdir / (
        f"bench_train_s{args.steps}_b{args.batch}_f{args.features}"
        f"_h{args.hidden}_{device.type}_{stamp}.csv"
    )
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["name", "variant", "first_call_s", "ms_per_iter", "steps_per_sec", "mib"]
        )
        w.writerows(results)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
