from crematorium import CrModule, StepOutput, Tensor, clamp_unit_interval
from crematorium.util.fused import mul_add


class LI(CrModule):
    """
    Leaky integrator: a non-spiking readout neuron.

    It low-pass filters its input and returns the membrane potential itself,
    so a network can end in real-valued outputs (logits, regression targets)
    instead of spikes. There is no threshold and no reset.

    Math:
        mem = beta * mem + x
        out = mem
    """

    class Params:
        beta = CrModule.Param(
            default=0.9,
            constraint=clamp_unit_interval,
        )

    class Specs:
        out = CrModule.OutputSpec()
        mem = CrModule.StateSpec()

    def _step(self, x: Tensor, mem: Tensor, *, beta: Tensor) -> StepOutput:
        mem = mul_add(beta, mem, x)

        return mem, mem
