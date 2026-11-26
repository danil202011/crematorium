from __future__ import annotations

from typing import Any, Callable, ClassVar, Optional

import torch

from ..specs import (
    InputSpec,
    InputTensor,
    Spec,
    StateSpec,
    StepOutput,
    Tensor,
)
from .states import StateMixin
from .validation import (
    check_hidden_input_shape,
    check_input_dtypes,
    check_step_output,
    is_validating,
)

# The per-timestep forward path and loop conveniences. Depends on StateMixin
# (shapes, alloc, stores, canonicalization); callers depend on this mixin
# for _cr_fwd_explicit instead of redeclaring it as a stub.


_SAFE_EXP_MAX_ARGS: dict[tuple[torch.dtype, torch.device], Tensor] = {}


def _safe_exp_max_arg(dtype: torch.dtype, device: torch.device) -> Tensor:
    """Return the finite-exp bound without recreating a device scalar per step."""
    if torch.compiler.is_compiling():
        # Keep the scalar inside the graph so Dynamo can fold it.
        bound = torch.tensor(torch.finfo(dtype).max, dtype=dtype, device=device)
        return torch.log(bound) - 1

    key = (dtype, device)
    max_arg = _SAFE_EXP_MAX_ARGS.get(key)
    if max_arg is None:
        bound = torch.tensor(torch.finfo(dtype).max, dtype=dtype, device=device)
        max_arg = torch.log(bound) - 1
        _SAFE_EXP_MAX_ARGS[key] = max_arg
    return max_arg


class ForwardMixin(StateMixin):
    init_hidden: bool
    size: Optional[int]
    _cr_allocated: bool
    _cr_input_names: ClassVar[tuple[str, ...]]
    _cr_state_names: ClassVar[tuple[str, ...]]
    _cr_output_names: ClassVar[tuple[str, ...]]
    _validate_override: Optional[bool]
    _cr_state_specs: ClassVar[tuple[StateSpec, ...]]
    _cr_input_specs: ClassVar[tuple[InputSpec, ...]]
    _cr_spec_entries: ClassVar[tuple[tuple[str, Spec], ...]]
    _buffers: dict[str, Optional[Tensor]]
    _cr_hook_post_steps: ClassVar[tuple[Callable[..., Any], ...]]
    _cr_hook_post_params: ClassVar[tuple[bool, ...]]
    _cr_step_kwonly: ClassVar[tuple[str, ...]]
    _cr_par_names: tuple[str, ...]
    _cr_par_exact: bool
    _cr_resolve_params: Callable[[], Any]

    @staticmethod
    def safe_exp(t: Tensor) -> Tensor:
        """
        Exponential that stays finite for any input.

        The argument is clamped below ``log(finfo(dtype).max)`` (with a small
        margin so the result can't round up to ``inf``), so neither the output
        nor its gradient ever overflows for any dtype. Matches ``exp`` wherever
        the plain exponential is safely below the dtype maximum.
        """
        max_arg = _safe_exp_max_arg(t.dtype, t.device)
        return torch.clamp(t, max=max_arg).exp()

    def _cr_hidden_step(self, inputs: tuple[Tensor, ...]) -> StepOutput:
        """
        One hidden-mode step: run the pure explicit step on the current hidden
        buffers, then store the results back into the buffers.
        """
        state = tuple(getattr(self, name) for name in self._cr_state_names)

        out = self._cr_forward_explicit(inputs, state)

        self._cr_store_hidden_outputs(out)
        return out

    def _cr_forward_hidden(self, inputs: tuple[Tensor, ...]) -> Tensor | StepOutput:
        if not self._cr_allocated:
            self._cr_alloc_hidden(inputs)
        elif is_validating(self):
            check_hidden_input_shape(self, inputs)

        out = self._cr_hidden_step(inputs)

        n_outputs = len(self._cr_output_names)

        if n_outputs == 1:
            return out[0]

        return out[:n_outputs]

    def _cr_post_step(self, out: StepOutput, params: Any = None) -> StepOutput:
        """
        Driver applied to the raw output of ``_step`` before it is returned
        or stored.

        Runs the frozen ``_cr_hook_post__*`` chain (child-first, collected
        once per class in ``CrModule.__init_subclass__``); empty for plain
        modules, so this is a single tuple iteration with no per-call
        ``super()``/``getattr`` resolution and nothing for Dynamo to choke
        on. Domain mixins (e.g. ``ResetMixin``) contribute bare transforms.
        The output is re-validated after the chain when validation is on,
        so a bad hook returning the wrong type or arity fails loudly in
        validated mode.
        """
        if not self._cr_hook_post_steps:
            return out
        # A hook declaring a third parameter also receives the mapping
        # resolved for this step/scan (flags frozen per class next to the
        # chain), so it never re-resolves parameters per timestep.
        for fn, wants_params in zip(
            self._cr_hook_post_steps, self._cr_hook_post_params, strict=True
        ):
            out = fn(self, out, params) if wants_params else fn(self, out)
        if is_validating(self):
            check_step_output(self, out)
        return out

    def _cr_forward_explicit(
        self,
        inputs: tuple[Tensor, ...],
        state: tuple[Tensor, ...],
        params: Any = None,
    ) -> StepOutput:
        # Structural checks are O(1) against step math that is O(B*F), so
        # they stay on even when validation is off: a wrong input/state arity
        # or a non-tuple _step return must fail loudly instead of handing the
        # caller silently garbled output in fast mode. Only the per-tensor
        # dtype checks (and the shape checks in the hidden paths) honor the
        # validate flag.
        self._cr_check_explicit_inputs(inputs, state)
        return self._cr_forward_core(inputs, state, params)

    def _cr_check_explicit_inputs(
        self,
        inputs: tuple[Tensor, ...],
        state: tuple[Tensor, ...],
    ) -> None:
        """Input/state arity (always) and input dtypes (when validating)."""
        expected_inputs = len(self._cr_input_names)

        if len(inputs) != expected_inputs:
            raise ValueError(
                f"{type(self).__name__} expects {expected_inputs} input "
                f"tensors, got {len(inputs)}"
            )

        expected_state = len(self._cr_state_names)
        if len(state) != expected_state:
            raise ValueError(
                f"{type(self).__name__} expects {expected_state} state "
                f"tensors, got {len(state)}"
            )

        if is_validating(self):
            check_input_dtypes(self, inputs)

    def _cr_forward_core(
        self,
        inputs: tuple[Tensor, ...],
        state: tuple[Tensor, ...],
        params: Any = None,
    ) -> StepOutput:
        """
        One explicit step after the input checks: ``_step``, the output
        contract check and the post-step chain. Sequence scans call this per
        timestep after checking the inputs once for the whole sequence; the
        step output arity check keeps the threaded state arity valid.

        ``params`` is the mapping from ``_cr_resolve_params``. A scan
        resolves it once and passes it to every timestep; when it is omitted
        (single-step entry points) it is resolved here.
        """
        if self._cr_par_names:
            if params is None:
                params = self._cr_resolve_params()
            kwonly = self._cr_step_kwonly
            if not kwonly:
                out = self._step(*inputs, *state)
            elif self._cr_par_exact:
                out = self._step(*inputs, *state, **params)
            else:
                out = self._step(
                    *inputs, *state, **{name: params[name] for name in kwonly}
                )
        else:
            out = self._step(*inputs, *state)

        # Runtime contract check: a user-authored _step may return a
        # non-tuple despite the annotation, so this is reachable in fast
        # mode too and must not be gated on the validate flag.
        check_step_output(self, out)

        return self._cr_post_step(out, params)

    def forward(
        self,
        inputs: InputTensor,
        *state: Tensor,
    ) -> Tensor | StepOutput:
        inputs = self._cr_canonicalize_inputs(inputs)

        if self.init_hidden:
            if state:
                raise ValueError(
                    f"{type(self).__name__} is in init_hidden=True mode; "
                    f"do not pass state explicitly"
                )

            return self._cr_forward_hidden(inputs)

        return self._cr_forward_explicit(inputs, tuple(state))

    def step_state(
        self,
        inputs: InputTensor,
        state: tuple[Tensor, ...],
    ) -> tuple[Tensor | StepOutput, tuple[Tensor, ...]]:
        """
        Explicit step with tuple state.

        Returns:
            (output(s), next_state)
        """
        if self.init_hidden:
            raise ValueError(
                f"{type(self).__name__}.step_state requires init_hidden=False"
            )

        out = self.forward(inputs, *state)
        assert isinstance(out, tuple)

        n_outputs = len(self._cr_output_names)

        if n_outputs == 1:
            return out[0], out[n_outputs:]

        return out[:n_outputs], out[n_outputs:]

    def step(
        self,
        inputs: InputTensor,
        state: tuple[Tensor, ...],
    ) -> tuple[Tensor | StepOutput, tuple[Tensor, ...]]:
        """
        Alias of step_state.
        """
        return self.step_state(inputs, state)

    def _step(self, x: Tensor, *state: Tensor) -> StepOutput:
        raise NotImplementedError(f"{type(self).__name__} must implement _step()")
