from __future__ import annotations

import inspect
from typing import Any, ClassVar

from ..specs import Constraint, ParamSpec, Tensor


class ParamMixin:
    """Declared learnable/fixed parameters and the constrained accessor."""

    _cr_param_specs: ClassVar[dict[str, ParamSpec]] = {}
    _cr_param_annotations: ClassVar[dict[str, Any]] = {}
    _cr_constraints: tuple[Constraint, ...]
    _cr_param_constraint_map: dict[str, Constraint | None]

    # Keyword-only ``_step`` parameters, frozen per class in
    # ``CrModule.__init_subclass__``: the framework injects the constrained
    # Param (or the Constant) of the same name.
    _cr_step_kwonly: ClassVar[tuple[str, ...]] = ()
    # Extra names other mixins need resolved alongside (e.g. reset targets).
    _cr_par_requested: tuple[str, ...] = ()
    # Union of the two, in resolution order; set at the end of __init__.
    _cr_par_names: tuple[str, ...] = ()
    # True when the resolved mapping is exactly the ``_step`` kwargs.
    _cr_par_exact: bool = True

    def _cr_par_request(self, *names: str) -> None:
        """Ask for ``names`` to be part of the resolved parameter mapping."""
        self._cr_par_requested = tuple(dict.fromkeys((*self._cr_par_requested, *names)))
        self._cr_par_freeze()

    def _cr_par_freeze(self) -> None:
        kwonly = self._cr_step_kwonly
        self._cr_par_names = tuple(dict.fromkeys((*kwonly, *self._cr_par_requested)))
        self._cr_par_exact = len(self._cr_par_names) == len(kwonly)

    def _cr_resolve_params(self) -> Any:
        """
        Resolve every injected value once: constrained Params and Constants
        named by ``_step``'s keyword-only parameters, plus anything requested
        through ``_cr_par_request``.

        Sequence scans call this once per scan (once per compiled block), so
        a learnable parameter's constraint runs once instead of once per
        timestep; the per-step entry points call it per step.
        """
        constraints = self._cr_param_constraint_map
        out: dict[str, Any] = {}
        for name in self._cr_par_names:
            value = getattr(self, name)
            constraint = constraints.get(name)
            out[name] = value if constraint is None else constraint(value)
        return out

    @classmethod
    def _cr_extra_init_params(cls) -> list[inspect.Parameter]:
        """
        Domain bases can extend the generated constructor signature.
        """
        return []

    def constrain(self, name: str) -> Tensor:
        """
        Return a single constrained parameter by ``Params`` name.

        One dict lookup plus one attribute lookup plus one constraint call;
        only the requested parameter is resolved, so ``_step`` bodies pay
        for what they use and never need positional placeholders for
        params consumed elsewhere (e.g. by declarative resets). Prefer
        this in ``_step``.
        """
        try:
            constraint = self._cr_param_constraint_map[name]
        except KeyError:
            raise KeyError(
                f"unknown Param {name!r}; valid: {sorted(self._cr_param_specs)}"
            ) from None
        value = getattr(self, name)
        return value if constraint is None else constraint(value)

    # NOTE: `constrained()` (tuple in Params declaration order) was removed.
    # It was fully dependent on declaration order: inserting a Param silently
    # shifted every positional unpacking downstream of it, and callers that
    # skipped reset-only params needed silent `_` placeholders that shifted
    # too. Use `constrain(name)` per parameter, or `constrained_dict()` for
    # the whole mapping.
    # def constrained(self) -> tuple[Tensor, ...]:
    #     return self._cr_constrained_fn()

    def constrained_dict(self) -> dict[str, Tensor]:
        """
        Constrained parameters keyed by Params declaration name.

        Same values as ``constrain(name)`` per name, so inserting a Param
        cannot silently shift values into the wrong variable. Prefer
        ``constrain(name)`` in ``_step`` — this builds the whole mapping
        every call.
        """
        return {name: self.constrain(name) for name in self._cr_param_specs}
