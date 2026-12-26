"""Operation-mode mixin for engines that return a set of plans."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import IO, Any
from warnings import warn

from unified_planning.engines.engine import Engine
from unified_planning.engines.results import (
    LogMessage,
    PlanGenerationResultStatus,
    Result,
)
from unified_planning.exceptions import UPUsageError
from unified_planning.model import AbstractProblem
from unified_planning.plans import Plan


@dataclass
class PlanSetGenerationResult(Result):
    """Class that represents the result of a `get_plan_set` call."""

    status: PlanGenerationResultStatus
    plans: list[Plan]
    engine_name: str
    metrics: dict[str, str] | None = field(default=None)
    log_messages: list[LogMessage] | None = field(default=None)
    complete: bool | None = field(default=None)
    """`True` if the set contains every plan within the quality bound."""

    def is_definitive_result(self, *args) -> bool:
        return self.status != PlanGenerationResultStatus.INTERMEDIATE


def _check_support(engine: Engine, problem: AbstractProblem) -> None:
    """As unified_planning's planner mixins check a problem before solving."""
    if engine.skip_checks or engine.supports(problem.kind):
        return
    msg = f"We cannot establish whether {engine.name} can solve this problem!"
    if engine.error_on_failed_checks:
        raise UPUsageError(msg)
    warn(msg, stacklevel=3)


class PlanSetPlannerMixin(ABC):
    """
    Base class that must be extended by an
    :class:`~unified_planning.engines.Engine` that is also a `PlanSetPlanner`.
    """

    @staticmethod
    def is_plan_set_planner() -> bool:
        return True

    # The signature mirrors the operation modes of unified_planning.engines.
    def get_plan_set(  # noqa: PLR0917
        self,
        problem: AbstractProblem,
        k: int | None,
        quality_bound: float | None = None,
        diversity: Any = None,
        timeout: float | None = None,
        output_stream: IO[str] | None = None,
        on_plan: Callable[[Plan], None] | None = None,
    ) -> PlanSetGenerationResult:
        """
        This method takes an `AbstractProblem` and returns a set of plans for it.

        :param problem: is the `AbstractProblem` to solve.
        :param k: is the number of plans requested; `None` means as many as possible.
        :param quality_bound: plans may cost up to `quality_bound` times the cost
            of an optimal plan; defaults to `None` (no bound). On an
            oversubscription problem the reference is a cheapest plan for all the
            goals with a utility, and the bound may be below 1: a budget.
        :param diversity: is an opaque, JSON-like description of the diversity
            requested, interpreted by the planner; defaults to `None`.
        :param timeout: is the time in seconds that the planner has at max;
            defaults to `None`.
        :param output_stream: is a stream of strings where the planner writes its
            output while it is solving the problem; defaults to `None`.
        :param on_plan: is a function called by the planner with every plan as soon
            as it is found; defaults to `None`.
        :return: the `PlanSetGenerationResult` created by the planner.
        """
        assert isinstance(self, Engine)  # noqa: S101 as in unified_planning mixins
        _check_support(self, problem)
        if k is not None and k < 1:
            raise UPUsageError("The number of plans must be positive!")
        if quality_bound is not None and not (
            quality_bound >= 1
            or (quality_bound > 0 and "OVERSUBSCRIPTION" in problem.kind.features)
        ):
            raise UPUsageError("The quality bound must be at least 1!")
        return self._get_plan_set(
            problem, k, quality_bound, diversity, timeout, output_stream, on_plan
        )

    @abstractmethod
    def _get_plan_set(  # noqa: PLR0917
        self,
        problem: AbstractProblem,
        k: int | None,
        quality_bound: float | None,
        diversity: Any,
        timeout: float | None,
        output_stream: IO[str] | None,
        on_plan: Callable[[Plan], None] | None,
    ) -> PlanSetGenerationResult:
        """Method called by the PlanSetPlannerMixin.get_plan_set method."""
        raise NotImplementedError
