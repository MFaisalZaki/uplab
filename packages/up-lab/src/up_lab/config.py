"""Experiment configuration: the pydantic models behind ``experiment.yaml``."""

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from unified_planning.exceptions import UPException


class UPLabError(UPException):
    """Raised for invalid configurations and failed experiment steps."""


Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")]

MIN_PYTHON = (3, 13)
"""The oldest Python up-lab and its worker run on."""


def _supported_python(value: str | None) -> str | None:
    """A planner's or stage's ``python``: a version such as ``3.13`` (or a
    ``uv`` request such as ``>=3.13``); plain versions below 3.13 are refused,
    because the worker installed into the environment needs 3.13."""
    major, _, rest = (value or "").partition(".")
    minor = rest.partition(".")[0]
    if major.isdigit() and minor.isdigit() and (int(major), int(minor)) < MIN_PYTHON:
        minimum = ".".join(map(str, MIN_PYTHON))
        raise ValueError(f"python {value} is too old: up-lab needs {minimum}+")
    return value


Python = Annotated[str | None, AfterValidator(_supported_python)]
"""An environment's interpreter; ``None`` lets up-lab pick 3.13 or newer."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OversubscriptionConfig(_Model):
    """The goals of every task become optional, goal number ``i`` (from 0) being
    worth ``first + i * step``."""

    first: int = Field(default=1, ge=1)
    step: int = Field(default=0, ge=0)


class BenchmarkConfig(_Model):
    """A benchmark source: git URL or local path, optionally pinned."""

    name: Name
    source: str
    rev: str | None = None
    subdir: str | None = None
    layout: str = "auto"
    manifest: str | None = None
    include: list[str] = []
    exclude: list[str] = []
    max_per_domain: int | None = Field(default=None, ge=1)
    attributes: dict[str, dict[str, Any]] = {}
    """Task attributes by ``fnmatch`` pattern on ``<domain>/<problem>``."""
    oversubscription: OversubscriptionConfig | None = None


class PlannerConfig(_Model):
    """Pip requirement(s) installed into the planner's own environment."""

    name: Name
    source: list[str] = Field(min_length=1)
    python: Python = None

    @field_validator("source", mode="before")
    @classmethod
    def _single_source(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value


class StepConfig(_Model):
    """One UP engine of a pipeline."""

    engine: str
    params: dict[str, Any] = {}
    compilation_kind: str | None = None


class VariantConfig(_Model):
    """A planner with a pipeline of engines and their parameters."""

    name: Name
    planner: str
    pipeline: list[StepConfig] = Field(min_length=1)
    compile_only: bool = False

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, data: Any) -> Any:
        if isinstance(data, dict) and "engine" in data:
            if "pipeline" in data:
                raise ValueError("give either 'pipeline' or 'engine', not both")
            data = dict(data)
            step = {"engine": data.pop("engine"), "params": data.pop("params", {})}
            data["pipeline"] = [step]
        return data


class RequestConfig(_Model):
    """What is asked of the planner."""

    name: Name
    mode: Literal["oneshot", "anytime", "planset"] = "oneshot"
    k: int | None = Field(default=1, ge=1)
    quality_bound: float | None = None
    diversity: Any = None


class LimitsConfig(_Model):
    """Per-run limits: seconds, megabytes, cores."""

    time: int = Field(default=300, gt=0)
    memory_mb: int = Field(default=4096, gt=0)
    cores: int = Field(default=1, gt=0)


class SlurmConfig(_Model):
    """Options of the Slurm submitter (minutes for ``controller_time``, seconds
    for ``poll_interval`` and ``time_headroom``)."""

    partition: str | None = None
    qos: str | None = None
    account: str | None = None
    array_parallelism: int = Field(default=100, ge=1)
    max_array_size: int | None = Field(default=None, ge=1)
    max_queued: int | None = Field(default=None, ge=1)
    max_submissions: int = Field(default=2, ge=1)
    poll_interval: int = Field(default=60, ge=1)
    controller_time: int = Field(default=1440, ge=1)
    time_headroom: int = Field(default=600, ge=0)
    memory_headroom_mb: int = Field(default=1024, ge=0)
    sbatch_args: list[str] = []
    """Any other sbatch options, e.g. ``["--constraint=avx2"]``."""


class ExecutorConfig(_Model):
    """How runs are executed."""

    kind: Literal["local", "slurm"] = "local"
    workers: int = Field(default=4, ge=1)
    slurm: SlurmConfig = SlurmConfig()


class AnalysisConfig(_Model):
    """An analysis plugin name or a path to a ``CONSTRUCT`` query."""

    name: str
    options: dict[str, Any] = {}


BEHAVIOUR_SPACES = (
    "behaviour-spaces @ git+https://github.com/MFaisalZaki/"
    "BehaviourSpaces4DiversityPlanning.git@d26f90ad6ab61d3f16d0075a2e4e75544aced3b2"
)
BUILTIN_STAGES: dict[str, dict[str, Any]] = {
    "behaviour-spaces": {
        "function": "up_lab_worker.stage.behaviour_spaces:score",
        "environment": [BEHAVIOUR_SPACES],
        "python": "3.13",  # Behaviour Spaces supports Python 3.10 to 3.13
    },
}
"""Stages up-lab provides: what a stage of that name defaults to."""
PLAN, VALIDATE = "plan", "validate"


class ValidationConfig(_Model):
    """The built-in ``validate`` stage: its Slurm limits."""

    limits: LimitsConfig = LimitsConfig(time=1800)


class StageConfig(_Model):
    """A stage: a Python function run on every run, or group of runs."""

    name: Name
    function: str | None = Field(default=None, pattern=r"^[\w.]+:[\w.]+$")
    """``module:function``; defaults to the built-in stage of this name."""
    over: Literal["run", "group"] = "run"
    """``group``: the runs of every variant on one task, request and seed."""
    after: list[str] = [VALIDATE]
    """Stages whose output it needs: ``plan``, ``validate`` or stages above it."""
    environment: list[str] | None = None
    """Requirements of the stage's own environment (up-lab's when empty)."""
    python: Python = None
    limits: LimitsConfig = LimitsConfig(time=1800)
    options: dict[str, Any] = {}

    @model_validator(mode="after")
    def _builtin(self) -> "StageConfig":
        builtin = BUILTIN_STAGES.get(self.name, {})
        if self.function is None and not builtin:
            raise ValueError(
                f"stage {self.name!r} needs a function (module:function); "
                f"built-in stages: {sorted(BUILTIN_STAGES)}"
            )
        if self.function is None:
            self.function = builtin["function"]
            if self.environment is None:
                self.environment = list(builtin["environment"])
            self.python = self.python or builtin["python"]
        return self


class ReportConfig(_Model):
    """A saved query and the renderer of its result."""

    name: Name
    query: str
    render: str
    options: dict[str, Any] = {}


def _duplicates(values: list[Any]) -> list[Any]:
    return sorted({v for v in values if values.count(v) > 1})


def _unique(values: list[Any], what: str) -> None:
    duplicates = _duplicates(values)
    if duplicates:
        raise ValueError(f"duplicate {what}: {duplicates}")


class ExperimentConfig(_Model):
    """The whole experiment; mirrors ``experiment.yaml``."""

    name: Name
    benchmarks: list[BenchmarkConfig]
    planners: list[PlannerConfig]
    variants: list[VariantConfig]
    requests: list[RequestConfig]
    seeds: list[int] = Field(default=[0], min_length=1)
    limits: LimitsConfig = LimitsConfig()
    executor: ExecutorConfig = ExecutorConfig()
    validation: ValidationConfig = ValidationConfig()
    stages: list[StageConfig] = []
    analyses: list[AnalysisConfig] = []
    reports: list[ReportConfig] = []

    @model_validator(mode="after")
    def _check_names(self) -> "ExperimentConfig":
        sections = ("benchmarks", "planners", "variants", "requests", "reports")
        for section in (*sections, "stages"):
            _unique(
                [item.name for item in getattr(self, section)], f"names in {section}"
            )
        _unique(self.seeds, "seeds")
        planners = {planner.name for planner in self.planners}
        unknown = [v for v in self.variants if v.planner not in planners]
        if unknown:
            variant = unknown[0]
            raise ValueError(
                f"variant {variant.name!r}: unknown planner {variant.planner!r}"
            )
        return self

    @model_validator(mode="after")
    def _check_stages(self) -> "ExperimentConfig":
        known = {PLAN, VALIDATE}
        for stage in self.stages:
            if stage.name in (PLAN, VALIDATE):
                raise ValueError(f"stage name {stage.name!r} is built in")
            unknown = [name for name in stage.after if name not in known]
            if unknown:
                raise ValueError(
                    f"stage {stage.name!r}: 'after' names {unknown}, which are "
                    "neither plan, validate nor stages listed above it"
                )
            known.add(stage.name)
        return self


def _local(requirements: list[str], root: Path) -> list[str]:
    # A requirement starting with ".", "/" or "~" is a local path.
    return [
        _absolute(r, root) if r.startswith((".", "/", "~")) else r for r in requirements
    ]


def is_url(source: str) -> bool:
    """
    :param source: a benchmark source.
    :return: whether it is a git URL rather than a local path.
    """
    return "://" in source or source.startswith("git@")


def _absolute(value: str, base: Path) -> str:
    return str((base / Path(value).expanduser()).resolve())


def _resolve_benchmark(benchmark: "BenchmarkConfig", root: Path) -> None:
    if not is_url(benchmark.source):
        benchmark.source = _absolute(benchmark.source, root)
    if benchmark.manifest is not None:
        benchmark.manifest = _absolute(benchmark.manifest, root)


def parse_config(data: Any, base: str | Path | None = None) -> ExperimentConfig:
    """
    Validates a configuration and makes its local paths absolute.

    :param data: the content of an ``experiment.yaml``.
    :param base: directory against which relative paths are resolved.
    :return: the validated configuration.
    """
    try:
        config = ExperimentConfig.model_validate(data)
    except ValidationError as error:
        raise UPLabError(f"invalid experiment configuration: {error}") from error
    root = Path(base) if base is not None else Path.cwd()
    for benchmark in config.benchmarks:
        _resolve_benchmark(benchmark, root)
    for planner in config.planners:
        planner.source = _local(planner.source, root)
    for stage in config.stages:
        stage.environment = _local(stage.environment or [], root)
    return config


def load_config(path: str | Path) -> ExperimentConfig:
    """
    :param path: an ``experiment.yaml``; relative local paths in it are
        resolved against its directory.
    :return: the validated configuration.
    """
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise UPLabError(f"cannot read {path}: {error}") from error
    return parse_config(data, path.resolve().parent)


def dump_config(config: ExperimentConfig, path: Path) -> None:
    """
    Writes the resolved copy of a configuration.

    :param config: the configuration.
    :param path: the destination YAML file.
    """
    path.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False))


def select[T](items: dict[str, T], names: list[str] | None, kind: str) -> dict[str, T]:
    """
    :param items: configured items by name, e.g. analyses or reports.
    :param names: the names asked for, or ``None`` for all.
    :param kind: what the items are, for the error message.
    :return: the items asked for, in configuration order.
    :raises UPLabError: when a name asked for is not configured.
    """
    unknown = set(names or []) - set(items)
    if unknown:
        raise UPLabError(f"Unknown {kind}: {sorted(unknown)}")
    return {n: item for n, item in items.items() if names is None or n in names}
