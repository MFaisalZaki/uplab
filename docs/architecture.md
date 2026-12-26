# up-lab architecture and contracts

up-lab is to the Unified Planning library (UP) what Lab is to Fast Downward:
it runs planners over benchmark tasks under limits, records everything about
every run, and turns the records into tables.

This file is the contract between the modules. Change it before changing a
schema.

## Principles

1. **Files are the source of truth.** A run writes only into its own
   directory. The RDF store and tables are derived and rebuildable.
2. **Planners are isolated.** Each planner lives in its own virtual
   environment (built with `uv`, or `venv` + `pip` when `uv` is absent); a run is a subprocess of that environment's Python.
3. **Planners cannot certify themselves.** Costs and validity are recomputed
   by `collect`, outside the planner's process.
4. **Little code, maintained libraries.** Glue only; no speculative
   abstraction.
5. **Unified Planning style** (see the last section).

## Distributions

| Distribution | Module | Depends on | Role |
|---|---|---|---|
| `up-lab-worker` | `up_lab_worker` | `unified-planning` only (otherwise stdlib) | Installed into every planner environment. Plan-set mixin, in-environment runner, the `run.json`/`result.json` schema (`up_lab_worker.schema`, TypedDicts shared with `up_lab`). |
| `up-lab` | `up_lab` | `up-lab-worker`, pydantic, PyYAML, typer, pluggy, submitit, pyoxigraph, pandas, jinja2 (for `to_latex`) | Orchestrator and CLI `uplab`. |
| `up-lab-stats` | `up_lab_stats` | `up-lab`, scipy | Plugin (entry point only, never imported by `up_lab`): planner-comparison analyses and their queries. Its terms are in `up_lab_stats/vocab.ttl`. |

## Vocabulary

| Term | Meaning |
|---|---|
| Benchmark source | Git URL or local path, pinned to a commit, yielding tasks |
| Task | One problem: PDDL/HDDL/ANML files, or a Python factory returning a UP `Problem` |
| Planner | Installable distribution(s) exposing UP engines |
| Variant | Planner + pipeline of UP engines + parameters |
| Request | What is asked: `mode`, `k`, `quality_bound`, `diversity` |
| Run | task x variant x request x seed |

## Pipeline

```
uplab resolve   clone benchmark sources, build planner and stage environments, write lock.json
uplab build     expand the run matrix, write runs/<run-id>/{run.json,run.sh}
uplab run       run the stages (plan, validate, configured) through the executor
uplab status    runs by state, items of each stage by state
uplab collect   write record.jsonld with stage values, load the store
uplab analyze   run analysis plugins, each into its own named graph
uplab report    saved SPARQL queries -> CSV / LaTeX / PDF, optional HTML
uplab export    flat CSV tables of runs, plans, tasks and engine metrics
uplab notebook  marimo notebook on the store
uplab serve     SPARQL endpoint (Oxigraph server)
```

## Experiment directory

Defaults to `experiments/<name>` next to the experiment YAML.

```
<exp-dir>/
  experiment.yaml     resolved copy of the configuration
  lock.json           benchmark commits, planner environments
  benchmarks/<name>/  checkouts
  envs/<planner>/     uv virtual environments; envs/stage-<name>/ for stages
  runs/index.jsonl    one line per run: run_id + coordinates
  runs/<run-id>/      see "Run directory"
  stages/<name>/      stage.json (what the runner reads), groups/<group>.json, logs/
  slurm/              ledger.json, jobs/<job-id>/ (submitit: script, logs, pickled call)
  store/              Oxigraph store (rebuildable)
  reports/            report outputs
  exports/            runs.csv, plans.csv, tasks.csv, metrics.csv
```

## Configuration (`experiment.yaml`)

Validated by pydantic models in `up_lab.config`; the same models are the
Python API. Unknown keys are errors.

```yaml
name: demo
benchmarks:
  - name: classical                 # unique
    source: https://github.com/AI-Planning/classical-domains  # git URL or local path
    rev: null                       # branch, tag or commit; null = default branch / working tree
    subdir: classical               # optional
    layout: auto                    # auto | <layout plugin name>
    manifest: null                  # optional path to a manifest outside the repo
    include: ["gripper/*"]          # fnmatch on "<domain>/<problem>"; empty = all
    exclude: []
    max_per_domain: null
    attributes: {}                  # {<fnmatch on "<domain>/<problem>">: {<name>: <value>}}, see "Task attributes"
    oversubscription: null          # {first: 1, step: 0}: the goals become optional, see "Oversubscription tasks"
planners:
  - name: pyperplan                 # unique
    source: [up-pyperplan]          # pip requirement(s): PyPI spec, git URL, or local path
    python: null                    # optional interpreter version for uv
variants:
  - name: pyperplan
    planner: pyperplan
    pipeline:                       # all steps but the last are compilers
      - engine: pyperplan           # UP engine name, or "module:Class"
        params: {}                  # constructor kwargs; "${k}", "${quality_bound}", "${seed}", "${task.<name>}" are substituted
        compilation_kind: null      # compilers only, a CompilationKind name
    compile_only: false             # true: every step is a compiler, no planning
requests:
  - name: sat
    mode: oneshot                   # oneshot | anytime | planset
    k: 1                            # null = as many as the engine yields (anytime)
    quality_bound: null             # plans may cost up to quality_bound x reference cost
    diversity: null                 # opaque JSON, interpreted by the planner
seeds: [0]
limits: {time: 300, memory_mb: 4096, cores: 1}
executor:
  kind: local                       # local | slurm
  workers: 4                        # local
  slurm:
    partition: null
    qos: null
    account: null
    array_parallelism: 100          # %N
    max_array_size: null            # null = ask scontrol, fall back to 1000
    max_queued: null                # optional cap on queued array elements
    max_submissions: 2              # give up on a run after this many submissions without a result
    poll_interval: 60               # seconds between the controller's checks
    controller_time: 1440           # minutes; the controller resubmits itself before this
    time_headroom: 600              # seconds added to the Slurm limit
    memory_headroom_mb: 1024
    sbatch_args: []                 # other sbatch options, e.g. ["--constraint=avx2"]
validation: {limits: {time: 1800, memory_mb: 4096, cores: 1}}   # Slurm limits of `validate`
stages: []                          # [{name, function: module:fn, over: run | group, after, environment, python, limits, options}]; README "Stages"
analyses: []                        # [{name: <analysis plugin or path.rq>, options: {}}]
reports: []                         # [{name, query: builtin:<name> | plugin:<name> | path.rq, render: <renderer>, options: {}}]
```

A variant may use the shorthand `engine:` + `params:` instead of a one-step
`pipeline`.

### Task attributes

A task carries free-form `attributes`: what an engine has to be told about
the task that is not in its files, such as the objects a diversity feature
counts. They are given per benchmark, by `fnmatch` pattern on
`<domain>/<problem>` (every matching pattern applies, later ones override
earlier ones), and per task in a manifest, which has the last word. A
parameter `"${task.<name>}"` is replaced by the attribute, with its type, and
by `null` on a task that does not have it.

```yaml
benchmarks:
  - name: classical
    source: https://github.com/AI-Planning/classical-domains
    subdir: classical
    attributes:
      "rovers/*": {resource_kinds: [rover]}
variants:
  - name: mine
    planner: mine
    engine: "up_mine.engine:MyEngine"
    params: {resource_kinds: "${task.resource_kinds}"}
```

### Oversubscription tasks

With `oversubscription: {first: F, step: S}` on a benchmark, no plan of its
tasks has to reach the goals. Goal number `i`, counted from 0 in the order of
the problem file, is instead worth `F + i * S` to a plan that ends with it.
Every step that loads the task (planner, `validate`, stages) gets the same
problem: no goals, and Unified Planning's `Oversubscription` metric as the only
one, so action costs are dropped and `validate` reports a plan's length as its
cost. `run.json` has the option as `task.oversubscription`.

On these tasks a request's `quality_bound` may be below 1: it is a budget,
relative to a cheapest plan that reaches all the goals.

### Benchmark manifest (`uplab-benchmark.yaml`)

Optional; in the repository root (or `subdir`), or given by `manifest:`.
Overrides layout discovery.

```yaml
tasks:
  - domain: gripper
    problem: prob01
    format: pddl                    # pddl | anml | python
    domain_file: gripper/domain.pddl
    problem_file: gripper/prob01.pddl
    factory: null                   # python: "module:function" returning a Problem
    factory_args: {}
    reference_cost: 11
    tags: [ipc-1998]
    attributes: {}                  # see "Task attributes"
```

HDDL is read by UP's `PDDLReader`, so it uses `format: pddl`.

## Run directory

```
runs/<run-id>/
  run.json         inputs; written by build, never modified
  run.sh           standalone launcher: exec <env python> -m up_lab_worker <run-dir>
  result.json      outcome; written atomically (tmp + rename) when the run ends
  plans.jsonl      one line per plan, appended as plans arrive
  plans/00001.plan one file per plan
  events.jsonl     timeline
  stdout.log stderr.log
  work/            the planner's current directory, removed when the run ends
  validation.json  written by collect
  record.jsonld    merged JSON-LD record written by collect; this is what the store loads
```

`solve.json` (the solving process's checkpoint) and `driver.log` (local
executor, only when a launcher failed) may also appear.

A run is **done** iff `result.json` exists. `run_id` is the first 12 hex
digits of sha1 over `task.id|variant.name|request.name|seed`.

### `run.json`

```json
{
  "schema": "uplab/run/1",
  "run_id": "3f2a9c01d4e7",
  "experiment": "demo",
  "seed": 0,
  "task": {
    "id": "classical/gripper/prob01",
    "source": "classical", "source_rev": "<commit or null>",
    "domain": "gripper", "problem": "prob01",
    "format": "pddl",
    "domain_file": "/abs/domain.pddl", "problem_file": "/abs/prob01.pddl",
    "files_sha256": {"domain_file": "...", "problem_file": "..."},
    "factory": null, "factory_args": {}, "python_path": null,
    "reference_cost": null, "tags": [], "attributes": {}
  },
  "variant": {
    "name": "pyperplan", "planner": "pyperplan", "compile_only": false,
    "pipeline": [{"engine": "pyperplan", "params": {}, "compilation_kind": null}]
  },
  "request": {"name": "sat", "mode": "oneshot", "k": 1, "quality_bound": null, "diversity": null},
  "limits": {"time": 300, "memory_mb": 4096, "cores": 1},
  "planner_env": {"python": "/abs/envs/pyperplan/bin/python", "source": ["up-pyperplan"],
                  "freeze_sha256": "...", "packages": {"up-pyperplan": "1.1.0"}}
}
```

For `format: python`, `python_path` is prepended to `sys.path` and
`factory(**factory_args)` returns the problem. Parameters in `pipeline` are
already substituted.

### `result.json`

```json
{
  "schema": "uplab/result/1",
  "run_id": "3f2a9c01d4e7",
  "status": "SOLVED",
  "up_status": "SOLVED_SATISFICING",
  "exit_code": 0, "signal": null, "error": null,
  "started_at": "2026-11-27T10:00:00+00:00", "ended_at": "2026-11-27T10:00:02+00:00",
  "resources": {"wall_time": 1.93, "cpu_time": 1.80, "peak_memory_mb": 91.2},
  "phases": {
    "parse": {"wall": 0.21, "cpu": 0.20},
    "compile": [{"engine": "up_quantifiers_remover", "wall": 0.01, "cpu": 0.01,
                 "output": {"actions": 12, "fluents": 9, "objects": 6}}],
    "solve": {"wall": 1.5, "cpu": 1.4},
    "first_plan": {"wall": 1.5, "cpu": 1.4},
    "last_plan": {"wall": 1.5, "cpu": 1.4}
  },
  "problem": {"kind": ["ACTION_BASED", "FLAT_TYPING"], "actions": 3, "fluents": 4, "objects": 6},
  "plans": {"count": 1, "claimed_optimal": false, "claimed_complete": null},
  "engine": {"name": "pyperplan", "metrics": {}, "log_messages": []},
  "machine": {"hostname": "n01", "cpu_model": "...", "cpu_count": 8, "memory_mb": 32000,
              "os": "Linux-6.1", "python": "3.12.3", "unified_planning": "1.3.0",
              "up_lab_worker": "0.1.0", "slurm_job_id": null,
              "slurm_array_job_id": null, "slurm_array_task_id": null}
}
```

`status` (set by the worker):

| Status | Meaning |
|---|---|
| `SOLVED` | at least one plan was returned |
| `UNSOLVABLE` | the engine proved or reported unsolvability |
| `COMPILED` | `compile_only` variant finished |
| `TIMEOUT` | time limit hit: reported by the planner, or Slurm stopped the run (plans found before it are kept) |
| `MEMOUT` | memory limit hit: the planner ran out of memory, or Slurm stopped the run |
| `UNSUPPORTED` | an engine does not support the problem kind |
| `ERROR` | anything else; `error` holds the message |

The worker enforces no limits. The engine is given the remaining time as its
timeout, so a planner that honours it returns its plans and `TIMEOUT` by
itself. On Slurm the array's `--time` and `--mem` enforce the limits; a run
Slurm stops cannot write its result, so the controller writes it from the
task's `sacct` state (`TIMEOUT` or `OUT_OF_MEMORY`, see below). Local runs
have no limits.

Phase times are measured inside the solving process; `resources` are measured
by the parent for the whole process tree. Unknown values are `null`, never
omitted.

### `plans.jsonl`

```json
{"index": 1, "file": "plans/00001.plan", "wall_time": 1.5, "cpu_time": 1.4, "claimed_cost": null, "length": 11, "kind": "SEQUENTIAL_PLAN"}
```

Times are seconds since the solving process started. Plans are expressed on
the **original** problem (mapped back through compiler steps).

### Plan file format

Text, one action per line, parseable back against the original problem:

```
pick(ball1, rooma, left)            sequential
0.0: move(a, b) [5.0]               time-triggered: start, action, optional duration
```

Arguments are object names (or literal constants). `up_lab_worker.plans`
provides `write_plan(plan, path)` and `read_plan(problem, path)`; plan kinds
it cannot express are written with `str(plan)` and marked unreadable at
validation.

### `events.jsonl`

`{"t": <wall seconds>, "event": "<name>", ...}` with events `start`,
`parse_end`, `compile_end`, `solve_start`, `plan`, `solve_end`, `limit`,
`error`.

### `validation.json` (written by the `validate` stage)

```json
{
  "schema": "uplab/validation/1",
  "run_id": "3f2a9c01d4e7",
  "validator": "sequential_plan_validator",
  "plans": [{"index": 1, "valid": true, "cost": 11, "length": 11, "duplicate_of": null, "within_bound": null}],
  "summary": {"valid": 1, "invalid": 0, "unvalidated": 0, "distinct_valid": 1, "best_cost": 11},
  "parsed": {}
}
```

`valid` is `null` when no validator applies. `cost` is the value of the
problem's quality metric from Unified Planning's plan validator (plan length
when the problem has none); it is `null` for invalid and unvalidated plans. `parsed` holds
the output of log-parser plugins. In the record, the values of `parsed` are
`uplab:Metric`s of the run with `metricSource` `parsed`.

### `stages/<name>/result.json` (written by a configured stage)

```json
{
  "schema": "uplab/stage-result/1",
  "stage": "behaviour-spaces",
  "hash": "9c1d0e7a52b3",
  "item": "3f2a9c01d4e7",
  "status": "done",
  "error": null,
  "run": {"dimensions": "go;rc", "dropped": "", "plans": 5, "b_coverage": 4},
  "plans": {"1": {"behaviour": "go:at(p1, l2) $$ rc:2", "go": "at(p1, l2)", "rc": "2"}}
}
```

`item` is the run id, or the group id for a group stage (which also writes
`stages/<name>/groups/<group>.json`). `hash` covers the stage's function,
options, environment and the hashes of the stages it needs; an output with
another hash is out of date and the item is run again. `status` is `failed`
when the function raised (`error` holds the traceback). `collect` stores the
values of a current, `done` output: those of `run` as `uplab:Metric`s of the
run, those of `plans` as `uplab:Metric`s of the plan, with `metricSource`
the stage's name.

## Worker (`up_lab_worker`)

- `python -m up_lab_worker <run-dir>`: the **driver**. Starts
  `python -m up_lab_worker.solve <run-dir>` in a new session, redirects
  stdout/stderr to the log files, waits for it to end (enforcing no
  limits), removes any process it left behind, measures resources with
  `resource.getrusage(RUSAGE_CHILDREN)`, and writes `result.json`. Modules:
  `process` (running and measuring), `classify` (status from what the
  solving process reported), `files` (atomic JSON writes), `placeholders`
  (`${…}` substitution, shared by planner parameters and stage options),
  `machine`,
  `problems` (loading tasks, shared with `collect`), `schema`.
- `up_lab_worker.solve`: loads the problem, checks `supports(problem.kind)`,
  runs the pipeline, appends plans and events as they arrive, writes
  `solve.json` (its part of the result) at the end. Problems are loaded with
  the UP environment flag `error_used_name` off, here and in `collect`:
  benchmark domains use one name for, say, a predicate and an action.
- Engines: `"module:Class"` is registered with `factory.add_engine`; the
  class comes from `factory.engine(name)` and is instantiated with the
  parameters and used as a context manager.
- Modes: `oneshot` -> `OneshotPlannerMixin.solve`; `anytime` ->
  `AnytimePlannerMixin.get_solutions`, distinct plans, stop at `k`;
  `planset` -> `PlanSetPlannerMixin.get_plan_set` if the engine has it,
  otherwise the anytime adapter, otherwise oneshot.
- `python -m up_lab_worker.stage <stage.json> <item>`: the **stage
  runner**. Reads the stage's spec (function, options, `over`, hash),
  builds a `StageRun` per run of the item (options with placeholders filled
  in, problem and plans as UP objects, validation results), calls the
  function and writes `runs/<run-id>/stages/<name>/result.json` atomically.
  `up_lab_worker.stage` is the API stage functions import (`StageRun`,
  `StageResult`, `PlanEntry`, `per_plan`, `group_id`);
  `up_lab_worker.stage.behaviour_spaces:score` is the built-in
  `behaviour-spaces` stage.

### Plan-set mixin

Mirrors `unified_planning.engines.mixins`:

```python
class PlanSetPlannerMixin(ABC):
    @staticmethod
    def is_plan_set_planner() -> bool: ...
    def get_plan_set(self, problem, k, quality_bound=None, diversity=None,
                     timeout=None, output_stream=None, on_plan=None) -> PlanSetGenerationResult: ...
    @abstractmethod
    def _get_plan_set(self, problem, k, quality_bound, diversity,
                      timeout, output_stream, on_plan) -> PlanSetGenerationResult: ...

@dataclass
class PlanSetGenerationResult:
    status: PlanGenerationResultStatus
    plans: List[Plan]
    engine_name: str
    metrics: Optional[Dict[str, str]] = None
    log_messages: Optional[List[LogMessage]] = None
    complete: Optional[bool] = None   # the set contains every plan within the bound
```

`on_plan(plan)` lets a planner report plans as it finds them so they are
timestamped; plans not reported are stamped when the call returns.

## Orchestrator modules (`up_lab`)

| Module | Owner | Contract |
|---|---|---|
| `config` | core | pydantic models; `load_config(path) -> ExperimentConfig` |
| `plugins`, `hookspecs` | core | `hook(name) -> dict[str, Callable]` merging all plugins |
| `model` | core | TypedDicts of `lock.json` and `runs/index.jsonl`; re-exports the worker schema |
| `benchmarks/` | core | `fetch` (clone and pin sources), `layouts` (detectors), `select` (manifest, selection) |
| `envs` | core | uv environments, `lock.json` |
| `build` | core | run matrix, `run.json`, `run.sh`, `runs/index.jsonl` |
| `stages` | core | the stages of an experiment (`Stage`: name, command, resources, hash), their items (`Layout`), and `survey` of every item's state |
| `executors/local` | core | thread pool running ready items until no stage has one |
| `executors/slurm/` | core | `pilot` (the only submitit user), `ledger`, `controller` |
| `experiment` | core | `Experiment` Python API wrapping the steps |
| `cli` | core | typer app; imports results modules lazily |
| `records/` | results | `validation` (one run -> `validation.json`), `nodes` (JSON-LD record), `collect(exp_dir, jobs=1)` |
| `builtin/` | results | built-in plugin: `reference-cost` and `scores` analyses, csv/latex renderers |
| `store` | results | `open_store(exp_dir, read_only=False)`, `query(exp_dir, sparql) -> DataFrame` |
| `vocab/` | results | `context.jsonld`, `uplab.ttl` |
| `queries/` | results | built-in `.rq` files |
| `analysis` | results | `analyze(exp_dir, names=None)` |
| `reports` | results | `report(exp_dir, names=None, html=False)` |
| `notebook` | results | `write_notebook(exp_dir) -> Path` |
| `export` | results | `tables(exp_dir) -> dict[str, DataFrame]`, `export(exp_dir) -> list[Path]` |
| `serve` | results | `serve(exp_dir, host, port)` |
| `mcp_server` | results | `uplab mcp <folder>`: `make_server(root)`, read-only tools over every experiment under the folder (extra `mcp`) |
| `mcp_runner` | results | runs `run_python` code in its own process with the tables loaded; saves figures and tables to `analysis/<time>/` |

### Plugins

`pluggy`, project name and entry-point group `up_lab`. Every hook returns a
`dict` mapping a name to a callable (a text for `uplab_queries`);
`up_lab.plugins.hook(name)` merges them.

| Hook | Callable |
|---|---|
| `uplab_benchmark_layouts` | `(root: Path) -> list[dict] | None` task dicts as in the manifest, or `None` if the layout does not match |
| `uplab_analyses` | `(store, exp_dir: Path, options: dict) -> Iterable[pyoxigraph.Triple]` |
| `uplab_renderers` | `(df: DataFrame, stem: Path, options: dict) -> list[Path]` |
| `uplab_queries` | SPARQL text, keyed by query name |
| `uplab_log_parsers` | `(stdout: str) -> dict`, keyed by engine name |

An analysis may also be a `.rq` file with a `CONSTRUCT` query: no code.

`analyze` runs the built-in analyses `reference-cost` and `scores` first, then
the configured ones in the order of `analyses:`; listing a built-in there only
sets its options. A query reference `builtin:<name>` is looked up among
up-lab's own `queries/<name>.rq`, then among the `uplab_queries` of plugins;
`plugin:<name>` only among the latter.

### Slurm submitter

`uplab run` with `executor.kind: slurm` queues one small **controller job**
and returns. The controller runs the stages; the arrays it submits carry no
Slurm dependencies, it holds an item back until its inputs are there. It:

1. Reads `slurm/ledger.json` and asks `sacct` (through submitit's watcher)
   which array tasks are still live. An ended task whose `sacct` state is
   `TIMEOUT` or `OUT_OF_MEMORY` was stopped by Slurm at a limit
   (`executors/slurm/stopped.py`): a `plan` run gets a `result.json` with
   `TIMEOUT` or `MEMOUT` (replacing an `ERROR` the worker wrote after its
   planner was killed, keeping its plans and measurements), an item of a
   configured stage a `failed` output; a `validate` item is resubmitted like
   any lost one. Then it surveys every item of every stage
   (`up_lab.stages.survey`): `done` or `failed` from its output, `queued`
   when in a live array, `waiting` or `skipped` from the items it needs,
   `lost` after `max_submissions` arrays without output, else `ready`. A job
   `sacct` does not report counts as live.
2. Submits the ready items as job arrays through submitit, earlier stages
   first, **one item per array index**, sized to `max_array_size` and
   throttled with `array_parallelism`, until everything is queued,
   `max_queued` is reached or `sbatch` refuses. The ledger records the stage
   and items of each accepted array.
3. Sleeps `poll_interval` seconds and repeats, refilling the queue as slots
   free up.
4. When no item of any stage is queued, ready or waiting, runs `collect` and
   ends.
5. Shortly before `controller_time`, queues a new controller and ends.

`UPLAB_SLURM_CONTROLLER=1 uplab run <exp-dir>` runs the same loop in the
foreground, for clusters where a job may not call `sbatch`.

Each array element of `plan` executes its run's `run.sh`; its Slurm limits
are the run limits plus headroom (`time_headroom`, `memory_headroom_mb`) for
the driver and Python's start-up, so a planner that honours its time limit
ends before Slurm stops it. One
of `validate` runs `python -m up_lab.records.validation <run-dir>` with
up-lab's Python; one of a configured stage runs
`python -m up_lab_worker.stage stages/<name>/stage.json <item>` in the
stage's environment. Both take their limits from the configuration.

`executors/slurm/pilot.py` is the only module that imports submitit. Each
array task calls a pickled `Command` (the stage's command with the item
filled in) with up-lab's Python, without `srun`, so the controller job can
itself call `sbatch`. Jobs are named `uplab-<experiment>-<stage>` (or
`-controller`); each gets a folder `slurm/jobs/<job-id>/`, and `sbatch_args`
become `#SBATCH` lines. The ledger records the Slurm job id of every array.
`uplab` must run on the login node.

### Store

Oxigraph (pyoxigraph), on disk in `store/`. Namespace
`PREFIX uplab: <urn:uplab:ns#>`, reusing PROV-O (`uplab:Run` is a
`prov:Activity`, `uplab:Variant` a `prov:SoftwareAgent`, `uplab:Plan` a
`prov:Entity` with `prov:wasGeneratedBy`). Named graphs:
`urn:uplab:graph:<experiment>` for records and
`urn:uplab:graph:<experiment>:analysis:<name>` per analysis, so an analysis
can be dropped and recomputed. Queries see the union of the graphs, in which
a triple stored in two graphs matches twice: an analysis describes only
resources of its own, or adds properties to those of the records. Per-plan
facts are loaded by default.

## Unified Planning style

- Operation-mode mixins with a public method doing the checks and an
  abstract `_method`, as in `unified_planning.engines.mixins`.
- Engines are obtained from the UP `Factory`, used as context managers, and
  filtered with `supports(problem.kind)`.
- Results are dataclasses carrying a `PlanGenerationResultStatus`.
- Exceptions derive from `unified_planning.exceptions.UPException`.
- Typed code, `black` formatting, reStructuredText docstrings with
  `:param:` / `:return:`, tests with `pytest`.
- Distribution names `up-...`, module names `up_...`.
