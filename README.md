# up-lab

up-lab is to the [Unified Planning](https://github.com/aiplan4eu/unified-planning)
library what [Lab](https://lab.readthedocs.io) is to Fast Downward: it runs
planners over benchmark tasks under time and memory limits, records everything
about every run, and turns the records into tables.

- Every planner lives in its own `uv` virtual environment.
- Every run is a directory of plain files; the RDF store and tables are
  derived from them and can be rebuilt.
- Plan validity and cost are recomputed outside the planner's process.
- Runs execute on a local process pool or on Slurm, as job arrays submitted by a controller job.

The schemas and module contracts are in
[docs/architecture.md](docs/architecture.md).

## Quick start

`./setup.sh` does the installation below in one step (`--example` also runs
the example experiment, `--help` lists the options).

Requirements: Python >= 3.13 and `git`. [`uv`](https://docs.astral.sh/uv/)
is optional.

```sh
uv sync                                   # installs up-lab, up-lab-worker, up-lab-stats
uv run uplab all examples/local.yaml
```

Without `uv`:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -e packages/up-lab-worker -e packages/up-lab -e packages/up-lab-stats
uplab all examples/local.yaml
```

Planner environments are built with `uv` when it is on `PATH`, and with the
standard `venv` and `pip` otherwise. Only `uv` can fetch a Python version
that is not installed (a planner's `python:` option).

`examples/local.yaml` runs pyperplan on two small domains. `uplab all`
is the following steps, which can also be run one at a time; after `resolve`
they accept the experiment directory (here `examples/experiments/demo-local`) in
place of the YAML file.

| Command | Effect |
|---|---|
| `uplab resolve <yaml> [--dir <exp-dir>]` | fetch benchmark sources, build planner environments, write `lock.json` |
| `uplab build <exp>` | expand the run matrix into `runs/<run-id>/{run.json,run.sh}` |
| `uplab run <exp>` | execute the pending runs (local pool or Slurm) |
| `uplab status <exp>` | number of runs per state |
| `uplab collect <exp>` | validate plans, write the records, load the store |
| `uplab analyze <exp>` | run the analyses |
| `uplab report <exp>` | write the reports |
| `uplab export <exp>` | write every run, plan, task and engine metric as CSV to `exports/` |
| `uplab notebook <exp>` | write a marimo notebook on the store |
| `uplab serve <exp>` | SPARQL endpoint on the store |

The same steps are methods of `up_lab.experiment.Experiment`:

```python
from up_lab.experiment import Experiment

exp = Experiment("examples/local.yaml")
exp.resolve(); exp.build(); exp.run()
print(exp.status())
```

A run that has a `result.json` is done and is never run again: `uplab build`
and `uplab run` can be repeated after adding tasks, variants or seeds.

## Concepts

| Term | Meaning |
|---|---|
| Benchmark source | Git URL or local path, pinned to a commit, yielding tasks |
| Task | One problem: PDDL/HDDL/ANML files, or a Python factory returning a UP `Problem` |
| Planner | Installable distribution(s) exposing UP engines |
| Variant | Planner + pipeline of UP engines + parameters |
| Request | What is asked: `mode`, `k`, `quality_bound`, `diversity` |
| Run | task x variant x request x seed |
| Stage | A step over every run (or group of runs) of the experiment: `plan`, `validate`, then your own |
| Group | The runs of one task, request and seed: one per variant |

## Raw data

`uplab export <exp>` (also the last step of `uplab all`) writes the results
as flat tables to `<exp-dir>/exports/`:

| File | One row per | Columns |
|---|---|---|
| `runs.csv` | run | `run`, `benchmark`, `domain`, `problem`, `task`, `variant`, `request`, then every recorded field: status, outcome, CPU and wall times (total, parse, solve, first and last plan), peak memory, limits, problem size and kind, plan counts, best cost, scores, machine and versions, and any property an analysis added |
| `plans.csv` | plan | the run's coordinates and `seed`, the plan's `index`, `actions` (one per line), `valid`, `cost`, `length`, `duplicate`, `duplicate_of`, `within_bound`, `found_cpu_time`, `found_wall_time`, `file` |
| `tasks.csv` | task | `task`, `benchmark`, `domain`, `problem`, the files, the reference cost and where it comes from |
| `metrics.csv` | run and metric | `run`, `source`, `metric`, `value`: what the engine reported |

Column names are the record's terms in snake case; a property with several
values (such as `problem_kind`) has them joined with `;`. In Python,
`Experiment.tables()` returns the same tables as pandas DataFrames:

```python
plans = Experiment.open("examples/experiments/demo-local").tables()["plans"]
plans.groupby(["domain", "variant"])["cost"].mean()
```

The files behind them stay in `runs/<run-id>/`: `plans/*.plan`,
`stdout.log`, `stderr.log`, `events.jsonl`, `result.json`, `validation.json`.

A plan's `cost` is the value of the problem's quality metric as Unified
Planning's plan validator computes it, or the plan's length when the problem
has no metric. Invalid plans, and plans no validator could check, have no
cost.

## Analysing results with an LLM

`uplab mcp <folder>` serves every experiment under a folder to an LLM over
MCP (stdio). It needs the extra:

```sh
pip install 'up-lab[mcp]'
claude mcp add up-lab -- uplab mcp ~/experiments    # Claude Code
```

Its tools only read results; it never resolves, builds, runs or collects:

| Tool | What it does |
|---|---|
| `list_experiments` | the resolved experiments under the folder, their runs per outcome, whether they are collected |
| `experiment_status` | an experiment's configuration and the state of every stage |
| `describe_tables` | the rows and columns of `runs`, `plans`, `tasks`, `metrics` |
| `get_table` | rows of a table as CSV, with chosen columns and a pandas filter |
| `list_queries`, `run_sparql` | the built-in SPARQL queries, and any query on the store |
| `run_python` | Python the LLM writes, run in its own process, returning what it prints and its figures |

`run_python` sees the four tables as DataFrames and `pd`, `np`, `plt`,
`query(sparql)` and `save_table(df, name)`. It is how the LLM draws figures
and builds tables for a paper: each open matplotlib figure is returned as an
image and saved as PNG and PDF, and `save_table` writes CSV and LaTeX. Each
analysis is kept in `<exp-dir>/analysis/<time>/` with its code, so it can be
rerun. The code runs on your machine with your permissions: only connect
the server to an LLM client you control.

## Adding a planner

A planner is anything `uv pip install` accepts that registers a UP engine:

```yaml
planners:
  - name: mine
    source: [./path/to/up-mine]     # PyPI spec, git URL, or local path
    python: "3.13"                  # optional: 3.13 or newer (default: any of those)
variants:
  - name: mine-k
    planner: mine
    pipeline:
      - engine: up_quantifiers_remover          # compilers first
        compilation_kind: QUANTIFIERS_REMOVING
      - engine: "up_mine.engine:MyEngine"       # UP engine name or module:Class
        params: {k: "${k}", seed: "${seed}"}
```

`${k}`, `${quality_bound}` and `${seed}` are replaced per run, and
`${task.<name>}` by an attribute of the task (see "Adding a benchmark"). A planner that
returns several plans implements `up_lab_worker.mixins.PlanSetPlannerMixin`
and is asked with a `mode: planset` request; anytime engines work with
`mode: anytime`.

## Adding a benchmark

```yaml
benchmarks:
  - name: classical
    source: https://github.com/AI-Planning/classical-domains
    rev: main                       # branch, tag or commit; the commit is recorded
    subdir: classical
    include: ["gripper/*"]          # fnmatch on "<domain>/<problem>"
    max_per_domain: 5
    attributes:                     # optional, by the same patterns
      "gripper/*": {resource_kinds: [gripper]}
```

`attributes` tells engines what is not in the task files: a parameter
`"${task.resource_kinds}"` of a variant becomes `[gripper]` on these tasks and
`null` on the others.

`oversubscription: {first: 2, step: 2}` on a benchmark makes the goals of its
tasks optional, worth 2, 4, 6, ... in the order of the problem file; see
[docs/architecture.md](docs/architecture.md#oversubscription-tasks).

Tasks are found by layout: `pddl` (a directory with one domain file and
problem files, or `pNN.pddl` / `pNN-<name>.pddl` with `pNN-domain.pddl` /
`domain_pNN.pddl`; `.pddl` and `.hddl`) or `anml` (`*.anml` files). Anything else, including
tasks built by a Python function, is listed in a manifest
`uplab-benchmark.yaml` in the source (or given by `manifest:`); see
[docs/architecture.md](docs/architecture.md#benchmark-manifest-uplab-benchmarkyaml).

## Slurm

`examples/slurm.yaml` is the local example with the Slurm executor; its
header lists the commands to run. Set the partition, QOS and account your
cluster requires (null uses the cluster's default):

```yaml
executor:
  kind: slurm
  slurm: {partition: compute, qos: normal, account: my-project, array_parallelism: 20}
```

Every job the experiment submits, the controller included, carries these
options; `sbatch_args` adds any others (e.g. `["--constraint=avx2"]`). Run
`uplab` on the cluster's login node: jobs are submitted there with
[submitit](https://github.com/facebookincubator/submitit). The experiment
directory, with the planner environments in it, must be on a filesystem the
compute nodes can see.

`uplab run` queues one small controller job and returns. The controller
runs every stage (see [Stages](#stages)) as job arrays, one run or group per
array index: it submits the items that are ready until everything is queued
or the scheduler refuses, records what was accepted in `slurm/ledger.json`,
and refills the queue as slots free up, so a run's validation and scoring
start while other runs still plan. An item whose job ended without output is
submitted again, up to `max_submissions` times. When every item of every
stage has ended it runs `uplab collect`. Before its own time limit
(`controller_time`, minutes) it queues a new controller. Each job's script
and logs are in `slurm/jobs/<job-id>/`. The `plan` stage's Slurm limits
come from `limits`, `validate`'s from `validation.limits`, a stage's from its
own `limits`.

Slurm enforces the limits; up-lab doesn't watch time or memory inside a run.
The planner is told its time limit, and a run Slurm stops at `--time` or
`--mem` is recorded from its `sacct` state as `TIMEOUT` or `MEMOUT` (plans it
found before are kept). Local runs (`kind: local`) have no limits, so keep
them to small checks.

If your cluster does not let a job call `sbatch`, run the controller
yourself, for example in `tmux` on the login node:

```bash
UPLAB_SLURM_CONTROLLER=1 uplab run <exp-dir>
```

## Plugins

Plugins use [pluggy](https://pluggy.readthedocs.io); the entry-point group is
`up_lab`. Each hook returns a `dict` from names to callables (executors are fixed:
`local` and `slurm`):

| Hook | Adds |
|---|---|
| `uplab_benchmark_layouts` | benchmark layouts |
| `uplab_analyses` | analyses writing triples into the store |
| `uplab_renderers` | report renderers (built in: `csv`, `latex`) |
| `uplab_queries` | saved queries, used in reports as `builtin:<name>` or `plugin:<name>` |
| `uplab_log_parsers` | parsers of an engine's output |

```python
# up_mine/uplab_plugin.py
from up_lab.hookspecs import hookimpl

@hookimpl
def uplab_benchmark_layouts():
    return {"mine": lambda root: [{"domain": "d", "problem": "p", "format": "pddl",
                                   "domain_file": "d.pddl", "problem_file": "p.pddl"}]}
```

```toml
[project.entry-points.up_lab]
mine = "up_mine.uplab_plugin"
```

`packages/up-lab-stats` is such a plugin: up-lab never imports it, its
`pyproject.toml` registers it with

```toml
[project.entry-points.up_lab]
stats = "up_lab_stats.plugin"
```

## Stages

An experiment is a pipeline of stages over the same experiment directory.
Two are built in: `plan` runs the planners and `validate` checks every plan.
List your own after them, under `stages:`; each is a Python function that
runs in its own environment, on Slurm as job arrays like the runs:

```yaml
stages:
  - name: behaviour-spaces                # built in: Behaviour Spaces scoring
    options:
      dimensions:
        - go
        - [rc, {resources: "${task.resources}", min-count: 1}]
        - [cbin, {optimal-cost: "${task.reference_cost}", q: 2.0}]
      kappa: 3
  - name: plan-stats
    function: up_mine.stages:plan_stats   # module:function
    environment: ["./up-mine"]            # pip requirements; none: up-lab's own Python
    after: [validate]                     # the default
    limits: {time: 600, memory_mb: 8000}  # for the Slurm array jobs
  - name: compare
    function: up_mine.stages:compare
    over: group                           # all variants of one task, request and seed
    after: [behaviour-spaces]
```

`uplab resolve` builds each stage's environment (`envs/stage-<name>`), with
`up-lab-worker` in it. `uplab run` runs every stage in order: an item runs
once the stages it needs (`after`) are done for it. A group stage waits until
every item of the stages it needs has ended, then gets the runs of its group
together, e.g. to compare planners on the same instance. `uplab status`
shows each stage's items: `done`, `failed`, `queued`, `ready`, `waiting`,
`lost` (left no output after `max_submissions` tries) and `skipped` (what it
needs failed).

A function gets a `StageRun` (a group function a list of them) and returns
values for the run, for each plan, or both. They are written to
`runs/<run-id>/stages/<name>/result.json`, and `uplab collect` stores them,
so `uplab export` writes them as columns `<stage>.<value>` of `runs.csv` and
`plans.csv` (and rows of `metrics.csv`). Files go to `run.output_dir()`.

```python
# up_mine/stages.py
from up_lab_worker.stage import PlanEntry, StageResult, StageRun, per_plan

def plan_stats(run: StageRun) -> StageResult:              # once per run
    valid = [p for p in run.plans if p.valid]
    (run.output_dir() / "notes.txt").write_text(f"{len(valid)} valid\n")
    return StageResult(run={"valid": len(valid)},
                       plans={p.index: {"length": len(p.actions)} for p in valid})

@per_plan                                                  # once per plan
def first_action(run: StageRun, plan: PlanEntry) -> dict:
    return {"first": str(plan.actions[0]) if plan.actions else None}

def compare(runs: list[StageRun]) -> dict[str, StageResult]:   # once per group
    scores = {r.run["run_id"]: r.previous("behaviour-spaces")["run"]["b_coverage"]
              for r in runs}
    best = max(scores.values())
    return {i: StageResult(run={"best": s == best}) for i, s in scores.items()}
```

A `StageRun` has `problem` and `plans` as Unified Planning objects (each
plan a `PlanEntry` with `index`, `plan`, `actions`, `valid`, `cost`,
`duplicate_of`, `file`), `options`, `run` (the `run.json`), `run_dir`,
`output_dir()` and `previous(stage)` (an earlier stage's output).

**Inputs.** Options may hold placeholders, filled in per run:
`${task.<name>}` (a task attribute, else a task field such as
`reference_cost`), `${request.<name>}`, `${variant.<name>}` and `${seed}`. A
placeholder that is the whole value keeps its type (a list or dict
attribute stays one); one with no value becomes `null`.

**Behaviour Spaces.** The built-in `behaviour-spaces` stage scores each
run's valid, distinct plans with
[Behaviour Spaces](https://github.com/MFaisalZaki/BehaviourSpaces4DiversityPlanning)
(installed in the stage's environment only): run values `b_coverage`,
`b_maxsum`, `b_maxmin`, `b_novelty` (`kappa` option, default 3), and per plan
its `behaviour` and each dimension's value. `rc`/`ru` resources may be
`{kinds: [truck]}` (the objects of those types, or of those unary
predicates in an untyped domain), a list of names, `{file: ...}` next to the
domain, or `(:resource ...)` lines; `fn` functions `{fluents: {fuel: [0, 100,
5]}}` (minimum, maximum and bin width, for that fluent of every object), a list
or a file; `uv` utility goals `{"delivered(p1)": 5}`, by default those of an
[oversubscription task](docs/architecture.md#oversubscription-tasks). A dimension whose input has no value
for a task is dropped for that task: the run values `dimensions` and
`dropped` say which were used, so compare distance-based indicators only
between runs with the same `dimensions`.

A function that raises marks its items `failed` (with the error in its
output), and is not tried again; stages after it skip those items. Changing
a stage's function, options or environment redoes it, and the stages after
it, at the next `uplab run`.

## Statistics plugin

`up-lab-stats` adds the planner comparisons of the benchmarking literature.
List the analyses you want under `analyses:` and render their queries (same
names unless noted) under `reports:`:

```yaml
analyses:
  - name: scores                    # built-in; here only to set an option
    options: {agile_base: 300}      # T of the agile score; default: the time limit (the IPC uses 300)
  - name: pairwise-tests
    options: {censor_factor: 1.0}
  - name: portfolio
reports:
  - {name: tests, query: builtin:pairwise-tests, render: csv}
  - {name: portfolio, query: builtin:portfolio, render: latex}
  - {name: anytime, query: builtin:anytime-quality, render: csv}
```

Variants are compared per request and over tasks. With several seeds, the
runs of a variant on a task are aggregated first: the task is covered if at
least half of the runs are, and its CPU time and cost are the means over the
covered runs. All analyses build on the built-in `reference-cost` and
`scores`, which always run first.

| Analysis | Computes | Options | Follows |
|---|---|---|---|
| `optimality-claims` | `uplab:wrongOptimalityClaim` on every run that claimed optimality: true if its best valid cost exceeds the task's reference cost. Query `wrong-claims` lists them. | | |
| `pairwise-tests` | For every pair of variants, two-sided tests: sign (binomial) test on coverage over the tasks only one side covers; Wilcoxon signed-rank on CPU time over the tasks at least one side covers, the other side counting as `censor_factor` x time limit; Wilcoxon signed-rank on best cost over the double hits. Sample size, wins of each side, statistic and p-value; no p-value when there is no difference. | `censor_factor` (1.0) | IPC 2011 analysis: Linares López, Jiménez Celorrio & García Olaya, AIJ 2015 (after Gerevini et al., AIJ 2009); `scipy.stats.binomtest`, `scipy.stats.wilcoxon` |
| `double-hits` | For every pair of variants: the number of tasks both cover and each side's mean CPU time, cost and quality score on these tasks. | | as above |
| `domain-scores` | Per variant and domain: coverage, domain-normalised coverage (fraction of the domain's tasks covered; overall the mean over domains) and Borda count (in each domain the best of `n` variants by coverage gets `n` points, the worst 1, ties share the mean of their points; summed over domains). | | Vallati, Chrpa & McCluskey, KER 2018 |
| `portfolio` | Virtual best solver per request (a task is covered if any variant covers it, with the best CPU time and cost); each variant's marginal contribution to its coverage (all variants minus all but this one) and Shapley value for the coverage game, exact up to 10 variants, else estimated from `samples` random orders. | `samples` (2000), `seed` (0) | Fréchette et al., AAAI 2016 |
| `lab-scores` | Per run `uplab:labTimeScore` and `uplab:labMemoryScore`: `(log v - log U) / (log L - log U)` with `v` clamped to `[L, U]`, 0 if not covered. Time: total CPU time, `L` = 1 s, `U` = time limit. Memory: peak memory, `L` = 2000 KB, `U` = memory limit. Query `lab-scores` sums them per variant and domain. | | Downward Lab (`score_total_time`, `score_memory`) |

The query `anytime-quality` returns every valid plan with the CPU time at
which it was found, its cost and the reference cost: the data of an anytime
quality curve. Its curve is not drawn; plot the exported tables with the
tool of your choice. The terms the analyses add to the vocabulary are in
`up_lab_stats/vocab.ttl`.

### Comparing plan sets

For `mode: planset` requests, scored by the `behaviour-spaces` stage:

```sh
uplab-plansets <exp-dir>        # --out <dir>, --stage <name>, --grace <s>, --labels <file>, --config <file>, --no-figures,
                                # --versus <score> <variant> <variant>
```

`--versus b_coverage mine other` (repeatable) compares two variants on a score,
instance by instance, with 0 for one that did not solve the instance.
`versus-<score>-{grid,row,column}.pdf` draw the instances with a symbol per
domain, above the diagonal where the first variant is better. The score 0 is a
band in which symbols are stacked, and symbols on the same spot are moved apart,
never across the diagonal; a domain has one symbol where several would overlap.
`versus-common-*` and `domain-wins-common.*` are the same for the instances both
solved. `totals.csv` and
`totals.tex` have both scores summed over the instances both solved.
`violin-<score>-{grid,row,column}.pdf` show the distribution of the scores on the
instances both solved, with the quartiles and the median.

`significance.*` tests the scores on the same instances: paired t-test and Wilcoxon signed-rank test, over the instances and, since those of a domain
resemble each other, over one mean gain per domain, with a bootstrap interval.
`significance-solved.*` tests who solves more: exact McNemar test, and Wilcoxon
over the domains. The p-values are Holm-adjusted over the table.
`runtime.*` compares the wall times on the same instances, as the geometric mean
of the ratio, with the tests on its logarithm, and `runtime-*` draw them: below
the diagonal the first is faster. They are wall times since the CPU time misses
processes that a planner stopped without waiting for them; `survival-wall-*` are
the survival plots with it. `gain-<score>.pdf` and `gains.csv` have the mean gain
of every domain. `domain-wins.csv` and `domain-wins.tex` list
the domains.

`results.*` and `outcomes-*` count how the runs ended, `errors.*` the kinds of
errors: the last line of the message, or what `--config` calls it. That YAML file
also has more comparisons, each written to its own directory of the output:

```yaml
comparisons:
  against-old: [[b_coverage, mine, old]]
errors:
  axioms: does not support axioms     # what it is called: pattern of the message
```

`--labels` names a YAML file from variants and requests to what the figures and
`results.tex` call them, in LaTeX (`mine: $M_{\texttt{fast}}$`, or
`b_coverage:mine: ...` for what it is called when compared on that score). The figures
need no LaTeX: matplotlib sets the labels, which may use what its mathtext knows
and `\texttt`.

It reads the runs' files, not the store, so it needs no `uplab collect` and
works on a copy of an experiment directory. A variant solves an instance (task
and seed) when it returned at least k distinct valid plans, in a run that ended
at most `--grace` seconds (5) after the time limit. It writes to
`<exp-dir>/analysis/plansets/`:

| File | Contents |
|---|---|
| `results.csv`, `results.tex` | How the runs ended, per request and variant: solved, fewer than k plans, error or unsupported, time-out, memory-out |
| `coverage.csv` | Per request and variant: instances solved, the mean of the domains' fractions, the same count on the instances no variant refused (`ERROR`, `UNSUPPORTED`), runs that were too late, runs per status |
| `domain-coverage.csv` | Instances solved per request, domain and variant |
| `diversity.csv` | Mean scores and CPU time over the instances every variant solved |
| `pairwise.csv` | Every pair of variants: sign test on the instances solved; Wilcoxon signed-rank tests on each score and the CPU time over the instances both solved; wins, ties, p-values and their Holm adjustment over the whole table |
| `solved.pdf`, `survival-{grid,row,column}.pdf`, `diversity.pdf` | The figures, the survival plot in three arrangements of its panels. Black and white: variants differ in marker, line pattern and hatching. They need `up-lab-stats[figures]`, which `setup.sh` installs |

## Development

```sh
uv sync
uv run pre-commit install    # checks on commit; tests before push
uv run pytest
```

Each commit runs ruff (lint and format, with no function above cyclomatic
complexity 7), mypy, basedpyright, deptry and a complexity gate (no function
above radon rank B, checked with xenon). A push also runs
the tests, which must cover at least 80% of the code. The GitHub workflow
`.github/workflows/checks.yml` runs the same checks.
