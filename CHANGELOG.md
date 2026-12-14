# Changelog

## 0.4.0 (2026-12-14)

Sets of vectors as genomes, NSGA-II with four and five objectives, and a stricter check that a resumed run is the same run.

**Upgrading: some runs recorded with 0.3.x cannot be resumed.** Their description has changed, so `resume` stops with a
`ConfigurationMismatchError` that shows both. It happens when the recording has one of these: a `functools.partial`, a callable
object with a `describe()` or `__repr__`, or a method of such an object, as a fitness function; such a method, or a partial with
an array, as an aggregator source; a numpy function as either, if it was recorded with numpy 1.26; a factory function in a
`GymnasiumEnvironment`, or a partial in a `StepEnvironment`. Finish those runs with 0.3.3. Runs with plain functions resume as
before, every recording can still be read, and nothing in the API has been removed.

- **`VectorSetSpace`, sets of real vectors whose number evolves** (design doc §4.5): a genome is a `VectorSet`, an immutable
  `(k, d)` matrix of `min_length` to `max_length` items of a `Box`, stored in a canonical order, so that the same set always
  has the same bytes, and recorded exactly in base64, at about half the size of JSON numbers. An optional `repair` function
  keeps items on something thinner than the box, such as the unit sphere; it is part of the run's identity.
- **Default operators for it** in `NSGA2` and `StructuredGeneticAlgorithm` (design doc §3.3): perturb, insert, delete, split
  and merge mutations, each named in the origins of the children it makes, and `VectorSetCrossover`, which always keeps the
  items that both parents have. `vector_set_mutations()` gives the mix, to reweight or extend.
- A structured mutation may have `applies(genome, ctx)`, which says whether it can change a genome; a mix of operators then
  chooses among those that can. Operators without it behave as before.
- **`NSGA2` is tested and benchmarked with four and five objectives**, on DTLZ2 against pymoo's NSGA-II and random search
  (`benchmarks/reports/nsga2-0.4.0-dev/`): it is not worse than pymoo's and far better than random search. The algorithm is
  unchanged. Its docstring and design doc §15 say what to expect as the objectives grow.
- Fixed: **`PolynomialMutation` (the default of `NSGA2`) made NaN genes in a dimension whose bounds are the same number in the
  run's precision**, such as `[1, 1 + 1e-8]` in float32: it divided by the width, and the evaluations of those children
  failed. Such a gene is now left as it is; in every other dimension the operator is unchanged.
- Fixed: `SequenceMutation` and a `mutation=` mix of the structured strategies accepted probabilities that are infinite or NaN,
  or whose sum overflows, and then almost always chose the last operator. They are now a `ValueError`.
- Fixed: **a changed parameter of a method used as an aggregator source resumed silently.** `mean(Weighted(0.5).total)` was
  labelled `Weighted.total` for any weight. The label now starts with the object's `describe()` or its class's `__repr__`
  (design doc §6.5); the methods of objects with neither keep their labels. A run recorded before with such a source has a
  different description now, so resuming it is refused with a `ConfigurationMismatchError` that shows both labels.
- Fixed: **a changed parameter of a fitness function resumed silently** (#76). `FunctionEvaluator` and `VectorisedEvaluator`
  described the function by its name alone, and a `functools.partial` as just `partial`. The description now has the arguments
  of a partial, and the `describe()` or `__repr__` of a callable object or of the object of a method (design doc §5.3), so
  such a resume is refused. **A run recorded before with one of these cannot be resumed** (a `ConfigurationMismatchError` shows
  both descriptions); with a plain function nothing changes.
- Fixed: **a run of a `GymnasiumEnvironment` built from a factory function could not be resumed from another process**: its
  description held the function's memory address. And a `StepEnvironment` described a `functools.partial` as just `partial`,
  so a changed parameter of the world resumed silently. Both now describe the factory like a fitness function. Runs recorded
  with a factory function in the first or a partial in the second cannot be resumed with this version; an environment id, and
  a plain function or a class in a `StepEnvironment`, keep their descriptions.
- The descriptions of fitness functions, aggregator sources and repairs are the same in every process: no memory addresses, and
  sets in order. An array bound by a partial is shown by a digest of all its values, not by a shortened repr.
- Fixed: with numpy 1.26 a numpy function was described differently from numpy 2, both as a fitness function (`ufunc`, whichever
  it was) and as an aggregator source (`<ufunc 'absolute'>`): a changed function resumed silently, or an upgrade of numpy
  stopped a resume. It is now its name (`absolute`) with both. A run recorded with one on numpy 1.26 cannot be resumed with this version.
- The CI job for the lowest versions of the dependencies tested the newest ones, because `uv run` had installed them again. It
  now tests the lowest, and the whole suite passes with them.
- **A release whose tag, `pyproject.toml`, changelog and built wheel do not agree on the version is never published** (#55):
  `scripts/check_release.py` checks them, by hand before tagging, in CI on every pushed tag `v*`, and at the start of the release
  workflow. The tag `v0.3.1` was made on a commit whose version was still 0.3.0.

## 0.3.3 (2026-10-17)

The first version of the new core on PyPI, published on 2026-12-13.

- Fixed: **one Ctrl-C did not stop a run whose evaluator computes on the driver's thread** (a `VectorisedEvaluator`, a
  batched `EpisodeEvaluator`, inline). `asyncio.run` turns the first Ctrl-C into a cancellation of the driver's task, which is
  delivered only when the task yields to the event loop, and the live loop yielded only while replaying: the run went on to
  the end of its budget, and only a second Ctrl-C stopped it, in the middle of a batch. The driver now yields after every tell,
  so one Ctrl-C stops a run after the batch in progress, recorded as interrupted with a checkpoint (design doc §10.4).
- Fixed: **a changed parameter of an aggregator source resumed silently.** A reduction labelled a callable source by its
  `__qualname__`, so a callable object or a `functools.partial` got its class's name whatever its parameters
  (`mean(<Weighted>)` for any weight), the evaluator's description did not change, and `resume` accepted a run whose fitness
  weights had changed, re-judging the rest of it with the new ones. A source is now labelled by its `describe()`, its class's
  own `__repr__`, or, for a partial, its function and bound arguments (design doc §6.5); functions and objects without a
  description keep their labels. A run recorded before with such a source has a different description now, so resuming it
  is refused with a `ConfigurationMismatchError` that shows both labels.

## 0.3.2 (2026-10-14)

- **The generations of a recorded run, after the fact** (design doc §10.2): `RunReader` (from `auxein.open_run`) answers "what was the best genome at generation *k*?" and "how did fitness evolve?" from a run directory, without re-running anything. Generation *k* is the *k*-th tell across sessions, what `Progress.generation` counts. `generations()`, `generation_of(id)` (None for a candidate that was never told, such as a final batch cut by the budget), `best_up_to(k=None)` (the champion so far), `best_in(k)`, `pareto_front_up_to(k=None)`, `evaluations_in(k)`, `champions(every=n)` (the champion every *n* generations and at the last one, for rendering milestones) and `generation_history()` / `generation_history_csv()` (the rows of `ProgressHistory`, without `elapsed`). The answers are the run's: the recorded evaluations go through the driver's own ranking, now in `auxein.core.tracking` with the batch statistics, so `best_up_to(k)` and `pareto_front_up_to(k)` are `Progress.best` and `Progress.pareto_front` at generation *k*, and without *k* they are `RunResult.best` and `pareto_front`. Queries rank without decoding genomes and decode only what they return; `benchmarks/reader_queries.py` times them on a 300 × 200 × 2,000-float recording (0.5 s to index, then milliseconds).
- **Recording schema version 5:** each `tell` event names the batch it delivered (`first_id`, the id of its first candidate), and `candidates.event_seq` is indexed. **Runs recorded with version 4 cannot be resumed or read.**
- **Progress callbacks** (design doc §9.6): `run`, `arun`, `resume` and `aresume` take `callbacks`, callables that receive a read-only `Progress` snapshot after each tell has been recorded, told and checkpointed (once per generation in generation delivery) and once more, with `final=True`, when a run completes. The snapshot has the generation, evaluations used and remaining, elapsed time, `best` and `pareto_front`, the last told batch's statistics per objective in natural units (best, mean, median, worst; `OK`, `FAILED` and `TIMEOUT` counts; feasible fraction), status counts, speed and ETA, and whether the run is replaying. A callback returns `None` or `StopRun(reason)`, which ends the run with the stop reason `callback:<reason>`; such a run resumes and extends like any other. Callbacks also fire, with `replaying=True`, while a resumed run replays its recording; an error in a callback fails the run, which can be resumed once it is fixed; and without callbacks nothing is built and the event log is unchanged. `auxein.callbacks` has `every`, `every_evaluations`, `print_progress`, `stop_when` and `ProgressHistory`. `Progress` and `StopRun` are exported from `auxein`.
- **`MLPPolicy`, a neural-network policy decoder** (`auxein.environments`): a genome is the weights of a feed-forward network (`observation_size`, `hidden`, `outputs`, a `tanh`, `relu` or `identity` activation, and an output mode: `"linear"`, `"tanh"`, `Clip(low, high)`, `Tanh(low, high)` or `"argmax"`), laid out layer by layer (weight matrix `out × in`, then bias). `decode_batch` turns a whole `(n, d)` genome array into per-candidate networks on the array's own backend and device, with no host round trip, and `act_batch` applies each candidate's network to all of its observations (`(n, scenarios, agents, observation_size)` in, `(n, scenarios, agents, outputs)` out, as batched matrix products), so one genome controls a team of identical agents (parameter sharing). `decode` gives the agent of the per-episode path with the same numbers. `space(scale)` is a box with bounds scaled by fan-in, so the GA's uniform sampling is a Glorot-like initialisation. `BatchPolicy` is the protocol a batched environment can be written against, and `MLPPolicy.for_spaces` builds a policy from Gymnasium spaces (imported lazily). A `GeneticAlgorithm` evolves one with a four-unit hidden layer to balance CartPole. The GPU smoke suite decodes and acts on the device and probes its speed.
- Fixed: the torch cross-checks of the benchmark tests and one adapter assertion failed instead of skipping when torch is not installed. The 0.3.0 entry named `0.3.0.dev0` as its version.

## 0.3.0 (2026-10-10)

Auxein is rewritten around a new core, designed as a framework for evolving agents that act in environments (see the
[design document](docs/design/core.md)). **There is no backward compatibility with 0.x**: the old engine, its API and its
notebooks are gone from the repository, and remain available at the git tag [`v0.2.0`](https://github.com/auxein/auxein/tree/v0.2.0).
This is the first version of the new core, tagged `v0.3.0` but not published to PyPI: the first version of the new core there is 0.3.3. Known gap: the GPU smoke suite has been run on Apple Metal and on the CPU but not yet on CUDA (design doc §11.4, criterion 5).

What exists now:

- **Strategies ask, evaluators evaluate, the driver runs the loop.** `auxein.run` / `auxein.arun`, budgets in evaluations (and wall time and cost units), results with `best`, a Pareto front and a trace.
- **Evaluators:** `FunctionEvaluator` and `VectorisedEvaluator`; fitness functions return a number or an explicit `Result` / `BatchResult`.
- **Failures, timeouts and crashes:** `failure_policy="infeasible"` (the default) records an exception, a timeout or a worker crash as a `FAILED` or `TIMEOUT` evaluation that ranks last, and `"fail_fast"` stops at the first one. The first failure is shown at once with its traceback (`EvaluationFailureWarning`), and a run whose first 10 evaluations all fail is stopped (`initial_failure_guard`). A non-finite objective is a failure. `timeout=` is hard for `async def` and worker processes and soft for threads (abandoned daemon threads that never block exit). Process execution uses a pool of Auxein's own that kills a timed-out worker, survives a crashed one and leaves no orphan. `RunResult.status_counts` counts the outcomes. In the genetic algorithm a failed member is never a parent while there is another.
- **Concurrent evaluation:** `concurrency=N` and `executor="auto" | "inline" | "thread" | "process"` (processes are never automatic and always use `spawn`); `async def` functions run natively. `delivery="steady_state"` keeps a window of `batch_size` candidates in flight, and `deterministic=True` (the default) makes the event log identical whatever the number of workers; `deterministic=False` tells results as they finish. Evaluation streams (`rng_for`) are now numpy-backed on every backend.
- **Strategies:** `RandomSearch`, and a composable `GeneticAlgorithm` (tournament and SUS selection, intermediate and uniform recombination, Gaussian and self-adaptive mutation, plus selection of survivors, constraints supported). At equal budgets it beats the stored reference results on every problem of the benchmark suite, at a lower cost per evaluation: see the [comparison report](benchmarks/reports/core-ga-0.3.0-dev/report.md).
- **Backends:** numpy and PyTorch, float64 and float32, reproducible random streams derived from one seed. CPU runs are tested in CI; CUDA and Metal devices are covered by a GPU smoke suite that is run by hand (see below).
- **Search spaces:** `Box`, a bounded real vector with optional log scale.
- **Recording:** an opt-in run directory (`run_dir`) with metadata and an SQLite event log of candidates, lineage and evaluations, and a reader (`auxein.open_run`).
- **Checkpoints and resume:** with `run_dir`, the strategy's and the driver's state is checkpointed (JSON and arrays, no pickle, written atomically; `checkpoint_every`, `checkpoint_every_evaluations`, `keep_checkpoints`), also at the end and on interrupt, and `auxein.resume` / `auxein.aresume` continue a run that was interrupted, killed or finished. Resuming in deterministic mode replays the recording (recorded evaluations are never repeated, and a candidate that differs is an error naming it), so a killed run, or a finished run extended with a larger budget, has exactly the event log of the run that was never stopped. In throughput mode it truncates to the latest checkpoint and redoes. Only the budget may change; a lock file keeps two processes from writing to one run. The run directory has schema version 2 (older runs cannot be resumed), with `checkpoints`, a `resume` event and the sessions in `metadata.json`.
- **The agent layer:** `EpisodeEvaluator(decoder, environment, scenarios, aggregator)` evaluates agents by running them in every scenario of a `ScenarioSet` (seeded instances, fingerprinted, with selection and held-out splits) and turning the raw measurements of the episodes into objectives, constraints and descriptors with a declarative `Aggregator` (mean, worst case, quantile, CVaR). Environments run whole episodes (plain or `async def`), optionally batched on the array backend, and step-level `reset`/`step` worlds plug in through `StepEnvironment`. Every candidate faces the same world (common random numbers); a candidate fails if any of its episodes does; timeouts apply per episode. The per-scenario measurements are recorded (schema version 3, an `episodes` table), `RunReader.reaggregate` re-judges a recorded run with another aggregator without re-simulating, and `auxein.driver.evaluate_held_out` judges chosen candidates on held-out scenarios after a run. Runs of episode evaluators resume like any other.
- **Structured genomes:** a search space can have a codec (genome to canonical JSON and back), so that genomes that are not arrays are recorded, replayed byte for byte and checkpointed. `SequenceSpace` is a built-in variable-length space (tuples of items from a vocabulary, optionally unique), and `StructuredGeneticAlgorithm` evolves such genomes with the numeric GA's ranking, survivor selection and parent selection and with structure-aware operators (insert, delete, replace and swap mutations, one- and two-point cut-and-splice crossover). **External proposal operators** (the slot for LLM-driven mutation) are called through the run's log: each call is recorded with its output, cost and time, and replayed on resume or extension, so a resumed run never pays twice. The recording gets a **content-addressed genome store** in `events.sqlite` (schema version 4): genomes over 4 KiB are stored once by their SHA-256, which shrinks a run with large, repetitive genomes by 6 to 56 times. Functions in worker processes can now return a `Result`.
- **PyTorch everywhere:** every numeric code path (spaces, both strategies' ranking and selection, operators, the three evaluators, aggregators, checkpoints and the genome store for arrays) is tested on numpy and PyTorch, in float64 and float32: unit tests on all four configurations, integration tests (runs, kill and resume, failures, timeouts, episodes) on numpy-float64 and torch-float32. A statistical cross-check requires the torch GA to search as well as numpy's (Vargha–Delaney A₁₂ in [0.35, 0.65] on the sphere and Rastrigin), `quick.toml` runs a torch entry in CI, and the benchmark adapters take `backend`, `precision` and `device`. Fixed on the way: the structured GA read a random draw with `np.asarray`, which raises on CUDA and Metal tensors; CVaR put one scenario too many in the tail for some `alpha` (`cvar_upper(.., 0.07)` over 100 scenarios); sigma-scaled selection lost all selection pressure when one objective overflowed float32. **The GPU smoke suite** (`tests/gpu/`, `uv run pytest -m gpu --device mps`) checks backends, streams, spaces, runs, the batched point mass and checkpoint/resume on a device, times a CPU-against-device probe, and writes a report to `docs/gpu-smoke/`. It has been run on Apple Metal; a CUDA run is pending. The design document now states the reproducibility scope across CPU architectures (float32 results are not portable between arm64 and x86-64).
- **Mixed search spaces:** `MixedSpace` combines `Real` (optionally log-scale), `Integer`, `Binary` and `Categorical` dimensions by name in one array genome (integers as integral floats, categories as indices), so recording, replay, the genome store, GPUs and `VectorisedEvaluator` work unchanged; `values` and `columns` decode genomes for user code, `IntegerSpace` and `BinarySpace` are shortcuts, and integer bounds that the run's precision cannot hold (float32 beyond 2²⁴) are refused when the run starts. `RandomSearch` and the numeric `GeneticAlgorithm` work on them; the GA applies MIES-style operators by type (integer steps as the difference of two geometric variables with an adapted mean step that has a floor, bit flips, categorical resampling to a different category, discrete recombination) and keeps its results on a `Box` byte-identical.
- **Multi-objective optimisation:** `NSGA2`, the standard NSGA-II (Deb et al.), on `Box`, `MixedSpace` and `SequenceSpace`: "plus" selection by non-dominated sorting and crowding distance with Deb's constrained domination (failed evaluations last), parents by binary tournament on the crowded-comparison order (through the unchanged `TournamentSelection`), defaults that are the textbook ones (population 100, simulated binary crossover η = 15 with probability 0.9, polynomial mutation η = 20), the same contract and exact `state_dict` continuation as the GAs, vectorised on the backend. `SimulatedBinaryCrossover` and `PolynomialMutation` are numeric operators the GA can use too. **Scalarisation:** `Scalarised(strategy, scalarisation)` runs any single-objective strategy on a multi-objective problem with `WeightedSum` or `Chebyshev` (an explicit reference point), while the recording and `RunResult` keep every objective; `best_by_scalarisation` finds the winner. The benchmark harness has a multi-objective family (ZDT1-3, DTLZ2; hypervolume and IGD+; pymoo as the benchmark-only reference): `NSGA2` is significantly ahead of pymoo's NSGA-II and of random search on all four problems (see the [report](benchmarks/reports/nsga2-0.3.0-dev/report.md)). The driver's Pareto archive is now vectorised.
- **External strategies, the Gymnasium adapter and the notebooks (the last step of the roadmap):** `PycmaStrategy` wraps pycma's CMA-ES (`pip install auxein[cma]`): single-objective, `Box` only, no constraints, bounds through pycma's own handling, failed evaluations told as the worst finite value of the generation plus a margin, and **all of its randomness from the strategy's own stream** (numpy's global generator is never touched). pycma's state cannot be saved without pickle, so the new capability flag `StrategyCapabilities.supports_checkpoints=False` makes the driver write no checkpoints for it, and a resumed run replays the recording from the start without evaluating again. `GymnasiumEnvironment` (`pip install auxein[gymnasium]`) runs a Gymnasium environment through `StepEnvironment`, with each episode's reset seed derived from its scenario so that every candidate faces the same initial state, and `LinearPolicy` is a minimal linear decoder (a `GeneticAlgorithm` evolves one that balances CartPole, 475 or more on held-out scenarios). Four executed notebooks in `notebooks/` (Rastrigin, linear regression, logistic regression, polynomial regression) are the introductory documentation, run in CI with nbmake. The benchmark harness has an `auxein-pycma` entry, cross-checked against raw pycma. The README lists what Auxein offers.
- **A benchmark harness** (`benchmarks/`), with frozen reference results.
- Version `0.3.0`, strict typing across the package, and a global-random-state ban enforced by a test.

## 0.2.0

### Behaviour changes

- `Fps` now raises `ValueError` when any fitness is negative or when the total fitness is zero. Previously it silently favoured the *worst* individual for negative fitness. Use `FpsWithWindowing` or `SigmaScaling` for negative fitness (e.g. with `GlobalMinimum` or the regression fitness functions).
- `MaximumLikelihood` now returns the log-likelihood `Σ y·log(p) + (1−y)·log(1−p)`, with `p` clipped to `[1e-12, 1 − 1e-12]`, instead of a sum of probabilities. Fitness values are now `<= 0`.
- `build_individual(dna)` now defaults the mask to ones (it used to be empty), also when an empty mask is passed. `Genotype` raises `ValueError` if the mask and dna lengths differ.
- `Mutation` extension now appends the existing step size (`mask[-1]`) to the mask, instead of a fresh random value, so `SelfAdaptiveSingleStep` keeps a single shared step size.
- `MatrixRecombination` now really crosses over: the matrices are flattened to 1-D before they are handed to the inner recombination. It also calls `Recombination.__init__`, so it has an `allow_uneven` attribute.
- `StochasticUniversalSampling.select` validates its input (same lengths, finite, non-negative, positive sum) and normalises the probabilities, raising `ValueError` otherwise.
- `polynomial_fit` requires `x` to be a `np.ndarray` of size 1; the coefficients may be a list.
- Importing `auxein` no longer configures global logging (`logging.basicConfig` was removed). `Static` logs through `logging.getLogger("auxein.playgrounds.static")`.
- `FixedVariance` mutation draws its noise with a single vectorised call, so results for a given seed differ from previous versions.

### Fixes

- `StochasticUniversalSampling` no longer loops forever on NaN probabilities or when rounding leaves the cumulative sum just below the last pointer.
- `FpsWithWindowing` and `SigmaScaling` return a uniform distribution on a converged population instead of NaN.
- `ReplaceWorst` no longer crashes when fewer offspring than `offspring_size` are available (e.g. after pruning), no longer shrinks the population on failure, and is a no-op with no offspring.
- `SelfAdaptiveSingleStep` no longer crashes on individuals built without a mask.
- `Population.get_full_genome` supports populations of individuals with different dimensions, which fixes `Static.train` for variable-dimension populations.
- `auxein.fitness` exports `MaximumLikelihood` (and `MultipleLinearRegression` only once).
- `SigmaScaling` computes the population mean and standard deviation once per call instead of once per individual.

### Tooling and packaging

- Python 3.11+ is required; tested on 3.11, 3.12, 3.13 and 3.14. numpy is `>=1.26` (it was pinned to `1.24.3`).
- Poetry replaced by uv and hatchling; flake8 replaced by ruff (`E, F, W, B, UP, I`); pyright is clean and enforced in CI.
- The package ships a `py.typed` marker.
- GitHub Actions replaces Travis. CI runs the tests on every supported Python version, a lowest-direct-dependencies job, linting, type checking and the example notebooks.
- The example notebooks were fixed, re-executed and are now run in CI.
