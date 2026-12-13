"""The run that tests kill and resume (started as `python -m tests.support.resume_cli '<json>'`).

The configuration names a strategy, a delivery, an executor and so on; the run is recorded in `run_dir`. Every call of the
evaluation function appends a line to the file named by `AUXEIN_CALL_LOG`, if it is set, in the worker process or the
driver's, so that a test can count how often the function really ran.
"""

import os
import time
from typing import Any

import numpy as np

import auxein
from auxein.backend import backend_of
from auxein.strategies.ga import GeneticAlgorithm
from auxein.strategies.structured import ExternalMutation, SequenceMutation
from tests.support import mixed, mixture, multiobjective, pointmass, sequences, team
from tests.support.pointmass import PointMassEnvironment
from tests.support.sequences import FakeLLM


def logged_sphere(genome: np.ndarray) -> float:
    """A sphere that takes about 3 ms, so that a run is long enough to be killed in the middle, and that logs each call."""
    path = os.environ.get("AUXEIN_CALL_LOG")
    if path:
        with open(path, "a") as handle:
            handle.write("x\n")
    time.sleep(0.003)
    return float((genome * genome).sum())


def logged_mixed(genome: Any) -> Any:
    """The mixed-variable fixture for one genome, taking about 3 ms and logging each call like `logged_sphere`."""
    path = os.environ.get("AUXEIN_CALL_LOG")
    if path:
        with open(path, "a") as handle:
            handle.write("x\n")
    time.sleep(0.003)
    return mixed.evaluate_one(genome, backend_of(genome))


def logged_zdt1(genome: Any) -> Any:
    """ZDT1 for one genome (two objectives), taking about 3 ms and logging each call like `logged_sphere`."""
    path = os.environ.get("AUXEIN_CALL_LOG")
    if path:
        with open(path, "a") as handle:
            handle.write("x\n")
    time.sleep(0.003)
    f1, f2 = multiobjective.zdt1(backend_of(genome).to_numpy(genome)[None, :])[0]
    return auxein.Result({"f1": float(f1), "f2": float(f2)})


class LoggedPointMass(PointMassEnvironment):
    """The point mass, logging each episode it really runs (see `AUXEIN_CALL_LOG`), and taking a moment so that runs can be killed."""

    def run_episode(self, agents: Any, scenario: Any, rng: Any) -> Any:
        path = os.environ.get("AUXEIN_CALL_LOG")
        if path:
            with open(path, "a") as handle:
                handle.write("x\n")
        time.sleep(0.0005)
        return super().run_episode(agents, scenario, rng)

    def __repr__(self) -> str:
        return "LoggedPointMass()"


class LoggedTeam(team.TeamEnvironment):
    """The team of point masses, taking a moment per batch so that a run can be killed in the middle (see `AUXEIN_CALL_LOG`)."""

    def run_batch(self, agents: Any, scenarios: Any, rng: Any) -> Any:
        path = os.environ.get("AUXEIN_CALL_LOG")
        if path:
            with open(path, "a") as handle:
                handle.write("x\n")
        time.sleep(0.02)
        return super().run_batch(agents, scenarios, rng)

    def __repr__(self) -> str:
        return "LoggedTeam()"


def strategy_for(name: str) -> Any:
    if name == "random":
        return auxein.RandomSearch()
    if name == "nsga2":
        return auxein.NSGA2(population_size=12, offspring_size=12)
    if name == "structured":
        return auxein.StructuredGeneticAlgorithm(population_size=12, offspring_size=12)
    if name == "structured-llm":
        mixed = [(SequenceMutation(), 2.0), (ExternalMutation(FakeLLM()), 1.0)]
        return auxein.StructuredGeneticAlgorithm(population_size=12, offspring_size=12, mutation=mixed)
    return GeneticAlgorithm(population_size=12, offspring_size=12)


def backend_config(backend: auxein.Backend) -> list[str]:
    """A backend as the JSON a test passes to the subprocess that runs the configuration (`config["backend"]`)."""
    return [backend.name, backend.precision]


def settings(config: dict[str, Any]) -> dict[str, Any]:
    """The arguments of `run` and `resume` for a configuration. The evaluator is built by the caller's module."""
    name, precision = config.get("backend", ["numpy", "float64"])
    if config.get("evaluator") == "episode":
        evaluator: Any = auxein.EpisodeEvaluator(
            pointmass.GainsDecoder() if config.get("batched") else pointmass.PerEpisodeDecoder(),
            LoggedPointMass(),
            pointmass.scenario_set(config.get("scenarios", 4)),
            pointmass.aggregator(),
        )
        problem: dict[str, Any] = {
            "space": pointmass.SPACE,
            "objectives": [auxein.Objective("error")],
            "constraints": ["overshoot"],
            "descriptors": ["success_rate"],
        }
    elif config.get("evaluator") == "team":
        evaluator = auxein.EpisodeEvaluator(team.POLICY, LoggedTeam(), team.scenario_set(config.get("scenarios", 4)), team.aggregator())
        problem = {"space": team.POLICY.space(), "objectives": [auxein.Objective("error")], "descriptors": ["success_rate"]}
    elif config.get("evaluator") == "biobjective":
        evaluator = auxein.FunctionEvaluator(logged_zdt1)
        problem = {"space": multiobjective.ZDT_SPACE, "objectives": [multiobjective.F1, multiobjective.F2]}
    elif config.get("evaluator") == "mixture":
        evaluator = auxein.FunctionEvaluator(mixture.LoggedMixture(0))
        problem = {"space": mixture.SPACE, "objectives": list(mixture.OBJECTIVES)}
    elif config.get("evaluator") == "mixed":
        evaluator = auxein.FunctionEvaluator(logged_mixed)
        problem = {"space": mixed.SPACE, "objectives": [auxein.Objective("value")], "constraints": ["too_big"]}
    elif config.get("evaluator") == "sequence":
        evaluator = auxein.FunctionEvaluator(sequences.distance)
        problem = {"space": sequences.SPACE, "objectives": [auxein.Objective("distance")], "constraints": ["too_long"]}
    else:
        evaluator = auxein.FunctionEvaluator(logged_sphere)
        problem = {"space": auxein.Box(-5.0, 5.0, dim=4)}
    return {
        **problem,
        "strategy": strategy_for(config["strategy"]),
        "evaluator": evaluator,
        "seed": config.get("seed", 5),
        "batch_size": config.get("batch_size", 10),
        "concurrency": config.get("concurrency", 1),
        "executor": config.get("executor", "auto"),
        "delivery": config.get("delivery"),
        "deterministic": config.get("deterministic", True),
        "run_dir": config["run_dir"],
        "backend": auxein.Backend(name, "cpu", precision),
        "checkpoint_every_evaluations": config.get("checkpoint_every_evaluations", 40),
        "checkpoint_every": config.get("checkpoint_every"),
        "keep_checkpoints": config.get("keep_checkpoints"),
        "genome_store_threshold": config.get("genome_store_threshold", 4096),
    }
