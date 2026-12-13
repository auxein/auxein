"""Vector sets through the driver: what `NSGA2` finds on the mixture fixture, recording, resuming and killing (design doc §4.5)."""

import json
import signal
import sqlite3
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import auxein
from auxein.driver import ConfigurationMismatchError
from auxein.recording import open_run
from auxein.spaces import VectorSet, VectorSetSpace
from tests.driver.resume_test import comparable, same_result
from tests.support import mixture as mx
from tests.support.fixtures import integration_backend
from tests.support.reading import peek
from tests.support.resumable import backend_config, settings

ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.usefixtures("use_corner_backend"),
    pytest.mark.filterwarnings("ignore::auxein.RecordingDisabledWarning"),
]

TOLERANCE = 0.3
"""A third of the smallest distance between two true centres: an item this near to a centre belongs to it and to no other."""


def shrunk(item: np.ndarray, by: float) -> np.ndarray:
    return item * by


class Shrinker:
    """A repair that is a method of a parameterised object."""

    def __init__(self, by: float) -> None:
        self.by = by

    def __repr__(self) -> str:
        return f"Shrinker(by={self.by})"

    def shrink(self, item: np.ndarray) -> np.ndarray:
        return item * self.by


def arguments(run_dir: Path | None, **over: Any) -> dict[str, Any]:
    settings_: dict[str, Any] = {
        "strategy": auxein.NSGA2(population_size=20, offspring_size=20),
        "evaluator": auxein.FunctionEvaluator(mx.MixtureFitness(0)),
        "space": mx.SPACE,
        "objectives": mx.OBJECTIVES,
        "seed": 3,
        "batch_size": 20,
        "backend": integration_backend(),
        "run_dir": run_dir,
    }
    settings_.update(over)
    return settings_


@pytest.mark.parametrize("seed", [0, 5, 10])
def test_nsga2_finds_the_true_components_and_where_they_are(seed: int):
    """The number of items is an objective, so the true *number* is on the front of almost any run, random search included;
    the test is that the set of that size has an item at every true centre. Three components at a quarter of the budget of
    the 25-seed experiment of design doc §4.5, with 3 to 7 components, which is too long for a test."""
    result = mx.solve(auxein.NSGA2(), seed, 10_000, integration_backend())
    assert mx.worst_miss((e.candidate.genome for e in result.pareto_front), seed) < TOLERANCE


def test_random_search_does_not():
    result = mx.solve(auxein.RandomSearch(), 0, 10_000, integration_backend())
    assert mx.worst_miss((e.candidate.genome for e in result.pareto_front), 0) > 2 * TOLERANCE


def test_genomes_are_recorded_exactly_and_the_front_decodes_from_the_recording(tmp_path: Path):
    result = auxein.run(budget=auxein.Budget(evaluations=200), **arguments(tmp_path / "r"))
    with open_run(tmp_path / "r", codec=mx.SPACE.codec) as run:
        genomes = {e.candidate_id: e.genome for e in run.evaluations()}
        front = run.pareto_front_up_to()
    assert len(genomes) == 200 and all(isinstance(g, VectorSet) and mx.SPACE.contains(g) for g in genomes.values())
    assert [e.genome for e in front] == [e.candidate.genome for e in result.pareto_front]
    precision = integration_backend().precision
    assert all(str(g.vectors.dtype) == precision for g in genomes.values())  # type: ignore[attr-defined]


@pytest.mark.parametrize(("executor", "concurrency"), [("thread", 4), ("process", 3)])
def test_the_run_is_the_same_with_every_executor(executor: Any, concurrency: int):
    """The genomes pickle to worker processes and back."""
    base = auxein.run(budget=auxein.Budget(evaluations=120), delivery="steady_state", **arguments(None))
    other = auxein.run(
        budget=auxein.Budget(evaluations=120), delivery="steady_state", concurrency=concurrency, executor=executor, **arguments(None)
    )
    same_result(base, other)
    assert [e.candidate.genome for e in base.pareto_front] == [e.candidate.genome for e in other.pareto_front]


@pytest.mark.parametrize("delivery", ["generation", "steady_state"])
def test_extending_a_run_gives_the_run_a_larger_budget_would_have_made(tmp_path: Path, delivery: Any):
    auxein.run(budget=auxein.Budget(evaluations=130), delivery=delivery, **arguments(tmp_path / "a"))
    extended = auxein.resume(budget=auxein.Budget(evaluations=300), delivery=delivery, **arguments(tmp_path / "a"))
    reference = auxein.run(budget=auxein.Budget(evaluations=300), delivery=delivery, **arguments(tmp_path / "b"))
    assert comparable(tmp_path / "a") == comparable(tmp_path / "b")
    same_result(extended, reference)


def test_random_search_extends_too_when_the_first_budget_cut_a_batch(tmp_path: Path):
    """The shorter last ask of the first run must be the start of the longer one: the space samples one genome after the other."""
    for name, evaluations, start in (("a", 50, auxein.run), ("a", 100, auxein.resume), ("b", 100, auxein.run)):
        start(budget=auxein.Budget(evaluations=evaluations), **arguments(tmp_path / name, strategy=auxein.RandomSearch()))
    assert comparable(tmp_path / "a") == comparable(tmp_path / "b")


def test_a_changed_space_or_repair_is_refused_on_resume(tmp_path: Path):
    def space(by: float, longest: int = 12) -> VectorSetSpace:
        return VectorSetSpace(mx.SPACE.item, 1, longest, repair=partial(shrunk, by=by))

    auxein.run(budget=auxein.Budget(evaluations=40), **arguments(tmp_path / "r", space=space(0.9)))
    for changed in (space(0.8), space(0.9, longest=11), mx.SPACE):
        with pytest.raises(ConfigurationMismatchError, match="problem.space: recorded"):
            auxein.resume(budget=auxein.Budget(evaluations=80), **arguments(tmp_path / "r", space=changed))
    auxein.resume(budget=auxein.Budget(evaluations=80), **arguments(tmp_path / "r", space=space(0.9)))


def test_a_repair_that_is_a_method_of_a_changed_object_is_refused_on_resume(tmp_path: Path):
    def space(by: float) -> VectorSetSpace:
        return VectorSetSpace(mx.SPACE.item, 1, 12, repair=Shrinker(by).shrink)

    auxein.run(budget=auxein.Budget(evaluations=40), **arguments(tmp_path / "r", space=space(0.9)))
    with pytest.raises(ConfigurationMismatchError, match=r"Shrinker\(by=0.9\).shrink"):
        auxein.resume(budget=auxein.Budget(evaluations=80), **arguments(tmp_path / "r", space=space(0.8)))
    auxein.resume(budget=auxein.Budget(evaluations=80), **arguments(tmp_path / "r", space=space(0.9)))


def test_checkpoints_hold_no_pickle(tmp_path: Path):
    auxein.run(budget=auxein.Budget(evaluations=100), checkpoint_every_evaluations=40, **arguments(tmp_path / "r"))
    saved = sorted((tmp_path / "r" / "checkpoints").glob("ckpt-*"))
    assert saved
    for checkpoint in saved:
        assert {p.name for p in checkpoint.iterdir()} <= {"state.json", "arrays.npz"}
        state = json.loads((checkpoint / "state.json").read_text())
        assert '"data"' in json.dumps(state)  # the population, through the codec
        with np.load(checkpoint / "arrays.npz", allow_pickle=False) as arrays:
            assert all(arrays[name].dtype != object for name in arrays.files)


def recorded(run_dir: Path) -> int:
    try:
        db = sqlite3.connect(f"file:{run_dir / 'events.sqlite'}?mode=ro", uri=True)
        try:
            return int(db.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0])
        finally:
            db.close()
    except sqlite3.Error:
        return -1


@pytest.mark.parametrize(
    ("config", "kill_after"),
    [
        ({"delivery": "generation", "executor": "inline", "concurrency": 1}, 70),
        ({"delivery": "steady_state", "executor": "thread", "concurrency": 4}, 90),
    ],
)
def test_a_killed_run_resumes_to_the_identical_event_log(tmp_path: Path, config: dict[str, Any], kill_after: int):
    total, run_dir = 220, tmp_path / "run"
    full = {
        "strategy": "nsga2",
        "evaluator": "mixture",
        "run_dir": str(run_dir),
        "evaluations": total,
        "backend": backend_config(integration_backend()),
        **config,
    }
    command = [sys.executable, "-m", "tests.support.resume_cli"]
    victim = subprocess.Popen([*command, json.dumps(full)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 120
    try:
        while victim.poll() is None and recorded(run_dir) < kill_after and time.monotonic() < deadline:
            time.sleep(0.003)
        victim.send_signal(signal.SIGKILL)
        victim.wait(timeout=30)
    finally:
        if victim.poll() is None:
            victim.kill()
            victim.wait()
    assert kill_after <= recorded(run_dir) < total  # it was really killed in the middle
    resumed = json.dumps({**full, "resume": True})
    survivor = subprocess.run([*command, resumed], cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert survivor.returncode == 0, survivor.stderr[-3000:]
    reference = tmp_path / "reference"
    auxein.run(budget=auxein.Budget(evaluations=total), **settings({**full, "run_dir": str(reference)}))
    assert comparable(run_dir) == comparable(reference)
    assert peek(run_dir).metadata["status"] == "completed"
