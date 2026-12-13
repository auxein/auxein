"""Resume refuses a fitness function whose parameters changed (design doc §5.3, §10.4)."""

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import auxein
from auxein.driver import ConfigurationMismatchError
from tests.support.fixtures import integration_backend

pytestmark = pytest.mark.usefixtures("use_corner_backend")


def loss(x: Any, weight: float) -> Any:
    return weight * (x * x).sum(-1)


def plain(x: Any) -> Any:
    return (x * x).sum(-1)


def distance(x: Any, data: np.ndarray) -> Any:
    return (x * x).sum(-1) + float(data.sum())


class Loss:
    def __init__(self, weight: float) -> None:
        self.weight = weight

    def __repr__(self) -> str:
        return f"Loss(weight={self.weight})"

    def __call__(self, x: Any) -> Any:
        return loss(x, self.weight)

    def compute(self, x: Any) -> Any:
        return loss(x, self.weight)


def go(start: Any, evaluator: Any, evaluations: int, run_dir: Path) -> Any:
    return start(
        strategy=auxein.GeneticAlgorithm(10, 10),
        evaluator=evaluator,
        space=auxein.Box(-1.0, 1.0, dim=2),
        budget=auxein.Budget(evaluations=evaluations),
        seed=1,
        batch_size=10,
        backend=integration_backend(),
        run_dir=run_dir,
    )


EVALUATORS = [auxein.FunctionEvaluator, auxein.VectorisedEvaluator]


@pytest.mark.parametrize("evaluator", EVALUATORS)
@pytest.mark.parametrize(
    "make",
    [
        lambda weight: partial(loss, weight=weight),
        Loss,
        lambda weight: Loss(weight).compute,
        lambda weight: partial(distance, data=np.where(np.arange(5000) == 2500, weight, 0.0)),
    ],
    ids=["partial", "object", "method", "data"],
)
def test_a_changed_parameter_is_refused_and_the_same_one_resumes(evaluator: Any, make: Any, tmp_path: Path):
    go(auxein.run, evaluator(make(1.0)), 20, tmp_path / "r")
    with pytest.raises(ConfigurationMismatchError, match="evaluator"):
        go(auxein.resume, evaluator(make(100.0)), 40, tmp_path / "r")
    assert go(auxein.resume, evaluator(make(1.0)), 40, tmp_path / "r").evaluations_used == 40


@pytest.mark.parametrize("evaluator", EVALUATORS)
def test_plain_functions_keep_the_label_of_earlier_recordings(evaluator: Any):
    assert repr(evaluator(plain)) == f"{evaluator.__name__}(fn=plain, uses_rng=False)"
    inner = "test_plain_functions_keep_the_label_of_earlier_recordings.<locals>.<lambda>"
    assert repr(evaluator(lambda x: 0.0)) == f"{evaluator.__name__}(fn={inner}, uses_rng=False)"
