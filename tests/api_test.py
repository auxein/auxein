"""The public API of the `auxein` package, and the README quickstart (which must keep running)."""

import pkgutil
import re
import subprocess
import sys
import tomllib
import warnings
from importlib import metadata
from pathlib import Path

import pytest

import auxein

ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "Aggregator",
    "Backend",
    "BatchResult",
    "Binary",
    "BinarySpace",
    "Box",
    "Budget",
    "Categorical",
    "Chebyshev",
    "EpisodeEvaluator",
    "EpisodeResult",
    "FunctionEvaluator",
    "GeneticAlgorithm",
    "Integer",
    "IntegerSpace",
    "MixedSpace",
    "NSGA2",
    "Objective",
    "Progress",
    "RandomSearch",
    "Real",
    "RecordingDisabledWarning",
    "Result",
    "RunResult",
    "Scenario",
    "Scalarised",
    "ScenarioSet",
    "SequenceSpace",
    "Status",
    "StopRun",
    "StructuredGeneticAlgorithm",
    "VectorSetSpace",
    "VectorisedEvaluator",
    "WeightedSum",
    "__version__",
    "aresume",
    "arun",
    "best_by_scalarisation",
    "open_run",
    "resume",
    "run",
}


def test_the_public_api_is_the_agreed_list():
    assert set(auxein.__all__) == EXPECTED
    assert len(auxein.__all__) == len(set(auxein.__all__))


def test_a_star_import_exposes_exactly_all():
    namespace: dict[str, object] = {}
    exec("from auxein import *", namespace)
    assert set(namespace) - {"__builtins__"} == set(auxein.__all__)


def test_every_exported_name_is_the_object_of_its_subpackage():
    from auxein import backend, core, driver, evaluators, recording, spaces, strategies

    for module, names in (
        (backend, ["Backend"]),
        (core, ["BatchResult", "Objective", "Result", "Status"]),
        (driver, ["Budget", "Progress", "RecordingDisabledWarning", "RunResult", "StopRun", "arun", "run"]),
        (evaluators, ["FunctionEvaluator", "VectorisedEvaluator"]),
        (recording, ["open_run"]),
        (spaces, ["Box", "MixedSpace", "Real", "Integer", "Binary", "Categorical", "IntegerSpace", "BinarySpace", "VectorSetSpace"]),
        (strategies, ["GeneticAlgorithm", "NSGA2", "RandomSearch"]),
    ):
        for name in names:
            assert getattr(auxein, name) is getattr(module, name)


def test_there_is_one_source_of_truth_for_the_version():
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert auxein.__version__ == metadata.version("auxein") == declared
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", auxein.__version__)


def test_importing_auxein_does_not_configure_logging():
    code = "import logging; import auxein; root = logging.getLogger(); print(root.level, len(root.handlers))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.split() == ["30", "0"]  # the root logger is untouched: WARNING and no handlers


def test_the_package_has_exactly_the_documented_subpackages():
    subpackages = {module.name for module in pkgutil.iter_modules(auxein.__path__) if module.ispkg}
    expected = {
        "aggregators",
        "backend",
        "callbacks",
        "core",
        "driver",
        "environments",
        "evaluators",
        "execution",
        "random",
        "recording",
        "spaces",
        "strategies",
    }
    assert subpackages == expected
    assert not [module.name for module in pkgutil.iter_modules(auxein.__path__) if not module.ispkg]


def test_the_notebooks_directory_holds_exactly_the_four_introductory_notebooks():
    notebooks = {path.stem for path in (ROOT / "notebooks").glob("*.ipynb")}
    assert notebooks == {"rastrigin", "linear_regression", "logistic_regression", "polynomial_regression"}


# --- the README quickstart ---


def snippets() -> list[str]:
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(), flags=re.S)
    assert len(blocks) == 4, (
        "the README has four Python snippets: the quickstart, 'Watching a run' and 'Looking back at a run', which continue it, "
        "and 'Evolving a set of vectors', which stands alone"
    )
    return blocks


def quickstart() -> str:
    return snippets()[0]


def run_snippet(code: str, capsys: pytest.CaptureFixture[str]) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", auxein.RecordingDisabledWarning)
        exec(compile(code, "README.md", "exec"), {"__name__": "__main__"})
    return capsys.readouterr().out.split()


def test_the_readme_quickstart_runs(capsys: pytest.CaptureFixture[str]):
    out = run_snippet(quickstart(), capsys)
    best = float(out[0])
    assert 0 <= best < 20  # Rastrigin in 10 dimensions: the optimum is 0, a random point is around 100
    assert out[1].startswith("[")  # the genome of the best candidate, printed as an array


def test_the_readme_quickstart_warns_that_it_is_not_recorded():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec(compile(quickstart(), "README.md", "exec"), {"__name__": "__main__"})
    assert [w for w in caught if issubclass(w.category, auxein.RecordingDisabledWarning)]


def test_the_readme_quickstart_records_a_run_when_run_dir_is_uncommented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    code = quickstart()
    assert '# run_dir="runs/rastrigin"' in code
    monkeypatch.chdir(tmp_path)
    run_snippet(code.replace('# run_dir="runs/rastrigin"', 'run_dir="runs/rastrigin"'), capsys)
    with auxein.open_run(tmp_path / "runs" / "rastrigin") as recorded:
        assert recorded.metadata["status"] == "completed" and len(list(recorded.evaluations())) == 20_000


def test_the_readme_watching_example_continues_the_quickstart_and_prints_progress(capsys: pytest.CaptureFixture[str]):
    first, second, _, _ = snippets()
    namespace: dict[str, object] = {"__name__": "__main__"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", auxein.RecordingDisabledWarning)
        exec(compile(first, "README.md", "exec"), namespace)
        capsys.readouterr()
        exec(compile(second, "README.md", "exec"), namespace)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("gen     10 |") and "ETA" in lines[0] and lines[-1] in ("callback:good enough", "budget:evaluations")
    assert any(line.endswith("| done: callback:good enough") or line.endswith("| done: budget:evaluations") for line in lines)


def test_the_readme_looking_back_example_reads_the_recorded_quickstart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    first, _, third, _ = snippets()
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "__main__"}
    exec(compile(first.replace('# run_dir="runs/rastrigin"', 'run_dir="runs/rastrigin"'), "README.md", "exec"), namespace)
    capsys.readouterr()
    exec(compile(third, "README.md", "exec"), namespace)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("generation,step,evaluations,best,front_size")
    milestones = {str(k) for k in range(25, 401, 25)}
    champions = [line.split()[0] for line in lines if line.split() and line.split()[0] in milestones]
    assert champions == [str(k) for k in range(25, 401, 25)]  # 400 generations of 50: every 25th, the last among them


def test_the_readme_vector_set_example_finds_the_three_clusters(capsys: pytest.CaptureFixture[str]):
    out = run_snippet(snippets()[3], capsys)
    errors = {int(k): float(error) for k, error in zip(out[::2], out[1::2], strict=True)}
    assert {1, 2, 3} <= set(errors) and errors[2] > 3 * errors[3] and errors[3] < 0.1


def test_the_callback_helpers_are_in_auxein_callbacks_and_not_at_the_top_level():
    from auxein import callbacks

    assert set(callbacks.__all__) == {"ProgressHistory", "every", "every_evaluations", "print_progress", "stop_when"}
    assert not any(hasattr(auxein, name) for name in callbacks.__all__)
