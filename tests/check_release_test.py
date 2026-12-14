"""The check that a release tag, the package version and the changelog agree (`scripts/check_release.py`)."""

import pytest

from scripts import check_release
from scripts.check_release import find_problems, main, sections

PYPROJECT = '[project]\nname = "auxein"\nversion = "0.4.0"\n'
RELEASED = "# Changelog\n\n## 0.4.0 (2026-12-15)\n\n- A new thing.\n\n## 0.3.3 (2026-10-17)\n\n- An old one.\n"


def test_a_tag_that_matches_the_version_and_the_changelog_is_fine():
    assert find_problems("v0.4.0", PYPROJECT, RELEASED) == []


def test_an_empty_unreleased_section_is_fine():
    assert find_problems("v0.4.0", PYPROJECT, RELEASED.replace("## 0.4.0", "## Unreleased\n\n## 0.4.0")) == []


@pytest.mark.parametrize("tag", ["v0.3.3", "v0.4", "v0.4.0.1", "v0.4.0-rc1", "0.4.0", "V0.4.0"])
def test_a_tag_of_another_version_or_form_is_a_problem(tag: str):
    problems = find_problems(tag, PYPROJECT, RELEASED)
    assert f"the tag is {tag}, but the version in pyproject.toml is 0.4.0" in problems[0]


@pytest.mark.parametrize("changelog", [RELEASED.replace("0.4.0", "0.4.0.1"), RELEASED.replace("- A new thing.", ""), "# Changelog\n"])
def test_a_changelog_without_the_section_of_the_version_is_a_problem(changelog: str):
    (problem,) = find_problems("v0.4.0", PYPROJECT, changelog)
    assert "no section `## 0.4.0`" in problem


def test_unreleased_entries_are_a_problem():
    (problem,) = find_problems("v0.4.0", PYPROJECT, RELEASED.replace("## 0.4.0", "## Unreleased\n\n- Forgotten.\n\n## 0.4.0"))
    assert "entries under `## Unreleased`" in problem


def test_every_problem_is_reported_at_once():
    """As `v0.3.1` was: tagged with the version of the release before, and its changes still under Unreleased."""
    problems = find_problems("v0.4.1", PYPROJECT, RELEASED.replace("## 0.4.0", "## Unreleased\n\n- New.\n\n## 0.4.0"))
    assert len(problems) == 3


def test_subheadings_belong_to_their_section():
    found = sections("# Changelog\n\n## 0.4.0 (2026-12-15)\n\n### Fixed\n\n- This.\n\n## 0.3.3\n")
    assert found == {"0.4.0": "### Fixed\n\n- This.", "0.3.3": ""}


@pytest.mark.parametrize(("built", "code"), [("0.4.0", 0), ("0.3.3", 1)])
def test_the_built_wheel_must_have_the_version_too(
    built: str, code: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(check_release, "find_problems", lambda *files: [])
    monkeypatch.setattr(check_release, "wheel_version", lambda root: built)
    assert main(["v0.4.0"]) == code
    assert ("the built wheel says that its version is 0.3.3" in capsys.readouterr().err) == (code == 1)


def test_nothing_is_built_when_the_files_disagree(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(check_release, "wheel_version", lambda root: pytest.fail("built"))
    assert main(["v0.0.0"]) == 1
    assert "error: the tag is v0.0.0" in capsys.readouterr().err
