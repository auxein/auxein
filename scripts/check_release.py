"""Check that a release tag, the package version and the changelog agree: `uv run python scripts/check_release.py v0.4.0`.

Run it by hand before tagging. CI runs it on every pushed tag `v*`, and the release workflow before it builds anything.
"""

import argparse
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sections(changelog: str) -> dict[str, str]:
    """The text under each `## ` heading, by the first word of the heading: a version, or `Unreleased`."""
    parts = re.split(r"^## +(\S+).*$", changelog, flags=re.MULTILINE)
    return dict(zip(parts[1::2], (text.strip() for text in parts[2::2]), strict=True))


def find_problems(tag: str, pyproject: str, changelog: str) -> list[str]:
    """What is wrong with releasing `tag` from a tree with these two files, one message each. Empty if nothing is."""
    version = str(tomllib.loads(pyproject)["project"]["version"])
    problems: list[str] = []
    if tag != f"v{version}":
        problems.append(f"the tag is {tag}, but the version in pyproject.toml is {version}: its tag is v{version}")
    found = sections(changelog)
    released = tag.removeprefix("v")
    if not found.get(released):
        problems.append(f"CHANGELOG.md has no section `## {released}`, or it is empty")
    if found.get("Unreleased"):
        problems.append("CHANGELOG.md still has entries under `## Unreleased`: move them to the section of the version")
    return problems


def wheel_version(root: Path) -> str:
    """`auxein.__version__` of the wheel built from `root`, installed in a clean environment."""
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(["uv", "build", "--quiet", "--wheel", "--out-dir", directory, str(root)], check=True)
        (wheel,) = Path(directory).glob("*.whl")
        # `-I` and the working directory keep the source tree out of the import path: the wheel must be what is imported
        command = ["uv", "run", "--quiet", "--isolated", "--no-project", "--with", str(wheel)]
        command += ["python", "-I", "-c", "import auxein; print(auxein.__version__)"]
        return subprocess.run(command, cwd=directory, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that a release tag, the package version and the changelog agree.")
    parser.add_argument("tag", help="the tag of the release, such as v0.4.0")
    tag = str(parser.parse_args(arguments).tag)
    problems = find_problems(tag, (ROOT / "pyproject.toml").read_text("utf-8"), (ROOT / "CHANGELOG.md").read_text("utf-8"))
    if not problems:  # the build takes a while, and can only tell something new when the files agree
        built = wheel_version(ROOT)
        if tag != f"v{built}":
            problems.append(f"the tag is {tag}, but the built wheel says that its version is {built}")
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if not problems:
        print(f"{tag}: the tag, pyproject.toml, CHANGELOG.md and the built wheel agree")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
