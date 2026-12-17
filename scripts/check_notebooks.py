"""Run Ruff on tracked notebooks changed since a Git revision."""

import argparse
import os
import subprocess
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "base",
        nargs="?",
        default="HEAD",
        help="Compare against this revision (default HEAD)",
    )
    parser.add_argument(
        "--format", action="store_true", help="Format code cells before linting"
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    changed = subprocess.check_output(
        [
            "git",
            "diff",
            "--name-only",
            "-z",
            "--diff-filter=ACMR",
            "--end-of-options",
            args.base,
            "--",
            "notebooks/*.ipynb",
        ],
        cwd=root,
    )
    paths = [os.fsdecode(path) for path in changed.split(b"\0") if path]
    if not paths:
        print("No changed notebooks.")
        return 0

    fmt = ["ruff", "format"]
    if not args.format:
        fmt.append("--check")
    formatted = subprocess.run([*fmt, "--", *paths], cwd=root)
    linted = subprocess.run(["ruff", "check", "--", *paths], cwd=root)
    return formatted.returncode or linted.returncode


if __name__ == "__main__":
    raise SystemExit(main())
