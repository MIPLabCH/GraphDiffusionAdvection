#!/usr/bin/env python
"""
Check that the experiments in this repository are reproducible.

Every experiment is run twice, each time in a fresh interpreter and each time
with --recompute so that nothing is served from a cache, and the figures of the
two runs are compared byte for byte. An experiment passes when both runs write
exactly the same bytes.

Why byte comparison is the right test here
------------------------------------------
Matplotlib writes PNG files without a creation date, so two runs that compute
the same numbers produce the same file. That makes the comparison strict: it
catches a changed number, a changed draw order and a changed random draw alike,
without anyone having to pick a tolerance.

PDF files are skipped, because every PDF carries the time it was written in its
own header and so can never match byte for byte. Logs and experiment_results.json
are skipped for the same reason.

Usage
-----
    python -m scripts.check_reproducibility                 # every experiment
    python -m scripts.check_reproducibility exp_graph_filter exp_physical-kernel
    python -m scripts.check_reproducibility --list

Exit code is 0 when every experiment checked is reproducible, 1 otherwise, so
this can be used as a gate in CI.
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER = "paper_advection_diffusion"
PAPER_DIR = REPO_ROOT / "experiments" / PAPER

# Outputs that cannot match byte for byte no matter how deterministic the
# experiment is, because the writer stamps them with the current time.
SKIP_SUFFIXES = {".pdf", ".log", ".json", ".out"}


def experiment_names() -> list[str]:
    """The experiments in this paper, in the order they appear on disk."""
    return sorted(
        p.name
        for p in PAPER_DIR.iterdir()
        if p.is_dir()
        and p.name.startswith("exp")
        and (p / "code" / "experiment.py").exists()
    )


def comparable_outputs(results_dir: Path, written_after: float) -> dict[str, Path]:
    """
    Map each comparable output file to its path, keyed by name.

    Only files the run actually wrote are returned. A results folder can also
    hold figures left over from an earlier version of the experiment, and those
    would otherwise be "identical across both runs" purely because neither run
    touched them, which proves nothing.
    """
    if not results_dir.is_dir():
        return {}
    return {
        p.name: p
        for p in sorted(results_dir.rglob("*"))
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() not in SKIP_SUFFIXES
        and p.stat().st_mtime >= written_after
    }


def run_once(experiment: str) -> subprocess.CompletedProcess:
    """Run one experiment in a fresh interpreter, ignoring any cache."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.run",
            "--paper",
            PAPER,
            "--experiment",
            experiment,
            "--recompute",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        # Headless: the experiments call plt.show(), which needs no display
        # under the Agg backend.
        env={**_base_env(), "MPLBACKEND": "Agg"},
    )


def _base_env() -> dict[str, str]:
    import os

    return dict(os.environ)


def check(experiment: str, verbose: bool = True) -> tuple[bool, str]:
    """
    Run one experiment twice and compare the two sets of figures.

    Returns
    -------
    (passed, message)
    """
    results_dir = PAPER_DIR / experiment / "results"

    # A filesystem whose timestamps are coarse would otherwise drop the files
    # written in the same instant the run started.
    started = time.time() - 1
    first = run_once(experiment)
    if first.returncode != 0:
        return False, f"first run failed\n{_tail(first)}"

    produced = comparable_outputs(results_dir, started)
    if not produced:
        return False, "the run wrote no comparable output"

    # Park the first run's figures somewhere the second run cannot touch.
    with tempfile.TemporaryDirectory() as tmp:
        kept = Path(tmp)
        for name, path in produced.items():
            shutil.copy2(path, kept / name)

        restarted = time.time() - 1
        second = run_once(experiment)
        if second.returncode != 0:
            return False, f"second run failed\n{_tail(second)}"

        now = comparable_outputs(results_dir, restarted)

        missing = sorted(set(produced) - set(now))
        added = sorted(set(now) - set(produced))
        differing = sorted(
            name
            for name in set(produced) & set(now)
            if not filecmp.cmp(kept / name, now[name], shallow=False)
        )

    problems = []
    if missing:
        problems.append(f"only in the first run: {', '.join(missing)}")
    if added:
        problems.append(f"only in the second run: {', '.join(added)}")
    if differing:
        problems.append(f"differ between runs: {', '.join(differing)}")

    if problems:
        return False, "; ".join(problems)
    return True, f"{len(produced)} output file(s) identical across both runs"


def _tail(completed: subprocess.CompletedProcess, lines: int = 15) -> str:
    """The end of a failed run's output, indented so it reads as a block."""
    text = (completed.stdout or "") + (completed.stderr or "")
    return "\n".join("    " + line for line in text.strip().split("\n")[-lines:])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run each experiment twice and check the figures match.",
    )
    parser.add_argument(
        "experiments",
        nargs="*",
        help="Experiment names to check. Default: all of them.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the experiment names and exit.",
    )
    args = parser.parse_args()

    available = experiment_names()

    if args.list:
        for name in available:
            print(name)
        return 0

    chosen = args.experiments or available
    unknown = [name for name in chosen if name not in available]
    if unknown:
        print(f"Unknown experiment(s): {', '.join(unknown)}")
        print(f"Available: {', '.join(available)}")
        return 1

    print(f"Checking {len(chosen)} experiment(s); each is run twice.\n")

    failures = []
    for name in chosen:
        print(f"  {name} ... ", end="", flush=True)
        passed, message = check(name)
        print("reproducible" if passed else "NOT REPRODUCIBLE")
        if not passed:
            failures.append(name)
            print(f"      {message}")
        else:
            print(f"      {message}")

    print()
    if failures:
        print(f"{len(failures)} of {len(chosen)} not reproducible: {', '.join(failures)}")
        return 1
    print(f"All {len(chosen)} experiment(s) reproducible.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
