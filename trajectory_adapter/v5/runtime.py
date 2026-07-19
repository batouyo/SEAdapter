from __future__ import annotations

import subprocess
from pathlib import Path


def assert_diffusers_revision(expected_revision: str) -> None:
    """Fail early if V5 is run against a Flux implementation it was not tested on."""

    import diffusers

    location = Path(diffusers.__file__).resolve()
    repository = next((candidate for candidate in (location, *location.parents) if (candidate / ".git").exists()), None)
    if repository is None:
        raise RuntimeError("Cannot verify Diffusers revision: the installed package is not a Git checkout.")
    completed = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    actual = completed.stdout.strip()
    if actual != expected_revision:
        raise RuntimeError(
            f"V5 requires Diffusers {expected_revision}, but the active checkout is {actual}."
        )
