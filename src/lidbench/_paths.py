# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Location of the packaged benchmark data.

Override with the ``LIDBENCH_DATA`` environment variable to point at a copy of
``data/`` held outside the installed package, for example a Zenodo download.
"""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def data_dir() -> Path:
    """Return the directory holding the benchmark data."""
    env = os.environ.get("LIDBENCH_DATA")
    if env:
        p = Path(env).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(
                f"LIDBENCH_DATA points at {p}, which is not a directory"
            )
        return p
    return _HERE / "data"


def network_dir(name: str) -> Path:
    p = data_dir() / "networks" / name
    if not p.is_dir():
        from .networks import list_networks  # local import avoids a cycle
        raise KeyError(
            f"unknown network {name!r}; available: {', '.join(list_networks())}"
        )
    return p


def work_dir() -> Path:
    """Scratch directory for SWMM input and report files written during runs."""
    p = Path(os.environ.get("LIDBENCH_WORK", Path.cwd() / "lidbench_work"))
    p.mkdir(parents=True, exist_ok=True)
    return p
