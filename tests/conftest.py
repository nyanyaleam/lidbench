# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
import pytest

try:
    import pyswmm  # noqa: F401
    HAVE_SWMM = True
except ImportError:
    HAVE_SWMM = False


def pytest_collection_modifyitems(config, items):
    skip = pytest.mark.skip(reason="pyswmm not installed")
    for item in items:
        if "swmm" in item.keywords and not HAVE_SWMM:
            item.add_marker(skip)
