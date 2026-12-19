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
