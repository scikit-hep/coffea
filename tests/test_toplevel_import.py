import pkgutil
import subprocess
import sys

import pytest

import coffea

SUBMODULES = sorted(
    module.name
    for module in pkgutil.iter_modules(coffea.__path__)
    if not module.name.startswith("_")
)


def run_python(script):
    # A fresh interpreter, so that the submodules imported by other tests are not loaded
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_import_coffea_is_lazy():
    run_python("""
import sys
import coffea
loaded = sorted(name for name in sys.modules if name.startswith("coffea."))
assert loaded == ["coffea._version"], loaded
heavy = [name for name in ("awkward", "dask", "numba", "uproot") if name in sys.modules]
assert not heavy, heavy
""")


@pytest.mark.parametrize("name", SUBMODULES)
def test_submodule_attribute(name):
    run_python(f"""
import sys
import coffea
assert coffea.{name} is sys.modules["coffea.{name}"]
""")


def test_star_import():
    run_python("""
from coffea import *
import coffea
assert __version__ == coffea.__version__
""")


def test_dir_and_missing_attribute():
    # dir() lists the subpackages (for tab completion) and no other public name
    public = {name for name in dir(coffea) if not name.startswith("_")}
    assert public == set(SUBMODULES)
    with pytest.raises(AttributeError, match="has no attribute 'not_a_submodule'"):
        coffea.not_a_submodule
