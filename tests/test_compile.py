"""Every module must at least compile (catches syntax slips in sections CI wouldn't otherwise run)."""
import glob
import os
import py_compile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [os.path.join(ROOT, "appfinal.py")] + sorted(glob.glob(os.path.join(ROOT, "pricer", "**", "*.py"), recursive=True))


@pytest.mark.parametrize("path", FILES, ids=lambda p: os.path.relpath(p, ROOT))
def test_compiles(path):
    py_compile.compile(path, doraise=True)
