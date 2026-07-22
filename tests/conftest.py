"""
pytest configuration shared by the test suite.

Its only job is to put the `src/` directory on `sys.path` so tests can
`import cdn` without the package having to be pip-installed first. This mirrors
what `examples/simulation.py` does and keeps `pytest` runnable from a fresh clone
with zero setup. (pytest imports every `conftest.py` it finds before collecting
tests, which is why this path tweak belongs here.)
"""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
