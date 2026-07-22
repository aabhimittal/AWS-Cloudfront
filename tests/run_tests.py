"""
Zero-dependency test runner.
============================

This project has no third-party dependencies, and we keep that promise for the
tests too: they are written as plain `test_*` functions with bare `assert`s, so
they run under `pytest` *if you have it* — but you don't need it. This runner
discovers every `test_*.py` module in this directory, imports it, executes every
`test_*` function, and reports pass/fail with a summary.

Run it with:

    python tests/run_tests.py

Exit code is 0 if everything passes, 1 otherwise — so it drops straight into a
CI pipeline or a pre-commit hook.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import traceback
from typing import Callable, List, Tuple

# Ensure `import cdn` works (same job as conftest.py does under pytest).
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def _discover_test_modules() -> List[str]:
    """Return the file paths of every test_*.py module in this directory."""
    return sorted(
        os.path.join(_HERE, name)
        for name in os.listdir(_HERE)
        if name.startswith("test_") and name.endswith(".py")
    )


def _load_module(path: str):
    """Import a module from a file path without needing it on sys.path."""
    module_name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _collect_tests(module) -> List[Tuple[str, Callable]]:
    """Return (name, fn) for every zero-arg `test_*` function in a module."""
    tests = []
    for attr in dir(module):
        if attr.startswith("test_"):
            fn = getattr(module, attr)
            if callable(fn):
                tests.append((attr, fn))
    return tests


def main() -> int:
    passed = 0
    failed = 0
    failures: List[str] = []

    for path in _discover_test_modules():
        module = _load_module(path)
        mod_name = os.path.basename(path)
        for name, fn in _collect_tests(module):
            try:
                fn()
                passed += 1
                print(f"  PASS  {mod_name}::{name}")
            except Exception:  # noqa: BLE001 — a failing test is any exception
                failed += 1
                failures.append(f"{mod_name}::{name}")
                print(f"  FAIL  {mod_name}::{name}")
                traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"  {passed} passed, {failed} failed")
    if failures:
        print("  failing tests:")
        for f in failures:
            print(f"    - {f}")
    print("=" * 60)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
