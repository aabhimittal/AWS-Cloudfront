"""
Launch the live CDN metrics dashboard.
======================================

Starts a continuously-running CDN simulation and serves a live, self-updating
dashboard in your browser. Open the printed URL (default http://127.0.0.1:8000).

    python examples/dashboard.py                # default host/port
    python examples/dashboard.py 0.0.0.0 9000   # custom host and port

The page (stdlib-only, no external JS) polls a JSON metrics endpoint once a second
and repaints stat tiles, a live sparkline, the per-edge table, streaming QoE, and
an event log — all driven by a real simulation running server-side.
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from cdn.dashboard import run  # noqa: E402


if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    run(host=host, port=port)
