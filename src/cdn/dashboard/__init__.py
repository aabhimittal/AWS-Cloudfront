"""
cdn.dashboard — a live, browser-based metrics dashboard.

Runs a continuously-updating CDN simulation in a background thread and serves its
metrics over HTTP (stdlib only). Call `run()` and open the printed URL.
"""

from .server import LiveSimulation, run

__all__ = ["run", "LiveSimulation"]
