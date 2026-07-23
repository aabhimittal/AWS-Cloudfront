"""
An asyncio origin server.
=========================

The synchronous `OriginServer` computes a latency *number* and returns
immediately — perfect for a deterministic, fast simulation, but it cannot model
what actually happens when hundreds of edge fetches are *in flight at once*. This
async variant does: it `await asyncio.sleep(...)`s for the modelled latency, so
concurrent fetches genuinely overlap in wall-clock time on the event loop. That
is what lets the async edge demonstrate *real* request coalescing (many waiters
sharing one in-flight fetch) rather than merely counting it.

It deliberately reuses the synchronous `OriginServer` for all the actual logic —
the catalogue, conditional 304 revalidation, versioning, latency computation, and
egress accounting. The only thing this class adds is the `await` that turns a
computed latency into real elapsed time on the loop. Composition over
duplication: the origin's behaviour is defined once, in one place.

`time_scale` compresses modelled milliseconds into real sleep time so demos and
tests finish quickly (0.05 => a modelled 100 ms fetch really sleeps 5 ms) while
preserving the *relative* timing that makes concurrency observable.
"""

from __future__ import annotations

import asyncio
from typing import Optional

from ..models import GeoPoint
from ..origin.origin_server import OriginFetchResult, OriginServer


class AsyncOriginServer:
    """Async wrapper around a synchronous `OriginServer`."""

    def __init__(self, origin: OriginServer, time_scale: float = 0.05) -> None:
        # The wrapped synchronous origin holds all state and logic.
        self._origin = origin
        # Real-sleep-seconds per modelled-second. Small => fast demos.
        self.time_scale = time_scale

    @property
    def origin_id(self) -> str:
        return self._origin.origin_id

    @property
    def location(self) -> GeoPoint:
        return self._origin.location

    def publish(self, content) -> None:
        self._origin.publish(content)

    async def fetch(
        self,
        content_id: str,
        requesting_from: GeoPoint,
        known_etag: Optional[str] = None,
    ) -> OriginFetchResult:
        """
        Async fetch: delegate to the sync origin (which computes the latency and
        updates all counters), then actually *wait* that long on the event loop.
        Because the await yields control, other coroutines run during the wait —
        so N concurrent fetches take ~one fetch's wall time, not N times as long.
        """
        result = self._origin.fetch(content_id, requesting_from, known_etag)
        # Turn the modelled latency into real (scaled) elapsed time.
        await asyncio.sleep(result.latency_ms / 1000.0 * self.time_scale)
        return result

    def snapshot(self):
        return self._origin.snapshot()

    # Expose the underlying counters the demo/tests assert on.
    @property
    def total_fetches(self) -> int:
        return self._origin.total_fetches

    @property
    def bytes_egressed(self) -> int:
        return self._origin.bytes_egressed
