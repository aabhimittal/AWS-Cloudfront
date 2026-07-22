"""
An asyncio edge server — with *real* request coalescing.
========================================================

The synchronous edge could only *count* the origin shield's effect, because in a
single-threaded synchronous model requests never truly overlap: by the time
request #2 runs, request #1 has already finished its origin fetch and populated
the cache. The interesting, dangerous case — thousands of misses for the same
brand-new object arriving *while the first fetch is still in flight* — simply
cannot occur synchronously.

Under `asyncio` it can, and this class handles it correctly. The mechanism is an
**in-flight future map**: the first coroutine to miss a given key creates an
`asyncio.Future`, launches the single origin fetch, and stores the future under
that key. Every other coroutine that misses the *same* key while the fetch is
outstanding finds the future already there and simply `await`s it — sharing the
one result instead of stampeding the origin. This is a genuine
single-flight / request-coalescing implementation, the same pattern as Go's
`singleflight` or a real CDN's origin shield.

    time ─►
    req1  miss ─► create future F, start origin fetch ─────────────► set F ─► serve
    req2  miss ─► F exists ─► await F ..............................─► (F) ─► serve
    req3  miss ─► F exists ─► await F ..............................─► (F) ─► serve
                              (one origin fetch total, three responses)

Because everything runs on one event loop thread, the cache dict is safe to
touch between awaits without locks — but we are careful to re-check the cache and
the in-flight map at each await boundary, since another coroutine may have made
progress while we were suspended.
"""

from __future__ import annotations

import asyncio
from typing import Dict, List, Optional

from ..models import (
    CacheStatus,
    ContentObject,
    GeoPoint,
    Request,
    RequestOutcome,
    Response,
    simulate_latency_ms,
)
from ..edge.cache import Cache
from .async_origin import AsyncOriginServer


class AsyncEdgeServer:
    """An edge/PoP that serves requests concurrently on an asyncio event loop."""

    def __init__(
        self,
        edge_id: str,
        region: str,
        location: GeoPoint,
        origin: AsyncOriginServer,
        cache: Cache,
        bandwidth_mbps: float = 10_000.0,
        time_scale: float = 0.05,
    ) -> None:
        self.edge_id = edge_id
        self.region = region
        self.location = location
        self.origin = origin
        self.cache = cache
        self.bandwidth_mbps = bandwidth_mbps
        self.time_scale = time_scale

        # The single-flight map: content_id -> the Future for its in-flight fetch.
        # Presence of a key here means "someone is already fetching this; await
        # their result instead of starting your own."
        self._inflight: Dict[str, asyncio.Future] = {}

        # Counters for the demo/tests.
        self.served_from_edge = 0
        self.served_from_origin = 0
        self.coalesced_waiters = 0  # requests that shared an in-flight fetch
        self.background_revalidations = 0

    # -- the async request lifecycle ------------------------------------------

    async def handle_request(self, request: Request) -> Response:
        """Serve one request, coalescing concurrent misses for the same key."""
        now = request.timestamp
        lookup = self.cache.get(request.content_id, now)

        # HIT / STALE: served locally. STALE also schedules a background refresh.
        if lookup.status is CacheStatus.HIT:
            await self._sleep_serve(lookup.content)
            self.served_from_edge += 1
            return self._edge_response(lookup.content, CacheStatus.HIT)

        if lookup.status is CacheStatus.STALE:
            # Fire-and-forget the revalidation so it runs off the critical path.
            asyncio.create_task(self._revalidate(request.content_id, now))
            await self._sleep_serve(lookup.content)
            self.served_from_edge += 1
            return self._edge_response(lookup.content, CacheStatus.STALE)

        # MISS / EXPIRED: fill from origin, but only ONCE per key across all
        # concurrent misses.
        content = await self._fill_from_origin(request.content_id, now)
        if content is None:
            return Response(
                content=None,
                status=CacheStatus.ERROR,
                outcome=RequestOutcome.FAILED,
                latency_ms=0.0,
                served_by=self.origin.origin_id,
                hop_path=[self.edge_id, self.origin.origin_id],
            )
        await self._sleep_serve(content)
        return Response(
            content=content,
            status=CacheStatus.MISS,
            outcome=RequestOutcome.SERVED_FROM_ORIGIN,
            latency_ms=simulate_latency_ms(0.0, content.size_bytes, self.bandwidth_mbps),
            served_by=self.origin.origin_id,
            hop_path=[self.edge_id, self.origin.origin_id],
        )

    async def _fill_from_origin(
        self, content_id: str, now: float
    ) -> Optional[ContentObject]:
        """
        The single-flight core. If a fetch for `content_id` is already in flight,
        await and share its result (a coalesced waiter). Otherwise become the
        leader: create the future, perform the one origin fetch, publish the
        result to all waiters, and cache it.
        """
        existing = self._inflight.get(content_id)
        if existing is not None:
            # Someone else is already fetching this exact object — wait for them.
            self.coalesced_waiters += 1
            return await existing

        # We are the leader for this key. Create the shared future BEFORE any
        # await, so concurrent coroutines that run before our fetch completes see
        # it and coalesce onto us.
        loop = asyncio.get_event_loop()
        future: asyncio.Future = loop.create_future()
        self._inflight[content_id] = future
        try:
            result = await self.origin.fetch(content_id, self.location)
            content = result.content
            if content is not None:
                # Populate the cache once, for everyone.
                self.cache.put(content, now)
                self.served_from_origin += 1
            if not future.done():
                future.set_result(content)
            return content
        except Exception as exc:  # propagate the failure to all waiters
            if not future.done():
                future.set_exception(exc)
            raise
        finally:
            # Clear the in-flight slot so future misses (after this completes)
            # trigger a fresh fetch if the object later expires/evicts.
            self._inflight.pop(content_id, None)

    async def _revalidate(self, content_id: str, now: float) -> None:
        """Background refresh of a stale-served object (off the critical path)."""
        self.background_revalidations += 1
        stale = self.cache.peek(content_id)
        etag = stale.etag if stale is not None else None
        result = await self.origin.fetch(content_id, self.location, known_etag=etag)
        if result.content is not None:
            fresh = stale if (result.not_modified and stale) else result.content
            if fresh is not None:
                self.cache.put(fresh, now)

    # -- helpers ---------------------------------------------------------------

    async def _sleep_serve(self, content: ContentObject) -> None:
        """Model the time to stream `content` from this edge to the client."""
        serve_ms = simulate_latency_ms(0.0, content.size_bytes, self.bandwidth_mbps)
        await asyncio.sleep(serve_ms / 1000.0 * self.time_scale)

    def _edge_response(self, content: ContentObject, status: CacheStatus) -> Response:
        return Response(
            content=content,
            status=status,
            outcome=RequestOutcome.SERVED_FROM_EDGE,
            latency_ms=simulate_latency_ms(0.0, content.size_bytes, self.bandwidth_mbps),
            served_by=self.edge_id,
            hop_path=[self.edge_id],
        )

    def preload(self, content: ContentObject, now: float = 0.0) -> bool:
        """Pre-position content (as the proactive filler would)."""
        return self.cache.put(content, now)

    def snapshot(self) -> Dict[str, object]:
        return {
            "edge_id": self.edge_id,
            "served_from_edge": self.served_from_edge,
            "served_from_origin": self.served_from_origin,
            "coalesced_waiters": self.coalesced_waiters,
            "background_revalidations": self.background_revalidations,
            "cache": self.cache.snapshot(),
        }
