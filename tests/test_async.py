"""
Tests for the asyncio edge: real request coalescing (single-flight), concurrent
serving, and background stale-while-revalidate.

The tests are written as plain `test_*` functions that internally drive an event
loop with `asyncio.run`, so they work under both pytest and the bundled stdlib
runner (which calls them synchronously).
"""

import asyncio

from cdn import ContentObject, GeoPoint, OriginServer
from cdn.aio import AsyncEdgeServer, AsyncOriginServer
from cdn.edge.cache import Cache
from cdn.models import CacheStatus, Request

CLIENT = GeoPoint(40.71, -74.01)


def _build_edge(ttl=100.0, swr=0.0):
    base = OriginServer("o", GeoPoint(39.04, -77.49))
    base.publish(ContentObject("obj", size_bytes=4_000_000, ttl_seconds=ttl))
    origin = AsyncOriginServer(base, time_scale=0.02)
    edge = AsyncEdgeServer(
        "e1", "us", GeoPoint(40.71, -74.01), origin,
        Cache(1_000_000_000, "LRU", stale_while_revalidate_seconds=swr),
        time_scale=0.02,
    )
    return edge, origin


def test_concurrent_misses_coalesce_to_one_fetch():
    async def run():
        edge, origin = _build_edge()
        N = 500
        reqs = [Request("obj", CLIENT, timestamp=0.0) for _ in range(N)]
        responses = await asyncio.gather(*(edge.handle_request(r) for r in reqs))
        # The whole herd must collapse to exactly one origin fetch...
        assert origin.total_fetches == 1
        # ...with the remaining N-1 recorded as coalesced waiters...
        assert edge.coalesced_waiters == N - 1
        # ...and every request still served successfully.
        assert all(r.is_success for r in responses)

    asyncio.run(run())


def test_distinct_keys_each_fetch_once():
    async def run():
        base = OriginServer("o", GeoPoint(39, -77))
        for i in range(10):
            base.publish(ContentObject(f"k{i}", size_bytes=1_000_000, ttl_seconds=100))
        origin = AsyncOriginServer(base, time_scale=0.01)
        edge = AsyncEdgeServer("e", "us", GeoPoint(40, -74), origin,
                               Cache(1_000_000_000, "LRU"), time_scale=0.01)
        # 10 distinct keys, each requested 50 times concurrently.
        reqs = [Request(f"k{i%10}", CLIENT, timestamp=0.0) for i in range(500)]
        await asyncio.gather(*(edge.handle_request(r) for r in reqs))
        # One origin fetch per distinct key, no more.
        assert origin.total_fetches == 10

    asyncio.run(run())


def test_cached_second_request_is_edge_hit():
    async def run():
        edge, origin = _build_edge()
        r1 = await edge.handle_request(Request("obj", CLIENT, timestamp=0.0))
        r2 = await edge.handle_request(Request("obj", CLIENT, timestamp=1.0))
        assert r1.status is CacheStatus.MISS
        assert r2.status is CacheStatus.HIT
        assert origin.total_fetches == 1  # second request never touched origin

    asyncio.run(run())


def test_background_stale_while_revalidate():
    async def run():
        edge, origin = _build_edge(ttl=1.0, swr=30.0)
        await edge.handle_request(Request("obj", CLIENT, timestamp=0.0))  # prime
        fetches_after_prime = origin.total_fetches
        # Well past the 1 s TTL but within the 30 s stale window.
        resp = await edge.handle_request(Request("obj", CLIENT, timestamp=5.0))
        assert resp.status is CacheStatus.STALE  # served instantly, not a miss
        await asyncio.sleep(0.05)  # let the background revalidation task run
        # The background refresh ran exactly once...
        assert edge.background_revalidations == 1
        # ...and, because the version was unchanged, it was a cheap conditional
        # 304 (no full re-download), so the full-fetch count did NOT rise.
        assert origin.total_fetches == fetches_after_prime

    asyncio.run(run())


def test_concurrency_overlaps_latency():
    async def run():
        import time
        edge, origin = _build_edge()
        # Prime the cache so each request is a fast edge hit.
        await edge.handle_request(Request("obj", CLIENT, timestamp=0.0))
        N = 1000
        reqs = [Request("obj", CLIENT, timestamp=0.0) for _ in range(N)]
        t0 = time.perf_counter()
        await asyncio.gather(*(edge.handle_request(r) for r in reqs))
        elapsed = time.perf_counter() - t0
        # 1000 concurrent edge hits should finish far faster than doing them
        # one-after-another would (overlap, not sum). A loose bound suffices.
        assert elapsed < 1.0

    asyncio.run(run())
