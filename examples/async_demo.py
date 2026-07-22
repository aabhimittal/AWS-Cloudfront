"""
Asyncio edge demo — real request coalescing under concurrency.
=============================================================

The synchronous edge can only *count* the origin shield. This demo shows it
actually happening: thousands of coroutines miss the same key at the same instant
on a real event loop, and all but one coalesce onto a single in-flight origin
fetch — completing in roughly the time of that one fetch, not N times as long.

Run: python examples/async_demo.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from cdn import ContentObject, GeoPoint, OriginServer  # noqa: E402
from cdn.edge.cache import Cache  # noqa: E402
from cdn.aio import AsyncEdgeServer, AsyncOriginServer  # noqa: E402
from cdn.models import Request  # noqa: E402

CLIENT = GeoPoint(40.71, -74.01)
TIME_SCALE = 0.05  # compress modelled ms into real sleep so the demo is snappy


def build_edge():
    base = OriginServer("origin-us-east", GeoPoint(39.04, -77.49))
    for i in range(200):
        base.publish(ContentObject(f"seg-{i:03d}", size_bytes=4_000_000, ttl_seconds=100.0))
    base.publish(ContentObject("premiere", size_bytes=6_000_000, ttl_seconds=100.0))
    origin = AsyncOriginServer(base, time_scale=TIME_SCALE)
    edge = AsyncEdgeServer("edge-nyc", "us-east", GeoPoint(40.71, -74.01),
                           origin, Cache(2_000_000_000, "W_TINY_LFU"),
                           time_scale=TIME_SCALE)
    return edge, origin


async def demo_coalescing() -> None:
    print("=" * 78)
    print("1. THUNDERING HERD vs. THE ORIGIN SHIELD (real concurrency)")
    print("=" * 78)

    # -- (a) 2000 concurrent requests for the SAME brand-new key.
    edge, origin = build_edge()
    N = 2000
    reqs = [Request("premiere", CLIENT, timestamp=0.0) for _ in range(N)]
    t0 = time.perf_counter()
    responses = await asyncio.gather(*(edge.handle_request(r) for r in reqs))
    dt = (time.perf_counter() - t0) * 1000
    print(f"\n  {N:,} concurrent requests for the SAME new key 'premiere':")
    print(f"    origin fetches      : {origin.total_fetches}")
    print(f"    coalesced waiters   : {edge.coalesced_waiters}")
    print(f"    all served          : {sum(r.is_success for r in responses):,}/{N:,}")
    print(f"    wall time           : {dt:.0f} ms  (≈ ONE fetch — the shield held)")

    # -- (b) contrast: 2000 concurrent requests for 2000 DISTINCT new keys.
    edge2, origin2 = build_edge()
    reqs2 = [Request(f"seg-{i % 200:03d}", CLIENT, timestamp=0.0) for i in range(N)]
    # Use 200 distinct keys so 2000 requests hit each ~10x; only the FIRST of each
    # distinct key reaches origin, the rest coalesce or hit cache.
    t0 = time.perf_counter()
    await asyncio.gather(*(edge2.handle_request(r) for r in reqs2))
    dt2 = (time.perf_counter() - t0) * 1000
    print(f"\n  {N:,} concurrent requests across 200 distinct new keys:")
    print(f"    origin fetches      : {origin2.total_fetches}  "
          f"(one per distinct key — {edge2.coalesced_waiters:,} coalesced)")
    print(f"    wall time           : {dt2:.0f} ms")
    print("\n  The shield turns 'N concurrent misses' into 'one fetch per distinct")
    print("  object'. Without it, each of those misses would be its own origin hit.")


async def demo_throughput() -> None:
    print("\n" + "=" * 78)
    print("2. CONCURRENCY — overlapping latency instead of summing it")
    print("=" * 78)
    edge, origin = build_edge()
    # Warm the cache so these are edge hits with a small serve latency each.
    for i in range(200):
        await edge.handle_request(Request(f"seg-{i:03d}", CLIENT, timestamp=0.0))

    N = 5000
    import random
    rng = random.Random(1)
    reqs = [Request(f"seg-{rng.randint(0,199):03d}", CLIENT, timestamp=0.0) for _ in range(N)]
    t0 = time.perf_counter()
    await asyncio.gather(*(edge.handle_request(r) for r in reqs))
    dt = time.perf_counter() - t0
    print(f"\n  served {N:,} concurrent (mostly cached) requests in {dt*1000:.0f} ms")
    print(f"    → {N/dt:,.0f} requests/sec sustained on one event-loop thread")
    print(f"    edge hits: {edge.served_from_edge:,}  origin fetches: {origin.total_fetches}")


async def demo_stale_revalidate() -> None:
    print("\n" + "=" * 78)
    print("3. BACKGROUND STALE-WHILE-REVALIDATE (off the critical path)")
    print("=" * 78)
    base = OriginServer("origin", GeoPoint(39.04, -77.49))
    base.publish(ContentObject("live-manifest", size_bytes=2_000, ttl_seconds=1.0))
    origin = AsyncOriginServer(base, time_scale=TIME_SCALE)
    edge = AsyncEdgeServer("edge", "us", GeoPoint(40.71, -74.01), origin,
                           Cache(10_000_000, "LRU", stale_while_revalidate_seconds=30.0),
                           time_scale=TIME_SCALE)

    # Prime it, then let the TTL lapse.
    await edge.handle_request(Request("live-manifest", CLIENT, timestamp=0.0))
    # Request again well after the 1s TTL: should be served STALE instantly, with
    # a background revalidation task spawned.
    resp = await edge.handle_request(Request("live-manifest", CLIENT, timestamp=5.0))
    await asyncio.sleep(0.1)  # let the background task finish
    print(f"\n  request after TTL lapse served: {resp.status.value} "
          f"(instant, from edge)")
    print(f"  background revalidations run : {edge.background_revalidations}")
    print("  → the viewer never waited on the origin; freshness was restored behind them.")


async def main() -> None:
    await demo_coalescing()
    await demo_throughput()
    await demo_stale_revalidate()
    print("\nDone. See docs/EXTENSIONS.md for the async-edge architecture.\n")


if __name__ == "__main__":
    asyncio.run(main())
