"""
Integration tests: origin behaviour, the edge request lifecycle (incl. the
origin shield), health/circuit-breaker hysteresis, invalidation strategies, the
metrics collector, and a full end-to-end cluster run.
"""

from cdn.cluster import CDNCluster, EdgeSpec
from cdn.edge.cache import Cache
from cdn.edge.edge_server import EdgeServer
from cdn.health.health_checker import BreakerState, CircuitBreaker, HealthChecker
from cdn.invalidation.invalidator import Invalidator
from cdn.models import CacheStatus, ContentObject, GeoPoint, Request, RequestOutcome
from cdn.observability.metrics import LatencyDigest, MetricsCollector
from cdn.origin.origin_server import OriginServer


# --- origin -----------------------------------------------------------------


def test_origin_fetch_and_conditional_revalidation():
    origin = OriginServer("o", GeoPoint(0, 0))
    obj = ContentObject("a", size_bytes=1000)
    origin.publish(obj)

    far = GeoPoint(50, 50)
    # Full fetch ships bytes and costs more than a 304.
    full = origin.fetch("a", far)
    assert full.content is not None and not full.not_modified

    # Conditional request with the current etag => 304, no bytes shipped.
    revalidate = origin.fetch("a", far, known_etag=obj.etag)
    assert revalidate.not_modified is True
    assert revalidate.latency_ms < full.latency_ms


def test_origin_versioning_invalidates_etag():
    origin = OriginServer("o", GeoPoint(0, 0))
    obj = ContentObject("a", size_bytes=1000)
    origin.publish(obj)
    old_etag = obj.etag
    updated = origin.publish_new_version("a")
    assert updated.version == 2
    # The old etag no longer matches => a conditional request now returns bytes.
    result = origin.fetch("a", GeoPoint(0, 0), known_etag=old_etag)
    assert result.not_modified is False


# --- edge lifecycle ---------------------------------------------------------


def _edge_with_origin():
    origin = OriginServer("o", GeoPoint(0, 0))
    origin.publish(ContentObject("a", size_bytes=1000, ttl_seconds=100.0))
    edge = EdgeServer("e1", "us", GeoPoint(1, 1), origin, Cache(100_000, "LRU"))
    edge.set_peers([edge])
    return origin, edge


def test_edge_miss_then_hit():
    origin, edge = _edge_with_origin()
    r1 = edge.handle_request(Request("a", GeoPoint(1, 1), timestamp=0.0))
    assert r1.outcome is RequestOutcome.SERVED_FROM_ORIGIN
    r2 = edge.handle_request(Request("a", GeoPoint(1, 1), timestamp=1.0))
    assert r2.status is CacheStatus.HIT
    assert r2.outcome is RequestOutcome.SERVED_FROM_EDGE
    assert r2.latency_ms < r1.latency_ms  # edge hit is faster than origin fetch


def test_edge_peer_fill():
    origin = OriginServer("o", GeoPoint(0, 0))
    origin.publish(ContentObject("a", size_bytes=1000, ttl_seconds=100.0))
    e1 = EdgeServer("e1", "us", GeoPoint(1, 1), origin, Cache(100_000, "LRU"))
    e2 = EdgeServer("e2", "us", GeoPoint(1, 1), origin, Cache(100_000, "LRU"))
    for e in (e1, e2):
        e.set_peers([e1, e2])
    # Warm e2 only.
    e2.handle_request(Request("a", GeoPoint(1, 1), timestamp=0.0))
    # e1 misses locally but should fill from peer e2, not the origin.
    r = e1.handle_request(Request("a", GeoPoint(1, 1), timestamp=1.0))
    assert r.outcome is RequestOutcome.SERVED_FROM_PEER
    assert any("peer:" in hop for hop in r.hop_path)


def test_origin_shield_coalesces_burst():
    # THE origin-shield property: N concurrent misses collapse to 1 origin fetch
    # with the shield, but stampede as N without it, and 0 when pre-positioned.
    origin, edge = _edge_with_origin()
    herd = edge.handle_burst("a", concurrent_requests=500, now=0.0, coalesce=False)
    assert herd["origin_fetches"] == 500

    _, edge2 = _edge_with_origin()
    shielded = edge2.handle_burst("a", concurrent_requests=500, now=0.0, coalesce=True)
    assert shielded["origin_fetches"] == 1

    _, edge3 = _edge_with_origin()
    edge3.preload(ContentObject("a", size_bytes=1000, ttl_seconds=100.0), now=0.0)
    warm = edge3.handle_burst("a", concurrent_requests=500, now=0.0, coalesce=True)
    assert warm["origin_fetches"] == 0


# --- health & circuit breaker -----------------------------------------------


def test_circuit_breaker_trips_and_recovers():
    cb = CircuitBreaker(failure_threshold=3, success_threshold=2, cooldown_seconds=10.0)
    assert cb.state is BreakerState.CLOSED
    for _ in range(3):
        cb.record_failure(now=0.0)
    assert cb.state is BreakerState.OPEN
    # While OPEN and before cooldown, requests are blocked.
    assert cb.allows_request(now=1.0) is False
    # After cooldown it goes HALF_OPEN and allows a trial.
    assert cb.allows_request(now=20.0) is True
    assert cb.state is BreakerState.HALF_OPEN
    # Two successes close it again.
    cb.record_success()
    cb.record_success()
    assert cb.state is BreakerState.CLOSED


def test_health_checker_hysteresis():
    # An edge must fail the probe N times in a row before being marked down, so a
    # single blip does not evict it from rotation.
    state = {"up": True}
    hc = HealthChecker(unhealthy_threshold=3, healthy_threshold=2)
    hc.register("e1", probe=lambda: state["up"])

    hc.run_probe_cycle(now=0.0)
    assert hc.is_routable("e1", now=0.0)

    state["up"] = False
    hc.run_probe_cycle(now=1.0)   # 1 failure
    hc.run_probe_cycle(now=2.0)   # 2 failures — still up (hysteresis)
    assert hc.is_routable("e1", now=2.0)
    hc.run_probe_cycle(now=3.0)   # 3 failures — now down
    assert not hc.is_routable("e1", now=3.0)


# --- invalidation -----------------------------------------------------------


def test_invalidation_purge_vs_versioned_cost():
    origin = OriginServer("o", GeoPoint(0, 0))
    origin.publish(ContentObject("a", size_bytes=1000, ttl_seconds=100.0))
    edges = [
        EdgeServer(f"e{i}", "us", GeoPoint(1, 1), origin, Cache(100_000, "LRU"))
        for i in range(3)
    ]
    for e in edges:
        e.set_peers(edges)
        e.handle_request(Request("a", GeoPoint(1, 1), timestamp=0.0))  # warm all

    inv = Invalidator(origin, edges)
    purge = inv.purge("a")
    assert purge.edges_touched == 3 and purge.objects_dropped == 3

    origin.publish(ContentObject("b", size_bytes=1000))
    versioned = inv.bump_version("b")
    # Versioned invalidation touches ZERO edges — that is its scalability win.
    assert versioned.edges_touched == 0 and versioned.new_version == 2


# --- metrics ----------------------------------------------------------------


def test_latency_percentiles():
    d = LatencyDigest()
    for v in range(1, 101):  # 1..100
        d.add(float(v))
    assert d.percentile(50) == 50
    assert d.percentile(99) == 99
    assert d.percentile(100) == 100


def test_metrics_ratios():
    m = MetricsCollector()

    def resp(outcome, latency):
        return __import__("cdn.models", fromlist=["Response"]).Response(
            content=ContentObject("a", 1),
            status=CacheStatus.HIT,
            outcome=outcome,
            latency_ms=latency,
            served_by="e1",
        )

    m.record(resp(RequestOutcome.SERVED_FROM_EDGE, 5))
    m.record(resp(RequestOutcome.SERVED_FROM_EDGE, 5))
    m.record(resp(RequestOutcome.SERVED_FROM_PEER, 12))
    m.record(resp(RequestOutcome.SERVED_FROM_ORIGIN, 100))
    # 3 of 4 kept off the origin.
    assert abs(m.offload_ratio - 0.75) < 1e-9
    assert abs(m.origin_load_ratio - 0.25) < 1e-9


# --- full cluster -----------------------------------------------------------


def test_cluster_end_to_end():
    origin = OriginServer("o", GeoPoint(39, -77))
    for i in range(20):
        origin.publish(ContentObject(f"t{i}", size_bytes=1000, ttl_seconds=100.0))
    cluster = CDNCluster.build(
        origin,
        [
            EdgeSpec("e-us", "us", GeoPoint(40, -74), 100_000, "W_TINY_LFU"),
            EdgeSpec("e-eu", "eu", GeoPoint(51, 0), 100_000, "W_TINY_LFU"),
        ],
    )
    # Repeatedly request a small hot set from a US client; hit ratio should climb.
    now = 0.0
    for _ in range(200):
        cluster.process_request("t0", GeoPoint(40, -74), now=now)
        now += 0.1
    report = cluster.metrics.report()
    assert report["total_requests"] == 200
    # After the first miss, every subsequent request for t0 is an edge hit.
    assert report["edge_hit_ratio"] > 0.95


def test_cluster_routes_to_nearest_region():
    origin = OriginServer("o", GeoPoint(39, -77))
    origin.publish(ContentObject("t0", size_bytes=1000, ttl_seconds=100.0))
    # candidate_pool=1 => strict nearest-edge routing (no load-balancing across a
    # pool), so a Tokyo client is guaranteed to hit the Tokyo edge.
    cluster = CDNCluster.build(
        origin,
        [
            EdgeSpec("e-us", "us", GeoPoint(40, -74), 100_000),
            EdgeSpec("e-jp", "jp", GeoPoint(35, 139), 100_000),
        ],
        candidate_pool=1,
    )
    # A Tokyo client should be served via the Tokyo edge (first request fills
    # from origin, so it appears as the entry hop in the path).
    resp = cluster.process_request("t0", GeoPoint(35, 139), now=0.0)
    assert resp.hop_path[0] == "e-jp"
