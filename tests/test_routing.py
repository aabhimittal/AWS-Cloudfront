"""
Tests for the routing layer: consistent hashing (incl. bounded loads), the load
balancers, and the geo-router's proximity/health selection.
"""

from random import Random

from cdn.models import GeoPoint
from cdn.routing.consistent_hashing import HashRing
from cdn.routing.geo_router import GeoRouter
from cdn.routing.load_balancer import (
    LeastConnectionsBalancer,
    PowerOfTwoChoicesBalancer,
    RoundRobinBalancer,
    make_load_balancer,
)


# --- consistent hashing -----------------------------------------------------


def test_hash_ring_is_deterministic():
    ring = HashRing(virtual_nodes=50)
    for node in ("n1", "n2", "n3"):
        ring.add_node(node)
    # The same key always maps to the same node.
    assert ring.get_node("key-abc") == ring.get_node("key-abc")


def test_hash_ring_distributes_reasonably():
    ring = HashRing(virtual_nodes=200)
    for node in ("n1", "n2", "n3", "n4"):
        ring.add_node(node)
    keys = [f"object-{i}" for i in range(4000)]
    dist = ring.distribution(keys)
    # With 200 vnodes over 4 nodes, no node should be wildly off the 25% mean.
    for count in dist.values():
        assert 0.15 * len(keys) < count < 0.35 * len(keys)


def test_removing_node_remaps_few_keys():
    # The defining property of consistent hashing: removing one of N nodes should
    # remap only ~1/N of keys, not almost all of them (as hash % N would).
    ring = HashRing(virtual_nodes=200)
    for node in ("n1", "n2", "n3", "n4"):
        ring.add_node(node)
    keys = [f"object-{i}" for i in range(5000)]
    before = {k: ring.get_node(k) for k in keys}
    ring.remove_node("n3")
    after = {k: ring.get_node(k) for k in keys}
    remapped = sum(1 for k in keys if before[k] != after[k])
    # Keys previously on n3 (~25%) must remap; keys elsewhere must NOT. So total
    # remapped should be close to 25%, and certainly well under 50%.
    assert remapped < 0.40 * len(keys)


def test_bounded_load_respects_capacity():
    # Under bounded-load placement no node may exceed (1+eps)*avg. We assign many
    # keys, updating the loads map, and assert the cap holds.
    ring = HashRing(virtual_nodes=100)
    for node in ("n1", "n2", "n3"):
        ring.add_node(node)
    loads = {"n1": 0, "n2": 0, "n3": 0}
    total = 300
    epsilon = 0.25
    cap = int((1 + epsilon) * total / 3) + 1
    for i in range(total):
        node = ring.get_node_bounded(f"k{i}", loads, total_items=total, epsilon=epsilon)
        loads[node] += 1
    for node, load in loads.items():
        assert load <= cap, f"{node} load {load} exceeds cap {cap}"


# --- load balancers ---------------------------------------------------------


def test_round_robin_cycles():
    lb = RoundRobinBalancer()
    picks = [lb.choose(["a", "b", "c"], {}) for _ in range(6)]
    assert picks == ["a", "b", "c", "a", "b", "c"]


def test_least_connections_picks_min():
    lb = LeastConnectionsBalancer()
    assert lb.choose(["a", "b", "c"], {"a": 5, "b": 1, "c": 9}) == "b"


def test_power_of_two_prefers_less_loaded():
    # With only two candidates P2C samples both and returns the less loaded one
    # deterministically.
    lb = PowerOfTwoChoicesBalancer(rng=Random(1))
    assert lb.choose(["a", "b"], {"a": 10, "b": 2}) == "b"


def test_make_load_balancer_variants():
    assert isinstance(make_load_balancer("round_robin"), RoundRobinBalancer)
    assert isinstance(make_load_balancer("p2c"), PowerOfTwoChoicesBalancer)
    assert isinstance(make_load_balancer("least_connections"), LeastConnectionsBalancer)


# --- geo router -------------------------------------------------------------


def test_router_picks_nearest_healthy_edge():
    router = GeoRouter(candidate_pool=1)  # strict nearest
    # Two edges: one in London, one in Tokyo.
    router.register_edge("lon", GeoPoint(51.5, -0.1), lambda: True)
    router.register_edge("tok", GeoPoint(35.7, 139.7), lambda: True)
    from cdn.models import Request

    # A client in Paris should route to London, not Tokyo.
    paris = Request("x", GeoPoint(48.85, 2.35), timestamp=0.0)
    decision = router.route(paris)
    assert decision is not None and decision.edge_id == "lon"


def test_router_skips_unhealthy_edges():
    router = GeoRouter(candidate_pool=1)
    # Nearest edge is unhealthy; router must fall back to the far one.
    router.register_edge("lon", GeoPoint(51.5, -0.1), lambda: False)  # DOWN
    router.register_edge("tok", GeoPoint(35.7, 139.7), lambda: True)
    from cdn.models import Request

    paris = Request("x", GeoPoint(48.85, 2.35), timestamp=0.0)
    decision = router.route(paris)
    assert decision is not None and decision.edge_id == "tok"


def test_router_returns_none_when_all_down():
    router = GeoRouter()
    router.register_edge("lon", GeoPoint(51.5, -0.1), lambda: False)
    from cdn.models import Request

    assert router.route(Request("x", GeoPoint(0, 0), timestamp=0.0)) is None
