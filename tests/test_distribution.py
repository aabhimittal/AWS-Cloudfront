"""
Tests for the distribution subsystem: the popularity predictor (decay, trend,
per-region ranking) and the proactive filler (planning, budget, region affinity,
idempotence).
"""

from cdn.distribution.popularity_predictor import PopularityPredictor
from cdn.distribution.proactive_filler import ProactiveFiller
from cdn.edge.cache import Cache
from cdn.edge.edge_server import EdgeServer
from cdn.models import ContentObject, GeoPoint
from cdn.origin.origin_server import OriginServer


# --- popularity predictor ---------------------------------------------------


def test_predictor_ranks_by_demand():
    p = PopularityPredictor()
    now = 0.0
    for _ in range(10):
        p.observe("popular", region="us", now=now)
        now += 1
    p.observe("rare", region="us", now=now)
    top = p.top_n(2, region="us", now=now)
    assert top[0].content_id == "popular"


def test_predictor_decays_over_time():
    p = PopularityPredictor(fast_half_life_seconds=10.0, slow_half_life_seconds=10.0)
    for i in range(5):
        p.observe("x", region="us", now=float(i))
    score_now = p.score("x", region="us", now=5.0)
    score_later = p.score("x", region="us", now=500.0)  # long after, no new hits
    assert score_later < score_now


def test_predictor_detects_rising_trend():
    p = PopularityPredictor(fast_half_life_seconds=5.0, slow_half_life_seconds=500.0)
    now = 0.0
    # A sudden burst should push the fast EWMA above the slow one => trend > 1.
    for _ in range(20):
        p.observe("viral", region="us", now=now)
        now += 0.1
    assert p.trend("viral", region="us", now=now) > 1.0


def test_predictor_is_per_region():
    p = PopularityPredictor()
    p.observe("eu-hit", region="eu", now=0.0)
    p.observe("us-hit", region="us", now=0.0)
    eu_top = p.top_n(1, region="eu", now=1.0)
    assert eu_top[0].content_id == "eu-hit"


# --- proactive filler -------------------------------------------------------


def _mini_cluster(cache_bytes=10_000):
    """Build a tiny origin + two edges in one region for filler tests."""
    origin = OriginServer("o", GeoPoint(0, 0))
    for i in range(5):
        origin.publish(ContentObject(f"c{i}", size_bytes=1000))
    edges = [
        EdgeServer("e1", "us", GeoPoint(0, 0), origin,
                   Cache(cache_bytes, "LRU")),
        EdgeServer("e2", "us", GeoPoint(0, 0), origin,
                   Cache(cache_bytes, "LRU")),
    ]
    for e in edges:
        e.set_peers(edges)
    return origin, {"us": edges}


def test_filler_preloads_popular_content():
    origin, edges_by_region = _mini_cluster()
    predictor = PopularityPredictor()
    # Make c0 the clear favourite.
    for _ in range(10):
        predictor.observe("c0", region="us", now=0.0)
    filler = ProactiveFiller(predictor, origin, edges_by_region,
                             top_n_per_region=3, fill_budget_fraction=1.0)
    report = filler.run_fill_cycle(now=1.0)
    assert report.objects_placed > 0
    # c0 should now be resident on the edges without any client request.
    assert edges_by_region["us"][0].cache.contains_fresh("c0", now=1.0)


def test_filler_is_idempotent():
    origin, edges_by_region = _mini_cluster()
    predictor = PopularityPredictor()
    for _ in range(10):
        predictor.observe("c0", region="us", now=0.0)
    filler = ProactiveFiller(predictor, origin, edges_by_region,
                             top_n_per_region=3, fill_budget_fraction=1.0)
    filler.run_fill_cycle(now=1.0)
    second = filler.run_fill_cycle(now=2.0)
    # The second cycle should skip what is already present, not re-ship it.
    assert second.skipped_already_present > 0


def test_filler_respects_region_affinity():
    origin = OriginServer("o", GeoPoint(0, 0))
    # A title locked to 'eu' should never be filled into 'us' edges.
    origin.publish(ContentObject("eu-only", size_bytes=1000, region_affinity="eu"))
    edges = [EdgeServer("e1", "us", GeoPoint(0, 0), origin, Cache(10_000, "LRU"))]
    edges_by_region = {"us": edges}
    predictor = PopularityPredictor()
    for _ in range(10):
        predictor.observe("eu-only", region="us", now=0.0)
    filler = ProactiveFiller(predictor, origin, edges_by_region,
                             top_n_per_region=3, fill_budget_fraction=1.0)
    report = filler.run_fill_cycle(now=1.0)
    assert not edges[0].cache.contains_fresh("eu-only", now=1.0)
    assert report.objects_placed == 0


def test_filler_respects_budget():
    # With a tiny budget fraction only a few objects fit; the rest are skipped.
    origin = OriginServer("o", GeoPoint(0, 0))
    for i in range(20):
        origin.publish(ContentObject(f"c{i}", size_bytes=1000))
    edges = [EdgeServer("e1", "us", GeoPoint(0, 0), origin, Cache(10_000, "LRU"))]
    edges_by_region = {"us": edges}
    predictor = PopularityPredictor()
    for i in range(20):
        for _ in range(20 - i):  # descending popularity
            predictor.observe(f"c{i}", region="us", now=0.0)
    filler = ProactiveFiller(predictor, origin, edges_by_region,
                             top_n_per_region=20, fill_budget_fraction=0.3)
    filler.run_fill_cycle(now=1.0)
    # Budget is 30% of 10_000 = 3000 bytes => at most 3 objects of 1000 bytes.
    assert edges[0].cache.object_count <= 3
