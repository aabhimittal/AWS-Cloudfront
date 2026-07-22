"""
Tests for the byte-budgeted edge cache: TTL/freshness, stale-while-revalidate,
the byte budget, admission, and invalidation.
"""

from cdn.edge.cache import Cache
from cdn.models import CacheStatus, ContentObject


def _obj(cid, size=100, ttl=10.0):
    return ContentObject(cid, size_bytes=size, ttl_seconds=ttl)


def test_hit_then_miss_semantics():
    cache = Cache(capacity_bytes=1000, policy_name="LRU")
    assert cache.get("a", now=0.0).status is CacheStatus.MISS
    cache.put(_obj("a"), now=0.0)
    assert cache.get("a", now=1.0).status is CacheStatus.HIT


def test_ttl_expiry_becomes_expired_or_stale():
    # With stale-serving OFF, an expired object reports EXPIRED (a miss to serve).
    cache = Cache(capacity_bytes=1000, policy_name="LRU",
                  stale_while_revalidate_seconds=0.0)
    cache.put(_obj("a", ttl=10.0), now=0.0)
    assert cache.get("a", now=5.0).status is CacheStatus.HIT
    assert cache.get("a", now=20.0).status is CacheStatus.EXPIRED


def test_stale_while_revalidate_serves_stale():
    # With a stale window, a just-expired object is served STALE with a
    # revalidation flag rather than counted as a miss.
    cache = Cache(capacity_bytes=1000, policy_name="LRU",
                  stale_while_revalidate_seconds=30.0)
    cache.put(_obj("a", ttl=10.0), now=0.0)
    lk = cache.get("a", now=15.0)  # 5s past TTL, within 30s stale window
    assert lk.status is CacheStatus.STALE
    assert lk.should_revalidate is True
    assert lk.content is not None
    # Beyond the stale window it becomes a hard miss/expired.
    assert cache.get("a", now=100.0).status is CacheStatus.EXPIRED


def test_byte_budget_is_enforced():
    # Capacity 250 bytes, objects of 100 bytes each: at most 2 can be resident.
    cache = Cache(capacity_bytes=250, policy_name="LRU")
    for cid in ("a", "b", "c"):
        cache.put(_obj(cid, size=100), now=0.0)
    assert cache.used_bytes <= 250
    assert cache.object_count <= 2


def test_object_larger_than_cache_is_rejected():
    cache = Cache(capacity_bytes=100, policy_name="LRU")
    admitted = cache.put(_obj("huge", size=500), now=0.0)
    assert admitted is False
    assert cache.object_count == 0
    assert cache.stats.admissions_rejected == 1


def test_refresh_updates_in_place_without_growth():
    cache = Cache(capacity_bytes=1000, policy_name="LRU")
    cache.put(_obj("a", size=100), now=0.0)
    # Re-put the same id (a refresh / new version): object count stays 1.
    cache.put(_obj("a", size=100, ttl=20.0), now=1.0)
    assert cache.object_count == 1
    assert cache.used_bytes == 100


def test_invalidate_removes_object():
    cache = Cache(capacity_bytes=1000, policy_name="LRU")
    cache.put(_obj("a"), now=0.0)
    assert cache.invalidate("a") is True
    assert cache.get("a", now=1.0).status is CacheStatus.MISS
    assert cache.invalidate("a") is False  # already gone


def test_stats_track_hits_and_misses():
    cache = Cache(capacity_bytes=1000, policy_name="LRU")
    cache.get("a", now=0.0)          # miss
    cache.put(_obj("a"), now=0.0)
    cache.get("a", now=1.0)          # hit
    cache.get("a", now=2.0)          # hit
    assert cache.stats.hits == 2
    assert cache.stats.misses == 1
    assert abs(cache.stats.hit_ratio - (2 / 3)) < 1e-9


def test_peek_does_not_affect_stats():
    cache = Cache(capacity_bytes=1000, policy_name="LRU")
    cache.put(_obj("a"), now=0.0)
    before = (cache.stats.hits, cache.stats.misses)
    cache.peek("a")
    assert (cache.stats.hits, cache.stats.misses) == before
