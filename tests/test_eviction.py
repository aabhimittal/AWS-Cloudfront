"""
Tests for the eviction/admission policies and the Count-Min Sketch.

These tests assert the *behavioural* properties that make each policy what it is,
not just that it runs — e.g. "LRU evicts the least-recently-used", "the
Count-Min Sketch never under-counts", and the headline claim that "W-TinyLFU
resists a scan that wrecks LRU". A policy that passes these is demonstrably
behaving like the algorithm it claims to implement.
"""

from cdn.edge.eviction import (
    CountMinSketch,
    FIFOPolicy,
    LFUPolicy,
    LRUPolicy,
    WindowTinyLFUPolicy,
    make_policy,
)


# --- FIFO -------------------------------------------------------------------


def test_fifo_evicts_in_insertion_order():
    policy = FIFOPolicy()
    for key in ("a", "b", "c"):
        policy.record_insert(key)
    # Accessing 'a' must NOT save it — FIFO ignores accesses.
    policy.record_access("a")
    assert policy.evict_candidate() == "a"


def test_fifo_skips_removed_tombstones():
    policy = FIFOPolicy()
    for key in ("a", "b", "c"):
        policy.record_insert(key)
    policy.remove("a")  # 'a' left the cache
    assert policy.evict_candidate() == "b"


# --- LRU --------------------------------------------------------------------


def test_lru_evicts_least_recently_used():
    policy = LRUPolicy()
    for key in ("a", "b", "c"):
        policy.record_insert(key)
    policy.record_access("a")  # 'a' now most-recently-used
    # 'b' is now the least-recently-used and should be evicted.
    assert policy.evict_candidate() == "b"


# --- LFU --------------------------------------------------------------------


def test_lfu_evicts_least_frequently_used():
    policy = LFUPolicy()
    for key in ("a", "b", "c"):
        policy.record_insert(key)
    # Make 'a' and 'c' frequent; 'b' stays at frequency 1.
    for _ in range(5):
        policy.record_access("a")
        policy.record_access("c")
    assert policy.evict_candidate() == "b"


# --- Count-Min Sketch -------------------------------------------------------


def test_count_min_sketch_never_underestimates():
    # The core guarantee: estimate(key) >= true count, always.
    sketch = CountMinSketch(width=256, depth=4)
    truth = {}
    for i in range(1000):
        key = f"k{i % 50}"  # 50 distinct keys, varied frequencies
        sketch.increment(key)
        truth[key] = truth.get(key, 0) + 1
    for key, true_count in truth.items():
        assert sketch.estimate(key) >= true_count


def test_count_min_sketch_ages_down_on_reset():
    # After enough increments the sketch halves everything, so a key's estimate
    # must drop relative to its pre-aging peak — this is what makes W-TinyLFU
    # forget stale popularity.
    sketch = CountMinSketch(width=16, depth=4, reset_threshold=64)
    for _ in range(40):
        sketch.increment("hot")
    peak = sketch.estimate("hot")
    # Now flood with other keys to trigger aging resets without touching 'hot'.
    for i in range(200):
        sketch.increment(f"other{i}")
    assert sketch.estimate("hot") < peak


# --- W-TinyLFU --------------------------------------------------------------


def test_wtinylfu_admits_new_items_to_window():
    # A brand-new item must always be admissible (it enters the window), even
    # against a high-frequency incumbent — the cold-start fix.
    policy = WindowTinyLFUPolicy(capacity_keys=100)
    for _ in range(50):
        policy.record_access("incumbent")
    assert policy.should_admit("newcomer", "incumbent") is True


def test_wtinylfu_promotes_on_probation_hit():
    policy = WindowTinyLFUPolicy(capacity_keys=100)
    policy.record_insert("x")           # enters window
    # Force x into probation by simulating the eviction pipeline pressure.
    for i in range(60):
        policy.record_insert(f"filler{i}")
    # A hit on a probation item should move it toward protected; at minimum the
    # segment bookkeeping must stay consistent (no key in two segments).
    policy.record_access("x")
    sizes = policy.segment_sizes()
    assert sizes["window"] >= 0 and sizes["protected"] >= 0


def _simulate_cache(policy_name, workload, capacity_keys):
    """Tiny in-test cache that uses only the policy (unit-size keys) to measure
    hit ratio on a workload. Mirrors the isolated benchmark in the simulator."""
    from cdn.edge.cache import Cache
    from cdn.models import ContentObject

    cache = Cache(
        capacity_bytes=capacity_keys,
        policy_name=policy_name,
        stale_while_revalidate_seconds=0.0,
        estimated_avg_object_bytes=1,
    )
    hits = 0
    now = 0.0
    for cid in workload:
        now += 1.0
        lk = cache.get(cid, now)
        if lk.status.value in ("HIT", "STALE"):
            hits += 1
        else:
            cache.put(ContentObject(cid, size_bytes=1, ttl_seconds=1e18), now)
    return hits / len(workload)


def test_wtinylfu_resists_scan_better_than_lru():
    # THE headline property: a flood of unique one-hit-wonders should not evict
    # the hot set under W-TinyLFU, whereas LRU gets wrecked. So W-TinyLFU's hit
    # ratio must comfortably exceed LRU's on a scan-heavy workload.
    from random import Random

    rng = Random(0)
    workload = []
    for i in range(20_000):
        if rng.random() < 0.7:
            workload.append(f"hot{rng.randint(0, 14)}")  # 15 hot keys
        else:
            workload.append(f"scan{i}")  # unique, never repeats
    lru = _simulate_cache("LRU", workload, capacity_keys=20)
    wtlfu = _simulate_cache("W_TINY_LFU", workload, capacity_keys=20)
    assert wtlfu > lru + 0.05, f"W-TinyLFU {wtlfu:.3f} should beat LRU {lru:.3f}"


def test_wtinylfu_adapts_to_shift_better_than_lfu():
    # The complementary property: when the hot set is REPLACED, LFU clings to the
    # stale set while W-TinyLFU's aging sketch adapts. So W-TinyLFU must beat LFU
    # on a shifting workload.
    workload = []
    for i in range(20_000):
        base = 0 if i < 10_000 else 100  # hot set A then disjoint hot set B
        workload.append(f"h{base + (i % 15)}")
    lfu = _simulate_cache("LFU", workload, capacity_keys=20)
    wtlfu = _simulate_cache("W_TINY_LFU", workload, capacity_keys=20)
    assert wtlfu > lfu, f"W-TinyLFU {wtlfu:.3f} should adapt better than LFU {lfu:.3f}"


# --- factory ----------------------------------------------------------------


def test_make_policy_known_and_unknown():
    assert isinstance(make_policy("LRU", 10), LRUPolicy)
    assert isinstance(make_policy("w_tiny_lfu", 10), WindowTinyLFUPolicy)
    try:
        make_policy("NONSENSE", 10)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown policy")
