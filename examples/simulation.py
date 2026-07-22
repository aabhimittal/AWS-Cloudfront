"""
End-to-end CDN simulation.
==========================

This script is the project's living proof: it builds a realistic multi-region
CDN, drives synthetic-but-representative traffic through it, and prints the
metrics that show *why* each design choice matters. It is meant to be read and
run — every phase is narrated so the output tells a story.

Run it with:

    python examples/simulation.py

What it demonstrates, in order:

  Phase 1 — REACTIVE baseline.
      Pure pull-through caching (the classic CDN). Cold caches warm up only as
      users request content. We measure hit ratio, origin load and latency.

  Phase 2 — PROACTIVE pre-positioning (the Netflix Open Connect idea).
      We let the popularity predictor learn from a warm-up day, run an off-peak
      fill cycle to pre-position predicted-popular content, then replay the same
      peak traffic. We compare against Phase 1 to quantify the win.

  Phase 3 — EVICTION POLICY bake-off.
      The same workload against edges configured with FIFO / LRU / LFU /
      W-TinyLFU, to show the hit-ratio advantage of frequency-aware admission.

  Phase 4 — RESILIENCE.
      We kill an edge mid-run and watch the router fail traffic over to
      survivors, and demonstrate both invalidation strategies.

The whole thing is deterministic (fixed RNG seed) so runs are reproducible and
the numbers in the README stay stable.

WORKLOAD MODEL
--------------
Real content demand is extremely skewed: a tiny head of titles accounts for the
bulk of views (a "Zipfian" / power-law distribution). We generate exactly that,
because a CDN's whole value proposition depends on this skew — if every object
were equally (un)popular, caching a subset would not help. The Zipf exponent `s`
controls the skew (higher = more concentrated on the head).
"""

from __future__ import annotations

import os
import sys
from random import Random
from typing import Dict, List, Tuple

# --- make the `cdn` package importable when run directly from the repo -------
# The package lives under src/ (a standard "src layout"). Rather than requiring
# an install, we prepend it to sys.path so `python examples/simulation.py` just
# works from a fresh clone. An installed package would not need this.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from cdn import (  # noqa: E402  (import after sys.path tweak, intentionally)
    CDNCluster,
    ContentObject,
    EdgeSpec,
    GeoPoint,
    OriginServer,
)
from cdn.observability.metrics import MetricsCollector  # noqa: E402
from cdn.distribution.proactive_filler import ProactiveFiller  # noqa: E402


# ---------------------------------------------------------------------------
# World setup: a handful of edges spread across real-ish geography.
# ---------------------------------------------------------------------------
# Coordinates are approximate real city locations so the Haversine distances —
# and therefore the modelled latencies — are physically meaningful.

ORIGIN_LOCATION = GeoPoint(39.04, -77.49)  # us-east (N. Virginia), like CloudFront

EDGE_DEFINITIONS: List[Tuple[str, str, float, float]] = [
    # (edge_id,      region,     lat,     lon)
    ("edge-nyc", "us-east", 40.71, -74.01),
    ("edge-sfo", "us-west", 37.77, -122.42),
    ("edge-lon", "eu-west", 51.51, -0.13),
    ("edge-fra", "eu-central", 50.11, 8.68),
    ("edge-sin", "ap-southeast", 1.35, 103.82),
    ("edge-tok", "ap-northeast", 35.68, 139.69),
]

# Client population centres, each near one of the edges, with a relative weight
# (population share). Requests are drawn from these so traffic is geographically
# distributed the way real user demand is.
CLIENT_REGIONS: List[Tuple[str, float, float, float]] = [
    # (name,   lat,     lon,    weight)
    ("nyc", 40.71, -74.01, 0.25),
    ("sfo", 37.77, -122.42, 0.20),
    ("lon", 51.51, -0.13, 0.20),
    ("fra", 50.11, 8.68, 0.10),
    ("sin", 1.35, 103.82, 0.15),
    ("tok", 35.68, 139.69, 0.10),
]

# Content catalogue parameters.
CATALOGUE_SIZE = 500          # distinct titles/objects
ZIPF_EXPONENT = 1.1           # demand skew; ~1.0-1.2 is typical for video
EDGE_CACHE_BYTES = 60_000_000  # 60 MB per edge — deliberately small vs. the
#                                catalogue so caching decisions actually bite.
AVG_OBJECT_BYTES = 4_000_000   # ~4 MB per object (a video segment)


# ---------------------------------------------------------------------------
# Zipfian sampler
# ---------------------------------------------------------------------------


class ZipfSampler:
    """
    Draws content indices from a Zipf (power-law) distribution. We precompute the
    cumulative distribution once so each draw is an O(log N) binary search — fast
    enough to generate millions of requests.

    rank r (1-based) has probability proportional to 1 / r^s. With s≈1.1 the top
    ~20 objects out of 500 attract the majority of requests, exactly the "head"
    a CDN caches.
    """

    def __init__(self, n: int, exponent: float, rng: Random) -> None:
        self.n = n
        self.rng = rng
        # Unnormalised weights 1/r^s for r = 1..n.
        weights = [1.0 / (r ** exponent) for r in range(1, n + 1)]
        total = sum(weights)
        # Build the cumulative distribution (normalised to 1.0).
        self._cumulative: List[float] = []
        running = 0.0
        for w in weights:
            running += w / total
            self._cumulative.append(running)

    def sample(self) -> int:
        """Return a 0-based content index drawn from the Zipf distribution."""
        import bisect

        x = self.rng.random()
        return bisect.bisect_left(self._cumulative, x)


class ShiftingZipfSampler:
    """
    A Zipf sampler whose *identity mapping* shifts partway through the run. The
    demand skew (the shape) stays Zipfian, but WHICH content ids occupy the hot
    ranks changes at `shift_at` — modelling a release cycle where a fresh batch of
    titles becomes popular and yesterday's hits fade.

    This is the workload that separates the eviction policies: classic LFU keeps
    protecting the OLD hot set (its access counts are high and never decay), so it
    adapts slowly and its hit ratio craters right after the shift. W-TinyLFU's
    frequency sketch *ages*, so it forgets the stale hits and re-warms to the new
    hot set quickly. This is precisely W-TinyLFU's reason for existing.
    """

    def __init__(
        self, n: int, exponent: float, shift_at: int, rng: Random
    ) -> None:
        self._base = ZipfSampler(n, exponent, rng)
        self.n = n
        self.shift_at = shift_at
        self._count = 0
        # Two permutations mapping a Zipf rank -> content index. Before the shift
        # we use identity (rank r -> object r); after, a rotation by n/2 so the
        # previously-cold second half becomes the new hot head.
        self._offset = 0
        self._rotated_offset = n // 2

    def sample(self) -> int:
        rank = self._base.sample()
        self._count += 1
        offset = self._offset if self._count < self.shift_at else self._rotated_offset
        return (rank + offset) % self.n


class RegionSampler:
    """Weighted picker over client regions, so ~25% of traffic originates near
    NYC, ~20% near SF, etc. — realistic geographic demand distribution."""

    def __init__(self, regions: List[Tuple[str, float, float, float]], rng: Random):
        self.rng = rng
        self.regions = regions
        total = sum(w for *_, w in regions)
        self._cumulative: List[float] = []
        running = 0.0
        for *_, w in regions:
            running += w / total
            self._cumulative.append(running)

    def sample(self) -> Tuple[str, GeoPoint]:
        import bisect

        x = self.rng.random()
        idx = bisect.bisect_left(self._cumulative, x)
        name, lat, lon, _ = self.regions[idx]
        return name, GeoPoint(lat, lon)


# ---------------------------------------------------------------------------
# Cluster + catalogue construction
# ---------------------------------------------------------------------------


def build_origin() -> OriginServer:
    """Create the origin and publish the whole catalogue into it. Object sizes
    vary a little around the average so the byte-budget math isn't trivially
    uniform."""
    rng = Random(7)
    origin = OriginServer("origin-us-east", ORIGIN_LOCATION)
    for i in range(CATALOGUE_SIZE):
        # Size jitter of +-40% keeps the cache's byte accounting realistic.
        size = int(AVG_OBJECT_BYTES * rng.uniform(0.6, 1.4))
        origin.publish(
            ContentObject(
                content_id=f"title-{i:04d}",
                size_bytes=size,
                ttl_seconds=300.0,
            )
        )
    return origin


def build_cluster(origin: OriginServer, policy: str = "W_TINY_LFU") -> CDNCluster:
    """Assemble a cluster with one edge per defined location, each using the given
    eviction policy."""
    specs = [
        EdgeSpec(
            edge_id=edge_id,
            region=region,
            location=GeoPoint(lat, lon),
            cache_capacity_bytes=EDGE_CACHE_BYTES,
            policy=policy,
        )
        for (edge_id, region, lat, lon) in EDGE_DEFINITIONS
    ]
    return CDNCluster.build(origin, specs)


# ---------------------------------------------------------------------------
# Traffic driver
# ---------------------------------------------------------------------------


def drive_traffic(
    cluster: CDNCluster,
    zipf: ZipfSampler,
    regions: RegionSampler,
    num_requests: int,
    start_time: float,
    seconds_per_request: float = 0.05,
) -> None:
    """
    Push `num_requests` synthetic requests through the cluster, advancing a
    virtual clock by `seconds_per_request` each time. Using a virtual clock (as
    opposed to real wall-time) keeps the simulation fast and deterministic while
    still exercising all the time-dependent logic (TTLs, decay, stale windows).
    """
    now = start_time
    for _ in range(num_requests):
        content_index = zipf.sample()
        content_id = f"title-{content_index:04d}"
        _, client_loc = regions.sample()
        cluster.process_request(content_id, client_loc, now=now)
        now += seconds_per_request


# ---------------------------------------------------------------------------
# Experiment parameters for the headline reactive-vs-proactive comparison.
# ---------------------------------------------------------------------------
# The peak is deliberately SHORT and uses FIXED seeds so both the reactive and
# proactive runs see the *identical* request stream — the only variable is
# whether the caches were pre-warmed. This isolates the effect of pre-positioning.
WARMUP_REQUESTS = 20_000     # history the predictor learns from (a prior "day")
PEAK_REQUESTS = 8_000        # the measured evening peak
FLASH_REQUESTS = 600         # the cold-start "opening minutes" sub-window
PEAK_ZIPF_SEED = 1000
PEAK_REGION_SEED = 2000


def _peak_samplers() -> Tuple[ZipfSampler, RegionSampler]:
    """Build the fixed-seed peak workload samplers. Called identically by both
    the reactive and proactive runs so they replay the same requests."""
    return (
        ZipfSampler(CATALOGUE_SIZE, ZIPF_EXPONENT, Random(PEAK_ZIPF_SEED)),
        RegionSampler(CLIENT_REGIONS, Random(PEAK_REGION_SEED)),
    )


def _train_predictor(rng: Random):
    """Run a 'previous day' of traffic through a throwaway cluster purely to
    train a popularity predictor, then return that predictor. This models the
    real world: the fill decision is made from YESTERDAY's demand history, before
    today's peak has happened."""
    origin = build_origin()
    cluster = build_cluster(origin)
    zipf = ZipfSampler(CATALOGUE_SIZE, ZIPF_EXPONENT, Random(rng.random()))
    regions = RegionSampler(CLIENT_REGIONS, Random(rng.random()))
    drive_traffic(cluster, zipf, regions, WARMUP_REQUESTS, start_time=0.0)
    return cluster.predictor


def _drive_flash_and_full(
    cluster: CDNCluster,
    start_time: float,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """
    Drive the fixed-seed peak in two segments and return (flash_report,
    full_report). The FLASH segment is the first `FLASH_REQUESTS` requests — the
    cold-start / opening-minutes window where pre-positioning matters most. The
    FULL report covers the whole peak (flash + the rest), which shows how the two
    strategies CONVERGE once reactive caches have had time to warm. Reporting both
    is the honest way to present pre-positioning: a big early win that amortises.
    """
    zipf, regions = _peak_samplers()
    spr = 0.05
    drive_traffic(cluster, zipf, regions, FLASH_REQUESTS, start_time, spr)
    flash_report = cluster.metrics.report()  # cumulative == flash (metrics fresh)
    drive_traffic(
        cluster,
        zipf,
        regions,
        PEAK_REQUESTS - FLASH_REQUESTS,
        start_time + FLASH_REQUESTS * spr,
        spr,
    )
    return flash_report, cluster.metrics.report()


def phase_reactive() -> Dict[str, object]:
    """
    Phase 1: pure reactive caching. Cold caches at the start of the peak — every
    object's first request eats a slow origin miss. Returns a bundle with flash &
    full metrics and peak origin egress.
    """
    print("\n" + "=" * 78)
    print("PHASE 1 — REACTIVE baseline (classic pull-through CDN)")
    print("=" * 78)
    print(
        "Cold caches at peak start. Content is cached only AFTER a user requests\n"
        "it and eats a slow first-request origin miss. No prediction is used.\n"
    )

    origin = build_origin()
    cluster = build_cluster(origin)
    flash, full = _drive_flash_and_full(cluster, start_time=0.0)

    print(f"  FLASH window (first {FLASH_REQUESTS:,} requests, cold caches):")
    print(f"    edge hit ratio : {flash['edge_hit_ratio'] * 100:6.2f}%")
    print(f"    origin load    : {flash['origin_load_ratio'] * 100:6.2f}%")
    print(f"    mean latency   : {flash['latency_ms']['mean']:6.1f} ms")
    print(f"\n  FULL peak ({PEAK_REQUESTS:,} requests):")
    print(cluster.metrics.render_text())
    peak_egress = origin.bytes_egressed
    print(f"\n  PEAK origin egress: {peak_egress / 1e6:,.1f} MB")
    return {"flash": flash, "full": full, "peak_egress": peak_egress}


def phase_proactive(rng: Random) -> Dict[str, object]:
    """
    Phase 2: proactive pre-positioning (Netflix Open Connect style). We train a
    predictor on yesterday's traffic, pre-position the predicted-popular titles
    into FRESH edges during the off-peak trough, then replay the *same* peak as
    Phase 1 against those pre-warmed caches.

    We reset the origin's egress counter to zero after the fill, so the reported
    PEAK egress excludes the off-peak fill bytes — that is the whole point: the
    fill was paid for during the cheap off-peak window, shifting load OFF peak.
    """
    print("\n" + "=" * 78)
    print("PHASE 2 — PROACTIVE pre-positioning (Netflix Open Connect style)")
    print("=" * 78)
    print(
        "A predictor trained on YESTERDAY's traffic drives an OFF-PEAK FILL that\n"
        "pushes predicted-popular titles into fresh edges BEFORE the peak. Then we\n"
        "replay the exact same peak as Phase 1 against those pre-warmed caches.\n"
    )

    # 1. Learn demand from history (a prior day), on a throwaway cluster.
    predictor = _train_predictor(rng)

    # 2. Fresh, COLD cluster for the measured peak.
    origin = build_origin()
    cluster = build_cluster(origin)

    # 3. Off-peak fill: pre-position the head into every edge. A moderate budget
    #    (40%) warms the head while leaving room for reactive caching of the tail.
    filler = ProactiveFiller(
        predictor=predictor,
        origin=origin,
        edges_by_region=cluster.edges_by_region,
        top_n_per_region=15,
        fill_budget_fraction=0.4,
    )
    fill_report = filler.run_fill_cycle(now=2000.0)  # t=2000s ~ the 4am trough
    print(
        f"  OFF-PEAK FILL: pre-positioned {fill_report.objects_placed} objects "
        f"({fill_report.bytes_moved / 1e6:,.1f} MB) during the trough.\n"
    )

    # 4. Exclude the off-peak fill from the PEAK egress accounting.
    origin.bytes_egressed = 0

    # 5. Replay the identical peak on the pre-warmed caches.
    flash, full = _drive_flash_and_full(cluster, start_time=2100.0)

    print(f"  FLASH window (first {FLASH_REQUESTS:,} requests, PRE-WARMED caches):")
    print(f"    edge hit ratio : {flash['edge_hit_ratio'] * 100:6.2f}%")
    print(f"    origin load    : {flash['origin_load_ratio'] * 100:6.2f}%")
    print(f"    mean latency   : {flash['latency_ms']['mean']:6.1f} ms")
    print(f"\n  FULL peak ({PEAK_REQUESTS:,} requests):")
    print(cluster.metrics.render_text())
    peak_egress = origin.bytes_egressed
    print(f"\n  PEAK origin egress: {peak_egress / 1e6:,.1f} MB")
    return {"flash": flash, "full": full, "peak_egress": peak_egress}


def phase_thundering_herd() -> None:
    """
    Phase (herd): the premiere / flash-crowd, where the ORIGIN SHIELD and proactive
    pre-positioning show their most dramatic value. A brand-new title goes live and
    a burst of simultaneous requests hits every edge at once, before any edge has
    the bytes. We compare three regimes on the resulting origin load.
    """
    print("\n" + "=" * 78)
    print("PHASE 2b — THUNDERING HERD & the ORIGIN SHIELD (a premiere goes live)")
    print("=" * 78)
    print(
        "A new title goes live. BURST simultaneous requests hit EACH of the edges\n"
        "at the same instant, before any edge holds the bytes. How many of those\n"
        "requests stampede the origin?\n"
    )

    BURST = 2000  # concurrent requests per edge at the instant of release

    def run(regime: str) -> int:
        origin = build_origin()
        cluster = build_cluster(origin)
        # Publish a brand-new premiere title that is in NO cache.
        premiere = ContentObject("premiere-blockbuster", size_bytes=6_000_000)
        origin.publish(premiere)
        if regime == "proactive":
            # Open Connect pre-positions scheduled releases overnight.
            for edge in cluster.edges:
                edge.preload(premiere, now=0.0)
        total_origin_fetches = 0
        for edge in cluster.edges:
            report = edge.handle_burst(
                "premiere-blockbuster",
                concurrent_requests=BURST,
                now=1.0,
                coalesce=(regime != "no_shield"),
            )
            total_origin_fetches += report["origin_fetches"]
        return total_origin_fetches

    n_edges = len(EDGE_DEFINITIONS)
    print(
        f"  {BURST:,} concurrent requests x {n_edges} edges "
        f"= {BURST * n_edges:,} total requests for the new title.\n"
    )
    for regime, label in (
        ("no_shield", "reactive, NO origin shield  (thundering herd)"),
        ("shield", "reactive, origin shield ON  (request coalescing)"),
        ("proactive", "proactive (pre-positioned overnight)"),
    ):
        fetches = run(regime)
        print(f"    {label:<48}: {fetches:>6,} origin fetches")
    print(
        "\n  The shield collapses N concurrent misses per edge into 1; pre-positioning\n"
        "  removes them entirely. This is the difference between an origin that\n"
        "  shrugs off a premiere and one that falls over during it."
    )


def phase_policy_character() -> None:
    """
    Phase 3: the *character* of each eviction policy, measured at the CACHE level
    (isolated from routing/peering so the policy is the only variable). Three
    workloads expose three different behaviours:

      * STATIONARY — fixed hot set. LFU is near-optimal; W-TinyLFU matches it.
      * SCAN       — hot set + a flood of unique one-hit-wonders. LRU is wrecked;
                     W-TinyLFU's admission filter resists it (≈ LFU).
      * SHIFT      — the hot set is replaced halfway through. LFU clings to the
                     stale set; W-TinyLFU's aging sketch adapts (≈ LRU).

    The headline: W-TinyLFU is the only policy that is near-best on ALL THREE — it
    inherits LFU's scan resistance AND LRU's adaptivity. That is why it is the
    modern default and this project's recommended edge policy.
    """
    print("\n" + "=" * 78)
    print("PHASE 3 — EVICTION POLICY CHARACTER (isolated cache-level benchmark)")
    print("=" * 78)

    from cdn.edge.cache import Cache  # local import: only this phase needs it

    # The cache is deliberately SMALLER than each workload's working set, so the
    # policy's choices actually bite (with a cache bigger than the hot set, every
    # policy trivially keeps everything and they all look identical).
    HOT = 150            # size of each hot set
    CACHE_SLOTS = 100    # cache holds only 100 unit-size objects (< hot set)
    N = 40_000           # requests per run

    def bench(policy: str, workload: List[str]) -> float:
        # Unit-size objects so byte-capacity == object-count capacity, making the
        # cache a clean object-count cache and isolating the eviction policy.
        cache = Cache(
            capacity_bytes=CACHE_SLOTS,
            policy_name=policy,
            stale_while_revalidate_seconds=0.0,
            estimated_avg_object_bytes=1,
        )
        pool: Dict[str, ContentObject] = {}
        hits = 0
        now = 0.0
        for cid in workload:
            now += 1.0
            lk = cache.get(cid, now)
            if lk.status.value in ("HIT", "STALE"):
                hits += 1
            else:
                obj = pool.get(cid) or ContentObject(cid, size_bytes=1, ttl_seconds=1e18)
                pool[cid] = obj
                cache.put(obj, now)
        return hits / len(workload)

    rng = Random(2024)

    def stationary() -> List[str]:
        # Zipf over a universe (300) larger than the cache (100), so the policy
        # must concentrate its 100 slots on the true head. LFU/W-TinyLFU keep the
        # head by frequency; LRU/FIFO churn more.
        z = ZipfSampler(300, 0.9, Random(1))
        return [f"s{z.sample()}" for _ in range(N)]

    def scan() -> List[str]:
        # 70% Zipf over the hot set, 30% globally-unique one-hit-wonders.
        w = []
        z = ZipfSampler(HOT, 0.9, Random(2))
        for i in range(N):
            if rng.random() < 0.7:
                w.append(f"hot{z.sample()}")
            else:
                w.append(f"scan{i}")
        return w

    def shift() -> List[str]:
        # Hot set A for the first half, a disjoint hot set B for the second.
        w = []
        za = ZipfSampler(HOT, 0.9, Random(3))
        zb = ZipfSampler(HOT, 0.9, Random(4))
        for i in range(N):
            if i < N // 2:
                w.append(f"A{za.sample()}")
            else:
                w.append(f"B{zb.sample()}")
        return w

    workloads = [
        ("STATIONARY (fixed hot set)", stationary()),
        ("SCAN (hot set + unique flood)", scan()),
        ("SHIFT (hot set replaced midway)", shift()),
    ]

    header = f"  {'workload':<34}{'FIFO':>9}{'LRU':>9}{'LFU':>9}{'W-TinyLFU':>12}"
    print("\n  cache hit ratio, higher is better:\n")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for label, wl in workloads:
        results = {p: bench(p, wl) for p in ("FIFO", "LRU", "LFU", "W_TINY_LFU")}
        row = (
            f"  {label:<34}"
            f"{results['FIFO'] * 100:>8.1f}%"
            f"{results['LRU'] * 100:>8.1f}%"
            f"{results['LFU'] * 100:>8.1f}%"
            f"{results['W_TINY_LFU'] * 100:>11.1f}%"
        )
        print(row)


def phase_resilience(rng: Random) -> None:
    """Phase 4: kill an edge and demonstrate failover + invalidation."""
    print("\n" + "=" * 78)
    print("PHASE 4 — RESILIENCE: edge failure & invalidation")
    print("=" * 78)

    origin = build_origin()
    cluster = build_cluster(origin)
    zipf = ZipfSampler(CATALOGUE_SIZE, ZIPF_EXPONENT, Random(rng.random()))
    regions = RegionSampler(CLIENT_REGIONS, Random(rng.random()))

    # Warm up, then take down the NYC edge and keep serving.
    drive_traffic(cluster, zipf, regions, num_requests=5_000, start_time=0.0)

    print("  Taking edge-nyc OFFLINE (simulated outage)...")
    cluster.edge_by_id["edge-nyc"].healthy = False
    cluster.run_health_cycle(now=300.0)  # probes notice the outage
    cluster.run_health_cycle(now=310.0)
    cluster.run_health_cycle(now=320.0)  # 3 consecutive failures -> marked down
    print(f"    router health view: {cluster.health.snapshot()['edge-nyc']}")

    before_failures = cluster.metrics.failures
    drive_traffic(cluster, zipf, regions, num_requests=5_000, start_time=400.0)
    after_failures = cluster.metrics.failures
    print(
        f"    served 5,000 more requests with edge-nyc down; "
        f"new failures: {after_failures - before_failures} "
        f"(traffic failed over to nearby edges)."
    )

    # Invalidation demonstration: compare purge vs. versioned cost.
    print("\n  INVALIDATION strategies:")
    purge = cluster.invalidator.purge("title-0000")
    print(
        f"    active purge  of title-0000 -> touched {purge.edges_touched} edges, "
        f"dropped {purge.objects_dropped} copies (fast, costly)."
    )
    versioned = cluster.invalidator.bump_version("title-0001")
    print(
        f"    versioned inval of title-0001 -> touched {versioned.edges_touched} "
        f"edges, new version v{versioned.new_version} "
        f"(free to trigger, propagates on TTL/revalidate)."
    )
    print(f"\n    invalidation cost summary: {cluster.invalidator.cost_summary()}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    # One master RNG seeds all the per-phase samplers, so the entire run is
    # reproducible from a single seed.
    master = Random(2025)

    print("#" * 78)
    print("#  Netflix-inspired CDN — end-to-end simulation")
    print("#  Deterministic (seed=2025). All latencies in milliseconds.")
    print("#" * 78)

    reactive = phase_reactive()
    proactive = phase_proactive(master)

    # -- Head-to-head summary of the headline experiment. We compare the FLASH
    #    (cold-start) window, where pre-positioning helps most, and the FULL peak,
    #    where the strategies converge as reactive caches warm up.
    print("\n" + "=" * 78)
    print("REACTIVE vs PROACTIVE — the headline comparison (identical peak stream)")
    print("=" * 78)
    rf, pf = reactive["flash"], proactive["flash"]
    rF, pF = reactive["full"], proactive["full"]
    print("  FLASH window (opening minutes / cold start):")
    print(
        f"    edge hit ratio : reactive {rf['edge_hit_ratio'] * 100:5.2f}%  ->  "
        f"proactive {pf['edge_hit_ratio'] * 100:5.2f}%  "
        f"({(pf['edge_hit_ratio'] - rf['edge_hit_ratio']) * 100:+.2f} pts)"
    )
    print(
        f"    mean latency   : reactive {rf['latency_ms']['mean']:5.1f}ms ->  "
        f"proactive {pf['latency_ms']['mean']:5.1f}ms"
    )
    print("  FULL peak (strategies converge as reactive caches warm):")
    print(
        f"    edge hit ratio : reactive {rF['edge_hit_ratio'] * 100:5.2f}%  ->  "
        f"proactive {pF['edge_hit_ratio'] * 100:5.2f}%"
    )
    print(
        "\n  Takeaway: pre-positioning's win is concentrated at the cold-start moment\n"
        "  (a premiere, a cache flush, a new edge) and in shifting head bytes to the\n"
        "  cheap off-peak window. Over a long steady peak the two converge — which is\n"
        "  exactly why real CDNs use BOTH reactive caching and proactive fills."
    )

    phase_thundering_herd()
    phase_policy_character()
    phase_resilience(master)

    print("\n" + "#" * 78)
    print("#  Simulation complete. See docs/ for the architecture deep-dives.")
    print("#" * 78 + "\n")


if __name__ == "__main__":
    main()
