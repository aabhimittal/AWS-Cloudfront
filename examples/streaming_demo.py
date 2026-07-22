"""
Adaptive-bitrate streaming demo.
================================

Shows the streaming layer end to end:

  1. A real HLS master playlist generated for a title.
  2. A single playback session's per-segment trace — watch ABR climb the quality
     ladder as the buffer fills and react when the network drops.
  3. A head-to-head of the three ABR algorithms on the same variable network.
  4. The CDN's effect on Quality of Experience: the SAME playback against a cold
     cache vs. a warm cache vs. a proactively pre-positioned cache.

Run: python examples/streaming_demo.py
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from cdn import CDNCluster, EdgeSpec, GeoPoint, OriginServer  # noqa: E402
from cdn.distribution.proactive_filler import ProactiveFiller  # noqa: E402
from cdn.streaming import (  # noqa: E402
    StreamingSession,
    make_abr,
    make_title,
    master_playlist,
)

NYC = GeoPoint(40.71, -74.01)


def build(cold: bool = True):
    """A one-title, one-edge world. Returns (cluster, origin, title)."""
    origin = OriginServer("origin-us-east", GeoPoint(39.04, -77.49))
    title = make_title("stranger-things-s5e1", duration_s=160.0, segment_duration_s=4.0)
    title.publish_to(origin)
    cluster = CDNCluster.build(
        origin,
        [EdgeSpec("edge-nyc", "us-east", NYC, 1_500_000_000, "W_TINY_LFU")],
        candidate_pool=1,
    )
    return cluster, origin, title


def variable_network(t: float) -> float:
    """A client link that starts healthy, drops hard mid-stream, then recovers —
    the scenario where ABR earns its keep."""
    if t < 50:
        return 9_000_000     # 9 Mbps
    if t < 100:
        return 3_000_000     # congestion: 3 Mbps
    return 9_000_000


def demo_manifest(title) -> None:
    print("=" * 78)
    print("1. HLS MASTER PLAYLIST (what the player fetches first)")
    print("=" * 78)
    print(master_playlist(title))


def demo_trace(cluster, title) -> None:
    print("=" * 78)
    print("2. PER-SEGMENT TRACE — one session, hybrid ABR, variable network")
    print("=" * 78)
    session = StreamingSession(cluster, NYC, title, make_abr("hybrid"),
                               client_link=variable_network)
    report = session.play()
    print(f"  {'seg':>3} {'quality':>8} {'cache':>6} {'thr(Mbps)':>10} "
          f"{'buffer(s)':>10} {'stall(s)':>9}")
    print("  " + "-" * 52)
    # Print a representative sample of segments (every 3rd) to keep it readable.
    for s in report.segments[::3]:
        print(f"  {s.index:>3} {s.rendition_name:>8} {s.cache_status:>6} "
              f"{s.throughput_bps/1e6:>10.2f} {s.buffer_after_s:>10.1f} {s.stalled_s:>9.2f}")
    print("\n  QoE:", report.as_dict())


def demo_abr_bakeoff(cluster, title) -> None:
    print("\n" + "=" * 78)
    print("3. ABR ALGORITHM BAKE-OFF — identical variable network, warm cache")
    print("=" * 78)
    # Warm the cache so cache state is not the variable — ABR is.
    for _ in range(3):
        StreamingSession(cluster, NYC, title, make_abr("hybrid"),
                         client_link=50_000_000).play()
    header = (f"  {'ABR':<12}{'avg bitrate':>13}{'rebuffer':>10}"
              f"{'switches':>10}{'startup':>9}{'QoE':>8}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for abr in ("throughput", "buffer", "hybrid"):
        q = StreamingSession(cluster, NYC, title, make_abr(abr),
                             client_link=variable_network).play().as_dict()
        print(f"  {abr:<12}{q['avg_bitrate_mbps']:>10.2f} Mb"
              f"{q['rebuffer_time_s']:>9.2f}s{q['quality_switches']:>10}"
              f"{q['startup_delay_s']:>8.2f}s{q['qoe_score']:>8.2f}")
    print("\n  Higher QoE is better. buffer-based maximises bitrate & stability")
    print("  when the sustainable rate sits mid-ladder; hybrid is the safe default.")


def demo_scale() -> None:
    """The CDN's real streaming payoff is at SCALE: many viewers of one episode.
    A reactive cold cluster fetches each needed segment from the origin; a
    proactively pre-positioned cluster serves them all from the edge, taking
    peak-hour origin egress to near zero."""
    print("\n" + "=" * 78)
    print("4. CDN VALUE AT SCALE — 40 viewers of a new episode across the globe")
    print("=" * 78)

    # A six-edge world (as in the main simulation), viewers near each edge.
    edges = [
        ("edge-nyc", "us-east", 40.71, -74.01), ("edge-sfo", "us-west", 37.77, -122.42),
        ("edge-lon", "eu-west", 51.51, -0.13), ("edge-fra", "eu-central", 50.11, 8.68),
        ("edge-sin", "ap-southeast", 1.35, 103.82), ("edge-tok", "ap-northeast", 35.68, 139.69),
    ]

    def new_world():
        origin = OriginServer("origin-us-east", GeoPoint(39.04, -77.49))
        title = make_title("new-episode", duration_s=160.0)
        title.publish_to(origin)
        specs = [EdgeSpec(e, r, GeoPoint(la, lo), 2_000_000_000, "W_TINY_LFU")
                 for (e, r, la, lo) in edges]
        return CDNCluster.build(origin, specs), origin, title

    def run_viewers(cluster, title, from_time):
        """40 viewers (spread across the six regions) each stream the title."""
        import random
        rng = random.Random(7)
        startup_total, qoe_total = 0.0, 0.0
        for i in range(40):
            _, _, la, lo = edges[i % len(edges)]
            client = GeoPoint(la + rng.uniform(-1, 1), lo + rng.uniform(-1, 1))
            q = StreamingSession(cluster, client, title, make_abr("hybrid"),
                                 client_link=20_000_000,
                                 start_time=from_time + i * 4.0).play()
            startup_total += q.startup_delay_s
            qoe_total += q.qoe_score
        return startup_total / 40, qoe_total / 40

    # -- Reactive: cold caches, viewers arrive and warm them organically.
    cluster, origin, title = new_world()
    r_startup, r_qoe = run_viewers(cluster, title, from_time=0.0)
    reactive_egress = origin.bytes_egressed

    # -- Proactive: pre-position the episode into every edge overnight, then the
    #    same 40 viewers arrive to already-warm caches.
    cluster, origin, title = new_world()
    predictor = cluster.predictor
    for seg in title.all_segments():           # publisher signals a big release
        predictor.observe(seg.content_id, region=None, now=0.0)
        for region in cluster.edges_by_region:
            predictor.observe(seg.content_id, region=region, now=0.0)
    filler = ProactiveFiller(predictor, origin, cluster.edges_by_region,
                             top_n_per_region=10_000, fill_budget_fraction=0.9)
    fill = filler.run_fill_cycle(now=1.0)
    origin.bytes_egressed = 0                   # off-peak fill excluded from peak
    p_startup, p_qoe = run_viewers(cluster, title, from_time=100.0)
    proactive_egress = origin.bytes_egressed

    print(f"  off-peak fill pre-positioned {fill.objects_placed} segment copies "
          f"({fill.bytes_moved/1e9:.2f} GB) across 6 edges.\n")
    print(f"  {'strategy':<28}{'peak origin egress':>20}{'avg startup':>14}{'avg QoE':>10}")
    print("  " + "-" * 70)
    print(f"  {'reactive (cold caches)':<28}{reactive_egress/1e9:>17.2f} GB"
          f"{r_startup*1000:>11.0f} ms{r_qoe:>10.2f}")
    print(f"  {'proactive (pre-positioned)':<28}{proactive_egress/1e9:>17.2f} GB"
          f"{p_startup*1000:>11.0f} ms{p_qoe:>10.2f}")
    cut = (1 - proactive_egress / reactive_egress) * 100 if reactive_egress else 0
    print(f"\n  → proactive pre-positioning cut PEAK origin egress by {cut:.0f}% and")
    print(f"    lowered average startup delay (segments come from the local edge).")


def main() -> None:
    cluster, origin, title = build()
    demo_manifest(title)
    demo_trace(cluster, title)
    demo_abr_bakeoff(cluster, title)
    demo_scale()
    print("\nDone. See docs/EXTENSIONS.md for the streaming architecture.\n")


if __name__ == "__main__":
    main()
