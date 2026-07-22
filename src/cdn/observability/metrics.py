"""
Observability — turning raw events into the numbers that matter.
================================================================

You cannot improve what you cannot measure, and a CDN lives or dies by a handful
of numbers. This module aggregates the per-request `Response` objects produced by
the edges into the fleet-wide metrics that actually tell you whether the CDN is
doing its job:

  * **Hit ratio** (edge, peer, origin breakdown) — the master efficiency metric.
    Every percentage point of edge-hit ratio is origin cost and tail latency
    removed.

  * **Latency percentiles** (p50 / p90 / p99) — averages lie. A CDN can have a
    great *average* latency while 1% of users (the p99) have a miserable time
    because they hit cold caches or distant origins. Percentiles expose that
    tail, which is where user-perceived quality really lives.

  * **Origin offload** — what fraction of requests the edges absorbed vs. what
    reached the origin. This is the dollar-value of the CDN stated directly.

The `LatencyDigest` computes exact percentiles from the collected samples. For a
teaching/simulation codebase, storing all samples and sorting is perfectly fine
and gives *exact* percentiles; a production system would use a streaming
sketch (t-digest / HDR histogram) to bound memory, but the reported numbers would
mean the same thing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..models import CacheStatus, RequestOutcome, Response, humanize_bytes


@dataclass
class LatencyDigest:
    """
    Collects latency samples and reports exact percentiles. We keep the raw list
    because in a simulation it is cheap and lets us compute any percentile after
    the fact. `percentile(50)` is the median, `percentile(99)` the tail.
    """

    samples: List[float] = field(default_factory=list)

    def add(self, latency_ms: float) -> None:
        self.samples.append(latency_ms)

    def percentile(self, p: float) -> float:
        """
        The p-th percentile latency using the "nearest-rank" method: sort the
        samples and pick the value at rank ceil(p/100 * N). Nearest-rank is exact
        and needs no interpolation assumptions — the reported value is always a
        real observed latency, which is the honest thing to show.
        """
        if not self.samples:
            return 0.0
        ordered = sorted(self.samples)
        # Clamp p into (0, 100]; rank is 1-based.
        p = min(max(p, 0.0), 100.0)
        rank = max(1, math.ceil((p / 100.0) * len(ordered)))
        return ordered[rank - 1]

    @property
    def mean(self) -> float:
        return (sum(self.samples) / len(self.samples)) if self.samples else 0.0

    @property
    def count(self) -> int:
        return len(self.samples)


class MetricsCollector:
    """
    The single sink every served request flows into. The driver calls
    `record(response)` for each request; at the end `report()` produces the
    fleet-wide summary. Keeping collection in one place means the *definitions* of
    hit ratio, offload, etc. live in exactly one spot and can't drift.
    """

    def __init__(self) -> None:
        self.total_requests = 0
        self.edge_hits = 0       # served from local edge cache (HIT or STALE)
        self.peer_hits = 0       # served from a sibling edge
        self.origin_hits = 0     # had to reach the origin
        self.failures = 0        # could not be served at all

        # Separate latency digests per outcome so we can show *why* the tail is
        # what it is (origin fetches dominate the tail, edge hits the head).
        self.latency_all = LatencyDigest()
        self.latency_edge = LatencyDigest()
        self.latency_peer = LatencyDigest()
        self.latency_origin = LatencyDigest()

    def record(self, response: Response) -> None:
        """Fold a single request's `Response` into the running aggregates."""
        self.total_requests += 1
        self.latency_all.add(response.latency_ms)

        if response.outcome is RequestOutcome.SERVED_FROM_EDGE:
            self.edge_hits += 1
            self.latency_edge.add(response.latency_ms)
        elif response.outcome is RequestOutcome.SERVED_FROM_PEER:
            self.peer_hits += 1
            self.latency_peer.add(response.latency_ms)
        elif response.outcome is RequestOutcome.SERVED_FROM_ORIGIN:
            self.origin_hits += 1
            self.latency_origin.add(response.latency_ms)
        else:  # FAILED
            self.failures += 1

    # -- derived metrics -------------------------------------------------------

    @property
    def edge_hit_ratio(self) -> float:
        """Fraction served entirely from the nearest edge — the headline number.
        Includes stale-served responses, because from the user's latency
        perspective those *were* instant edge hits."""
        return self.edge_hits / self.total_requests if self.total_requests else 0.0

    @property
    def offload_ratio(self) -> float:
        """Fraction of requests kept off the origin (edge + peer). This is the
        proportion of traffic the CDN absorbed — its economic value in one
        number."""
        served_without_origin = self.edge_hits + self.peer_hits
        return (
            served_without_origin / self.total_requests
            if self.total_requests
            else 0.0
        )

    @property
    def origin_load_ratio(self) -> float:
        """The complement of offload: fraction that reached the origin. Lower is
        better; this is what you're paying to reduce."""
        return self.origin_hits / self.total_requests if self.total_requests else 0.0

    # -- reporting -------------------------------------------------------------

    def report(self) -> Dict[str, object]:
        """A structured, JSON-friendly summary — the thing the simulator prints
        and that a dashboard would ingest."""
        return {
            "total_requests": self.total_requests,
            "edge_hits": self.edge_hits,
            "peer_hits": self.peer_hits,
            "origin_hits": self.origin_hits,
            "failures": self.failures,
            "edge_hit_ratio": round(self.edge_hit_ratio, 4),
            "offload_ratio": round(self.offload_ratio, 4),
            "origin_load_ratio": round(self.origin_load_ratio, 4),
            "latency_ms": {
                "mean": round(self.latency_all.mean, 2),
                "p50": round(self.latency_all.percentile(50), 2),
                "p90": round(self.latency_all.percentile(90), 2),
                "p99": round(self.latency_all.percentile(99), 2),
            },
            "latency_by_source_ms": {
                "edge_p50": round(self.latency_edge.percentile(50), 2),
                "peer_p50": round(self.latency_peer.percentile(50), 2),
                "origin_p50": round(self.latency_origin.percentile(50), 2),
            },
        }

    def render_text(self) -> str:
        """A human-readable, aligned text block for terminal output. Kept separate
        from `report()` so machines get JSON and humans get something legible."""
        r = self.report()
        lat = r["latency_ms"]
        by_src = r["latency_by_source_ms"]
        lines = [
            f"  requests           : {r['total_requests']:,}",
            f"  edge hit ratio     : {r['edge_hit_ratio'] * 100:6.2f}%  "
            f"({r['edge_hits']:,} reqs served from nearest edge)",
            f"  peer hit ratio     : "
            f"{(self.peer_hits / self.total_requests * 100) if self.total_requests else 0:6.2f}%  "
            f"({r['peer_hits']:,} reqs served from a sibling edge)",
            f"  origin load        : {r['origin_load_ratio'] * 100:6.2f}%  "
            f"({r['origin_hits']:,} reqs reached the origin)",
            f"  ORIGIN OFFLOAD     : {r['offload_ratio'] * 100:6.2f}%  "
            f"(kept off the origin)",
            f"  failures           : {r['failures']:,}",
            f"  latency  mean/p50/p90/p99 (ms): "
            f"{lat['mean']:.1f} / {lat['p50']:.1f} / {lat['p90']:.1f} / {lat['p99']:.1f}",
            f"  latency by source  p50 (ms)   : "
            f"edge={by_src['edge_p50']:.1f}  peer={by_src['peer_p50']:.1f}  "
            f"origin={by_src['origin_p50']:.1f}",
        ]
        return "\n".join(lines)
