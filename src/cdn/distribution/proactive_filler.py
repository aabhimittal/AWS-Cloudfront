"""
Proactive filler — pre-positioning content ahead of demand.
===========================================================

This is the second half of the "Netflix-inspired" novelty and the strategic
heart of the whole project. Everything else (caches, routing, tiering) is about
serving a request *well once it arrives*. The proactive filler is about
**arranging the world so the request never misses in the first place**.

The idea, straight from Netflix's Open Connect playbook:

  * Watched traffic is extraordinarily predictable at the population level.
    Tomorrow's most-watched titles are, with high probability, today's trending
    titles plus scheduled releases. You don't need to guess per-user; you need
    the top-N per region, which the `PopularityPredictor` already gives us.

  * Networks have a strong **diurnal cycle**: a nightly peak and a quiet trough
    in the early morning. Bandwidth during the trough is nearly free — it would
    otherwise sit idle. So Netflix *fills* caches during that off-peak window,
    pushing predicted-popular content to every edge before the evening rush.

  * The result: when peak arrives, the content is already at the edge. The first
    viewer of the night gets an edge HIT instead of a cold-origin MISS, the
    origin is spared the peak-hour load entirely, and expensive peak backbone
    bandwidth is never spent shipping the same blockbuster to every region.

This module implements that as a **fill planner + executor**:

  ┌──────────────── ProactiveFiller.run_fill_cycle ────────────────┐
  │                                                                │
  │  for each region:                                              │
  │      1. ask predictor for top-N content ids in that region     │
  │      2. resolve them to ContentObjects from the origin catalog │
  │      3. plan: which edges in the region, respecting a byte      │
  │         budget per edge (don't blow the whole cache on fills)   │
  │      4. execute: edge.preload(content) — no client latency      │
  │                                                                │
  │  return a FillReport (what was placed where, bytes moved)      │
  └────────────────────────────────────────────────────────────────┘

Guardrails that make this production-shaped rather than naive:

  * **Per-edge fill budget.** We never let proactive fills consume more than a
    configured fraction of an edge's cache, so reactive caching of the long tail
    still has room. Pre-positioning the head must not starve the tail.

  * **Idempotence / skip-if-present.** If an edge already holds a fresh copy
    (because it was filled last cycle or served organically), we don't re-ship
    it. Fills are cheap but not free.

  * **Trend gating.** Optionally require a minimum trend so we spend the fill
    budget on content that is *rising*, not content that is fading but still
    has a high absolute score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ..edge.edge_server import EdgeServer
from ..origin.origin_server import OriginServer
from .popularity_predictor import PopularityPredictor


@dataclass
class FillPlacement:
    """One concrete pre-positioning action: put `content_id` on `edge_id`. The
    planner produces a list of these; the executor performs them. Separating the
    plan from the execution makes the filler dry-runnable and testable — you can
    inspect what it *would* do without touching a single cache."""

    edge_id: str
    content_id: str
    size_bytes: int
    region: str
    score: float
    trend: float


@dataclass
class FillReport:
    """Summary of a completed fill cycle, for observability and the simulator's
    before/after comparison."""

    placements: List[FillPlacement] = field(default_factory=list)
    bytes_moved: int = 0
    skipped_already_present: int = 0
    skipped_budget: int = 0
    skipped_trend: int = 0

    @property
    def objects_placed(self) -> int:
        return len(self.placements)

    def as_dict(self) -> Dict[str, object]:
        return {
            "objects_placed": self.objects_placed,
            "bytes_moved": self.bytes_moved,
            "skipped_already_present": self.skipped_already_present,
            "skipped_budget": self.skipped_budget,
            "skipped_trend": self.skipped_trend,
        }


class ProactiveFiller:
    """
    Plans and executes off-peak pre-positioning of predicted-popular content.

    It is wired with the predictor (what's popular), the origin (the source of
    truth for the actual bytes/objects), and the set of edges grouped by region
    (where to place things). It deliberately holds no state between cycles beyond
    its configuration: each `run_fill_cycle` is a fresh decision based on the
    predictor's current view, which is exactly how a nightly fill job behaves.
    """

    def __init__(
        self,
        predictor: PopularityPredictor,
        origin: OriginServer,
        edges_by_region: Dict[str, List[EdgeServer]],
        # How many top titles per region to consider filling each cycle.
        top_n_per_region: int = 20,
        # Max fraction of an edge's cache that proactive fills may occupy. The
        # rest is reserved for reactive caching of the long tail.
        fill_budget_fraction: float = 0.5,
        # Only fill content whose trend is at least this. 0.0 disables gating
        # (fill by absolute popularity regardless of direction).
        min_trend: float = 0.0,
    ) -> None:
        self.predictor = predictor
        self.origin = origin
        self.edges_by_region = edges_by_region
        self.top_n_per_region = top_n_per_region
        self.fill_budget_fraction = fill_budget_fraction
        self.min_trend = min_trend

    # -- planning --------------------------------------------------------------

    def plan(self, now: float) -> List[FillPlacement]:
        """
        Produce the list of placements for this cycle **without executing them**.

        For each region we take the predictor's top-N, resolve each id to a real
        ContentObject via the origin catalogue, and schedule it onto every edge
        in that region that (a) doesn't already hold it fresh and (b) still has
        room within its proactive fill budget. Region-affinity content is only
        placed in its home region.

        Returning a pure plan (no side effects) is what lets the simulator show
        "here's what the nightly fill would do" and lets tests assert on
        decisions without a live cluster.
        """
        placements: List[FillPlacement] = []

        for region, edges in self.edges_by_region.items():
            rankings = self.predictor.top_n(
                self.top_n_per_region, region=region, now=now
            )
            if not rankings:
                # Fall back to the global ranking if a region has no local
                # history yet (e.g. a brand-new edge/region at cold start).
                rankings = self.predictor.top_n(
                    self.top_n_per_region, region=None, now=now
                )

            # Track, per edge, how many bytes we've already scheduled this cycle
            # so we honour the fill budget across the whole plan, not per object.
            scheduled_bytes: Dict[str, int] = {e.edge_id: 0 for e in edges}

            for rank in rankings:
                # Trend gate: skip content that isn't rising enough, if gating on.
                if self.min_trend > 0.0 and rank.trend < self.min_trend:
                    continue

                content = self._resolve(rank.content_id)
                if content is None:
                    continue  # id known to predictor but not in origin catalogue

                # Respect region-affinity: don't ship a region-locked title to
                # regions it isn't relevant to.
                if (
                    content.region_affinity is not None
                    and content.region_affinity != region
                ):
                    continue

                for edge in edges:
                    budget_bytes = int(
                        edge.cache.capacity_bytes * self.fill_budget_fraction
                    )
                    if scheduled_bytes[edge.edge_id] + content.size_bytes > budget_bytes:
                        continue  # would exceed this edge's fill budget
                    placements.append(
                        FillPlacement(
                            edge_id=edge.edge_id,
                            content_id=content.content_id,
                            size_bytes=content.size_bytes,
                            region=region,
                            score=rank.score,
                            trend=rank.trend,
                        )
                    )
                    scheduled_bytes[edge.edge_id] += content.size_bytes

        return placements

    # -- execution -------------------------------------------------------------

    def run_fill_cycle(self, now: float) -> FillReport:
        """
        Plan and then execute a full off-peak fill. This is what a scheduler would
        invoke at, say, 4am local time. Returns a `FillReport` detailing exactly
        what moved — the raw material for the simulator's "proactive vs reactive"
        comparison.
        """
        report = FillReport()

        # Build a fast lookup from edge_id -> EdgeServer for execution.
        edge_index: Dict[str, EdgeServer] = {}
        for edges in self.edges_by_region.values():
            for edge in edges:
                edge_index[edge.edge_id] = edge

        for placement in self.plan(now):
            edge = edge_index.get(placement.edge_id)
            if edge is None:
                continue

            # Idempotence: skip if the edge already holds a fresh copy.
            if edge.cache.contains_fresh(placement.content_id, now):
                report.skipped_already_present += 1
                continue

            content = self._resolve(placement.content_id)
            if content is None:
                continue

            # preload() places bytes with zero client-visible latency — the fill
            # runs off-peak, ahead of any user request.
            admitted = edge.preload(content, now)
            if admitted:
                report.placements.append(placement)
                report.bytes_moved += content.size_bytes
                # Count the fill as origin egress: the bytes really did leave the
                # origin once, to seed the edges. This is the (cheap, off-peak)
                # cost we pay to avoid many expensive peak-hour misses.
                self.origin.bytes_egressed += content.size_bytes
            else:
                # The edge's admission policy declined (e.g. cache full of
                # higher-value content). Honest accounting: record the skip.
                report.skipped_budget += 1

        return report

    # -- helpers ---------------------------------------------------------------

    def _resolve(self, content_id: str):
        """Look up the authoritative ContentObject for an id from the origin. The
        filler ships whatever the origin currently holds, so a title updated since
        the last cycle is filled at its new version automatically."""
        return self.origin._catalogue.get(content_id)  # noqa: SLF001 (intentional)
