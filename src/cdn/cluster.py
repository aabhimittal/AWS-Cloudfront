"""
The CDN cluster — assembling the pieces into a working system.
=============================================================

Each subsystem in this project is deliberately small and single-purpose (cache,
edge, origin, router, health, distribution, invalidation, metrics). That makes
them individually understandable and testable — but someone has to wire them
together into a coherent whole. That is this module's job.

`CDNCluster` is a **facade**: a thin coordinator that owns one origin, many
edges, a router, a health checker, the popularity predictor, and the metrics
collector, and exposes one high-level method — `process_request` — that drives a
client request through the entire stack in the correct order:

  ┌──────────────────── CDNCluster.process_request ────────────────────┐
  │                                                                    │
  │  1. router.route(request)      → choose the serving edge            │
  │  2. health gate + breaker      → is that edge actually routable?    │
  │  3. predictor.observe(...)     → feed the popularity model          │
  │  4. edge.handle_request(...)   → tiered cache lookup / fill          │
  │  5. add router first-mile latency to the edge's latency             │
  │  6. health.record_request_result + metrics.record                   │
  │                                                                    │
  └──────────────────────────────────────────────────────────────────────┘

Keeping this orchestration in one place means the simulator (and any future
"real" front end) doesn't have to know the choreography — it just builds a
cluster and calls `process_request`. The wiring is written once, correctly, here.
"""

from __future__ import annotations

from random import Random
from typing import Dict, List, Optional

from .distribution.popularity_predictor import PopularityPredictor
from .distribution.proactive_filler import ProactiveFiller
from .edge.cache import Cache
from .edge.edge_server import EdgeServer
from .health.health_checker import HealthChecker
from .invalidation.invalidator import Invalidator
from .models import (
    CacheStatus,
    GeoPoint,
    Request,
    RequestOutcome,
    Response,
)
from .observability.metrics import MetricsCollector
from .origin.origin_server import OriginServer
from .routing.geo_router import GeoRouter
from .routing.load_balancer import make_load_balancer


class EdgeSpec:
    """
    A lightweight description of an edge to create, used when building a cluster.
    Separating the *specification* of an edge from the constructed `EdgeServer`
    keeps cluster-building declarative: you hand `CDNCluster.build` a list of
    specs and it does the wiring (peers, router registration, health probes).
    """

    __slots__ = (
        "edge_id",
        "region",
        "location",
        "cache_capacity_bytes",
        "policy",
    )

    def __init__(
        self,
        edge_id: str,
        region: str,
        location: GeoPoint,
        cache_capacity_bytes: int,
        policy: str = "W_TINY_LFU",
    ) -> None:
        self.edge_id = edge_id
        self.region = region
        self.location = location
        self.cache_capacity_bytes = cache_capacity_bytes
        self.policy = policy


class CDNCluster:
    """
    A fully-wired CDN: one origin, N edges across regions, a router, health
    checking, a popularity predictor, and metrics. Construct via the `build`
    classmethod, which performs all the cross-wiring in the right order.
    """

    def __init__(
        self,
        origin: OriginServer,
        edges: List[EdgeServer],
        router: GeoRouter,
        health: HealthChecker,
        predictor: PopularityPredictor,
        metrics: MetricsCollector,
        invalidator: Invalidator,
    ) -> None:
        self.origin = origin
        self.edges = edges
        self.router = router
        self.health = health
        self.predictor = predictor
        self.metrics = metrics
        self.invalidator = invalidator

        # Index edges by id and by region for O(1) lookup during processing and
        # for handing the proactive filler its region groups.
        self.edge_by_id: Dict[str, EdgeServer] = {e.edge_id: e for e in edges}
        self.edges_by_region: Dict[str, List[EdgeServer]] = {}
        for edge in edges:
            self.edges_by_region.setdefault(edge.region, []).append(edge)

    # -- construction ----------------------------------------------------------

    @classmethod
    def build(
        cls,
        origin: OriginServer,
        edge_specs: List[EdgeSpec],
        load_balancer_strategy: str = "POWER_OF_TWO",
        candidate_pool: int = 2,
        stale_while_revalidate_seconds: float = 30.0,
        rng: Optional[Random] = None,
    ) -> "CDNCluster":
        """
        Build and cross-wire a complete cluster from an origin and a list of edge
        specs. This method is where all the "connect A to B" glue lives, done once
        and in dependency order:

          1. Create each `EdgeServer` (with its own `Cache`).
          2. Wire the peer mesh (every edge learns its siblings).
          3. Register every edge with the router (location + live health getter).
          4. Register every edge with the health checker (with a probe closure).
          5. Assemble predictor, metrics, invalidator.

        Doing this in a classmethod (rather than a sprawling script in the
        simulator) means every consumer builds clusters identically and correctly.
        """
        rng = rng or Random(1234)

        # 1. Create edges, each with its own cache using the spec'd policy.
        edges: List[EdgeServer] = []
        for spec in edge_specs:
            cache = Cache(
                capacity_bytes=spec.cache_capacity_bytes,
                policy_name=spec.policy,
                stale_while_revalidate_seconds=stale_while_revalidate_seconds,
            )
            edges.append(
                EdgeServer(
                    edge_id=spec.edge_id,
                    region=spec.region,
                    location=spec.location,
                    origin=origin,
                    cache=cache,
                )
            )

        # 2. Peer mesh: within this reference model every edge can fill from every
        #    other. A larger deployment would restrict peers to the same region;
        #    the edge's `_try_peer_fill` already prefers what is actually cached,
        #    and we bias peer *distance* to intra-region in the edge server.
        for edge in edges:
            edge.set_peers(edges)

        # 3. Router: register each edge with a *live* health getter so routing
        #    always reflects the current health verdict.
        router = GeoRouter(
            load_balancer=make_load_balancer(load_balancer_strategy, rng),
            candidate_pool=candidate_pool,
        )
        health = HealthChecker()

        for edge in edges:
            # Closure capturing this edge's id; the router asks the health checker
            # for the combined verdict (probe + circuit breaker). We default `now`
            # inside the getter to 0.0-safe behaviour by reading the edge's own
            # flag as a fast path, then deferring to the health checker.
            def make_health_getter(edge_id: str):
                def getter() -> bool:
                    # The router calls this with no time context, so we consult
                    # the edge's own boolean (flipped by probe cycles) which the
                    # health checker keeps in sync. The circuit-breaker time-gated
                    # decision is applied in `process_request` where `now` exists.
                    return cls._edge_healthy_flag(edges_by_id, edge_id)

                return getter

            edges_by_id = {e.edge_id: e for e in edges}
            router.register_edge(
                edge.edge_id, edge.location, make_health_getter(edge.edge_id)
            )

            # 4. Health checker probe: returns the edge's live `healthy` flag.
            #    In a real system this would be an HTTP ping; here the edge's flag
            #    can be toggled by tests/simulations to model outages.
            def make_probe(e: EdgeServer):
                return lambda: e.healthy

            health.register(edge.edge_id, make_probe(edge))

        predictor = PopularityPredictor()
        metrics = MetricsCollector()
        invalidator = Invalidator(origin, edges)

        return cls(
            origin=origin,
            edges=edges,
            router=router,
            health=health,
            predictor=predictor,
            metrics=metrics,
            invalidator=invalidator,
        )

    @staticmethod
    def _edge_healthy_flag(edges_by_id: Dict[str, EdgeServer], edge_id: str) -> bool:
        edge = edges_by_id.get(edge_id)
        return bool(edge and edge.healthy)

    # -- the main entry point --------------------------------------------------

    def process_request(
        self, content_id: str, client_location: GeoPoint, now: float
    ) -> Response:
        """
        Drive one client request through the full stack and record its metrics.
        This is the method a real front-end (or the simulator) calls per request.

        Every numbered step corresponds to the diagram in the module docstring.
        The most subtle part is latency composition: the router owns the *first
        mile* (client→edge), and the edge owns everything from itself upward
        (serve / peer-fill / origin-fetch). We add the two so the client's total
        latency reflects the entire journey.
        """
        request = Request(content_id=content_id, client_location=client_location,
                          timestamp=now)

        # 1. Route to an edge.
        decision = self.router.route(request)
        if decision is None:
            # No healthy edge anywhere — a total outage. Record a failure.
            failed = Response(
                content=None,
                status=CacheStatus.ERROR,
                outcome=RequestOutcome.FAILED,
                latency_ms=0.0,
                served_by="<no-edge>",
                hop_path=[],
            )
            self.metrics.record(failed)
            return failed

        edge = self.edge_by_id[decision.edge_id]

        # 2. Circuit-breaker gate with real time. If the breaker is open, treat as
        #    a routing failure for this request (in a fuller model we'd re-route to
        #    the next-nearest edge; we keep it simple and honest here).
        if not self.health.is_routable(edge.edge_id, now):
            failed = Response(
                content=None,
                status=CacheStatus.ERROR,
                outcome=RequestOutcome.FAILED,
                latency_ms=decision.first_mile_latency_ms,
                served_by=edge.edge_id,
                hop_path=[edge.edge_id],
            )
            self.health.record_request_result(edge.edge_id, success=False, now=now)
            self.metrics.record(failed)
            return failed

        # 3. Feed the popularity model. We do this on *every* request so the
        #    predictor reflects true demand, which the proactive filler later uses.
        self.predictor.observe(content_id, region=edge.region, now=now)

        # 4. Let the edge serve it (tiered cache lookup/fill).
        self.router.mark_load_start(edge.edge_id)
        try:
            response = edge.handle_request(request)
        finally:
            self.router.mark_load_end(edge.edge_id)

        # 5. Compose latency: add the router's first-mile term to the edge's cost.
        response.latency_ms += decision.first_mile_latency_ms

        # 6. Health feedback + metrics.
        self.health.record_request_result(
            edge.edge_id, success=response.is_success, now=now
        )
        self.metrics.record(response)
        return response

    # -- distribution helpers --------------------------------------------------

    def make_proactive_filler(
        self,
        top_n_per_region: int = 20,
        fill_budget_fraction: float = 0.5,
        min_trend: float = 0.0,
    ) -> ProactiveFiller:
        """Construct a proactive filler bound to this cluster's predictor, origin
        and region groups. Kept as a factory so the caller decides *when* to run
        fill cycles (e.g. at simulated off-peak times)."""
        return ProactiveFiller(
            predictor=self.predictor,
            origin=self.origin,
            edges_by_region=self.edges_by_region,
            top_n_per_region=top_n_per_region,
            fill_budget_fraction=fill_budget_fraction,
            min_trend=min_trend,
        )

    def run_health_cycle(self, now: float) -> Dict[str, bool]:
        """Run one probe cycle across all edges. The driver calls this
        periodically to keep the router's health view fresh."""
        return self.health.run_probe_cycle(now)

    # -- observability ---------------------------------------------------------

    def snapshot(self) -> Dict[str, object]:
        return {
            "origin": self.origin.snapshot(),
            "metrics": self.metrics.report(),
            "health": self.health.snapshot(),
            "edges": [e.snapshot() for e in self.edges],
            "invalidation": self.invalidator.cost_summary(),
        }
