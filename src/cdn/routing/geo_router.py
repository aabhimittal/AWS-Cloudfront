"""
The request router — geography- and health-aware edge selection.
================================================================

This is the CDN's "front door". Before a request ever touches a cache, the
router must answer: **which edge should serve this client?** In real CDNs this
decision is made by GeoDNS / Anycast BGP; here we model the *logic* those
systems encode, which is what actually determines user-perceived latency.

The routing decision is a three-stage filter, each stage narrowing the field:

  1. **Health filter.** Never route to an edge the health checker has marked
     down. Routing to a dead edge guarantees a failed or slow request.

  2. **Geographic proximity.** Of the healthy edges, find the ones physically
     closest to the client (great-circle distance). Proximity is the dominant
     lever on latency because propagation delay is bounded by the speed of light
     over distance — the whole reason edges exist is to be *near* users. We keep
     not just the single closest but the closest `candidate_pool` edges, because…

  3. **Load balancing** across that proximity pool. The single nearest edge might
     be momentarily overloaded; spreading across the few nearest edges (via the
     configured `LoadBalancer`) trades a hair of extra distance for much better
     tail latency. This is the classic "nearest is not always best" refinement.

The client<->edge distance the router computes is also handed back so the caller
can attribute the client-side network latency correctly — the edge server prices
only its own serve/fill costs, and the router owns the first mile.

  client ──(1) drop unhealthy──►(2) keep K nearest──►(3) LB picks one──► edge
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ..models import GeoPoint, Request, simulate_latency_ms
from .load_balancer import LoadBalancer, PowerOfTwoChoicesBalancer


class GeoRouter:
    """
    Routes client requests to edges using proximity + health + load balancing.

    The router holds only *references* to edges plus their locations, not the
    edges' internals — it needs geography and health, nothing more. This keeps
    the router decoupled from the caching machinery and independently testable.
    """

    def __init__(
        self,
        load_balancer: Optional[LoadBalancer] = None,
        # How many of the nearest edges form the pool the load balancer chooses
        # among. 1 = strict nearest-edge routing; larger = more latency headroom
        # against hot spots at the cost of a slightly longer average hop.
        candidate_pool: int = 2,
        # Default client access-link bandwidth (Mbps) for last-mile latency.
        client_bandwidth_mbps: float = 100.0,
    ) -> None:
        self._balancer = load_balancer or PowerOfTwoChoicesBalancer()
        self.candidate_pool = max(1, candidate_pool)
        self.client_bandwidth_mbps = client_bandwidth_mbps

        # edge_id -> location. Registered by the cluster at setup.
        self._edge_locations: Dict[str, GeoPoint] = {}
        # edge_id -> health flag getter. We store a callable rather than a bool so
        # the router always reads *live* health, never a stale snapshot.
        self._edge_health: Dict[str, "callable"] = {}
        # edge_id -> current in-flight load, for the load balancer.
        self._edge_load: Dict[str, int] = {}

    # -- registration ----------------------------------------------------------

    def register_edge(
        self, edge_id: str, location: GeoPoint, health_getter
    ) -> None:
        """Add an edge to the routable set. `health_getter` is a zero-arg callable
        returning the edge's current health, so routing always sees live state."""
        self._edge_locations[edge_id] = location
        self._edge_health[edge_id] = health_getter
        self._edge_load.setdefault(edge_id, 0)

    # -- routing ---------------------------------------------------------------

    def _healthy_edges_by_distance(
        self, client: GeoPoint
    ) -> List[Tuple[str, float]]:
        """
        Return healthy edges paired with their distance to `client`, sorted
        nearest-first. This is stages 1+2 of the filter. Computing all distances
        is O(E); for the modest edge counts a CDN control-plane routes against
        (hundreds), an exact sort is simplest and fast. At planetary scale you'd
        index edges in a spatial structure, but the selection *logic* is the same.
        """
        scored: List[Tuple[str, float]] = []
        for edge_id, location in self._edge_locations.items():
            health_getter = self._edge_health.get(edge_id)
            if health_getter is not None and not health_getter():
                continue  # stage 1: skip unhealthy edges entirely
            distance = client.distance_km_to(location)
            scored.append((edge_id, distance))
        scored.sort(key=lambda pair: pair[1])  # stage 2: nearest first
        return scored

    def route(self, request: Request) -> Optional["RouteDecision"]:
        """
        Choose an edge for `request`. Returns a `RouteDecision` carrying the
        chosen edge id, the client<->edge distance, and the modelled first-mile
        latency — or None if no healthy edge exists (total outage).
        """
        ranked = self._healthy_edges_by_distance(request.client_location)
        if not ranked:
            return None

        # Stage 3: the load balancer picks among the K nearest.
        pool = [edge_id for edge_id, _ in ranked[: self.candidate_pool]]
        chosen = self._balancer.choose(pool, self._edge_load)
        if chosen is None:
            chosen = pool[0]

        # Recover the chosen edge's distance for latency accounting.
        chosen_distance = next(
            dist for edge_id, dist in ranked if edge_id == chosen
        )
        # First-mile latency: client to the chosen edge. Payload size is unknown
        # at routing time, so this term is the propagation/handshake cost of
        # reaching the edge; the edge later adds the content-transfer term.
        first_mile_ms = simulate_latency_ms(
            distance_km=chosen_distance,
            size_bytes=0,
            bandwidth_mbps=self.client_bandwidth_mbps,
        )
        return RouteDecision(
            edge_id=chosen,
            distance_km=chosen_distance,
            first_mile_latency_ms=first_mile_ms,
            considered=pool,
        )

    # -- load accounting (called by the driver around each request) ------------

    def mark_load_start(self, edge_id: str) -> None:
        """Increment an edge's in-flight count. The simulator calls this when it
        dispatches a request so least-connections / power-of-two see live load."""
        self._edge_load[edge_id] = self._edge_load.get(edge_id, 0) + 1

    def mark_load_end(self, edge_id: str) -> None:
        """Decrement an edge's in-flight count when its request completes."""
        self._edge_load[edge_id] = max(0, self._edge_load.get(edge_id, 0) - 1)

    def load_snapshot(self) -> Dict[str, int]:
        return dict(self._edge_load)


class RouteDecision:
    """
    The immutable result of a routing decision. Bundling the chosen edge with the
    distance and first-mile latency (rather than returning a bare edge id) means
    the caller has everything it needs to both dispatch the request *and*
    correctly account for the client-side latency the router is responsible for.
    """

    __slots__ = ("edge_id", "distance_km", "first_mile_latency_ms", "considered")

    def __init__(
        self,
        edge_id: str,
        distance_km: float,
        first_mile_latency_ms: float,
        considered: Sequence[str],
    ) -> None:
        self.edge_id = edge_id
        self.distance_km = distance_km
        self.first_mile_latency_ms = first_mile_latency_ms
        # The pool the balancer chose from, for tracing/debugging routing.
        self.considered = list(considered)

    def __repr__(self) -> str:
        return (
            f"RouteDecision(edge={self.edge_id!r}, "
            f"distance_km={self.distance_km:.0f}, "
            f"first_mile_ms={self.first_mile_latency_ms:.2f})"
        )
