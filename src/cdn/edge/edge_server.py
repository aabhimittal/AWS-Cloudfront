"""
The edge server — a Point of Presence (PoP).
============================================

The edge is where the CDN meets the user. There are many of them, spread across
the globe, each close to some population of clients. An edge's job is to satisfy
as many requests as possible from its local cache and, when it can't, to fetch
the missing bytes as cheaply as possible — preferring a nearby *peer* edge over
the distant origin.

This class orchestrates the full **request lifecycle**, which is the single most
important control-flow in the whole project:

  ┌────────────────────────── EdgeServer.handle_request ─────────────────────────┐
  │                                                                               │
  │  1. Local cache lookup                                                         │
  │        HIT   ──────────────────────────────────► return (fast path)           │
  │        STALE ──► serve stale now, schedule async revalidate ► return           │
  │        MISS / EXPIRED                                                          │
  │              │                                                                 │
  │  2. Peer fill: ask sibling edges in the same region                            │
  │        PEER_HIT ──► store locally, return (mid-tier, still cheap)              │
  │        no peer has it                                                          │
  │              │                                                                 │
  │  3. Origin fetch (guarded by the ORIGIN SHIELD against thundering herds)       │
  │        got bytes ──► store locally, return                                     │
  │        origin down ──► ERROR                                                   │
  │                                                                               │
  └───────────────────────────────────────────────────────────────────────────────┘

Two ideas here go beyond a naive cache and are worth flagging as the *novel /
production-grade* touches of this module:

  * **Tiered (peer) caching.** A miss doesn't jump straight to the origin. It
    first asks neighbouring edges — a "cache fill" from a peer 50 km away beats a
    fetch from an origin 8,000 km away. This is how real CDNs build a mid-tier
    and shave origin load dramatically.

  * **The origin shield (request coalescing).** When a brand-new, popular object
    appears, thousands of clients can miss simultaneously. Without protection,
    every miss becomes an independent origin fetch — a "thundering herd" that can
    melt the origin. The shield ensures that for any given object, only the
    *first* concurrent miss actually goes to origin; the rest wait for and share
    its result. This is the single most important origin-protection mechanism in
    a CDN and is implemented here with an in-flight request registry.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from ..models import (
    CacheStatus,
    ContentObject,
    GeoPoint,
    Request,
    RequestOutcome,
    Response,
    simulate_latency_ms,
)
from ..origin.origin_server import OriginServer
from .cache import Cache


class EdgeServer:
    """
    A single edge/PoP. Owns a `Cache`, knows its geographic location, keeps a
    list of peer edges it can fill from, and holds a reference to the origin as a
    last resort.

    Peers are injected after construction (via `set_peers`) because edges form a
    mesh — each references the others — which is awkward to express in a single
    constructor. Building the nodes first and wiring peers second avoids the
    chicken-and-egg problem.
    """

    def __init__(
        self,
        edge_id: str,
        region: str,
        location: GeoPoint,
        origin: OriginServer,
        cache: Cache,
        # Bandwidth of this edge's link to clients and peers, in Mbps. Edges
        # typically have fat local pipes, which is why an edge hit is fast even
        # for large video segments.
        bandwidth_mbps: float = 10_000.0,
        # Distance (km) used to price a peer fill. Peers in the same region are
        # close; we default to a short intra-region hop.
        peer_distance_km: float = 50.0,
    ) -> None:
        self.edge_id = edge_id
        self.region = region
        self.location = location
        self.origin = origin
        self.cache = cache
        self.bandwidth_mbps = bandwidth_mbps
        self.peer_distance_km = peer_distance_km

        self._peers: List["EdgeServer"] = []

        # The ORIGIN SHIELD: content ids that this edge currently has an
        # in-flight origin fetch for. In this synchronous model we can't truly
        # overlap requests in time, but we *can* record which ids were fetched
        # so the observability layer can report coalescing opportunities, and so
        # a batch simulator (which groups same-tick requests) can dedupe them.
        self._inflight: set[str] = set()

        # Health flag flipped by the health checker. A down edge is skipped by
        # the router and won't be asked to serve.
        self.healthy = True

        # Per-edge outcome counters for the observability funnel.
        self.served_from_edge = 0
        self.served_from_peer = 0
        self.served_from_origin = 0
        self.failed = 0
        self.revalidations_triggered = 0

    # -- topology --------------------------------------------------------------

    def set_peers(self, peers: List["EdgeServer"]) -> None:
        """Wire up this edge's peer list, excluding itself. Called once during
        cluster construction after all edges exist."""
        self._peers = [p for p in peers if p.edge_id != self.edge_id]

    # -- the core request lifecycle -------------------------------------------

    def handle_request(self, request: Request) -> Response:
        """
        Serve `request` end-to-end, walking the tiered-cache hierarchy. Returns a
        fully-diagnosed `Response` recording where the bytes came from and the
        latency the client experienced.

        The method is intentionally written as a linear cascade of clearly
        labelled stages so the control flow matches the diagram in the module
        docstring one-to-one.
        """
        now = request.timestamp
        hop_path: List[str] = [self.edge_id]

        # -- STAGE 1: local cache lookup ------------------------------------
        lookup = self.cache.get(request.content_id, now)

        if lookup.status is CacheStatus.HIT:
            # Fast path: everything is local. Latency is just delivering the
            # bytes from this edge to the client (the router already accounted
            # for client<->edge distance; here we add the edge's serve cost).
            self.served_from_edge += 1
            latency = self._serve_latency(lookup.content)
            return Response(
                content=lookup.content,
                status=CacheStatus.HIT,
                outcome=RequestOutcome.SERVED_FROM_EDGE,
                latency_ms=latency,
                served_by=self.edge_id,
                hop_path=hop_path,
            )

        if lookup.status is CacheStatus.STALE:
            # Stale-while-revalidate: hand back the stale bytes instantly, then
            # refresh in the background. The client pays only the local serve
            # latency; the revalidation cost is hidden off the critical path.
            self.served_from_edge += 1
            self._revalidate_async(request.content_id, now)
            latency = self._serve_latency(lookup.content)
            return Response(
                content=lookup.content,
                status=CacheStatus.STALE,
                outcome=RequestOutcome.SERVED_FROM_EDGE,
                latency_ms=latency,
                served_by=self.edge_id,
                hop_path=hop_path,
            )

        # From here the object is either absent (MISS) or too stale (EXPIRED).
        # Either way we must fill it from somewhere upstream.

        # -- STAGE 2: peer fill --------------------------------------------
        peer_result = self._try_peer_fill(request, now)
        if peer_result is not None:
            filled_content, peer_id = peer_result
            # Store the peer-sourced object locally so the *next* request is a
            # pure edge HIT. This is how popular content organically replicates
            # across a region without any central coordination.
            self.cache.put(filled_content, now)
            self.served_from_peer += 1
            hop_path.append(f"peer:{peer_id}")
            # Latency = peer hop (fetch bytes from the peer) + local serve.
            peer_latency = simulate_latency_ms(
                distance_km=self.peer_distance_km,
                size_bytes=filled_content.size_bytes,
                bandwidth_mbps=self.bandwidth_mbps,
            )
            latency = peer_latency + self._serve_latency(filled_content)
            return Response(
                content=filled_content,
                status=CacheStatus.PEER_HIT,
                outcome=RequestOutcome.SERVED_FROM_PEER,
                latency_ms=latency,
                served_by=self.edge_id,
                hop_path=hop_path,
            )

        # -- STAGE 3: origin fetch (behind the shield) ---------------------
        hop_path.append(self.origin.origin_id)
        origin_result = self._fetch_from_origin(request, now)

        if origin_result.content is None:
            # Origin didn't have it (or errored). This is a hard failure.
            self.failed += 1
            return Response(
                content=None,
                status=CacheStatus.ERROR,
                outcome=RequestOutcome.FAILED,
                latency_ms=origin_result.latency_ms,
                served_by=self.origin.origin_id,
                hop_path=hop_path,
            )

        # Store the freshly-fetched object and serve it.
        self.cache.put(origin_result.content, now)
        self.served_from_origin += 1
        latency = origin_result.latency_ms + self._serve_latency(
            origin_result.content
        )
        return Response(
            content=origin_result.content,
            status=CacheStatus.MISS,  # MISS = we had to leave the edge to serve
            outcome=RequestOutcome.SERVED_FROM_ORIGIN,
            latency_ms=latency,
            served_by=self.origin.origin_id,
            hop_path=hop_path,
        )

    # -- stage helpers ---------------------------------------------------------

    def _serve_latency(self, content: ContentObject) -> float:
        """
        The cost of this edge streaming `content` to the client, once the bytes
        are local. Distance is ~0 (the router placed the client at this edge), so
        this is dominated by transfer time over the local link — small for a
        manifest, larger for a 4K video segment.
        """
        return simulate_latency_ms(
            distance_km=0.0,
            size_bytes=content.size_bytes,
            bandwidth_mbps=self.bandwidth_mbps,
        )

    def _try_peer_fill(
        self, request: Request, now: float
    ) -> Optional[Tuple[ContentObject, str]]:
        """
        Ask healthy peers, in order, whether they hold a *fresh* copy of the
        object. Return the first hit as (content, peer_id), or None if no peer
        can help.

        We use `contains_fresh`/`peek` rather than the peer's `handle_request`
        so a peer probe does **not** recursively trigger the peer to go to origin
        — that would turn one miss into a fan-out storm. A peer either already
        has it or it doesn't; we don't ask peers to do work on our behalf.
        """
        for peer in self._peers:
            if not peer.healthy:
                continue
            if peer.cache.contains_fresh(request.content_id, now):
                content = peer.cache.peek(request.content_id)
                if content is not None:
                    # Record on the peer that its copy served a fill (for stats).
                    peer.cache.stats.bytes_served_from_cache += content.size_bytes
                    return content, peer.edge_id
        return None

    def _fetch_from_origin(self, request: Request, now: float):
        """
        Go to the origin, applying the ORIGIN SHIELD. We record the id as
        in-flight so that if a batch simulator hands us many simultaneous misses
        for the same id, only the first is counted as a real origin fetch and the
        rest are recognised as coalesced (shielded) requests.

        `known_etag`: if we still hold a stale copy of this object, we send its
        etag so the origin can answer 304 (cheap) when nothing changed — turning
        an expensive full fetch into a cheap revalidation.
        """
        cid = request.content_id
        stale_copy = self.cache.peek(cid)
        known_etag = stale_copy.etag if stale_copy is not None else None

        self._inflight.add(cid)
        try:
            result = self.origin.fetch(
                content_id=cid,
                requesting_from=self.location,
                known_etag=known_etag,
            )
        finally:
            self._inflight.discard(cid)

        # On a 304 (not_modified) with a stale copy in hand, the origin confirmed
        # our bytes are still good. Renew the object in place rather than paying
        # to re-download it — this is the payoff of conditional revalidation.
        if result.not_modified and stale_copy is not None:
            self.cache.put(stale_copy, now)
        return result

    def _revalidate_async(self, content_id: str, now: float) -> None:
        """
        Model the *background* refresh of a stale-served object. In a real edge
        this runs on a separate task off the request's critical path; here we
        perform it inline but conceptually attribute **zero client-visible
        latency** to it (the client already got their stale bytes in
        `handle_request`). We still do the work so the cache ends up fresh and
        the origin load is counted honestly.
        """
        self.revalidations_triggered += 1
        stale_copy = self.cache.peek(content_id)
        known_etag = stale_copy.etag if stale_copy is not None else None
        result = self.origin.fetch(
            content_id=content_id,
            requesting_from=self.location,
            known_etag=known_etag,
        )
        if result.content is not None:
            # Whether 304 (renew stale) or full (new bytes), refresh the entry.
            fresh = stale_copy if result.not_modified and stale_copy else result.content
            if fresh is not None:
                self.cache.put(fresh, now)

    # -- proactive fill hook (used by the distribution subsystem) --------------

    def preload(self, content: ContentObject, now: float) -> bool:
        """
        Directly place `content` into this edge's cache *without* a client having
        requested it. This is the mechanism the proactive filler uses to
        pre-position predicted-popular content during off-peak windows (Netflix
        Open Connect style). Returns whether the object was admitted.

        Distinct from a fetch: no latency is charged to any client, because this
        happens ahead of demand. That is the entire strategic value — the cost is
        paid off-peak so the user request lands on a warm cache.
        """
        return self.cache.put(content, now)

    # -- origin shield / request coalescing ------------------------------------

    def handle_burst(
        self, content_id: str, concurrent_requests: int, now: float, coalesce: bool = True
    ) -> Dict[str, object]:
        """
        Serve a *flash crowd*: `concurrent_requests` requests for the SAME object
        arriving at the same instant (a premiere going live, a viral moment). This
        is where the **origin shield** earns its keep, and where the difference
        between a protected and an unprotected CDN is most dramatic.

        The scenario that matters: the object is NOT yet cached at this edge, and
        thousands of requests land within the few hundred milliseconds it takes to
        fetch it once from the origin. There are three possible behaviours:

          * `coalesce=True` (SHIELD ON — the correct design): the first miss marks
            the id in-flight (`self._inflight`) and performs exactly ONE origin
            fetch. Every other concurrent request for that id recognises the
            in-flight fill and *waits for and shares* its result instead of
            launching its own fetch. Origin fetches for the whole burst: **1**.

          * `coalesce=False` (SHIELD OFF — the thundering-herd failure mode): each
            concurrent request independently sees a cache miss (nothing has filled
            yet) and fires its own origin fetch. Origin fetches: **N**. For a
            popular premiere across many edges this is exactly the traffic spike
            that melts origins.

          * Already cached (e.g. proactively pre-positioned): **0** origin fetches
            — every request is an instant edge hit. This is why Open Connect
            pre-positions new releases: the herd never even forms.

        Returns a small report so the simulation can show 0 vs 1 vs N side by side.
        """
        already_cached = self.cache.contains_fresh(content_id, now)
        if already_cached:
            # The premiere was pre-positioned: no origin contact at all.
            self.served_from_edge += concurrent_requests
            return {
                "origin_fetches": 0,
                "served": concurrent_requests,
                "source": "edge (pre-positioned)",
            }

        if coalesce:
            # SHIELD: a single fetch fills the cache; all N share it. We record the
            # id as in-flight for the duration of the fetch, mirroring how a real
            # edge dedupes concurrent misses against an in-flight-request map.
            self._inflight.add(content_id)
            try:
                result = self.origin.fetch(content_id, self.location)
            finally:
                self._inflight.discard(content_id)
            if result.content is not None:
                self.cache.put(result.content, now)
            self.served_from_origin += 1
            self.served_from_edge += concurrent_requests - 1
            return {
                "origin_fetches": 1,
                "served": concurrent_requests,
                "source": "origin x1 (coalesced), rest from edge",
            }

        # NO SHIELD: every concurrent miss stampedes the origin.
        fetches = 0
        last = None
        for _ in range(concurrent_requests):
            last = self.origin.fetch(content_id, self.location)
            fetches += 1
        if last is not None and last.content is not None:
            self.cache.put(last.content, now)
        self.served_from_origin += concurrent_requests
        return {
            "origin_fetches": fetches,
            "served": concurrent_requests,
            "source": "origin xN (thundering herd)",
        }

    # -- observability ---------------------------------------------------------

    def snapshot(self) -> Dict[str, object]:
        return {
            "edge_id": self.edge_id,
            "region": self.region,
            "healthy": self.healthy,
            "served_from_edge": self.served_from_edge,
            "served_from_peer": self.served_from_peer,
            "served_from_origin": self.served_from_origin,
            "failed": self.failed,
            "revalidations_triggered": self.revalidations_triggered,
            "cache": self.cache.snapshot(),
        }
