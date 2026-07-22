"""
The origin server — the CDN's source of truth.
==============================================

In a CDN, the *origin* is the authoritative home of the content: the storage
service, application server, or (in Netflix's case) the packaging/encoding
pipeline that produces the master copies of every video segment. Everything the
edges hold is ultimately a cached copy of what lives here.

The origin is deliberately the part of the system you want to talk to *least*:

  * It is **far away** from most users (there are a handful of origins vs.
    thousands of edges), so fetching from it is slow.
  * It is **expensive to scale** — origin egress bandwidth and compute is the
    dominant cost a CDN exists to avoid. Every request the edges absorb is money
    and latency saved here. This is why hit ratio is *the* headline metric.
  * It is a **single point of contention**: a "thundering herd" of edges all
    missing the same new object at once can overwhelm it. We model and defend
    against exactly this (see `origin_shield` in `edge_server.py` and the herd
    discussion below).

This module models the origin with three realistic behaviours that the rest of
the system has to cope with:

  1. **Latency** proportional to distance and object size (via the shared
     latency model), so "going to origin" genuinely hurts.
  2. **Conditional requests / revalidation**: an edge can ask "is my version
     still current?" and get a cheap "304 Not Modified" instead of re-shipping
     the whole object — the same mechanism real HTTP caches use.
  3. **Versioning**: the origin can publish a new version of an object, which is
     how content updates (and, indirectly, invalidations) propagate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from ..models import (
    ContentObject,
    GeoPoint,
    simulate_latency_ms,
)


@dataclass
class OriginFetchResult:
    """
    What an edge gets back when it talks to the origin.

    `not_modified=True` models an HTTP 304 response: the edge's cached version
    is still current, so no bytes were shipped and the latency reflects only a
    small round-trip. This is the cheap path that conditional revalidation
    unlocks and is a big part of why long-lived-but-revalidated caching works.
    """

    content: Optional[ContentObject]
    latency_ms: float
    not_modified: bool = False
    found: bool = True


class OriginServer:
    """
    A single origin. Holds the master copy of every content object and answers
    fetches and conditional revalidations from edges.

    Thread/async note: this reference implementation is single-threaded and
    synchronous. A production origin is massively concurrent, but the *decision
    logic* we care about teaching — conditional GETs, versioning, latency cost —
    is identical and clearer without concurrency machinery in the way.
    """

    def __init__(
        self,
        origin_id: str,
        location: GeoPoint,
        # Origin egress bandwidth per connection, in megabits/sec. Deliberately
        # generous but finite; the point is that transfer time is non-zero.
        bandwidth_mbps: float = 1000.0,
        # Fixed server-side processing time per request (auth, storage lookup).
        processing_ms: float = 5.0,
    ) -> None:
        self.origin_id = origin_id
        self.location = location
        self.bandwidth_mbps = bandwidth_mbps
        self.processing_ms = processing_ms

        # The authoritative catalogue: content_id -> current ContentObject.
        self._catalogue: Dict[str, ContentObject] = {}

        # Observability: how much load actually reached the origin. In a healthy
        # CDN these numbers stay small relative to total client requests — that
        # ratio IS the value the CDN delivers.
        self.total_fetches = 0
        self.total_revalidations = 0
        self.not_modified_responses = 0
        self.bytes_egressed = 0

    # -- content management (the publisher's side) ----------------------------

    def publish(self, content: ContentObject) -> None:
        """Add or replace a content object in the catalogue. Called at setup and
        whenever a publisher uploads something new."""
        self._catalogue[content.content_id] = content

    def publish_new_version(self, content_id: str) -> Optional[ContentObject]:
        """
        Bump an existing object's version (its bytes changed). Returns the new
        object, or None if the id is unknown. This is the event that makes every
        edge's cached copy stale on its next revalidation — the natural,
        pull-based way updates ripple outward through a CDN.
        """
        current = self._catalogue.get(content_id)
        if current is None:
            return None
        updated = current.with_new_version()
        self._catalogue[content_id] = updated
        return updated

    def catalogue_ids(self):
        return list(self._catalogue.keys())

    def get_current_version(self, content_id: str) -> Optional[int]:
        obj = self._catalogue.get(content_id)
        return obj.version if obj else None

    # -- the edge-facing fetch API --------------------------------------------

    def fetch(
        self,
        content_id: str,
        requesting_from: GeoPoint,
        known_etag: Optional[str] = None,
    ) -> OriginFetchResult:
        """
        Serve a fetch from an edge located at `requesting_from`.

        If `known_etag` is supplied, this is a **conditional request**: the edge
        already holds *some* version and is asking "is this still current?".
          * If the etag matches the current version -> return `not_modified`
            with only round-trip latency (no bytes shipped). This is the 304 fast
            path that makes revalidation cheap.
          * If it doesn't match (or None was supplied) -> ship the full object,
            paying propagation + transfer latency for its bytes.

        Distance drives latency via the shared physical model, so an edge in
        Frankfurt fetching from a us-east origin pays a realistic transatlantic
        penalty — the very penalty caching exists to avoid on subsequent hits.
        """
        obj = self._catalogue.get(content_id)

        # Unknown content: a real origin would 404. Model it as "not found" with
        # only the round-trip cost (no payload).
        if obj is None:
            self.total_fetches += 1
            latency = simulate_latency_ms(
                distance_km=self.location.distance_km_to(requesting_from),
                size_bytes=0,
                bandwidth_mbps=self.bandwidth_mbps,
                processing_ms=self.processing_ms,
            )
            return OriginFetchResult(
                content=None, latency_ms=latency, found=False
            )

        distance_km = self.location.distance_km_to(requesting_from)

        # Conditional revalidation: the edge's version is still current.
        if known_etag is not None and known_etag == obj.etag:
            self.total_revalidations += 1
            self.not_modified_responses += 1
            # A 304 carries no body, so size_bytes=0 => only propagation cost.
            latency = simulate_latency_ms(
                distance_km=distance_km,
                size_bytes=0,
                bandwidth_mbps=self.bandwidth_mbps,
                processing_ms=self.processing_ms,
            )
            return OriginFetchResult(
                content=obj, latency_ms=latency, not_modified=True
            )

        # Full fetch: ship the whole object.
        self.total_fetches += 1
        self.bytes_egressed += obj.size_bytes
        latency = simulate_latency_ms(
            distance_km=distance_km,
            size_bytes=obj.size_bytes,
            bandwidth_mbps=self.bandwidth_mbps,
            processing_ms=self.processing_ms,
        )
        return OriginFetchResult(content=obj, latency_ms=latency, not_modified=False)

    # -- observability ---------------------------------------------------------

    def snapshot(self) -> Dict[str, object]:
        return {
            "origin_id": self.origin_id,
            "catalogue_size": len(self._catalogue),
            "total_fetches": self.total_fetches,
            "total_revalidations": self.total_revalidations,
            "not_modified_responses": self.not_modified_responses,
            "bytes_egressed": self.bytes_egressed,
        }
