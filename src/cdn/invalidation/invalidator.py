"""
Cache invalidation — the hardest problem in caching.
====================================================

"There are only two hard things in Computer Science: cache invalidation and
naming things." — Phil Karlton. This module tackles the first one.

The problem: content at the origin changes (a video is re-encoded, a bug in a
manifest is fixed, a legal takedown lands). Thousands of edges around the world
are happily serving the *old* bytes and, thanks to TTLs, will keep doing so for
minutes or hours. Invalidation is how the control plane says "stop serving the
old version, now" without waiting for every TTL to lapse.

Two fundamentally different strategies exist, and this module implements both
because they have opposite trade-offs:

  1. **Purge (active invalidation).** Broadcast an explicit "drop this key"
     command to every edge; each edge evicts the object immediately. This is
     CloudFront's `CreateInvalidation`. It's *fast* (effective in seconds) but
     *expensive* and doesn't scale to invalidating millions of objects — you're
     touching every edge for every key.

  2. **Versioned invalidation (passive).** Bump the object's version at the
     origin. Edges don't get a command at all; instead, the *next* time an edge
     revalidates (on TTL expiry, sending its old etag), the origin answers with
     the new bytes instead of a 304. This costs nothing to trigger and scales
     infinitely, but is only as fast as the TTL. It's the technique behind
     "cache-busting" URLs (`app.js?v=7`).

The pragmatic real-world pattern — and the one this module encourages — is:
**version everything, and reserve active purge for the rare urgent case.** The
`Invalidator` exposes both and records enough to reason about the cost of each.

  Active purge:      control-plane ──"drop X"──►  every edge   (fast, costly)
  Versioned:         origin bumps X.v7  ──►  edges learn on next revalidate (cheap, TTL-bounded)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ..edge.edge_server import EdgeServer
from ..origin.origin_server import OriginServer


@dataclass
class InvalidationResult:
    """What happened when we invalidated something: which edges were touched and
    how many actually held a copy to drop. The `edges_touched` vs
    `objects_dropped` gap is informative — it shows how widely an object had
    actually propagated."""

    content_id: str
    strategy: str
    edges_touched: int = 0
    objects_dropped: int = 0
    new_version: Optional[int] = None

    def as_dict(self) -> Dict[str, object]:
        return {
            "content_id": self.content_id,
            "strategy": self.strategy,
            "edges_touched": self.edges_touched,
            "objects_dropped": self.objects_dropped,
            "new_version": self.new_version,
        }


class Invalidator:
    """
    The control-plane component that coordinates invalidation across the fleet.

    It holds references to the origin (to bump versions) and to every edge (to
    broadcast purges). In a real CDN this is a distributed control plane pushing
    to edges over a reliable channel; the logic — "who to tell, and how" — is
    what we model.
    """

    def __init__(self, origin: OriginServer, edges: Sequence[EdgeServer]) -> None:
        self.origin = origin
        self._edges = list(edges)
        # An audit log of every invalidation performed, useful for the report and
        # for reasoning about invalidation cost after a run.
        self.history: List[InvalidationResult] = []

    # -- strategy 1: active purge ---------------------------------------------

    def purge(self, content_id: str) -> InvalidationResult:
        """
        Active invalidation: command every edge to drop `content_id` right now.

        This is the fast, forceful option. We iterate all edges and call their
        cache's `invalidate`. The cost is O(number of edges) *per purge* — which
        is exactly why you don't purge millions of keys this way. Returns a result
        recording how many edges actually held (and dropped) the object.
        """
        result = InvalidationResult(content_id=content_id, strategy="purge")
        for edge in self._edges:
            result.edges_touched += 1
            if edge.cache.invalidate(content_id):
                result.objects_dropped += 1
        self.history.append(result)
        return result

    def purge_all(self) -> int:
        """Flush every object from every edge — the 'invalidate the whole
        distribution' hammer. Returns total objects dropped. Extremely disruptive
        (every subsequent request is a cold miss) and used only for emergencies
        or full re-deploys."""
        total = 0
        for edge in self._edges:
            total += edge.cache.invalidate_all()
        self.history.append(
            InvalidationResult(
                content_id="*",
                strategy="purge_all",
                edges_touched=len(self._edges),
                objects_dropped=total,
            )
        )
        return total

    # -- strategy 2: versioned (passive) invalidation -------------------------

    def bump_version(self, content_id: str) -> InvalidationResult:
        """
        Passive invalidation: publish a new version at the origin and let edges
        discover it lazily on their next revalidation.

        Notice what we *don't* do here: we don't touch a single edge. The origin
        object's version increments, which changes its etag. When an edge's TTL
        lapses and it revalidates with its now-stale etag, the origin will no
        longer answer 304 — it will ship the new bytes. Propagation is therefore
        bounded by the TTL, not by us pushing to every edge. This is the scalable
        default. Cost to trigger: O(1).
        """
        updated = self.origin.publish_new_version(content_id)
        result = InvalidationResult(
            content_id=content_id,
            strategy="versioned",
            edges_touched=0,  # the whole point: we touch zero edges
            objects_dropped=0,
            new_version=updated.version if updated else None,
        )
        self.history.append(result)
        return result

    # -- observability ---------------------------------------------------------

    def cost_summary(self) -> Dict[str, object]:
        """
        Aggregate the cost of invalidations performed, to make the purge-vs-
        versioned trade-off concrete. `edge_operations` is the total number of
        edge-level actions taken — the thing that actually costs money and does
        not scale for active purges.
        """
        edge_operations = sum(r.edges_touched for r in self.history)
        return {
            "invalidations": len(self.history),
            "edge_operations": edge_operations,
            "purges": sum(1 for r in self.history if r.strategy == "purge"),
            "versioned": sum(1 for r in self.history if r.strategy == "versioned"),
        }
