"""
Core domain models for the Netflix-inspired CDN.
=================================================

This module defines the *vocabulary* of the entire system. Every other module
(edge caches, origin, routers, the proactive filler, the simulator) speaks in
terms of the dataclasses and enums declared here. Keeping the data model in one
small, dependency-free file is a deliberate architectural choice:

  * It gives us a single source of truth for "what is a request", "what is a
    piece of content", "what does a response look like". When these concepts are
    scattered across modules they inevitably drift apart.
  * It keeps the dependency graph acyclic. `models.py` imports nothing from the
    rest of the package, so there is never an import cycle no matter how the
    higher-level modules evolve.

Design note on *why dataclasses*:
    We use `@dataclass` (standard library, zero external dependencies) instead
    of plain dicts because the objects that flow through a CDN are long-lived
    and passed through many layers (client -> router -> edge -> peer -> origin).
    Named, typed fields make that flow self-documenting and catch whole classes
    of bugs (typos in dict keys, missing fields) at construction time.

Everything here is intentionally framework-free: no async, no third-party
libraries. The "network" in this project is modeled with in-process latency
simulation (see `simulate_latency_ms`), which keeps the codebase runnable
anywhere with a stock Python 3.9+ interpreter while still exercising the same
control flow a real distributed CDN would.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
# Enums give us exhaustive, self-checking sets of states. Using an Enum instead
# of magic strings ("HIT", "MISS") means a typo becomes an AttributeError at the
# point of the mistake rather than a silent logic bug three layers deep.


class CacheStatus(str, Enum):
    """
    The outcome of a cache lookup, mirroring the semantics exposed by real CDNs
    in their `X-Cache` / `X-Cache-Status` response headers.

    We subclass `str` so a CacheStatus is also a plain string. This lets the
    value be used directly in logs, JSON, and dict keys while still giving us
    the type-safety and IDE autocompletion of an Enum.
    """

    # The object was found in the edge cache, fresh (within its TTL). This is
    # the ideal case: served entirely from the edge with no upstream traffic.
    HIT = "HIT"

    # The object was not in the edge cache at all. The edge must fetch it from a
    # peer or the origin (a "cache fill") before it can respond.
    MISS = "MISS"

    # The object was in the cache but its TTL had elapsed. It must be
    # revalidated/refetched before serving (unless stale-serving is enabled).
    EXPIRED = "EXPIRED"

    # The object was expired, but the edge served the stale copy immediately and
    # kicked off an asynchronous refresh. This is the `stale-while-revalidate`
    # optimization: it trades a little freshness for a large latency win.
    STALE = "STALE"

    # The object was served from a neighbouring edge in the same region (a
    # "peer fill") rather than the far-away origin. This is the mid-tier of the
    # tiered-cache hierarchy.
    PEER_HIT = "PEER_HIT"

    # Something went wrong fetching from origin (origin down, timeout, etc.).
    ERROR = "ERROR"


class EvictionPolicyName(str, Enum):
    """Identifiers for the cache eviction strategies implemented in
    `edge/eviction.py`. Kept here so the simulator and config can refer to
    policies by a stable name without importing the policy classes."""

    LRU = "LRU"          # Least Recently Used
    LFU = "LFU"          # Least Frequently Used
    FIFO = "FIFO"        # First In First Out
    W_TINY_LFU = "W_TINY_LFU"  # Window-TinyLFU (the modern, high-hit-rate default)


class RequestOutcome(str, Enum):
    """High-level classification of how a request was ultimately satisfied.
    Used by the observability layer to build the funnel: how many requests were
    served from edge vs. peer vs. origin vs. failed."""

    SERVED_FROM_EDGE = "SERVED_FROM_EDGE"
    SERVED_FROM_PEER = "SERVED_FROM_PEER"
    SERVED_FROM_ORIGIN = "SERVED_FROM_ORIGIN"
    FAILED = "FAILED"


# ---------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeoPoint:
    """
    A latitude/longitude coordinate on the surface of the Earth.

    `frozen=True` makes instances immutable and hashable, which matters because
    GeoPoints are used as stable identifiers for regions and are compared for
    equality when routing. Immutability also prevents an entire class of bugs
    where one subsystem accidentally mutates a shared coordinate.
    """

    latitude: float
    longitude: float

    def distance_km_to(self, other: "GeoPoint") -> float:
        """
        Great-circle distance to another point using the **Haversine formula**.

        Why Haversine and not simple Euclidean distance on (lat, lon)?
            Latitude/longitude are angles on a sphere, not points on a flat
            plane. One degree of longitude is ~111 km at the equator but shrinks
            to 0 km at the poles. Treating them as flat coordinates would route
            users to the wrong edge near the poles or across the antimeridian.
            Haversine accounts for the Earth's curvature and is the standard
            approach for "nearest server" routing.

        The formula:
            a = sin^2(dLat/2) + cos(lat1) * cos(lat2) * sin^2(dLon/2)
            c = 2 * atan2(sqrt(a), sqrt(1-a))
            distance = R * c        (R = Earth's mean radius in km)
        """
        earth_radius_km = 6371.0

        # Convert the four angles from degrees to radians, because the trig
        # functions in `math` operate on radians.
        lat1 = math.radians(self.latitude)
        lat2 = math.radians(other.latitude)
        d_lat = math.radians(other.latitude - self.latitude)
        d_lon = math.radians(other.longitude - self.longitude)

        # `a` is the square of half the chord length between the points.
        a = (
            math.sin(d_lat / 2) ** 2
            + math.cos(lat1) * math.cos(lat2) * math.sin(d_lon / 2) ** 2
        )
        # `c` is the angular distance in radians. atan2 is numerically stable
        # for the full range of inputs (unlike asin(sqrt(a)) which loses
        # precision for nearly-antipodal points).
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return earth_radius_km * c


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------


@dataclass
class ContentObject:
    """
    An immutable-ish unit of cacheable content: a video segment, a manifest, an
    image, a JS bundle, etc. In a video CDN the vast majority of these are the
    fixed-size chunks that make up an adaptive-bitrate stream.

    Fields worth calling out:

      * `version` / `etag`: real CDNs revalidate cached objects with the origin
        using conditional requests ("do you still have version 7?"). We model
        that with a monotonically increasing `version` and a derived `etag`.
        Bumping the version is exactly how cache invalidation works in this
        project (see `invalidation/invalidator.py`): rather than reaching into
        every edge and deleting keys, we invalidate by *making the cached copy
        stale relative to a newer version*.

      * `ttl_seconds`: how long an edge may serve this object without checking
        back with the origin. Short TTLs = fresher content but more origin
        traffic; long TTLs = the opposite. This is the central freshness/cost
        knob of any CDN.

      * `popularity_hint`: an optional, origin-supplied prior on how popular the
        publisher *expects* this to be (e.g. a just-released blockbuster). The
        proactive filler blends this with observed demand.
    """

    content_id: str
    size_bytes: int
    content_type: str = "application/octet-stream"
    # Time-to-live: max age in seconds before an edge must revalidate.
    ttl_seconds: float = 300.0
    # Version is bumped by the origin whenever the underlying bytes change.
    version: int = 1
    # Optional publisher-provided popularity prior in [0.0, 1.0].
    popularity_hint: float = 0.0
    # The region this content is most relevant to (e.g. a local news clip).
    # `None` means globally relevant. Used to bias proactive pre-positioning.
    region_affinity: Optional[str] = None

    @property
    def etag(self) -> str:
        """A content-addressable-ish tag derived from id + version. Two objects
        with the same id but different versions have different etags, which is
        exactly what conditional revalidation needs."""
        return f'"{self.content_id}.v{self.version}"'

    def with_new_version(self) -> "ContentObject":
        """Return a copy representing an updated origin object. We return a new
        instance rather than mutating in place so that any edge still holding
        the old version keeps serving consistent (if stale) bytes until it
        revalidates — mirroring real-world eventual consistency."""
        return ContentObject(
            content_id=self.content_id,
            size_bytes=self.size_bytes,
            content_type=self.content_type,
            ttl_seconds=self.ttl_seconds,
            version=self.version + 1,
            popularity_hint=self.popularity_hint,
            region_affinity=self.region_affinity,
        )


# ---------------------------------------------------------------------------
# Requests & Responses
# ---------------------------------------------------------------------------


@dataclass
class Request:
    """
    A single client request for a piece of content. This object is created by a
    client, handed to the router (which chooses an edge), then flows down the
    tiered-cache hierarchy. We attach the client's geography so the router can
    do latency-aware, nearest-edge selection.
    """

    content_id: str
    client_location: GeoPoint
    # Wall-clock time the request was issued, in seconds. We pass this explicitly
    # (rather than calling time.time() deep in the stack) so simulations can run
    # on virtual/accelerated clocks and remain deterministic.
    timestamp: float = field(default_factory=time.time)
    # A correlation id lets the observability layer stitch together every hop a
    # request takes. Defaults to a value derived from content + time.
    request_id: str = ""

    def __post_init__(self) -> None:
        if not self.request_id:
            # Cheap, dependency-free unique-ish id. Not cryptographic; it only
            # needs to be unique within a run for tracing purposes.
            self.request_id = f"{self.content_id}-{self.timestamp:.6f}"


@dataclass
class Response:
    """
    The result of serving a `Request`. Besides the payload, a Response carries a
    rich set of *diagnostics* — because in a CDN the interesting questions are
    rarely "what was returned" but "where did it come from and how long did it
    take". These fields are what the observability layer aggregates into
    hit-rate and latency reports.
    """

    content: Optional[ContentObject]
    status: CacheStatus
    outcome: RequestOutcome
    # Total end-to-end latency the client experienced, in milliseconds.
    latency_ms: float
    # Human-readable id of whatever node ultimately produced the bytes.
    served_by: str
    # The full chain of nodes the request touched, for tracing/debugging, e.g.
    # ["edge-us-east-1", "peer:edge-us-east-2", "origin"].
    hop_path: List[str] = field(default_factory=list)

    @property
    def is_success(self) -> bool:
        return self.status != CacheStatus.ERROR and self.content is not None


# ---------------------------------------------------------------------------
# Latency model
# ---------------------------------------------------------------------------
# A CDN's entire reason for existing is latency reduction, so a believable
# latency model is central to making this simulation meaningful. We model the
# dominant term in real network latency: propagation delay, which is bounded
# below by the speed of light in fibre.


# Signalling speed in optical fibre is ~2/3 c ≈ 200,000 km/s. We convert to a
# per-kilometre, round-trip millisecond cost. Round trip => multiply by 2.
_FIBRE_MS_PER_KM_ROUND_TRIP = (1.0 / 200_000.0) * 1000.0 * 2.0


def propagation_latency_ms(distance_km: float) -> float:
    """
    Convert a physical distance into a round-trip propagation latency floor.

    This is the *hard physical lower bound* on latency: no amount of clever
    engineering can move bytes between two points faster than light travels the
    fibre between them. It is precisely this term that a CDN attacks by moving
    content physically closer to the user — you cannot make light faster, so you
    shorten the distance instead. Modelling it explicitly is what makes the
    edge-vs-origin latency difference in this project physically grounded rather
    than arbitrary.
    """
    return distance_km * _FIBRE_MS_PER_KM_ROUND_TRIP


def transfer_latency_ms(size_bytes: int, bandwidth_mbps: float) -> float:
    """
    Time to actually push `size_bytes` over a link of a given bandwidth.

    latency = size_in_bits / bandwidth_in_bits_per_ms

    For small objects propagation dominates; for large video segments over a
    constrained link, transfer time dominates. Including both terms lets the
    simulation capture why edges near the user with fat local pipes matter.
    """
    if bandwidth_mbps <= 0:
        return float("inf")
    size_bits = size_bytes * 8
    bandwidth_bits_per_ms = bandwidth_mbps * 1_000_000 / 1000.0
    return size_bits / bandwidth_bits_per_ms


def simulate_latency_ms(
    distance_km: float,
    size_bytes: int,
    bandwidth_mbps: float,
    processing_ms: float = 0.5,
) -> float:
    """
    The composite latency a hop contributes: propagation + transfer + a small
    fixed processing/queueing term. This single helper is used everywhere a
    "network hop" happens in the simulation so the physics stays consistent.
    """
    return (
        propagation_latency_ms(distance_km)
        + transfer_latency_ms(size_bytes, bandwidth_mbps)
        + processing_ms
    )


# ---------------------------------------------------------------------------
# Small shared statistics container
# ---------------------------------------------------------------------------


@dataclass
class CacheStats:
    """
    Rolling counters for a single cache. Deliberately plain: the observability
    layer reads these fields, so keeping them as simple integers/floats (rather
    than hiding them behind a metrics library) keeps the whole system inspectable
    with a debugger and a print statement.
    """

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    admissions_rejected: int = 0  # requests the admission filter declined to cache
    bytes_stored: int = 0
    bytes_served_from_cache: int = 0

    @property
    def total_lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_ratio(self) -> float:
        """Fraction of lookups served from cache. The single most important
        number for any CDN: it is the lever on origin cost, tail latency, and
        resilience simultaneously."""
        total = self.total_lookups
        return (self.hits / total) if total else 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "admissions_rejected": self.admissions_rejected,
            "bytes_stored": self.bytes_stored,
            "bytes_served_from_cache": self.bytes_served_from_cache,
            "hit_ratio": round(self.hit_ratio, 4),
        }


def humanize_bytes(n: int) -> str:
    """Format a byte count as a human-readable string (used only in reports)."""
    step = 1024.0
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    value = float(n)
    for unit in units:
        if value < step:
            return f"{value:.1f}{unit}"
        value /= step
    return f"{value:.1f}EB"


# A convenient type alias used across the routing layer: an edge id paired with
# the physical distance from some client to that edge.
EdgeDistance = Tuple[str, float]
