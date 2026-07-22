"""
Netflix-inspired CDN — a complete, in-depth reference implementation.
====================================================================

This package models the core machinery of a modern content delivery network in
the spirit of AWS CloudFront and Netflix's Open Connect, built entirely on the
Python standard library so it runs anywhere with no dependencies.

The public surface is intentionally small: build a `CDNCluster`, feed it
requests, read the metrics. Everything else is an implementation detail you can
dive into module-by-module (each file is heavily annotated and can be read top to
bottom as a standalone explanation of its concept).

Quick start
-----------
    from cdn import CDNCluster, EdgeSpec, OriginServer, ContentObject, GeoPoint

    origin = OriginServer("origin-1", GeoPoint(39.0, -77.5))
    origin.publish(ContentObject("movie-42", size_bytes=8_000_000))

    cluster = CDNCluster.build(origin, [
        EdgeSpec("edge-nyc", "us-east", GeoPoint(40.7, -74.0), 200_000_000),
        EdgeSpec("edge-lon", "eu-west", GeoPoint(51.5, -0.1), 200_000_000),
    ])

    resp = cluster.process_request("movie-42", GeoPoint(40.7, -74.0), now=0.0)
    print(resp.status, round(resp.latency_ms, 2))

See `examples/simulation.py` for a full reactive-vs-proactive demonstration.
"""

from __future__ import annotations

# Re-export the primary types so consumers can `from cdn import X` without
# needing to know which submodule each lives in. This is the package's curated
# public API; internal helpers stay in their modules.
from .cluster import CDNCluster, EdgeSpec
from .distribution.popularity_predictor import PopularityPredictor
from .distribution.proactive_filler import FillReport, ProactiveFiller
from .edge.cache import Cache
from .edge.edge_server import EdgeServer
from .health.health_checker import BreakerState, CircuitBreaker, HealthChecker
from .invalidation.invalidator import Invalidator
from .models import (
    CacheStatus,
    ContentObject,
    GeoPoint,
    Request,
    RequestOutcome,
    Response,
)
from .observability.metrics import MetricsCollector
from .origin.origin_server import OriginServer
from .routing.consistent_hashing import HashRing
from .routing.geo_router import GeoRouter
from .routing.load_balancer import make_load_balancer

__all__ = [
    "CDNCluster",
    "EdgeSpec",
    "OriginServer",
    "EdgeServer",
    "Cache",
    "GeoRouter",
    "HashRing",
    "make_load_balancer",
    "PopularityPredictor",
    "ProactiveFiller",
    "FillReport",
    "Invalidator",
    "HealthChecker",
    "CircuitBreaker",
    "BreakerState",
    "MetricsCollector",
    "ContentObject",
    "GeoPoint",
    "Request",
    "Response",
    "CacheStatus",
    "RequestOutcome",
]

__version__ = "1.0.0"
