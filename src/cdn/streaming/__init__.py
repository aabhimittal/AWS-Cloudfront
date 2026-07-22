"""
cdn.streaming — adaptive-bitrate (HLS) streaming on top of the CDN.

Publishes titles as ladders of cacheable segments, generates real HLS manifests,
and models a full ABR playback session whose Quality of Experience is shaped by
CDN cache state. See the individual modules for heavily-annotated detail.
"""

from .abr import (
    ABRAlgorithm,
    BandwidthEstimator,
    BufferBasedABR,
    HybridABR,
    ThroughputABR,
    make_abr,
)
from .manifest import master_manifest_id, master_playlist, media_playlist
from .models import (
    STANDARD_LADDER,
    AdaptiveStream,
    MediaSegment,
    Rendition,
    make_title,
)
from .session import QoEReport, SegmentPlayback, StreamingSession

__all__ = [
    "AdaptiveStream",
    "Rendition",
    "MediaSegment",
    "STANDARD_LADDER",
    "make_title",
    "master_playlist",
    "media_playlist",
    "master_manifest_id",
    "ABRAlgorithm",
    "ThroughputABR",
    "BufferBasedABR",
    "HybridABR",
    "BandwidthEstimator",
    "make_abr",
    "StreamingSession",
    "QoEReport",
    "SegmentPlayback",
]
