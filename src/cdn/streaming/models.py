"""
Adaptive-bitrate (ABR) streaming — the domain model.
====================================================

Real video CDNs do not serve one file per title. They serve **adaptive
bitrate** streams: the same title, encoded at several quality *renditions*
(240p, 480p, 1080p, 4K…), each chopped into short, independently-cacheable
**segments** (typically 2–6 seconds). A text **manifest** describes the ladder of
renditions and lists the segment URLs. The player fetches the manifest, then
streams segments — and crucially, it may *switch renditions mid-stream* based on
the bandwidth it is currently observing. That switching is the "adaptive" part
and is what keeps playback smooth on a wobbly network.

This module defines the vocabulary for that world and, importantly, maps it onto
the CDN we already have: **every segment is just a `ContentObject`.** That is the
whole point — an ABR stream is thousands of small cacheable objects, which is
exactly the workload a CDN is built for (small, immutable, highly reusable, with
a steep popularity distribution). The most-watched title's 1080p segments become
scorching-hot edge cache entries; an obscure title's 4K segments live only at the
origin. The CDN machinery (W-TinyLFU, tiered caching, the origin shield) applies
unchanged.

Key relationships:

    AdaptiveStream (one title)
      ├── Rendition 240p  ─┐
      ├── Rendition 480p   │  each rendition × each segment index
      ├── Rendition 1080p  ├─►  MediaSegment  ──►  ContentObject(content_id, bytes)
      └── Rendition 4K    ─┘        e.g. "stranger-things/1080p/seg0042"

A segment's byte size is derived from physics, not guessed: a rendition streaming
at `bitrate` bits/sec, for `segment_duration` seconds, is `bitrate × duration / 8`
bytes. So a 5 Mbps 1080p rendition in 4-second segments yields ~2.5 MB segments —
realistic, and it makes the CDN's byte-budget and transfer-latency maths correct.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from ..models import ContentObject


@dataclass(frozen=True)
class Rendition:
    """
    One quality level in the ABR ladder. Immutable (frozen) because a rendition
    is a fixed property of how a title was encoded — it never changes at runtime.

    `bitrate_bps` is the average encoded bitrate in **bits per second**; it is the
    single most important field because (a) it determines segment byte size and
    thus transfer latency, and (b) the ABR algorithm compares it against measured
    network bandwidth to decide whether this rendition is sustainable.
    """

    name: str            # human label, e.g. "1080p"
    height: int          # vertical resolution in pixels, e.g. 1080
    bitrate_bps: int     # average encoded bitrate, bits/sec
    codec: str = "avc1.640028"  # a realistic H.264 High@L4.0 codec string

    def segment_size_bytes(self, segment_duration_s: float) -> int:
        """Bytes for one segment at this rendition: bitrate × duration / 8. This
        is the bridge from 'video quality' to 'cache bytes and transfer time'."""
        return int(self.bitrate_bps * segment_duration_s / 8)


@dataclass
class MediaSegment:
    """
    One time-slice of one rendition — the atomic unit a player actually fetches
    and a cache actually stores. Its `content_id` is the addressable key inside
    the CDN, deliberately structured `title/rendition/segNNNN` so that:
      * different renditions of the same moment are *different* cache objects
        (correct — they are different bytes), and
      * the popularity of "1080p seg 42 of the hit show" is tracked independently
        from "240p seg 42", which is exactly how real edge caches behave.
    """

    title_id: str
    rendition: Rendition
    index: int
    duration_s: float
    size_bytes: int

    @property
    def content_id(self) -> str:
        # Zero-padded index keeps ids lexicographically sortable and manifest-like.
        return f"{self.title_id}/{self.rendition.name}/seg{self.index:04d}"

    def to_content_object(self, ttl_seconds: float = 86_400.0) -> ContentObject:
        """
        Project this segment into the CDN's `ContentObject`. Segments are
        immutable once published (a re-encode produces a *new* title/version), so
        they get a long TTL — they are the ideal cache citizen: large-ish,
        never-changing, and often re-requested. `content_type` uses the MPEG-TS
        media type common to HLS segments.
        """
        return ContentObject(
            content_id=self.content_id,
            size_bytes=self.size_bytes,
            content_type="video/mp2t",
            ttl_seconds=ttl_seconds,
        )


@dataclass
class AdaptiveStream:
    """
    A whole title: its rendition ladder plus its segmentation. This is the object
    a publisher creates and the player consumes. It knows how to enumerate all of
    its segments (to publish them into an origin) and how to address a specific
    (rendition, index) segment (for the player to fetch).

    `region_affinity` flows through to the underlying content objects so the
    proactive filler can pre-position a locally-relevant title (a regional sports
    final) only where it matters.
    """

    title_id: str
    renditions: List[Rendition]
    total_duration_s: float
    segment_duration_s: float = 4.0
    region_affinity: str | None = None

    @property
    def num_segments(self) -> int:
        # Ceil-divide so a title that doesn't divide evenly still plays fully.
        return int((self.total_duration_s + self.segment_duration_s - 1) // self.segment_duration_s)

    def rendition_by_name(self, name: str) -> Rendition:
        for r in self.renditions:
            if r.name == name:
                return r
        raise KeyError(f"no rendition named {name!r} in {self.title_id}")

    def segment(self, rendition: Rendition, index: int) -> MediaSegment:
        """Build the `MediaSegment` for a given rendition and index on demand.
        We construct segments lazily rather than materialising thousands up front,
        because a two-hour 4K title has thousands of segments per rendition."""
        return MediaSegment(
            title_id=self.title_id,
            rendition=rendition,
            index=index,
            duration_s=self.segment_duration_s,
            size_bytes=rendition.segment_size_bytes(self.segment_duration_s),
        )

    def all_segments(self) -> List[MediaSegment]:
        """Every (rendition × index) segment — used to publish the whole title
        into an origin. This is the full object set the CDN will cache."""
        segments: List[MediaSegment] = []
        for rendition in self.renditions:
            for index in range(self.num_segments):
                segments.append(self.segment(rendition, index))
        return segments

    def publish_to(self, origin, manifest_ttl_seconds: float = 3600.0) -> None:
        """
        Publish this title into an `OriginServer`: every segment as a content
        object, plus the master manifest itself (manifests are cached too, with a
        shorter TTL because a live stream's manifest updates as new segments are
        appended). Importing the manifest generator here keeps the dependency
        one-way (models never import the manifest writer).
        """
        from .manifest import master_playlist_object

        for segment in self.all_segments():
            origin.publish(segment.to_content_object())
        origin.publish(master_playlist_object(self, ttl_seconds=manifest_ttl_seconds))

    def bitrate_ladder(self) -> List[int]:
        """The sorted list of available bitrates — what an ABR algorithm chooses
        among. Sorted ascending so 'the next rung up/down' is index arithmetic."""
        return sorted(r.bitrate_bps for r in self.renditions)


# ---------------------------------------------------------------------------
# A ready-made, realistic rendition ladder (Apple's HLS authoring guidance).
# ---------------------------------------------------------------------------
# These bitrates/resolutions mirror a typical real streaming ladder, so the
# simulation's segment sizes and bandwidth thresholds are believable.

STANDARD_LADDER: List[Rendition] = [
    Rendition("240p", 240, 400_000),
    Rendition("360p", 360, 800_000),
    Rendition("480p", 480, 1_400_000),
    Rendition("720p", 720, 2_800_000),
    Rendition("1080p", 1080, 5_000_000),
    Rendition("4K", 2160, 16_000_000),
]


def make_title(
    title_id: str,
    duration_s: float = 120.0,
    segment_duration_s: float = 4.0,
    ladder: List[Rendition] | None = None,
    region_affinity: str | None = None,
) -> AdaptiveStream:
    """Convenience factory for a title using the standard ladder."""
    return AdaptiveStream(
        title_id=title_id,
        renditions=list(ladder or STANDARD_LADDER),
        total_duration_s=duration_s,
        segment_duration_s=segment_duration_s,
        region_affinity=region_affinity,
    )
