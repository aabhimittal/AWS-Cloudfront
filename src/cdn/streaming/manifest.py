"""
HLS manifest generation.
========================

Before a player can fetch a single segment it must fetch a **manifest** — the
text document that describes the stream. This module produces real **HLS**
(HTTP Live Streaming, RFC 8216) playlists, the format Netflix, Apple, and most of
the web actually use. Producing the genuine text format (rather than a vague
abstraction) makes the model concrete: you can read the output and it is a valid
`.m3u8` file.

HLS has two playlist levels, and understanding the split is understanding ABR:

  1. **The master playlist** (`master.m3u8`) — lists the *renditions*. For each
     quality level it records the bitrate and resolution and points to that
     rendition's media playlist. This is what the player fetches first; it is the
     "menu" of qualities. The `#EXT-X-STREAM-INF` `BANDWIDTH` attribute is exactly
     what the ABR algorithm reads to know each rung's cost.

  2. **A media playlist** (`<rendition>.m3u8`) — lists the actual *segment* URLs
     for one rendition, in order, each with its duration (`#EXTINF`). The player
     fetches segments from here.

Both are themselves cacheable objects on the CDN (a manifest is just bytes with a
URL and a TTL), so this module can also wrap a manifest as a `ContentObject`. The
master playlist gets a modestly short TTL because for a *live* stream it changes
as new segments are appended; for VOD it is effectively static.

Example master playlist this produces:

    #EXTM3U
    #EXT-X-VERSION:7
    #EXT-X-STREAM-INF:BANDWIDTH=400000,RESOLUTION=426x240,CODECS="avc1.640028"
    stranger-things/240p.m3u8
    #EXT-X-STREAM-INF:BANDWIDTH=5000000,RESOLUTION=1920x1080,CODECS="avc1.640028"
    stranger-things/1080p.m3u8
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..models import ContentObject

if TYPE_CHECKING:  # avoid a runtime import cycle; only needed for type hints
    from .models import AdaptiveStream, Rendition


def _resolution_for(height: int) -> str:
    """Derive a 16:9 WIDTHxHEIGHT string from a vertical resolution. Real ladders
    are 16:9, so width = height × 16/9 rounded to an even number."""
    width = int(round(height * 16 / 9))
    width -= width % 2  # encoders require even dimensions
    return f"{width}x{height}"


def master_playlist(stream: "AdaptiveStream") -> str:
    """
    Render the master playlist text: one `#EXT-X-STREAM-INF` entry per rendition,
    ordered low-to-high bitrate (the conventional ordering, which also lets a
    player start conservatively). This is the document the ABR algorithm's world
    is built on — every rung it can pick is a line here.
    """
    lines = ["#EXTM3U", "#EXT-X-VERSION:7"]
    for rendition in sorted(stream.renditions, key=lambda r: r.bitrate_bps):
        lines.append(
            f"#EXT-X-STREAM-INF:BANDWIDTH={rendition.bitrate_bps},"
            f"RESOLUTION={_resolution_for(rendition.height)},"
            f'CODECS="{rendition.codec}"'
        )
        # The URI line: the media playlist for this rendition.
        lines.append(f"{stream.title_id}/{rendition.name}.m3u8")
    return "\n".join(lines) + "\n"


def media_playlist(stream: "AdaptiveStream", rendition: "Rendition") -> str:
    """
    Render one rendition's media playlist: a `#EXTINF` + URI pair per segment.
    `#EXT-X-PLAYLIST-TYPE:VOD` marks it as video-on-demand (a fixed, complete
    list); `#EXT-X-ENDLIST` signals there are no more segments coming. Segment
    URIs match the `MediaSegment.content_id` scheme so the player's fetches hit
    the very keys the origin published.
    """
    target = int(round(stream.segment_duration_s))
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:7",
        f"#EXT-X-TARGETDURATION:{target}",
        "#EXT-X-MEDIA-SEQUENCE:0",
        "#EXT-X-PLAYLIST-TYPE:VOD",
    ]
    for index in range(stream.num_segments):
        lines.append(f"#EXTINF:{stream.segment_duration_s:.3f},")
        lines.append(f"{stream.title_id}/{rendition.name}/seg{index:04d}")
    lines.append("#EXT-X-ENDLIST")
    return "\n".join(lines) + "\n"


def master_manifest_id(stream: "AdaptiveStream") -> str:
    """The content id under which the master playlist is cached/fetched."""
    return f"{stream.title_id}/master.m3u8"


def master_playlist_object(
    stream: "AdaptiveStream", ttl_seconds: float = 3600.0
) -> ContentObject:
    """
    Wrap the master playlist as a cacheable `ContentObject`. Its byte size is the
    real UTF-8 length of the manifest text — small, which is why manifests are
    latency-sensitive (propagation-bound) rather than bandwidth-bound, and why a
    manifest cache hit at the edge is such a cheap, common win at stream startup.
    """
    text = master_playlist(stream)
    return ContentObject(
        content_id=master_manifest_id(stream),
        size_bytes=len(text.encode("utf-8")),
        content_type="application/vnd.apple.mpegurl",
        ttl_seconds=ttl_seconds,
        region_affinity=stream.region_affinity,
    )
