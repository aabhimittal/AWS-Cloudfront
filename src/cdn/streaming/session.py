"""
A streaming playback session — the ABR control loop, end to end.
================================================================

This is where the pieces meet: a virtual video player that fetches a title's
manifest and segments *through the CDN*, runs an ABR algorithm to choose quality,
models a playback **buffer**, and reports **Quality of Experience (QoE)** — the
numbers that actually matter to a viewer: how long until playback started, how
much time was spent stalled (rebuffering), and what average quality they saw.

It is a faithful implementation of the standard ABR simulator loop used in
streaming research, with one addition that is the whole point of this project:
**every segment is fetched via `CDNCluster.process_request`**, so cache state
directly shapes QoE. A warm edge cache means fast segment downloads → the buffer
fills quickly → higher sustainable bitrate and fewer stalls. A cold, origin-heavy
cache means slow downloads → a starved buffer → stalls and lower quality. The CDN
is not a backdrop here; it is a QoE input.

The buffer model (the classic ABR dynamics):

    for each segment:
        1. ABR picks a rendition from (bandwidth estimate, buffer level)
        2. download it (time = server latency from the CDN + last-mile transfer)
        3. WHILE downloading, playback drains the buffer:
              if buffer >= download_time:  buffer -= download_time     (smooth)
              else:                        STALL for the shortfall,
                                           accrue rebuffer time, buffer = 0
        4. the finished segment ADDS `segment_duration` seconds to the buffer
        5. update the bandwidth estimate from the measured throughput

Startup delay is the time from "user pressed play" until the first frame — the
manifest fetch plus the first segment's download. It is the single metric a warm
CDN improves most dramatically, because it is dominated by round-trips to
wherever the bytes live.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Union

from ..models import CacheStatus, GeoPoint
from .abr import ABRAlgorithm, BandwidthEstimator
from .manifest import master_manifest_id
from .models import AdaptiveStream, Rendition


# A client link profile is either a constant bits/sec, or a function of the
# current playback wall-clock time -> bits/sec (to model a network that changes
# mid-stream, which is exactly where ABR algorithms differ).
LinkProfile = Union[float, Callable[[float], float]]


def _link_bps(profile: LinkProfile, at_time_s: float) -> float:
    return float(profile(at_time_s)) if callable(profile) else float(profile)


@dataclass
class SegmentPlayback:
    """A per-segment record — the raw material for QoE analysis and the live
    dashboard's stream panel."""

    index: int
    rendition_name: str
    bitrate_bps: int
    cache_status: str
    download_time_s: float
    throughput_bps: float
    buffer_after_s: float
    stalled_s: float


@dataclass
class QoEReport:
    """
    The quality-of-experience summary. These are the numbers streaming teams live
    and die by; `qoe_score` combines them into a single figure using the standard
    linear QoE model (reward bitrate, penalise stalls, switches, and startup).
    """

    title_id: str
    abr: str
    segments_played: int
    startup_delay_s: float
    avg_bitrate_bps: float
    rebuffer_time_s: float
    rebuffer_count: int
    quality_switches: int
    edge_hit_ratio: float
    qoe_score: float
    segments: List[SegmentPlayback] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "title_id": self.title_id,
            "abr": self.abr,
            "segments_played": self.segments_played,
            "startup_delay_s": round(self.startup_delay_s, 3),
            "avg_bitrate_mbps": round(self.avg_bitrate_bps / 1e6, 3),
            "rebuffer_time_s": round(self.rebuffer_time_s, 3),
            "rebuffer_count": self.rebuffer_count,
            "quality_switches": self.quality_switches,
            "edge_hit_ratio": round(self.edge_hit_ratio, 4),
            "qoe_score": round(self.qoe_score, 3),
        }


class StreamingSession:
    """
    One viewer watching one title through the CDN. Construct it with the cluster,
    the viewer's location, the title, an ABR algorithm, and a client link profile,
    then call `play()` to run the whole session and get a `QoEReport`.

    The session owns a virtual clock (`wall_time`) so it composes with the rest of
    the deterministic simulation — no real sleeping, fully reproducible.
    """

    # QoE score weights (the standard linear model). Bitrate is rewarded in Mbps;
    # rebuffering is heavily penalised (a stall is the worst experience); switches
    # and startup get modest penalties. These mirror the weights common in ABR
    # literature (e.g. the MPC / Pensieve QoE formulation).
    REBUFFER_PENALTY_PER_S = 4.3      # Mbps-equivalent penalty per second stalled
    SWITCH_PENALTY_PER_MBPS = 1.0     # penalty per Mbps of quality oscillation
    STARTUP_PENALTY_PER_S = 1.0       # penalty per second of startup delay

    def __init__(
        self,
        cluster,
        client_location: GeoPoint,
        stream: AdaptiveStream,
        abr: ABRAlgorithm,
        client_link: LinkProfile,
        start_time: float = 0.0,
        startup_buffer_target_s: Optional[float] = None,
        max_buffer_s: float = 60.0,
    ) -> None:
        self.cluster = cluster
        self.client_location = client_location
        self.stream = stream
        self.abr = abr
        self.client_link = client_link
        self.wall_time = start_time
        self.max_buffer_s = max_buffer_s
        # Playback starts once this many seconds are buffered. Default: two
        # segments' worth — enough to absorb one slow download at startup.
        self.startup_buffer_target_s = (
            startup_buffer_target_s
            if startup_buffer_target_s is not None
            else 2 * stream.segment_duration_s
        )

        self._estimator = BandwidthEstimator()
        # The ladder sorted ascending by bitrate — used for one-rung switch
        # damping (see below). Precomputed once.
        self._ladder = sorted(stream.renditions, key=lambda r: r.bitrate_bps)

    def _damp_switch(
        self, chosen: Rendition, previous: Optional[Rendition]
    ) -> Rendition:
        """
        Limit a quality change to at most **one ladder rung per segment**.

        Real players rate-limit switches: a jarring 240p→4K jump (and back) looks
        worse to a viewer than a smooth climb, and it wastes bandwidth. Clamping
        the per-segment change to a single rung is a standard, algorithm-agnostic
        stabiliser — it lets an aggressive controller (like the buffer-based one)
        still *reach* high quality, but only by climbing smoothly, which slashes
        oscillation and the QoE switch penalty it incurs.
        """
        if previous is None:
            return chosen
        prev_idx = self._ladder.index(previous)
        chosen_idx = self._ladder.index(chosen)
        # Move at most one step toward the chosen rung.
        if chosen_idx > prev_idx:
            return self._ladder[prev_idx + 1]
        if chosen_idx < prev_idx:
            return self._ladder[prev_idx - 1]
        return previous

    # -- the main loop ---------------------------------------------------------

    def play(self) -> QoEReport:
        """Run the full session and return the QoE report."""
        buffer_s = 0.0
        playback_started = False
        startup_delay = 0.0
        rebuffer_time = 0.0
        rebuffer_count = 0
        switches = 0
        prev_bitrate: Optional[int] = None
        prev_rendition: Optional[Rendition] = None
        bitrate_sum = 0
        edge_hits = 0
        records: List[SegmentPlayback] = []

        # -- Step 0: fetch the master manifest. This round-trip is the first thing
        #    a viewer waits on, so its latency is pure startup delay. Manifests are
        #    tiny and highly cacheable, which is why a warm edge makes startup snappy.
        manifest_latency_s = self._fetch(master_manifest_id(self.stream))[0] / 1000.0
        self.wall_time += manifest_latency_s
        startup_delay += manifest_latency_s

        # -- Stream each segment in order.
        for index in range(self.stream.num_segments):
            # 1. ABR picks a rendition from the current estimate and buffer.
            rendition = self.abr.select(
                self.stream.renditions,
                self._estimator.estimate_bps,
                buffer_s,
                self.stream.segment_duration_s,
            )
            # Damp the switch to at most one rung from the previous segment.
            rendition = self._damp_switch(rendition, prev_rendition)
            prev_rendition = rendition
            segment = self.stream.segment(rendition, index)

            # 2. Download it through the CDN. The server-side latency comes from
            #    the cache/peer/origin tier that served it; the last-mile transfer
            #    is bounded by the viewer's link at this instant.
            server_latency_ms, status = self._fetch(segment.content_id)
            link_bps = _link_bps(self.client_link, self.wall_time)
            segment_bits = segment.size_bytes * 8
            last_mile_s = segment_bits / link_bps if link_bps > 0 else float("inf")
            download_time = server_latency_ms / 1000.0 + last_mile_s

            if status in (CacheStatus.HIT.value, CacheStatus.STALE.value):
                edge_hits += 1

            # 3. Playback drains the buffer during the download (once started).
            stalled = 0.0
            if playback_started:
                if buffer_s >= download_time:
                    buffer_s -= download_time
                else:
                    # The buffer emptied mid-download: the player stalls for the
                    # shortfall. This is a rebuffering event — the QoE killer.
                    stalled = download_time - buffer_s
                    rebuffer_time += stalled
                    rebuffer_count += 1
                    buffer_s = 0.0
            else:
                # Still in startup: no playback yet, so the buffer doesn't drain,
                # but the wall clock (and thus startup delay) advances.
                startup_delay += download_time

            self.wall_time += download_time

            # 4. The finished segment adds its duration to the buffer.
            buffer_s += self.stream.segment_duration_s
            # VOD players throttle when the buffer is full: model the wait so the
            # clock stays honest (this idle time is not a stall — playback is fine).
            if buffer_s > self.max_buffer_s:
                self.wall_time += buffer_s - self.max_buffer_s
                buffer_s = self.max_buffer_s

            # Begin playback once we've buffered the startup target.
            if not playback_started and buffer_s >= self.startup_buffer_target_s:
                playback_started = True

            # 5. Feed the measured throughput back to the estimator.
            throughput = segment_bits / download_time if download_time > 0 else 0.0
            self._estimator.update(throughput)

            # -- QoE bookkeeping.
            bitrate_sum += rendition.bitrate_bps
            if prev_bitrate is not None and rendition.bitrate_bps != prev_bitrate:
                switches += 1
            prev_bitrate = rendition.bitrate_bps

            records.append(
                SegmentPlayback(
                    index=index,
                    rendition_name=rendition.name,
                    bitrate_bps=rendition.bitrate_bps,
                    cache_status=status,
                    download_time_s=round(download_time, 4),
                    throughput_bps=throughput,
                    buffer_after_s=round(buffer_s, 3),
                    stalled_s=round(stalled, 4),
                )
            )

        n = max(1, len(records))
        avg_bitrate = bitrate_sum / n
        edge_ratio = edge_hits / n

        return QoEReport(
            title_id=self.stream.title_id,
            abr=self.abr.name,
            segments_played=len(records),
            startup_delay_s=startup_delay,
            avg_bitrate_bps=avg_bitrate,
            rebuffer_time_s=rebuffer_time,
            rebuffer_count=rebuffer_count,
            quality_switches=switches,
            edge_hit_ratio=edge_ratio,
            qoe_score=self._qoe_score(
                avg_bitrate, rebuffer_time, switches, startup_delay, records
            ),
            segments=records,
        )

    # -- helpers ---------------------------------------------------------------

    def _fetch(self, content_id: str):
        """Fetch a content id through the cluster at the current wall time.
        Returns (server_latency_ms, cache_status_value)."""
        response = self.cluster.process_request(
            content_id, self.client_location, now=self.wall_time
        )
        return response.latency_ms, response.status.value

    def _qoe_score(
        self,
        avg_bitrate_bps: float,
        rebuffer_time_s: float,
        switches: int,
        startup_delay_s: float,
        records: List[SegmentPlayback],
    ) -> float:
        """
        The standard linear QoE model (Pensieve / MPC), normalised **per segment**
        so the score is interpretable and comparable across titles of different
        lengths. It is the well-known sum form —

            QoE_sum = Σ bitrate_i(Mbps)
                      - REBUFFER_PENALTY × Σ rebuffer_seconds
                      - SWITCH_PENALTY   × Σ |bitrate_i - bitrate_{i-1}|(Mbps)
                      - STARTUP_PENALTY  × startup_seconds

        — divided by the number of segments, which preserves the ordering while
        yielding a clean "average QoE per segment" figure. Higher is better. The
        heavy rebuffer penalty encodes the empirical truth that viewers abandon a
        stalling stream far faster than a merely soft one.
        """
        n = max(1, len(records))
        # Total magnitude of quality oscillation, in Mbps, from the segment record.
        switch_magnitude_mbps = 0.0
        for a, b in zip(records, records[1:]):
            switch_magnitude_mbps += abs(a.bitrate_bps - b.bitrate_bps) / 1e6

        qoe_sum = (
            avg_bitrate_bps / 1e6 * n
            - self.REBUFFER_PENALTY_PER_S * rebuffer_time_s
            - self.SWITCH_PENALTY_PER_MBPS * switch_magnitude_mbps
            - self.STARTUP_PENALTY_PER_S * startup_delay_s
        )
        return qoe_sum / n
