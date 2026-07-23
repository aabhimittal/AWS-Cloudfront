"""
Adaptive-bitrate (ABR) selection algorithms.
============================================

This is the brain of a video player: **which rendition should I request for the
next segment?** Pick too high and the segment won't finish downloading before the
buffer drains — the video stalls ("rebuffers"), the worst outcome for quality of
experience. Pick too low and you waste available bandwidth on ugly video. ABR is
the online control problem of walking that line, segment by segment, with only
noisy, delayed feedback about the network.

Three families are implemented behind one interface, because they embody three
genuinely different philosophies — and the simulation lets you race them:

  1. **Throughput-based** (rate-based). Estimate future bandwidth from *recent
     measured* download throughput, then pick the highest rendition whose bitrate
     fits under that estimate (times a safety margin). Simple and responsive, but
     throughput estimates are noisy — a single slow segment (or a CDN cache miss!)
     can cause a needless quality drop, and it can oscillate.

  2. **Buffer-based** (BOLA-style). Ignore the noisy bandwidth estimate almost
     entirely and steer by the one thing you can measure exactly: **how many
     seconds of video are buffered**. Low buffer → play it safe with a low
     rendition; high buffer → you can afford to gamble on high quality, because
     even if a big segment is slow the buffer absorbs it. This is the insight
     behind Netflix's BOLA: buffer occupancy is a sufficient signal, and it is
     far more stable than throughput.

  3. **Hybrid**. Use the buffer to gate the throughput choice — the approach most
     production players converge on. Trust throughput when the buffer is
     comfortable; clamp hard to low renditions when the buffer is dangerously low
     regardless of what throughput claims.

All three are pure functions of (ladder, bandwidth estimate, buffer level), which
makes them trivially unit-testable and lets the streaming session swap them out to
compare QoE head-to-head.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from .models import Rendition


class BandwidthEstimator:
    """
    An exponentially-weighted moving average of measured segment throughput. After
    each segment download the session feeds in `throughput = segment_bits /
    download_seconds`; this smooths those noisy per-segment samples into a usable
    estimate of near-future capacity.

    Why EWMA and not a simple average of the last N? An EWMA weights recent
    samples more (so it tracks a changing link) without storing a window, and its
    smoothing factor is a single, interpretable knob. We also keep the estimate
    *conservative* by blending toward the minimum recent sample, because in ABR
    the cost of over-estimating (a stall) is much worse than under-estimating (a
    slightly lower bitrate) — an asymmetry worth baking into the estimator.
    """

    def __init__(self, smoothing: float = 0.4) -> None:
        # smoothing in (0,1]: higher = more reactive, lower = more stable.
        self.smoothing = smoothing
        self._ewma_bps: Optional[float] = None
        self._last_bps: float = 0.0

    def update(self, throughput_bps: float) -> None:
        self._last_bps = throughput_bps
        if self._ewma_bps is None:
            self._ewma_bps = throughput_bps
        else:
            self._ewma_bps = (
                self.smoothing * throughput_bps
                + (1 - self.smoothing) * self._ewma_bps
            )

    @property
    def estimate_bps(self) -> float:
        """The current bandwidth estimate. Before any sample we return 0, which
        makes ABR start at the lowest rendition — the correct, safe startup
        behaviour (you don't yet know the network)."""
        if self._ewma_bps is None:
            return 0.0
        # Conservative: trust the lower of the smoothed and the most-recent
        # sample, so a sudden dip is respected immediately (stall-averse).
        return min(self._ewma_bps, self._last_bps) if self._last_bps else self._ewma_bps


class ABRAlgorithm(ABC):
    """Strategy interface: choose a rendition for the next segment."""

    name: str = "abr"

    @abstractmethod
    def select(
        self,
        ladder: List[Rendition],
        bandwidth_bps: float,
        buffer_seconds: float,
        segment_duration_s: float,
    ) -> Rendition:
        """Return the rendition to request next. `ladder` is assumed sorted
        ascending by bitrate; `buffer_seconds` is the currently-buffered playback
        time; `bandwidth_bps` is the estimator's output."""

    @staticmethod
    def _lowest(ladder: List[Rendition]) -> Rendition:
        return min(ladder, key=lambda r: r.bitrate_bps)

    @staticmethod
    def _highest_under(ladder: List[Rendition], budget_bps: float) -> Rendition:
        """Highest rendition whose bitrate fits under `budget_bps`, or the lowest
        rung if even that doesn't fit (you always play *something*)."""
        affordable = [r for r in ladder if r.bitrate_bps <= budget_bps]
        if affordable:
            return max(affordable, key=lambda r: r.bitrate_bps)
        return ABRAlgorithm._lowest(ladder)


class ThroughputABR(ABRAlgorithm):
    """
    Rate-based: pick the highest rendition under `safety × estimated bandwidth`.
    The safety factor (<1) leaves headroom so normal throughput variance doesn't
    immediately cause a stall. Responsive but can oscillate on a noisy link.
    """

    name = "throughput"

    def __init__(self, safety_factor: float = 0.9) -> None:
        self.safety_factor = safety_factor

    def select(self, ladder, bandwidth_bps, buffer_seconds, segment_duration_s):
        if bandwidth_bps <= 0:
            return self._lowest(ladder)  # cold start: no estimate yet → safest
        return self._highest_under(ladder, bandwidth_bps * self.safety_factor)


class BufferBasedABR(ABRAlgorithm):
    """
    Buffer-based (Netflix "BBA", Huang et al. 2014). Steer by buffer occupancy —
    the one signal measured *exactly*, with no estimation error — ignoring the
    noisy bandwidth estimate. The controller maps the buffer level to a **target
    bitrate** (not a ladder index) and picks the highest rendition at or under it:

        buffer ≤ reservoir                     → target = min bitrate  (refill!)
        buffer ≥ reservoir + cushion           → target = max bitrate  (spend it)
        in between                             → linear in bitrate

    Two details are what keep it stable rather than oscillating (the classic
    critique of naive buffer rules):

      * We map to **bitrate**, so a steady buffer yields a steady target and thus
        a steady rendition — the system settles at the rate the link can sustain.
      * The `cushion` is large relative to the buffer capacity, so the *top* rung
        is only selected when the buffer is nearly full — you don't gamble your
        whole buffer on 4K the moment you get a little ahead.

    Buffer level is measured exactly, so the controller is stall-averse by
    construction: quality only climbs as the safety margin (buffered seconds) grows.
    """

    name = "buffer"

    def __init__(self, reservoir_s: float = 10.0, cushion_s: float = 45.0) -> None:
        # reservoir: below this, target = the minimum bitrate (protect the buffer)
        # cushion: buffer span above the reservoir over which the target ramps to
        # the maximum bitrate. Large, so the top rung needs a nearly-full buffer.
        self.reservoir_s = reservoir_s
        self.cushion_s = cushion_s

    def select(self, ladder, bandwidth_bps, buffer_seconds, segment_duration_s):
        rungs = sorted(ladder, key=lambda r: r.bitrate_bps)
        min_bps, max_bps = rungs[0].bitrate_bps, rungs[-1].bitrate_bps
        # Fraction of the way from reservoir to (reservoir + cushion).
        if buffer_seconds <= self.reservoir_s:
            fraction = 0.0
        elif buffer_seconds >= self.reservoir_s + self.cushion_s:
            fraction = 1.0
        else:
            fraction = (buffer_seconds - self.reservoir_s) / self.cushion_s
        target_bps = min_bps + fraction * (max_bps - min_bps)
        # Highest rendition whose bitrate fits under the buffer-derived target.
        return self._highest_under(rungs, target_bps)


class HybridABR(ABRAlgorithm):
    """
    The pragmatic default most production players use: take the throughput
    algorithm's pick, but let the buffer **veto** it. When the buffer is below the
    panic threshold we clamp to the lowest rendition no matter how rosy the
    throughput estimate looks — because a stall is far costlier than a low-quality
    segment. When the buffer is healthy we trust throughput to chase quality.
    """

    name = "hybrid"

    def __init__(
        self,
        safety_factor: float = 0.9,
        panic_buffer_s: float = 6.0,
    ) -> None:
        self._throughput = ThroughputABR(safety_factor)
        self.panic_buffer_s = panic_buffer_s

    def select(self, ladder, bandwidth_bps, buffer_seconds, segment_duration_s):
        if buffer_seconds <= self.panic_buffer_s:
            # Buffer is draining dangerously: ignore optimistic throughput and
            # grab the cheapest, fastest-to-download segment to refill.
            return self._lowest(ladder)
        return self._throughput.select(
            ladder, bandwidth_bps, buffer_seconds, segment_duration_s
        )


def make_abr(name: str) -> ABRAlgorithm:
    """Factory so the session/config can select an algorithm by name."""
    key = name.lower()
    if key in ("throughput", "rate", "tput"):
        return ThroughputABR()
    if key in ("buffer", "bola", "buffer-based"):
        return BufferBasedABR()
    if key in ("hybrid", "default"):
        return HybridABR()
    raise ValueError(
        f"Unknown ABR algorithm {name!r}. Valid: throughput, buffer, hybrid."
    )
