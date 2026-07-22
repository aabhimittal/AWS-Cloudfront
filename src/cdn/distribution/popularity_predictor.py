"""
Popularity prediction — deciding *what* to pre-position.
========================================================

This is one half of the project's signature "Netflix-inspired" idea. Ordinary
CDNs are **reactive**: content lands in an edge cache only *after* a user
requests it and takes a slow first-request miss. Netflix's Open Connect flips
this: it *predicts* what will be popular and pushes it to edges **before** demand
arrives, during off-peak hours. To do that, you first need a popularity model.

The problem this module solves: given a stream of observed requests, estimate for
each content id a **popularity score** that (a) reflects sustained demand, (b)
reacts quickly to rising trends, and (c) *forgets* content whose moment has
passed. That last property is crucial — a title that was #1 last month should not
hog edge capacity forever.

The technique — **time-decayed exponential moving averages (EWMA) plus trend
detection**:

  * For each content id we keep a decaying popularity estimate. Each observed
    request adds a fixed increment; between updates the estimate decays toward
    zero at a configurable half-life. This is mathematically an EWMA over an
    irregular (event-driven) time series, computed in O(1) per event without
    storing history — we only keep the last-updated timestamp and the current
    value per id.

  * We keep **two** EWMAs per id with different half-lives: a *fast* one that
    reacts to bursts and a *slow* one that captures the baseline. Normalised by
    their half-lives (so they estimate the same underlying request *rate* over
    different windows), their ratio is a **trend signal**: recent-rate >>
    baseline-rate means "rising fast right now" (a title going viral); << means
    "cooling off". The proactive filler uses the trend to prioritise content that
    is *about to* be hot, not just content that *was*.

  * Everything is tracked **per region** as well as globally, because popularity
    is geographic (a local sports final, a country-specific release). The filler
    pre-positions region-specific content only where it's relevant, saving edge
    capacity elsewhere.

Why decay instead of a fixed time window? A sliding window needs you to store and
expire every event in the window (memory ∝ traffic). Exponential decay achieves
the same "recent matters more" effect with a *single float per id* and a closed-
form update, which is why it's the standard choice for streaming popularity.

  fast EWMA  ▁▁▂▅█▇▅▃▂   reacts to the burst
  slow EWMA  ▁▁▁▂▃▄▅▅▅   captures the baseline
  trend = (fast/fast_hl)/(slow/slow_hl) → spikes at the leading edge of a surge
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def _decay_factor(elapsed_seconds: float, half_life_seconds: float) -> float:
    """
    The multiplicative decay applied to an EWMA value after `elapsed_seconds`,
    given a `half_life_seconds` (the time for the value to halve with no new
    events).

        factor = 0.5 ** (elapsed / half_life)

    Derived from exponential decay v(t) = v0 * 2^(-t/H). Computing it on demand
    (lazily, only when an id is next touched) is what lets us avoid a background
    "tick everything" loop: an id's value is correct as of the moment we read it.
    """
    if half_life_seconds <= 0:
        return 0.0
    return math.pow(0.5, elapsed_seconds / half_life_seconds)


@dataclass
class _PopularityState:
    """
    Per-id popularity bookkeeping. Just three floats and a couple of counters —
    O(1) memory per distinct content id, independent of how many times it's been
    requested. `fast`/`slow` are the two EWMAs; `last_update` lets us apply the
    lazy decay described above.
    """

    fast: float = 0.0
    slow: float = 0.0
    last_update: float = 0.0
    total_requests: int = 0
    first_seen: float = 0.0

    def decay_to(self, now: float, fast_hl: float, slow_hl: float) -> None:
        """Bring both EWMAs up to date as of `now` by applying lazy decay. Called
        before every read or write so the stored values are always current."""
        if self.last_update == 0.0:
            self.last_update = now
            self.first_seen = now
            return
        elapsed = max(0.0, now - self.last_update)
        if elapsed > 0:
            self.fast *= _decay_factor(elapsed, fast_hl)
            self.slow *= _decay_factor(elapsed, slow_hl)
            self.last_update = now


@dataclass
class PopularityRanking:
    """A single entry in a ranked popularity list: the content id, its current
    (decayed) score, and its trend multiplier. Returned to the proactive filler,
    which turns these rankings into pre-positioning decisions."""

    content_id: str
    score: float
    trend: float
    total_requests: int


class PopularityPredictor:
    """
    Streaming popularity estimator with global and per-region breakdowns.

    Usage pattern:
        predictor.observe(content_id, region, now)   # on every request
        top = predictor.top_n(20, region="us-east", now=now)  # to plan a fill

    The two half-lives are the model's tuning knobs:
        fast_half_life_seconds — how quickly the trend signal reacts (small =
                                 twitchy, catches virality but noisy).
        slow_half_life_seconds — the memory of the baseline (large = stable,
                                 slow to forget).
    Sensible defaults model a service where interest rises/falls over hours.
    """

    def __init__(
        self,
        fast_half_life_seconds: float = 600.0,     # 10 minutes: burst reaction
        slow_half_life_seconds: float = 7200.0,    # 2 hours: baseline memory
        # Increment added per observed request. Its absolute value is irrelevant
        # (scores are only ever compared to each other), so 1.0 is fine.
        increment: float = 1.0,
    ) -> None:
        self.fast_hl = fast_half_life_seconds
        self.slow_hl = slow_half_life_seconds
        self.increment = increment

        # Global popularity across all regions.
        self._global: Dict[str, _PopularityState] = {}
        # region -> {content_id -> state}. Nested so a region's ranking is a
        # cheap dict lookup, and regions don't interfere with one another.
        self._by_region: Dict[str, Dict[str, _PopularityState]] = {}

    # -- ingestion -------------------------------------------------------------

    def observe(self, content_id: str, region: Optional[str], now: float) -> None:
        """
        Record one request for `content_id` from `region` at time `now`. Updates
        both the global model and (if a region is given) that region's model.

        Each update is: decay-to-now, then add the increment to both EWMAs. The
        fast EWMA will spike; the slow one will edge up. O(1) time and memory.
        """
        self._bump(self._global.setdefault(content_id, _PopularityState()), now)

        if region is not None:
            region_map = self._by_region.setdefault(region, {})
            self._bump(region_map.setdefault(content_id, _PopularityState()), now)

    def _bump(self, state: _PopularityState, now: float) -> None:
        state.decay_to(now, self.fast_hl, self.slow_hl)
        state.fast += self.increment
        state.slow += self.increment
        state.total_requests += 1
        state.last_update = now

    # -- querying --------------------------------------------------------------

    def score(self, content_id: str, region: Optional[str], now: float) -> float:
        """
        Current popularity score for an id: the stable `slow` EWMA (sustained
        popularity) multiplied by a trend boost when the id is rising:

            score = slow * (1 + 0.5 * max(0, trend - 1))

        where `trend` compares the half-life-normalised recent and baseline rates
        (see `_intensities`). Anchoring on `slow` keeps the ranking stable, while
        the boost tilts pre-positioning slightly toward content that is trending
        *up* — leaning the predictor forward into rising demand rather than merely
        cataloguing the past.
        """
        state = self._lookup(content_id, region)
        if state is None:
            return 0.0
        state.decay_to(now, self.fast_hl, self.slow_hl)
        return self._score_from(state)

    def _intensities(self, state: _PopularityState) -> Tuple[float, float]:
        """
        Convert the two accumulated EWMAs into comparable *intensities* (a rate-
        like quantity) by normalising each by its half-life.

        Why this normalisation is essential: with the "value = value*decay +
        increment" accumulator, an EWMA's steady-state magnitude is proportional
        to its half-life (a longer memory integrates more increments before they
        decay away). So the raw `fast` and `slow` values live on DIFFERENT scales
        and cannot be compared directly — in steady state `fast < slow` purely
        because fast forgets quicker, which would make a naive `fast/slow` ratio
        read as "always cooling". Dividing each by its half-life removes that
        scale factor, leaving two estimates of the SAME underlying request rate
        over different windows. Now `fast_intensity > slow_intensity` genuinely
        means "the recent rate exceeds the baseline rate" — i.e. rising demand.
        """
        return state.fast / self.fast_hl, state.slow / self.slow_hl

    def _trend_from(self, state: _PopularityState) -> float:
        fast_i, slow_i = self._intensities(state)
        if slow_i <= 1e-12:
            return 0.0
        return fast_i / slow_i

    def _score_from(self, state: _PopularityState) -> float:
        # Ranking is anchored on the stable `slow` EWMA (true sustained
        # popularity), then boosted for content that is trending UP so a rising
        # title is prioritised for pre-positioning slightly ahead of a flat one
        # of equal current popularity.
        trend = self._trend_from(state)
        return state.slow * (1.0 + 0.5 * max(0.0, trend - 1.0))

    def trend(self, content_id: str, region: Optional[str], now: float) -> float:
        """
        The trend multiplier: recent-rate / baseline-rate (both half-life
        normalised, see `_intensities`). >1 means rising, <1 means cooling, ~1
        means steady. Returns 0 for never-seen content.
        """
        state = self._lookup(content_id, region)
        if state is None:
            return 0.0
        state.decay_to(now, self.fast_hl, self.slow_hl)
        return self._trend_from(state)

    def top_n(
        self, n: int, region: Optional[str], now: float
    ) -> List[PopularityRanking]:
        """
        Return the `n` highest-scoring content ids (for a region, or globally if
        region is None), decayed to `now` and sorted by score descending. This is
        the predictor's primary output: the *fill list* the proactive filler will
        pre-position. O(M log n) where M is the number of distinct ids seen.
        """
        source = (
            self._by_region.get(region, {})
            if region is not None
            else self._global
        )
        rankings: List[PopularityRanking] = []
        for content_id, state in source.items():
            state.decay_to(now, self.fast_hl, self.slow_hl)
            rankings.append(
                PopularityRanking(
                    content_id=content_id,
                    score=self._score_from(state),
                    trend=self._trend_from(state),
                    total_requests=state.total_requests,
                )
            )
        # Sort by score desc; tie-break by total_requests desc for stability.
        rankings.sort(key=lambda r: (r.score, r.total_requests), reverse=True)
        return rankings[:n]

    def regions(self) -> List[str]:
        return list(self._by_region.keys())

    # -- internals -------------------------------------------------------------

    def _lookup(
        self, content_id: str, region: Optional[str]
    ) -> Optional[_PopularityState]:
        if region is not None:
            return self._by_region.get(region, {}).get(content_id)
        return self._global.get(content_id)
