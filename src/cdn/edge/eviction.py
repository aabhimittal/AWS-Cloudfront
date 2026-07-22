"""
Cache eviction & admission policies.
====================================

A cache is finite. The single most consequential decision a cache makes is
*which item to throw away* when it runs out of room (eviction), and — more
subtly — *whether a newly-requested item even deserves to displace something
already cached* (admission). Get this right and your hit ratio soars; get it
wrong and your expensive edge RAM is full of one-hit-wonders.

This module implements a small family of policies behind one interface so the
edge cache can be configured with any of them and the simulator can compare
them head-to-head:

    FIFO       - baseline: evict in insertion order. Ignores access patterns.
    LRU        - evict the least-recently-used. The classic default.
    LFU        - evict the least-frequently-used. Great for stable popularity,
                 but suffers from "cache pollution" by items that were popular
                 long ago and never age out.
    W-TinyLFU  - the modern approach (the novel centrepiece of this module):
                 a frequency-aware *admission* filter in front of a segmented
                 LRU, using a Count-Min Sketch with periodic aging. Delivers
                 near-optimal hit ratios across both stable and bursty
                 workloads. This is the algorithm behind Caffeine (Java) and
                 Go's Ristretto.

                 ┌────────────── W-TinyLFU ──────────────┐
                 │                                        │
   new item ───► │  Window LRU (1%)                       │
                 │      │ evicts window-victim            │
                 │      ▼                                 │
                 │  ┌─ TinyLFU admission filter ─┐        │
                 │  │ freq(window-victim) vs     │        │
                 │  │ freq(main-victim)?         │        │
                 │  └────────────┬───────────────┘        │
                 │   admit if strictly more popular       │
                 │      │                                  │
                 │      ▼                                  │
                 │  Main SLRU (99%): probation + protected │
                 └────────────────────────────────────────┘

Every policy here operates purely on *keys* (content ids) and *sizes*. The
actual bytes live in the `Cache` (see `edge/cache.py`); the policy only answers
"who should I evict?" and "should I admit this?". This separation keeps each
policy small and independently testable.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections import Counter, OrderedDict, deque
from typing import Deque, Dict, List, Optional


class EvictionPolicy(ABC):
    """
    Abstract base class for all eviction/admission policies.

    The contract, in order of a key's lifecycle:

      * `record_access(key)` — called on every cache lookup that *finds* the key
        (a hit). Lets frequency/recency-based policies update their bookkeeping.

      * `should_admit(candidate, victim)` — called on a miss when the cache is
        full and must decide whether the incoming `candidate` is worth evicting
        the policy-chosen `victim` for. Most policies always admit; TinyLFU is
        the interesting exception.

      * `record_insert(key)` — called after a key is actually stored.

      * `evict_candidate()` — return the key that should be removed to free
        space, or None if the policy holds no keys.

      * `remove(key)` — called when a key leaves the cache for any reason
        (eviction, expiry, explicit invalidation) so the policy can forget it.

    Splitting "who to evict" (`evict_candidate`) from "should I bother"
    (`should_admit`) is what lets the same cache engine host both simple
    replacement policies and sophisticated admission policies.
    """

    @abstractmethod
    def record_access(self, key: str) -> None:
        """Update bookkeeping for a cache hit on `key`."""

    @abstractmethod
    def record_insert(self, key: str) -> None:
        """Register that `key` has just been stored in the cache."""

    @abstractmethod
    def evict_candidate(self) -> Optional[str]:
        """Return the next key to evict (without removing it here), or None."""

    @abstractmethod
    def remove(self, key: str) -> None:
        """Forget `key` entirely; it has left the cache."""

    def should_admit(self, candidate_key: str, victim_key: Optional[str]) -> bool:
        """
        Decide whether to admit `candidate_key`, given the `victim_key` that
        would be evicted to make room. Default: always admit. Frequency-based
        admission filters override this to reject cache-polluting one-hit
        wonders. `victim_key` may be None if the cache still has free space.
        """
        return True


# ---------------------------------------------------------------------------
# FIFO
# ---------------------------------------------------------------------------


class FIFOPolicy(EvictionPolicy):
    """
    First-In-First-Out. The simplest possible policy: evict whatever has been in
    the cache longest, regardless of how often or recently it was used.

    We keep it mostly as a *baseline*. Its hit ratio on skewed (Zipfian) traffic
    is markedly worse than LRU/LFU, which makes it a useful control in the
    simulator: if a fancy policy can't beat FIFO, something is wrong.
    """

    def __init__(self) -> None:
        # A deque used as an insertion-ordered queue. Left = oldest.
        self._order: Deque[str] = deque()
        # Membership set for O(1) `remove`, since deque removal is O(n) and we
        # want `remove` (called on expiry/invalidation) to stay cheap on the
        # hot path. We tombstone in the deque and skip tombstones at eviction.
        self._present: set[str] = set()

    def record_access(self, key: str) -> None:
        # FIFO deliberately ignores accesses — that's the whole point of it.
        pass

    def record_insert(self, key: str) -> None:
        self._order.append(key)
        self._present.add(key)

    def evict_candidate(self) -> Optional[str]:
        # Pop tombstoned (already-removed) keys until we find a live one.
        while self._order:
            key = self._order[0]
            if key in self._present:
                return key
            self._order.popleft()  # discard tombstone
        return None

    def remove(self, key: str) -> None:
        # Lazy removal: drop from the membership set now, physically skip later.
        self._present.discard(key)


# ---------------------------------------------------------------------------
# LRU
# ---------------------------------------------------------------------------


class LRUPolicy(EvictionPolicy):
    """
    Least-Recently-Used. Evict the key that has gone the longest without being
    accessed. LRU is the workhorse of caching because it exploits *temporal
    locality*: something accessed recently is likely to be accessed again soon.

    Implementation: an `OrderedDict` used as an ordering structure. The rightmost
    entry is the most-recently-used; the leftmost is the eviction victim.
    `move_to_end` is O(1), giving us O(1) access, insert, and eviction.
    """

    def __init__(self) -> None:
        # Value is unused (None); we only care about key order. OrderedDict
        # preserves and lets us cheaply reorder insertion/access order.
        self._recency: "OrderedDict[str, None]" = OrderedDict()

    def record_access(self, key: str) -> None:
        # On a hit, promote the key to the most-recently-used end.
        if key in self._recency:
            self._recency.move_to_end(key, last=True)

    def record_insert(self, key: str) -> None:
        self._recency[key] = None
        self._recency.move_to_end(key, last=True)

    def evict_candidate(self) -> Optional[str]:
        if not self._recency:
            return None
        # The first (leftmost) key is the least recently used.
        return next(iter(self._recency))

    def remove(self, key: str) -> None:
        self._recency.pop(key, None)


# ---------------------------------------------------------------------------
# LFU
# ---------------------------------------------------------------------------


class LFUPolicy(EvictionPolicy):
    """
    Least-Frequently-Used. Evict the key with the fewest recorded accesses,
    breaking ties by recency. LFU shines when popularity is *stable* — the
    genuinely hot objects accrue high counts and are protected.

    The well-known weakness (which motivates W-TinyLFU below): raw LFU never
    forgets. An object that was hugely popular yesterday keeps its high count and
    squats in the cache long after interest has died — "cache pollution". Real
    LFU variants add aging; here we keep classic LFU as a clean comparison point
    and put the aging sophistication into TinyLFU.
    """

    def __init__(self) -> None:
        self._freq: Counter[str] = Counter()
        # Tie-breaker: an insertion/access sequence number so that among equally
        # frequent keys we evict the least-recently-touched one.
        self._seq: Dict[str, int] = {}
        self._clock = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def record_access(self, key: str) -> None:
        self._freq[key] += 1
        self._seq[key] = self._tick()

    def record_insert(self, key: str) -> None:
        # A freshly inserted key starts at frequency 1 (this very request).
        self._freq[key] += 1
        self._seq[key] = self._tick()

    def evict_candidate(self) -> Optional[str]:
        if not self._freq:
            return None
        # Choose min by (frequency, staleness). `_seq` smaller == older.
        return min(self._freq, key=lambda k: (self._freq[k], self._seq[k]))

    def remove(self, key: str) -> None:
        self._freq.pop(key, None)
        self._seq.pop(key, None)


# ---------------------------------------------------------------------------
# Count-Min Sketch — the frequency estimator behind TinyLFU
# ---------------------------------------------------------------------------


class CountMinSketch:
    """
    A **Count-Min Sketch**: a compact, probabilistic frequency estimator.

    Why not just a `Counter`? Because to admit intelligently, TinyLFU wants to
    know the approximate access frequency of items it is *not currently caching*
    — the whole universe of content ids seen recently, which is far larger than
    the cache. Storing an exact counter for every id ever seen would defeat the
    purpose of having a bounded cache. The Count-Min Sketch gives us frequency
    estimates in *fixed* memory (a few small integer arrays), independent of how
    many distinct keys we observe.

    How it works:
      * We keep `depth` independent rows, each `width` counters wide.
      * Each row has its own hash function mapping a key to a column.
      * To *increment* a key, we bump one counter in every row.
      * To *estimate* a key's count, we read one counter per row and take the
        **minimum**. Different keys can collide in a row and inflate a counter,
        but a collision has to happen in *every* row to inflate the estimate —
        so taking the min sharply reduces over-counting. The sketch never
        under-counts; it only ever over-estimates, and rarely.

    Aging ("reset"): to make frequencies *recency-aware* (so yesterday's hero
    fades), we halve every counter once the total number of increments crosses a
    threshold. This bounded, periodic decay is TinyLFU's answer to LFU's
    never-forget pollution problem.
    """

    def __init__(
        self, width: int, depth: int = 4, reset_threshold: Optional[int] = None
    ) -> None:
        # `width` controls accuracy (fewer collisions) vs. memory. `depth` is the
        # number of independent hashes; 4 is the value used by Caffeine and gives
        # a good error/space trade-off.
        self.width = max(1, width)
        self.depth = max(1, depth)
        # depth rows x width counters, all starting at zero.
        self._table: List[List[int]] = [
            [0] * self.width for _ in range(self.depth)
        ]
        # The aging cadence: halve every counter once this many increments have
        # accrued. This is the single most important knob for *adaptivity*. The
        # canonical TinyLFU value (from Caffeine) is a "sample size" of roughly
        # 10x the cache's key capacity — small enough that stale popularity fades
        # within a handful of cache-fulls, so the sketch tracks *current* demand
        # rather than all-time demand. Tying it to `width*10` (as an early draft
        # did) ages ~8x too slowly and cripples adaptation to popularity shifts;
        # the caller therefore passes an explicit, capacity-derived threshold.
        self._additions = 0
        self._reset_threshold = (
            reset_threshold if reset_threshold is not None else self.width * 10
        )

    def _hash(self, key: str, row: int) -> int:
        """
        Derive a per-row column index for `key`. We salt the key with the row
        index and hash with blake2b (fast, well-distributed, in the stdlib) so
        each of the `depth` rows scatters keys independently. Independent hashes
        are what make the "collide in every row" event rare.
        """
        digest = hashlib.blake2b(
            f"{row}:{key}".encode("utf-8"), digest_size=8
        ).digest()
        return int.from_bytes(digest, "big") % self.width

    def increment(self, key: str) -> None:
        for row in range(self.depth):
            col = self._hash(key, row)
            self._table[row][col] += 1
        self._additions += 1
        if self._additions >= self._reset_threshold:
            self._age()

    def estimate(self, key: str) -> int:
        # Minimum across rows = tightest (least collision-inflated) estimate.
        return min(
            self._table[row][self._hash(key, row)] for row in range(self.depth)
        )

    def _age(self) -> None:
        """Halve every counter (integer division). This is the 'sliding window'
        that lets old popularity decay so recent trends can win admission."""
        for row in range(self.depth):
            table_row = self._table[row]
            for col in range(self.width):
                table_row[col] >>= 1  # divide by two, cheaply
        self._additions >>= 1


# ---------------------------------------------------------------------------
# Window-TinyLFU
# ---------------------------------------------------------------------------


class WindowTinyLFUPolicy(EvictionPolicy):
    """
    **Window-TinyLFU (W-TinyLFU)** — a frequency-aware admission policy layered
    over a Segmented LRU. This is the modern state of the art for in-memory
    caches and the recommended default for this CDN's edges.

    The structure has three segments; all sizing is a fraction of the cache's
    key capacity `C`:

      1. **Window (≈1% of C)** — a small plain-LRU that every newcomer enters
         first. It catches short bursts and gives brand-new items a brief chance
         to prove themselves without immediately fighting the established set.

      2. **Main cache, run as a Segmented LRU (SLRU, ≈99% of C)**, split into:
           * **Probation (20% of main)** — where items promoted out of the
             window land. On probation an item is one step from eviction.
           * **Protected (80% of main)** — items that got a *second* hit while on
             probation graduate here. Protected items are shielded from eviction
             until they fall back to probation.

    The admission decision (the clever bit): when the window overflows, its LRU
    victim doesn't just get evicted — it *challenges* the main cache's victim.
    Using the Count-Min Sketch frequency estimates, the more popular of the two
    is kept and the other discarded. This is what stops a flood of unique,
    never-again-requested ids (think: a crawler, or a live event's long tail)
    from evicting genuinely hot content. Classic LRU has no such defence and
    gets wrecked by exactly this pattern.

    NOTE ON MODELLING: A production W-TinyLFU tracks item *sizes* to manage a
    byte budget. Here the outer `Cache` owns the byte budget and calls us for
    key-level decisions; we manage segment membership and frequency, which is
    where W-TinyLFU's hit-ratio advantage actually comes from. The result is a
    faithful, readable model of the algorithm's decision-making.
    """

    def __init__(self, capacity_keys: int) -> None:
        # Total number of keys the cache can hold. We derive segment sizes from
        # it. We guard against tiny capacities so every segment holds >= 1 key.
        self.capacity = max(4, capacity_keys)

        # Window is ~1% of capacity (min 1).
        self._window_cap = max(1, self.capacity // 100)
        main_cap = self.capacity - self._window_cap
        # Within the main cache: 20% probation, 80% protected (Caffeine's split).
        self._protected_cap = max(1, (main_cap * 80) // 100)
        self._probation_cap = max(1, main_cap - self._protected_cap)

        # Each segment is an LRU (OrderedDict; leftmost = LRU victim).
        self._window: "OrderedDict[str, None]" = OrderedDict()
        self._probation: "OrderedDict[str, None]" = OrderedDict()
        self._protected: "OrderedDict[str, None]" = OrderedDict()

        # The frequency oracle. `width` (accuracy) scales with capacity so larger
        # working sets collide less. The aging `reset_threshold` is the classic
        # "sample size" ~= 10x capacity: it makes the sketch forget stale demand
        # within ~10 cache-fulls, which is what lets W-TinyLFU adapt to shifting
        # popularity instead of clinging to yesterday's hits the way plain LFU does.
        self._sketch = CountMinSketch(
            width=max(64, self.capacity * 8),
            reset_threshold=max(64, self.capacity * 10),
        )

    # -- helpers ---------------------------------------------------------------

    def _segment_of(self, key: str) -> Optional[str]:
        if key in self._window:
            return "window"
        if key in self._protected:
            return "protected"
        if key in self._probation:
            return "probation"
        return None

    # -- policy interface ------------------------------------------------------

    def record_access(self, key: str) -> None:
        """
        On every hit we (a) bump the frequency sketch and (b) move the item
        toward safety. The promotion ladder is the heart of SLRU:
            window hit      -> stay in window, mark MRU
            probation hit   -> PROMOTE to protected (survived its trial)
            protected hit   -> stay protected, mark MRU
        """
        self._sketch.increment(key)
        seg = self._segment_of(key)
        if seg == "window":
            self._window.move_to_end(key)
        elif seg == "protected":
            self._protected.move_to_end(key)
        elif seg == "probation":
            # A hit while on probation is the signal we were waiting for: the
            # item is genuinely wanted. Graduate it to protected.
            self._probation.pop(key, None)
            self._admit_to_protected(key)

    def record_insert(self, key: str) -> None:
        """New items always enter through the window, never straight into the
        main cache. This gives newcomers a low-stakes staging area and keeps the
        main cache stable."""
        self._sketch.increment(key)
        self._window[key] = None
        self._window.move_to_end(key)

    def _admit_to_protected(self, key: str) -> None:
        """Move `key` into the protected segment, demoting protected's own LRU
        victim back to probation if protected is now over capacity. Nothing is
        deleted here — demotion just reshuffles which segment holds the key; the
        outer cache handles byte-level eviction via `evict_candidate`."""
        self._protected[key] = None
        self._protected.move_to_end(key)
        while len(self._protected) > self._protected_cap:
            demoted, _ = self._protected.popitem(last=False)  # protected LRU
            self._probation[demoted] = None
            self._probation.move_to_end(demoted)

    def should_admit(self, candidate_key: str, victim_key: Optional[str]) -> bool:
        """
        For W-TinyLFU, a brand-new object is **always** admitted — into the
        *window*, unconditionally. This is the crucial fix over a naive TinyLFU:
        a newcomer has ~zero observed frequency, so if we gated its entry on
        "beat an incumbent's frequency" it could *never* get cached (the cold-
        start problem). Instead, newcomers enter the low-stakes window freely and
        the real frequency contest happens later, when a window item is evicted
        and challenges the main cache (see `evict_candidate`). Hence: always True.
        """
        return True

    def evict_candidate(self) -> Optional[str]:
        """
        Choose the key to physically evict — and, in doing so, run the TinyLFU
        **admission contest**. This is where W-TinyLFU earns its hit ratio.

        The logic, in priority order:

          1. **Window overflow → admission contest.** If the window holds more
             than its cap, its LRU item (`candidate`) is aging out and wants into
             the main cache. Its fate:
               * If probation has room, admit the candidate to probation (no
                 contest needed) and free the required bytes from the window tail
                 instead — so the promotion sticks.
               * If probation is full, the candidate *contests* the probation LRU
                 (`main_victim`) on estimated frequency. The more popular of the
                 two survives; the loser is evicted. THIS is the filter that stops
                 a flood of one-hit-wonders from displacing genuinely hot content.

          2. **No window pressure → evict the least valuable resident**, in the
             order probation → window → protected. Protected content (proven by a
             repeat hit) is sacrificed only as a last resort.

        Returning exactly one key per call keeps the contract with the byte-driven
        cache simple: the cache loops, calling us until enough bytes are freed.
        """
        # -- 1. Window overflow: run the admission contest for one window victim.
        if len(self._window) > self._window_cap and self._window:
            candidate = next(iter(self._window))  # window LRU = admission candidate

            if len(self._probation) < self._probation_cap:
                # Probation has room: admit the candidate without a contest, then
                # free bytes from the window tail so the promotion actually holds.
                self._window.pop(candidate, None)
                self._probation[candidate] = None
                self._probation.move_to_end(candidate)
                if self._window:
                    return next(iter(self._window))  # evict next window LRU
                # Window emptied by the promotion; fall through to main tiers.
            else:
                # Probation is full: the candidate must beat the probation LRU.
                main_victim = next(iter(self._probation))
                if self._sketch.estimate(candidate) > self._sketch.estimate(
                    main_victim
                ):
                    # Candidate wins admission: promote it, evict the loser.
                    self._window.pop(candidate, None)
                    self._probation[candidate] = None
                    self._probation.move_to_end(candidate)
                    return main_victim
                # Candidate loses admission: it is evicted (the one-hit-wonder
                # filter in action). Ties favour the incumbent, so it's evicted.
                return candidate

        # -- 2. No window pressure: evict the least valuable resident.
        if self._probation:
            return next(iter(self._probation))
        if self._window:
            return next(iter(self._window))
        if self._protected:
            return next(iter(self._protected))
        return None

    def remove(self, key: str) -> None:
        self._window.pop(key, None)
        self._probation.pop(key, None)
        self._protected.pop(key, None)

    # -- introspection (used by tests and the observability layer) ------------

    def segment_sizes(self) -> Dict[str, int]:
        return {
            "window": len(self._window),
            "probation": len(self._probation),
            "protected": len(self._protected),
        }

    def estimated_frequency(self, key: str) -> int:
        return self._sketch.estimate(key)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def make_policy(name: str, capacity_keys: int) -> EvictionPolicy:
    """
    Construct a policy by name. Centralising construction here means the cache,
    the config, and the simulator all agree on how a policy name maps to an
    implementation — add a policy in one place and it's available everywhere.

    `capacity_keys` is only consulted by W-TinyLFU (to size its segments and
    sketch); the simpler policies ignore it.
    """
    normalized = name.upper()
    if normalized == "FIFO":
        return FIFOPolicy()
    if normalized == "LRU":
        return LRUPolicy()
    if normalized == "LFU":
        return LFUPolicy()
    if normalized in ("W_TINY_LFU", "WTINYLFU", "TINYLFU"):
        return WindowTinyLFUPolicy(capacity_keys)
    raise ValueError(
        f"Unknown eviction policy {name!r}. "
        f"Valid options: FIFO, LRU, LFU, W_TINY_LFU."
    )
