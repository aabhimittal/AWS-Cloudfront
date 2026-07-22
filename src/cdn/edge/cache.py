"""
The byte-budgeted edge cache.
=============================

`Cache` is the in-memory store that lives inside every edge server. It is where
the eviction/admission policies from `eviction.py` meet the real constraints of
a cache: a finite byte budget, per-object TTLs, and the freshness/latency
trade-offs a CDN must make on every request.

Responsibilities (and, just as importantly, what it does *not* do):

  DOES:
    * Store `ContentObject`s keyed by content id, tracking total bytes.
    * Enforce a hard byte budget, evicting via the configured policy.
    * Track freshness with TTLs and answer HIT / EXPIRED / MISS.
    * Support `stale-while-revalidate`: hand back a stale copy instantly while
      signalling that a background refresh is warranted.
    * Delegate *which key to evict* and *whether to admit* to the policy object,
      so the cache engine is policy-agnostic.

  DOES NOT:
    * Fetch from origin or peers. That is the edge server's job (see
      `edge_server.py`). The cache is a pure local data structure; keeping it
      free of any network concern is what makes it trivially unit-testable.

The clean split — "cache knows about bytes & time, policy knows about value,
edge server knows about the network" — is the backbone of the whole design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..models import CacheStats, CacheStatus, ContentObject
from .eviction import EvictionPolicy, make_policy


@dataclass
class _StoredEntry:
    """
    An object as it physically lives in the cache: the content plus the
    freshness metadata the cache needs to reason about it. Kept private
    (leading underscore) because callers should only ever see `ContentObject`s;
    the entry wrapper is an internal bookkeeping detail.
    """

    content: ContentObject
    # Absolute wall-clock time the entry was stored, in seconds.
    stored_at: float
    # Absolute time after which the entry is considered stale. Precomputing the
    # expiry (rather than recomputing stored_at + ttl each lookup) makes the hot
    # lookup path a single float comparison.
    expires_at: float
    # Last time this entry was served, for observability/debugging.
    last_accessed: float

    def is_fresh(self, now: float) -> bool:
        return now < self.expires_at

    def age_seconds(self, now: float) -> float:
        return now - self.stored_at


@dataclass
class Lookup:
    """
    The structured result of `Cache.get`. We return a small object instead of a
    bare tuple so the edge server's branching logic reads like prose:

        result = cache.get(cid, now)
        if result.status is CacheStatus.HIT: ...
        elif result.should_revalidate: ...

    `should_revalidate` is True when the caller was handed a *stale* body under
    the stale-while-revalidate rule and ought to trigger a background refresh.
    """

    status: CacheStatus
    content: Optional[ContentObject]
    should_revalidate: bool = False


class Cache:
    """
    A single edge's content store.

    Capacity is expressed in **bytes**, which is what actually constrains an edge
    (RAM/SSD), not object count. But the eviction policies reason in *keys*, so
    the cache bridges the two worlds: it asks the policy for a victim *key*, then
    reclaims that key's *bytes*, looping until the incoming object fits.
    """

    def __init__(
        self,
        capacity_bytes: int,
        policy_name: str = "W_TINY_LFU",
        # How long past its TTL an object may still be *served* (stale) while a
        # refresh happens in the background. 0 disables stale-serving. This is
        # the `stale-while-revalidate` window, one of the highest-leverage
        # latency optimizations a CDN has.
        stale_while_revalidate_seconds: float = 30.0,
        # A rough average object size, used *only* to estimate how many keys the
        # byte budget corresponds to so W-TinyLFU can size its segments. It does
        # not constrain actual storage.
        estimated_avg_object_bytes: int = 1_000_000,
    ) -> None:
        self.capacity_bytes = capacity_bytes
        self.used_bytes = 0
        self.stale_window = stale_while_revalidate_seconds

        # Estimate key-capacity for policy sizing (W-TinyLFU segment math).
        estimated_keys = max(4, capacity_bytes // max(1, estimated_avg_object_bytes))
        self.policy: EvictionPolicy = make_policy(policy_name, estimated_keys)
        self.policy_name = policy_name

        self._store: Dict[str, _StoredEntry] = {}
        self.stats = CacheStats()

    # -- read path -------------------------------------------------------------

    def get(self, content_id: str, now: float) -> Lookup:
        """
        Look up `content_id` as of time `now`. This is the single hottest code
        path in the entire system, so its logic is worth reading carefully:

          1. Not present at all              -> MISS.
          2. Present and fresh               -> HIT (the happy path).
          3. Present but expired, within the stale window and stale-serving on
                                             -> STALE: serve immediately, ask
                                                caller to revalidate in the
                                                background.
          4. Present but expired beyond the stale window (or stale-serving off)
                                             -> EXPIRED: treat like a miss for
                                                serving, but the bytes are still
                                                here to be refreshed in place.
        """
        entry = self._store.get(content_id)

        # Case 1: genuine miss.
        if entry is None:
            self.stats.misses += 1
            return Lookup(CacheStatus.MISS, None)

        entry.last_accessed = now

        # Case 2: fresh hit.
        if entry.is_fresh(now):
            self.stats.hits += 1
            self.stats.bytes_served_from_cache += entry.content.size_bytes
            # Tell the policy this key was used so recency/frequency updates.
            self.policy.record_access(content_id)
            return Lookup(CacheStatus.HIT, entry.content)

        # The entry is expired. Decide between STALE-serve and EXPIRED.
        seconds_stale = now - entry.expires_at
        can_serve_stale = self.stale_window > 0 and seconds_stale <= self.stale_window

        if can_serve_stale:
            # Case 3: serve stale now, revalidate later. We *count this as a hit*
            # for latency-accounting purposes because the client got bytes with
            # zero upstream wait — that is the entire point of the optimization —
            # but we flag `should_revalidate` so freshness is restored soon.
            self.stats.hits += 1
            self.stats.bytes_served_from_cache += entry.content.size_bytes
            self.policy.record_access(content_id)
            return Lookup(CacheStatus.STALE, entry.content, should_revalidate=True)

        # Case 4: too stale to serve. Count a miss and an expiration. The bytes
        # remain in the store so `put` can overwrite in place cheaply.
        self.stats.misses += 1
        self.stats.expirations += 1
        return Lookup(CacheStatus.EXPIRED, None)

    def peek(self, content_id: str) -> Optional[ContentObject]:
        """Read without affecting stats or policy state — used by peers doing a
        'do you have this?' probe, and by tests. Peeking must never look like a
        real access or it would pollute the frequency/recency signals."""
        entry = self._store.get(content_id)
        return entry.content if entry else None

    def contains_fresh(self, content_id: str, now: float) -> bool:
        entry = self._store.get(content_id)
        return entry is not None and entry.is_fresh(now)

    # -- write path ------------------------------------------------------------

    def put(self, content: ContentObject, now: float) -> bool:
        """
        Insert or refresh `content`, honouring the byte budget and the admission
        policy. Returns True if the object is resident afterwards, False if the
        admission policy declined to cache it.

        The sequence is deliberately ordered to respect W-TinyLFU semantics:

          A. If the object is already resident, this is a *refresh* (new version
             or renewed TTL): overwrite in place, no admission decision needed —
             we already decided it was worth caching.

          B. Otherwise it's a new admission. If the object alone exceeds the whole
             cache, reject it (it could never fit and would evict everything).

          C. Free space by evicting policy-chosen victims until the object fits.
             But before each eviction we consult `should_admit`: the admission
             filter can decide the *incumbent victim* is more valuable than the
             newcomer, in which case we abandon the insert entirely rather than
             evict something better for something worse.
        """
        size = content.size_bytes

        # -- A. In-place refresh of an already-cached key.
        existing = self._store.get(content.content_id)
        if existing is not None:
            self.used_bytes -= existing.content.size_bytes
            self.used_bytes += size
            self._store[content.content_id] = _StoredEntry(
                content=content,
                stored_at=now,
                expires_at=now + content.ttl_seconds,
                last_accessed=now,
            )
            self.policy.record_access(content.content_id)
            # A refresh can, in principle, grow the object; make room if so.
            self._enforce_budget(protect_key=content.content_id, now=now)
            return True

        # -- B. Pathological: object larger than the entire cache. Never cache.
        if size > self.capacity_bytes:
            self.stats.admissions_rejected += 1
            return False

        # -- C. New admission. Evict until it fits, subject to the admission gate.
        while self.used_bytes + size > self.capacity_bytes:
            victim_key = self.policy.evict_candidate()
            if victim_key is None:
                # Policy holds no evictable keys but we still don't fit — should
                # not happen given check B, but guard defensively.
                break
            # Ask the admission filter: is the newcomer worth more than this
            # victim? W-TinyLFU may say "no" and protect the incumbent.
            if not self.policy.should_admit(content.content_id, victim_key):
                self.stats.admissions_rejected += 1
                return False
            self._evict(victim_key)

        # It fits now (or the cache was empty). Store it.
        self._store[content.content_id] = _StoredEntry(
            content=content,
            stored_at=now,
            expires_at=now + content.ttl_seconds,
            last_accessed=now,
        )
        self.used_bytes += size
        self.stats.bytes_stored = self.used_bytes
        self.policy.record_insert(content.content_id)
        return True

    def _enforce_budget(self, protect_key: Optional[str], now: float) -> None:
        """Evict until within budget, never evicting `protect_key` (the object we
        just refreshed). Used after an in-place refresh that may have grown."""
        while self.used_bytes > self.capacity_bytes:
            victim_key = self.policy.evict_candidate()
            if victim_key is None or victim_key == protect_key:
                # If the only candidate is the protected key, stop to avoid an
                # infinite loop; the slight over-budget is transient.
                break
            self._evict(victim_key)

    def _evict(self, key: str) -> None:
        """Physically remove `key`, reclaim its bytes, and tell the policy."""
        entry = self._store.pop(key, None)
        if entry is not None:
            self.used_bytes -= entry.content.size_bytes
            self.stats.evictions += 1
            self.stats.bytes_stored = self.used_bytes
        self.policy.remove(key)

    # -- invalidation ----------------------------------------------------------

    def invalidate(self, content_id: str) -> bool:
        """
        Forcibly drop a single key regardless of freshness. Called by the
        invalidation subsystem when the origin declares a version dead. Returns
        True if something was actually removed.
        """
        if content_id in self._store:
            self._evict(content_id)
            return True
        return False

    def invalidate_all(self) -> int:
        """Purge everything (a 'flush the whole distribution' operation). Returns
        the number of objects dropped."""
        count = len(self._store)
        for key in list(self._store.keys()):
            self._evict(key)
        return count

    # -- introspection ---------------------------------------------------------

    @property
    def object_count(self) -> int:
        return len(self._store)

    @property
    def fill_ratio(self) -> float:
        """How full the cache is, 0..1. A useful health signal: an edge pinned at
        ~1.0 with a low hit ratio is thrashing and may be undersized."""
        return self.used_bytes / self.capacity_bytes if self.capacity_bytes else 0.0

    def resident_ids(self) -> List[str]:
        return list(self._store.keys())

    def snapshot(self) -> Dict[str, object]:
        """A JSON-friendly summary for the observability layer."""
        return {
            "policy": self.policy_name,
            "objects": self.object_count,
            "used_bytes": self.used_bytes,
            "capacity_bytes": self.capacity_bytes,
            "fill_ratio": round(self.fill_ratio, 4),
            **self.stats.as_dict(),
        }
