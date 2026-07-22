"""
Load balancing strategies.
==========================

Once the geo-router has narrowed the field to a set of *candidate* edges near a
client (see `geo_router.py`), something must pick exactly one. That is load
balancing. The choice matters: pick badly and you overload a hot edge while a
neighbour sits idle, driving up tail latency for everyone routed to the hot one.

This module implements three strategies behind a common interface so the router
can be configured with any of them:

  ROUND_ROBIN
      Cycle through candidates in order. Dead simple, perfectly even *when
      requests are uniform*, but blind to actual load — a slow/hot edge still
      gets its 1/N share.

  LEAST_CONNECTIONS
      Send each request to the candidate currently handling the fewest requests.
      Adapts to heterogeneity (a big edge drains its queue faster and thus keeps
      attracting work), but requires accurate, up-to-the-moment load counts —
      expensive to maintain globally and prone to "herd" effects where every
      router piles onto the same momentarily-idle node.

  POWER_OF_TWO_CHOICES  (the recommended default; the "clever" one)
      Pick two candidates at random, then send the request to the *less loaded*
      of the two. This astonishingly simple idea — "two random choices" — yields
      near-optimal balancing with none of the global-coordination cost of
      least-connections. The math (Mitzenmacher's "power of two choices") shows
      the maximum load drops from Θ(log n / log log n) with a single random
      choice to Θ(log log n) with two — an exponential improvement for one extra
      sample. It is the default in many production balancers (e.g. NGINX's random
      two, HAProxy) precisely because it is both cheap and provably good.

Determinism note: real load balancers use randomness. To keep simulations
reproducible we thread an explicit `random.Random` instance through, so a given
seed always produces the same routing decisions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from random import Random
from typing import Dict, List, Optional, Sequence


class LoadBalancer(ABC):
    """
    Strategy interface. A balancer is given the candidate edge ids and a live map
    of their current loads, and returns the chosen id. Keeping `loads` external
    (passed in per call) rather than owned by the balancer means one balancer can
    serve many edge sets and stays a pure decision function — easy to test.
    """

    @abstractmethod
    def choose(
        self, candidates: Sequence[str], loads: Dict[str, int]
    ) -> Optional[str]:
        """Return the chosen edge id, or None if there are no candidates."""


class RoundRobinBalancer(LoadBalancer):
    """Cycle through candidates. State (the cursor) is kept per candidate-tuple
    so that distinct candidate sets rotate independently."""

    def __init__(self) -> None:
        # Map from a candidate-set signature -> next index to hand out. Using the
        # tuple of ids as the key means adding/removing an edge naturally resets
        # that set's rotation without affecting others.
        self._cursors: Dict[tuple, int] = {}

    def choose(
        self, candidates: Sequence[str], loads: Dict[str, int]
    ) -> Optional[str]:
        if not candidates:
            return None
        signature = tuple(candidates)
        cursor = self._cursors.get(signature, 0)
        chosen = candidates[cursor % len(candidates)]
        self._cursors[signature] = (cursor + 1) % len(candidates)
        return chosen


class LeastConnectionsBalancer(LoadBalancer):
    """Pick the candidate with the smallest current load, breaking ties by order
    (stable and deterministic)."""

    def choose(
        self, candidates: Sequence[str], loads: Dict[str, int]
    ) -> Optional[str]:
        if not candidates:
            return None
        # min() is stable: among equal loads it keeps the first-seen candidate.
        return min(candidates, key=lambda edge_id: loads.get(edge_id, 0))


class PowerOfTwoChoicesBalancer(LoadBalancer):
    """
    The power-of-two-choices balancer. Sample two distinct candidates uniformly
    at random and return the less loaded. With fewer than two candidates it
    degenerates gracefully to the only/least option.
    """

    def __init__(self, rng: Optional[Random] = None) -> None:
        # Own an RNG so routing is reproducible under a fixed seed. If none is
        # supplied we make one; callers that care about determinism pass their
        # own seeded instance.
        self._rng = rng or Random(0xC0FFEE)

    def choose(
        self, candidates: Sequence[str], loads: Dict[str, int]
    ) -> Optional[str]:
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        # Sample two *distinct* candidates. random.sample guarantees distinctness
        # and is O(2) here.
        a, b = self._rng.sample(list(candidates), 2)
        # Return whichever of the two is currently less loaded.
        return a if loads.get(a, 0) <= loads.get(b, 0) else b


def make_load_balancer(
    strategy: str, rng: Optional[Random] = None
) -> LoadBalancer:
    """Factory mapping a strategy name to an instance, so config/simulator can
    select by string. Centralised here to keep the naming authoritative."""
    normalized = strategy.upper()
    if normalized in ("ROUND_ROBIN", "RR"):
        return RoundRobinBalancer()
    if normalized in ("LEAST_CONNECTIONS", "LEAST_CONN", "LC"):
        return LeastConnectionsBalancer()
    if normalized in ("POWER_OF_TWO", "P2C", "POWER_OF_TWO_CHOICES"):
        return PowerOfTwoChoicesBalancer(rng)
    raise ValueError(
        f"Unknown load balancer strategy {strategy!r}. "
        f"Valid: ROUND_ROBIN, LEAST_CONNECTIONS, POWER_OF_TWO."
    )
