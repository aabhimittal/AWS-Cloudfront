"""
Health checking and the circuit breaker.
========================================

A global fleet of edges is *always* partially broken: at any moment some edge is
rebooting, network-partitioned, or overloaded. The router must not send users to
those edges. The health subsystem is what keeps the router's view of "who can
serve" honest, and it does so with two classic reliability patterns.

**1. Active health checks (the heartbeat).**
Periodically probe each edge. A healthy edge answers; an unhealthy one times out
or errors. But a *single* failed probe is a bad reason to evict an edge from
rotation — probes fail transiently all the time (a dropped packet, a GC pause).
So we require **N consecutive failures** before declaring an edge down, and **M
consecutive successes** before declaring a recovered edge up again. This
hysteresis (different thresholds for down vs. up) prevents "flapping", where an
edge on the borderline rapidly oscillates in and out of rotation and wreaks havoc
on cache locality.

**2. The circuit breaker.**
Health checks are periodic; between them an edge can start failing *live
requests*. The circuit breaker watches real request outcomes and "trips" (opens)
when the failure rate crosses a threshold, immediately taking the edge out of
rotation without waiting for the next health check. After a cooldown it moves to
**half-open**: it lets a trickle of requests through to test the waters. If they
succeed it **closes** (back to normal); if they fail it re-opens. This is the
same three-state machine (CLOSED → OPEN → HALF_OPEN → …) used by Hystrix,
resilience4j, and Envoy.

        successes ≥ threshold
   ┌────────────────────────────┐
   ▼                            │
 CLOSED ──failures ≥ thresh──► OPEN ──cooldown elapsed──► HALF_OPEN
   ▲                                                        │  │
   └───────────── trial succeeds ───────────────────────────┘  │
                              trial fails ──────────────────────┘ (back to OPEN)

Together: health checks give a slow, steady "is it alive?" signal; the circuit
breaker gives a fast, reactive "is it failing right now?" signal. A real edge is
routable only if *both* agree it's good.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence


class BreakerState(str, Enum):
    CLOSED = "CLOSED"        # normal operation; requests flow
    OPEN = "OPEN"           # tripped; requests blocked, edge out of rotation
    HALF_OPEN = "HALF_OPEN"  # trial period; a few requests allowed through


@dataclass
class CircuitBreaker:
    """
    Per-edge circuit breaker. Tracks consecutive live-request failures and trips
    when they cross `failure_threshold`. Uses a monotonic time source supplied by
    the caller (so simulations control the clock and stay deterministic).
    """

    failure_threshold: int = 5
    # Consecutive successes in HALF_OPEN needed to fully close again.
    success_threshold: int = 2
    # How long (seconds) to stay OPEN before allowing a half-open trial.
    cooldown_seconds: float = 30.0

    state: BreakerState = BreakerState.CLOSED
    _consecutive_failures: int = 0
    _consecutive_successes: int = 0
    _opened_at: float = 0.0

    def allows_request(self, now: float) -> bool:
        """Whether the breaker currently permits a request through. In OPEN we
        block, except once the cooldown has elapsed we transition to HALF_OPEN and
        allow a trial. In CLOSED and HALF_OPEN we allow."""
        if self.state is BreakerState.OPEN:
            if now - self._opened_at >= self.cooldown_seconds:
                # Cooldown done: move to half-open and let a trial request test
                # whether the edge has recovered.
                self.state = BreakerState.HALF_OPEN
                self._consecutive_successes = 0
                return True
            return False
        return True

    def record_success(self) -> None:
        """Feed a successful live request outcome into the breaker."""
        self._consecutive_failures = 0
        if self.state is BreakerState.HALF_OPEN:
            self._consecutive_successes += 1
            if self._consecutive_successes >= self.success_threshold:
                # Enough trial successes: the edge is healthy again.
                self.state = BreakerState.CLOSED
                self._consecutive_successes = 0
        # In CLOSED, a success is unremarkable — nothing to do.

    def record_failure(self, now: float) -> None:
        """Feed a failed live request outcome into the breaker."""
        self._consecutive_successes = 0
        self._consecutive_failures += 1
        if self.state is BreakerState.HALF_OPEN:
            # A failure during the trial immediately re-opens the circuit.
            self._trip(now)
        elif (
            self.state is BreakerState.CLOSED
            and self._consecutive_failures >= self.failure_threshold
        ):
            self._trip(now)

    def _trip(self, now: float) -> None:
        self.state = BreakerState.OPEN
        self._opened_at = now
        self._consecutive_failures = 0


@dataclass
class _EdgeHealth:
    """Bookkeeping for one edge's active-probe state, with the hysteresis
    counters that prevent flapping."""

    healthy: bool = True
    consecutive_probe_failures: int = 0
    consecutive_probe_successes: int = 0
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)


class HealthChecker:
    """
    Coordinates active probes and circuit breakers across a set of edges, and
    exposes a single `is_routable(edge_id)` verdict combining both signals — the
    exact predicate the router uses to decide if an edge may receive traffic.

    Probing is driven explicitly by `run_probe_cycle(now)` rather than a
    background thread, so simulations advance health deterministically in lockstep
    with virtual time. In production this same method would be called on a timer.
    """

    def __init__(
        self,
        # Consecutive failed probes before marking an edge down.
        unhealthy_threshold: int = 3,
        # Consecutive successful probes before marking a recovered edge up.
        healthy_threshold: int = 2,
    ) -> None:
        self.unhealthy_threshold = unhealthy_threshold
        self.healthy_threshold = healthy_threshold
        # edge_id -> health record.
        self._edges: Dict[str, _EdgeHealth] = {}
        # edge_id -> probe callable returning True (up) / False (down). Injected
        # so the checker doesn't need to know *how* an edge is probed.
        self._probes: Dict[str, Callable[[], bool]] = {}

    def register(self, edge_id: str, probe: Callable[[], bool]) -> None:
        """Register an edge and how to probe it. `probe()` returns the raw
        liveness of the edge at call time."""
        self._edges[edge_id] = _EdgeHealth()
        self._probes[edge_id] = probe

    # -- active probing --------------------------------------------------------

    def run_probe_cycle(self, now: float) -> Dict[str, bool]:
        """
        Probe every edge once and apply the hysteresis rules. Returns the updated
        health verdict per edge. Called periodically by the driver.
        """
        verdicts: Dict[str, bool] = {}
        for edge_id, probe in self._probes.items():
            record = self._edges[edge_id]
            alive = False
            try:
                alive = probe()
            except Exception:
                # Any exception during a probe counts as a failure — a probe that
                # throws is not a healthy edge.
                alive = False

            if alive:
                record.consecutive_probe_successes += 1
                record.consecutive_probe_failures = 0
                # Only flip an unhealthy edge back to healthy after enough
                # consecutive successes (recovery hysteresis).
                if (
                    not record.healthy
                    and record.consecutive_probe_successes >= self.healthy_threshold
                ):
                    record.healthy = True
            else:
                record.consecutive_probe_failures += 1
                record.consecutive_probe_successes = 0
                # Only flip a healthy edge to unhealthy after enough consecutive
                # failures (failure hysteresis) — ignore transient blips.
                if (
                    record.healthy
                    and record.consecutive_probe_failures >= self.unhealthy_threshold
                ):
                    record.healthy = False

            verdicts[edge_id] = record.healthy
        return verdicts

    # -- live-request feedback (drives the circuit breakers) -------------------

    def record_request_result(
        self, edge_id: str, success: bool, now: float
    ) -> None:
        """Feed the outcome of a real request into the edge's circuit breaker so
        it can react faster than the probe interval."""
        record = self._edges.get(edge_id)
        if record is None:
            return
        if success:
            record.breaker.record_success()
        else:
            record.breaker.record_failure(now)

    # -- the verdict the router consumes --------------------------------------

    def is_routable(self, edge_id: str, now: float) -> bool:
        """
        The combined health verdict: an edge is routable only if the active
        probes say it's healthy AND its circuit breaker currently allows
        requests. This is the single predicate the router should gate on.
        """
        record = self._edges.get(edge_id)
        if record is None:
            return False
        return record.healthy and record.breaker.allows_request(now)

    def breaker_state(self, edge_id: str) -> Optional[BreakerState]:
        record = self._edges.get(edge_id)
        return record.breaker.state if record else None

    def snapshot(self) -> Dict[str, object]:
        return {
            edge_id: {
                "healthy": rec.healthy,
                "breaker": rec.breaker.state.value,
            }
            for edge_id, rec in self._edges.items()
        }
