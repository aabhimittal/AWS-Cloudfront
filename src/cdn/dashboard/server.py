"""
The live dashboard server.
==========================

Runs a **continuously-updating CDN simulation in a background thread** and serves
its metrics over HTTP, so you can watch a Netflix-inspired CDN behave in real
time in a browser. Built entirely on the standard library — `http.server` for the
web server, a `threading.Thread` for the simulation, a `threading.Lock` guarding a
single JSON-able snapshot that the two threads hand between them.

    ┌───────────────────────────┐        ┌──────────────────────────┐
    │  simulation thread        │        │  HTTP server (threaded)  │
    │  - drive Zipfian traffic  │  lock  │  GET /            → page  │
    │  - periodic proactive fill│ ─────► │  GET /api/metrics → JSON  │
    │  - inject edge failures   │ snap-  │        ▲                  │
    │  - run streaming sessions │  shot  │        │ browser polls 1s │
    │  - write snapshot dict    │        │        └──────────────────┘
    └───────────────────────────┘        └──────────────────────────┘

The two threads share exactly one thing — a plain dict of numbers, swapped under
a lock. The simulation owns all the live CDN objects; the HTTP side only ever
sees the immutable snapshot. That tiny, explicit sharing surface is what keeps a
multi-threaded program easy to reason about.

Start it with `python examples/dashboard.py` (or `cdn.dashboard.run()`), then open
http://localhost:8000.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from random import Random
from typing import Deque, Dict, List, Optional

from ..cluster import CDNCluster, EdgeSpec
from ..models import GeoPoint, humanize_bytes
from ..observability.metrics import MetricsCollector
from ..origin.origin_server import OriginServer
from ..streaming import make_title, make_abr, StreamingSession
from .page import PAGE_HTML


# Geography reused from the main simulation so the dashboard is representative.
_ORIGIN_LOC = GeoPoint(39.04, -77.49)
_EDGES = [
    ("edge-nyc", "us-east", 40.71, -74.01),
    ("edge-sfo", "us-west", 37.77, -122.42),
    ("edge-lon", "eu-west", 51.51, -0.13),
    ("edge-fra", "eu-central", 50.11, 8.68),
    ("edge-sin", "ap-southeast", 1.35, 103.82),
    ("edge-tok", "ap-northeast", 35.68, 139.69),
]
_CLIENTS = [
    (40.71, -74.01, 0.25), (37.77, -122.42, 0.20), (51.51, -0.13, 0.20),
    (50.11, 8.68, 0.10), (1.35, 103.82, 0.15), (35.68, 139.69, 0.10),
]
_CATALOGUE = 300
_ZIPF_S = 1.1


class _Zipf:
    """Minimal Zipf sampler (see examples/simulation.py for the annotated one)."""

    def __init__(self, n: int, s: float, rng: Random):
        self.rng = rng
        weights = [1.0 / (r ** s) for r in range(1, n + 1)]
        total = sum(weights)
        self.cum: List[float] = []
        run = 0.0
        for w in weights:
            run += w / total
            self.cum.append(run)

    def sample(self) -> int:
        import bisect
        return bisect.bisect_left(self.cum, self.rng.random())


class LiveSimulation:
    """
    Drives an ever-running CDN and maintains a thread-safe metrics snapshot.

    The public surface the HTTP server uses is a single method, `snapshot()`,
    which returns the latest plain dict under the lock. Everything else runs on
    the background thread started by `start()`.
    """

    def __init__(self, tick_seconds: float = 0.5, requests_per_tick: int = 400):
        self.tick_seconds = tick_seconds
        self.requests_per_tick = requests_per_tick
        self._rng = Random(2025)
        self._zipf = _Zipf(_CATALOGUE, _ZIPF_S, self._rng)

        self._lock = threading.Lock()
        self._snapshot: Dict[str, object] = {"totals": {"requests": 0}}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Rolling event log and time-series (bounded so memory stays flat).
        self._events: Deque[Dict[str, object]] = deque(maxlen=40)

        # Cumulative totals kept HERE (so we can periodically reset the cluster's
        # collector to bound its latency-sample memory without losing lifetime
        # counts).
        self._cum = {"requests": 0, "edge": 0, "peer": 0, "origin": 0}

        # Streaming QoE aggregates.
        self._stream = {
            "sessions": 0, "qoe": 0.0, "startup": 0.0, "bitrate": 0.0,
            "rebuffer": 0.0, "playback": 0.0, "last_title": "", "last_abr": "",
        }

        self._build()

    # -- construction ----------------------------------------------------------

    def _build(self) -> None:
        self.origin = OriginServer("origin-us-east", _ORIGIN_LOC)
        for i in range(_CATALOGUE):
            size = int(4_000_000 * self._rng.uniform(0.6, 1.4))
            from ..models import ContentObject
            self.origin.publish(ContentObject(f"title-{i:04d}", size_bytes=size, ttl_seconds=300.0))

        specs = [
            EdgeSpec(eid, region, GeoPoint(lat, lon), 60_000_000, "W_TINY_LFU")
            for (eid, region, lat, lon) in _EDGES
        ]
        self.cluster = CDNCluster.build(self.origin, specs)
        self.filler = self.cluster.make_proactive_filler(top_n_per_region=20, fill_budget_fraction=0.4)

        # A couple of streaming titles for the QoE panel.
        self.titles = [make_title(f"show-{i}", duration_s=120.0) for i in range(3)]
        for t in self.titles:
            t.publish_to(self.origin)

        self.sim_time = 0.0
        self._tick = 0

    # -- lifecycle -------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _log(self, msg: str) -> None:
        self._events.append({"t": self.sim_time, "msg": msg})

    # -- the simulation loop ---------------------------------------------------

    def _run(self) -> None:
        client_cum = []
        run = 0.0
        for (lat, lon, w) in _CLIENTS:
            run += w
            client_cum.append((run, GeoPoint(lat, lon)))
        total_w = client_cum[-1][0]

        def pick_client() -> GeoPoint:
            import bisect
            x = self._rng.random() * total_w
            idx = bisect.bisect_left([c for c, _ in client_cum], x)
            return client_cum[min(idx, len(client_cum) - 1)][1]

        self._log("dashboard started — driving Zipfian traffic across 6 edges")
        while not self._stop.is_set():
            t_wall_start = time.perf_counter()

            # -- snapshot the collector's counts at tick start, so we can compute
            #    clean per-tick deltas at tick end.
            m = self.cluster.metrics
            r0, e0, p0, o0 = m.total_requests, m.edge_hits, m.peer_hits, m.origin_hits

            for _ in range(self.requests_per_tick):
                cid = f"title-{self._zipf.sample():04d}"
                self.cluster.process_request(cid, pick_client(), now=self.sim_time)
                self.sim_time += 0.02

            # -- periodic proactive fill (every ~20 ticks = the "off-peak" job)
            if self._tick > 0 and self._tick % 20 == 0:
                report = self.filler.run_fill_cycle(now=self.sim_time)
                if report.objects_placed:
                    self._log(f"proactive fill: pre-positioned {report.objects_placed} "
                              f"objects ({humanize_bytes(report.bytes_moved)})")

            # -- occasional streaming session for the QoE panel
            if self._tick % 3 == 0:
                self._run_streaming_session(pick_client())

            # -- inject / heal an edge failure to make health visible
            if self._tick > 0 and self._tick % 37 == 0:
                self._toggle_random_edge()
            self.cluster.run_health_cycle(now=self.sim_time)

            # -- this tick's deltas, then fold into lifetime cumulative counts.
            d_req = m.total_requests - r0
            d_edge = m.edge_hits - e0
            d_peer = m.peer_hits - p0
            self._cum["requests"] += d_req
            self._cum["edge"] += d_edge
            self._cum["peer"] += d_peer

            elapsed = max(1e-6, time.perf_counter() - t_wall_start)
            self._publish(d_req, d_edge, d_peer, elapsed)

            # -- bound memory: periodically start a fresh collector so its latency
            #    sample list can't grow without bound over a long-running server.
            if self._tick > 0 and self._tick % 120 == 0:
                self.cluster.metrics = MetricsCollector()

            self._tick += 1
            # sleep the remainder of the tick so updates arrive ~every tick_seconds
            time.sleep(max(0.0, self.tick_seconds - elapsed))

    def _run_streaming_session(self, client: GeoPoint) -> None:
        title = self._rng.choice(self.titles)
        abr = self._rng.choice(["throughput", "buffer", "hybrid"])
        # A moderately-constrained, slightly variable client link.
        base = self._rng.choice([6_000_000, 9_000_000, 12_000_000])
        session = StreamingSession(
            self.cluster, client, title, make_abr(abr),
            client_link=base, start_time=self.sim_time,
        )
        q = session.play()
        s = self._stream
        s["sessions"] += 1
        s["qoe"] += q.qoe_score
        s["startup"] += q.startup_delay_s
        s["bitrate"] += q.avg_bitrate_bps / 1e6
        s["rebuffer"] += q.rebuffer_time_s
        s["playback"] += q.segments_played * title.segment_duration_s
        s["last_title"] = title.title_id
        s["last_abr"] = abr

    def _toggle_random_edge(self) -> None:
        edge = self._rng.choice(self.cluster.edges)
        edge.healthy = not edge.healthy
        state = "recovered" if edge.healthy else "went DOWN"
        self._log(f"{edge.edge_id} {state}")

    # -- snapshot --------------------------------------------------------------

    def _publish(self, d_req: int, d_edge: int, d_peer: int, elapsed_s: float) -> None:
        m = self.cluster.metrics
        window_req = max(1, d_req)
        window_hit_ratio = d_edge / window_req
        window_offload = (d_edge + d_peer) / window_req
        # Requests/sec over the real tick cadence (the loop sleeps to fill
        # tick_seconds), so this reads as a steady arrival rate rather than the
        # spiky raw processing throughput.
        rps = d_req / max(elapsed_s, self.tick_seconds)

        # Requests kept off the origin over the lifetime.
        served_locally = self._cum["edge"] + self._cum["peer"]
        # Origin egress SAVED = bytes served from caches (edge hits + peer fills)
        # that therefore never had to be shipped from the origin. Summed across
        # every edge's cache stats — a real, cumulative figure.
        egress_saved = sum(
            e.cache.stats.bytes_served_from_cache for e in self.cluster.edges
        )

        edges = []
        for e in self.cluster.edges:
            snap = e.snapshot()
            served = e.served_from_edge + e.served_from_peer + e.served_from_origin
            hitr = (e.served_from_edge / served) if served else 0.0
            edges.append({
                "edge_id": e.edge_id, "region": e.region,
                "healthy": e.healthy,
                "breaker": self.cluster.health.breaker_state(e.edge_id).value
                if self.cluster.health.breaker_state(e.edge_id) else "CLOSED",
                "fill_ratio": round(e.cache.fill_ratio, 3),
                "objects": e.cache.object_count,
                "hit_ratio": round(hitr, 4),
            })

        s = self._stream
        sess = max(1, s["sessions"])
        streaming = {
            "sessions": s["sessions"],
            "avg_qoe": s["qoe"] / sess,
            "avg_startup_s": s["startup"] / sess,
            "avg_bitrate_mbps": s["bitrate"] / sess,
            "rebuffer_ratio": (s["rebuffer"] / s["playback"]) if s["playback"] else 0.0,
            "last_title": s["last_title"], "last_abr": s["last_abr"],
        }

        snap = {
            "sim_time_s": round(self.sim_time, 1),
            "totals": {
                "requests": self._cum["requests"],
                "edge_hit_ratio": round(self._cum["edge"] / max(1, self._cum["requests"]), 4),
                "offload_ratio": round(served_locally / max(1, self._cum["requests"]), 4),
                "latency_ms": {
                    "mean": round(m.latency_all.mean, 1),
                    "p50": round(m.latency_all.percentile(50), 1),
                    "p90": round(m.latency_all.percentile(90), 1),
                    "p99": round(m.latency_all.percentile(99), 1),
                },
            },
            "window": {
                "requests_per_s": rps,
                "edge_hit_ratio": round(window_hit_ratio, 4),
                "origin_offload_ratio": round(window_offload, 4),
            },
            "origin": {
                "total_fetches": self.origin.total_fetches,
                "egress_saved_mb": egress_saved / 1e6,
            },
            "edges": edges,
            "streaming": streaming,
            "events": list(self._events),
        }
        with self._lock:
            self._snapshot = snap

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            return self._snapshot


def _make_handler(sim: LiveSimulation):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server API)
            if self.path.startswith("/api/metrics"):
                body = json.dumps(sim.snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path in ("/", "/index.html"):
                body = PAGE_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def log_message(self, *args):
            # Silence the default per-request stderr logging; the dashboard is
            # noisy enough on its own terms.
            pass

    return Handler


def run(host: str = "127.0.0.1", port: int = 8000,
        tick_seconds: float = 0.5, requests_per_tick: int = 400) -> None:
    """
    Start the live simulation and serve the dashboard. Blocks until interrupted.
    Open http://{host}:{port} in a browser.
    """
    sim = LiveSimulation(tick_seconds=tick_seconds, requests_per_tick=requests_per_tick)
    sim.start()
    httpd = ThreadingHTTPServer((host, port), _make_handler(sim))
    print(f"CDN live dashboard running at http://{host}:{port}  (Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down…")
    finally:
        sim.stop()
        httpd.shutdown()
