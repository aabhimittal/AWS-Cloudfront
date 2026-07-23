# AWS CloudFront–Style CDN — a Netflix Open Connect–Inspired Reference Implementation

A **complete, in-depth, runnable** model of a modern Content Delivery Network,
built in the spirit of **AWS CloudFront** and **Netflix Open Connect** — with
several genuinely novel techniques, exhaustively commented source, deep textual
explanations, and flow diagrams throughout.

It is written in **pure Python 3.9+ standard library** — **zero dependencies** —
so it runs anywhere and every line is auditable. It is a *teaching-grade
reference*: not a production CDN, but a faithful model of the decisions a real
CDN makes on every request, with the physics (speed-of-light latency), the
algorithms (W-TinyLFU, bounded-load consistent hashing), and the strategy
(proactive pre-positioning) all modelled honestly enough to measure.

```
        ┌──────────┐   nearest, healthy, load-balanced   ┌───────────────┐
 user ─►│  Router  │ ──────────────────────────────────► │   Edge (PoP)  │
        │ (GeoDNS) │                                      │  W-TinyLFU $  │
        └──────────┘                                      └───────┬───────┘
                                                       cache miss  │
                                          ┌────────────peer fill───┤
                                          ▼                        ▼
                                   ┌─────────────┐          ┌────────────┐
                                   │ Peer Edge $ │          │  Origin    │
                                   └─────────────┘          │ (shielded) │
                                                            └────────────┘
```

---

## Table of contents

- [Why this exists](#why-this-exists)
- [The six novel approaches](#the-six-novel-approaches)
- [Architecture](#architecture)
- [The request lifecycle (the core flow)](#the-request-lifecycle-the-core-flow)
- [Quick start](#quick-start)
- [Simulation results](#simulation-results)
- [Extensions: streaming, an async edge, a live dashboard](#extensions)
- [Repository layout](#repository-layout)
- [How the latency model works](#how-the-latency-model-works)
- [Design principles](#design-principles)
- [Further reading](#further-reading)

---

## Why this exists

A CDN exists to solve one problem: **the speed of light is too slow.** A user in
Frankfurt fetching a video from a Virginia origin pays an unavoidable
~80–110 ms round-trip that no amount of engineering can remove — you cannot make
light faster, so you must move the *content* closer. That single physical fact
drives every design decision in this codebase, and the codebase models it
literally (see [latency model](#how-the-latency-model-works)).

Around that core idea sit the hard problems every real CDN must solve, each
implemented here as a small, independently testable, heavily-commented module:

| Problem | Module | Technique |
|---|---|---|
| What to evict / admit to a full cache? | `edge/eviction.py` | **W-TinyLFU** (Count-Min Sketch + SLRU) |
| How to store within a byte budget? | `edge/cache.py` | TTL + stale-while-revalidate |
| Where to serve each user from? | `routing/geo_router.py` | Haversine proximity + health |
| How to pick among nearby edges? | `routing/load_balancer.py` | **Power-of-two-choices** |
| How to shard keys stably across nodes? | `routing/consistent_hashing.py` | **Bounded-load consistent hashing** |
| How to avoid slow first requests? | `distribution/` | **Predictive proactive pre-positioning** |
| How to survive a traffic spike? | `edge/edge_server.py` | **Origin shield** (request coalescing) |
| How to update stale content? | `invalidation/invalidator.py` | Purge vs. versioned invalidation |
| How to route around failures? | `health/health_checker.py` | Probes + **circuit breaker** |

---

## The six novel approaches

These are the techniques that make this more than a toy LRU cache. Each is
explained in depth — with diagrams and benchmark evidence — in
[`docs/NOVEL_APPROACHES.md`](docs/NOVEL_APPROACHES.md).

1. **Window-TinyLFU admission** — a frequency-aware admission filter (Count-Min
   Sketch with periodic aging) in front of a Segmented-LRU. It is the *only*
   policy benchmarked here that is near-best on **all** workloads: it inherits
   LFU's scan resistance **and** LRU's adaptivity. This is the modern algorithm
   behind Caffeine and Ristretto.

2. **Bounded-load consistent hashing** — Google's 2017 refinement that keeps
   consistent hashing's stability under churn while *guaranteeing* no node
   exceeds `(1+ε)×` the average load, by walking the ring past full nodes.

3. **Predictive proactive pre-positioning** — the Open Connect idea: a streaming
   popularity predictor (dual time-decayed EWMAs + trend detection) drives an
   off-peak "fill" that pushes tomorrow's hits to the edges *before* demand,
   shifting bandwidth off the expensive peak and eliminating cold-start misses.

4. **The origin shield (request coalescing)** — collapses a thundering herd of
   simultaneous misses for the same new object into a **single** origin fetch,
   the difference between an origin that shrugs off a premiere and one that melts.

5. **Power-of-two-choices load balancing** — near-optimal balancing from two
   random samples, with none of the global-state cost of least-connections.

6. **Stale-while-revalidate** — serve a just-expired object instantly and refresh
   it off the critical path, trading a sliver of freshness for a large latency win.

---

## Architecture

The system is a set of small components with strictly one-way dependencies —
`models.py` (the shared vocabulary) at the bottom, the `CDNCluster` facade at the
top wiring everything together.

```mermaid
graph TD
    subgraph ControlPlane["Control plane"]
        HC["HealthChecker<br/>(probes + circuit breakers)"]
        INV["Invalidator<br/>(purge / versioned)"]
        PRED["PopularityPredictor<br/>(dual EWMA + trend)"]
        FILL["ProactiveFiller<br/>(off-peak pre-positioning)"]
    end

    subgraph DataPlane["Data plane (per request)"]
        R["GeoRouter<br/>proximity + health + LB"]
        LB["LoadBalancer<br/>power-of-two-choices"]
        E1["EdgeServer (PoP)<br/>Cache + W-TinyLFU"]
        E2["Peer EdgeServer<br/>Cache + W-TinyLFU"]
        O["OriginServer<br/>(source of truth)"]
    end

    CLIENT(["Client"]) --> R
    R --> LB --> E1
    E1 -- "miss: peer fill" --> E2
    E1 -- "miss: origin fetch (shielded)" --> O
    E2 -. "peer probe" .-> E1

    HC -. "health verdict" .-> R
    PRED -. "top-N per region" .-> FILL
    FILL -- "preload (off-peak)" --> E1
    FILL -- "preload (off-peak)" --> E2
    INV -- "purge / bump version" --> E1
    INV --> O
    E1 -. "observe demand" .-> PRED

    classDef cp fill:#2d3748,stroke:#90cdf4,color:#fff;
    classDef dp fill:#1a365d,stroke:#63b3ed,color:#fff;
    class HC,INV,PRED,FILL cp;
    class R,LB,E1,E2,O dp;
```

The **tiered cache hierarchy** — the reason a CDN is fast — has three levels,
each dramatically cheaper than the one below it:

```mermaid
graph LR
    C(["Client"]) -->|"~5 ms"| E["Edge cache<br/>(local, W-TinyLFU)"]
    E -->|"miss → ~11 ms"| P["Peer edge<br/>(same region)"]
    P -->|"miss → ~108 ms"| O["Origin<br/>(far away, expensive)"]
    style E fill:#22543d,stroke:#68d391,color:#fff
    style P fill:#744210,stroke:#f6e05e,color:#fff
    style O fill:#742a2a,stroke:#fc8181,color:#fff
```

Full component-by-component detail, with every flow diagram, is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## The request lifecycle (the core flow)

This is the single most important control flow in the project — implemented in
`EdgeServer.handle_request` and orchestrated by `CDNCluster.process_request`:

```mermaid
flowchart TD
    START([Client request]) --> ROUTE{"Router:<br/>healthy edge<br/>available?"}
    ROUTE -->|no| FAIL([Fail: total outage])
    ROUTE -->|yes| BREAK{"Circuit breaker<br/>allows?"}
    BREAK -->|no| FAIL2([Fail over / error])
    BREAK -->|yes| LOOKUP{"Local cache<br/>lookup"}

    LOOKUP -->|HIT fresh| SERVE1([Serve from edge ~5ms])
    LOOKUP -->|STALE| SWR["Serve stale NOW +<br/>async revalidate"]
    SWR --> SERVE2([Serve from edge ~5ms])
    LOOKUP -->|MISS / EXPIRED| PEER{"Peer holds<br/>a fresh copy?"}

    PEER -->|yes| PFILL["Fill from peer,<br/>store locally"]
    PFILL --> SERVE3([Serve ~11ms · PEER_HIT])
    PEER -->|no| SHIELD["Origin fetch<br/>(shield: coalesce<br/>concurrent misses)"]

    SHIELD -->|got bytes| STORE["Store locally<br/>(conditional 304 if stale)"]
    STORE --> SERVE4([Serve ~108ms · MISS])
    SHIELD -->|origin error| ERR([Error])

    style SERVE1 fill:#22543d,stroke:#68d391,color:#fff
    style SERVE2 fill:#22543d,stroke:#68d391,color:#fff
    style SERVE3 fill:#744210,stroke:#f6e05e,color:#fff
    style SERVE4 fill:#742a2a,stroke:#fc8181,color:#fff
```

---

## Quick start

No installation or dependencies required — just Python 3.9+.

```bash
# 1. Run the end-to-end simulation (the guided tour of every feature)
python examples/simulation.py
#   ...or:  make sim

# 2. Run the test suite (70 tests; uses pytest if present, else the stdlib runner)
python tests/run_tests.py
#   ...or:  make test

# 3. Explore the extensions
python examples/streaming_demo.py     # adaptive-bitrate streaming + QoE
python examples/async_demo.py         # real concurrency + request coalescing
python examples/dashboard.py          # live metrics dashboard → http://127.0.0.1:8000
```

Use it as a library:

```python
from cdn import CDNCluster, EdgeSpec, OriginServer, ContentObject, GeoPoint

# One origin in Virginia, a catalogue of one movie.
origin = OriginServer("origin-us-east", GeoPoint(39.0, -77.5))
origin.publish(ContentObject("movie-42", size_bytes=8_000_000))

# Two edges: New York and London, each with a 200 MB W-TinyLFU cache.
# candidate_pool=1 forces strict nearest-edge routing for a deterministic demo.
cluster = CDNCluster.build(origin, [
    EdgeSpec("edge-nyc", "us-east", GeoPoint(40.7, -74.0), 200_000_000),
    EdgeSpec("edge-lon", "eu-west", GeoPoint(51.5, -0.1), 200_000_000),
], candidate_pool=1)

# First request: cold miss, fetched from origin. Second: warm edge hit.
r1 = cluster.process_request("movie-42", GeoPoint(40.7, -74.0), now=0.0)
r2 = cluster.process_request("movie-42", GeoPoint(40.7, -74.0), now=1.0)
print(r1.status.value, round(r1.latency_ms, 1), "ms")   # MISS  ~80 ms (8 MB from origin)
print(r2.status.value, round(r2.latency_ms, 1), "ms")   # HIT   ~7 ms (local edge)
```

---

## Simulation results

`examples/simulation.py` is a deterministic (fixed-seed), reproducible tour that
drives realistic **Zipfian** traffic across six globally-distributed edges. The
numbers below are what it prints — real output, not aspirational.

### Reactive vs. proactive — where pre-positioning wins

Pre-positioning's benefit is concentrated at the **cold-start moment** (a
premiere, a cache flush, a new edge). Over a long steady peak the two strategies
converge — which is exactly why real CDNs use **both**.

| Metric | Reactive (cold) | Proactive (pre-warmed) |
|---|---|---|
| Edge hit ratio — **flash window** (opening minutes) | 38.2% | **41.2%** (+3.0 pts) |
| Edge hit ratio — full peak (after warm-up) | 52.0% | 51.9% (converged) |

### The thundering herd & the origin shield

A brand-new title goes live; 2,000 requests hit **each** of the 6 edges at the
same instant, before any edge holds the bytes. How many stampede the origin?

| Regime | Origin fetches (of 12,000 requests) |
|---|---|
| Reactive, **no** origin shield (thundering herd) | **12,000** |
| Reactive, origin shield ON (request coalescing) | **6** |
| Proactive (pre-positioned overnight) | **0** |

### Eviction policy *character* (isolated cache-level benchmark)

Higher is better. The point is not a single winner but that **W-TinyLFU is the
only policy near-best across all three workloads** — LFU's scan resistance *and*
LRU's adaptivity in one policy:

| Workload | FIFO | LRU | LFU | **W-TinyLFU** |
|---|---|---|---|---|
| STATIONARY (fixed hot set) | 63.7% | 68.8% | 73.1% | **73.3%** |
| SCAN (hot set + unique flood) | 41.5% | 47.4% | **61.1%** | 58.6% |
| SHIFT (hot set replaced midway) | 83.3% | 86.6% | 46.0% | **87.6%** |

> LFU wins SCAN by a hair but *collapses* on SHIFT (46%); LRU handles SHIFT but
> is wrecked by SCAN. W-TinyLFU is the only column without a weak spot.

---

## Extensions

Three larger features build on the core — each reusing the caches, routing,
origin, and proactive filler unchanged, and each still **pure standard library**.
Full detail (with diagrams) is in [`docs/EXTENSIONS.md`](docs/EXTENSIONS.md).

### 1. Adaptive-bitrate (HLS) streaming — `cdn.streaming`

Real ABR video: titles are published as a **ladder of renditions** (240p…4K) cut
into cacheable **segments**, described by genuine **HLS `.m3u8` manifests**. A
playback session runs one of three ABR algorithms (throughput / buffer-based /
hybrid), models the client buffer, and reports **Quality of Experience** (startup
delay, rebuffering, average bitrate, QoE score). Every segment is just a
`ContentObject`, so W-TinyLFU, tiered caching, and proactive fills apply to video
unchanged. `python examples/streaming_demo.py`.

At scale the CDN's value is stark — 40 viewers of a new episode:

| Strategy | Peak origin egress |
|---|---|
| Reactive (cold caches) | 0.28 GB |
| Proactive (pre-positioned overnight) | **0.00 GB** (−100%) |

### 2. A real asyncio edge with request coalescing — `cdn.aio`

Where the sync edge only *counts* the origin shield, the async edge *demonstrates*
it: concurrent misses genuinely overlap on the event loop, and all but the first
**coalesce onto a single in-flight origin fetch** (`asyncio.Future` single-flight).
`python examples/async_demo.py`:

| Scenario | Origin fetches |
|---|---|
| 2,000 concurrent requests, **same** new key | **1** (1,999 coalesced, ~one fetch's wall time) |
| 2,000 concurrent requests, 200 distinct keys | **200** (one per distinct object) |
| 5,000 concurrent cached requests | 0 (~40,000 req/s on one thread) |

### 3. A live metrics dashboard — `cdn.dashboard`

A background simulation thread + a stdlib HTTP server serve a self-updating,
dependency-free web dashboard: live stat tiles, a hand-rolled canvas sparkline,
per-edge health, streaming QoE, and an event log. `python examples/dashboard.py`,
then open http://127.0.0.1:8000.

![CDN live dashboard](docs/images/dashboard.png)

---

## Repository layout

```
AWS-Cloudfront/
├── src/cdn/
│   ├── models.py                     # Shared vocabulary: content, requests, geo, latency physics
│   ├── cluster.py                    # CDNCluster facade — wires everything, process_request()
│   ├── edge/
│   │   ├── cache.py                  # Byte-budgeted cache: TTL, stale-while-revalidate, admission
│   │   ├── eviction.py               # FIFO / LRU / LFU / W-TinyLFU + Count-Min Sketch
│   │   └── edge_server.py            # PoP: request lifecycle, peer fill, origin shield
│   ├── origin/origin_server.py       # Source of truth: fetch, 304 revalidation, versioning
│   ├── routing/
│   │   ├── geo_router.py             # Proximity + health + load-balanced edge selection
│   │   ├── load_balancer.py          # Round-robin / least-conn / power-of-two-choices
│   │   └── consistent_hashing.py     # Hash ring + virtual nodes + bounded loads
│   ├── distribution/
│   │   ├── popularity_predictor.py   # Streaming dual-EWMA popularity + trend detection
│   │   └── proactive_filler.py       # Off-peak predictive pre-positioning (Open Connect)
│   ├── invalidation/invalidator.py   # Active purge vs. passive versioned invalidation
│   ├── health/health_checker.py      # Probes with hysteresis + circuit breaker
│   ├── observability/metrics.py      # Hit ratios, offload, latency percentiles
│   ├── streaming/                    # [ext] HLS manifests, ABR algorithms, playback + QoE
│   ├── aio/                          # [ext] asyncio edge + origin with real coalescing
│   └── dashboard/                    # [ext] live HTTP metrics dashboard (stdlib only)
├── examples/
│   ├── simulation.py                 # The deterministic end-to-end guided tour
│   ├── streaming_demo.py             # HLS + ABR + QoE
│   ├── async_demo.py                 # real concurrency + coalescing
│   └── dashboard.py                  # launch the live dashboard
├── tests/                            # 70 tests (pytest-compatible + stdlib runner)
├── docs/
│   ├── ARCHITECTURE.md               # Deep component design + all flow diagrams
│   ├── NOVEL_APPROACHES.md           # The six novel techniques, explained with evidence
│   └── EXTENSIONS.md                 # Streaming, async edge, and dashboard deep dive
├── pyproject.toml · Makefile · LICENSE
```

---

## How the latency model works

Every "network hop" in the simulation is priced by the same physically-grounded
model (`models.py`), so the edge-vs-origin latency gap is real, not arbitrary:

- **Propagation** — the hard floor. Signals travel through fibre at ~⅔ c
  (~200,000 km/s). A round trip therefore costs `distance_km × 0.01 ms/km`.
  This is the term a CDN attacks by shortening `distance_km`.
- **Transfer** — `bytes × 8 / bandwidth`. Small objects are propagation-bound;
  large 4K segments over a thin link are transfer-bound.
- **Processing** — a small fixed per-hop term (queueing, lookup).

```
latency(hop) = distance_km × 0.01 ms/km          (propagation, round trip)
             + size_bits / bandwidth               (transfer)
             + processing                          (fixed)
```

That is why an edge hit near the user is ~5 ms while an origin fetch across an
ocean is ~108 ms — a **20×** difference the whole system is engineered to exploit.

---

## Design principles

- **Zero dependencies.** Everything is stdlib. The "network" is modelled with an
  in-process latency function, keeping the codebase runnable and auditable while
  exercising the same control flow a distributed CDN would.
- **One-way dependency graph.** `models.py` imports nothing from the package;
  higher layers build on lower ones. No import cycles, ever.
- **Separation of concerns.** The cache knows *bytes and time*; the policy knows
  *value*; the edge knows *the network*; the router knows *geography and health*.
  Each is testable in isolation, and each is one small file.
- **Deterministic.** Every source of randomness threads an explicit seed, so
  simulations and tests are perfectly reproducible.
- **Honesty over hype.** The benchmarks show where each technique wins *and where
  it doesn't* — proactive fills converge with reactive over a long peak; LFU beats
  W-TinyLFU on a purely stationary scan. Real trade-offs, measured.

---

## Further reading

- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — every component in depth,
  with the full set of flow diagrams (request lifecycle, tiered cache, routing,
  health state machine, proactive fill cycle, invalidation).
- **[`docs/NOVEL_APPROACHES.md`](docs/NOVEL_APPROACHES.md)** — the six novel
  techniques, each with the problem it solves, how it works, a diagram, and the
  benchmark evidence.
- **The source itself** — every module opens with a long docstring explaining the
  *why*, and the code is commented at the density of a textbook. Reading
  `edge/eviction.py` top to bottom is a complete tutorial on modern cache
  admission.

---

## License

MIT — see [`LICENSE`](LICENSE).
