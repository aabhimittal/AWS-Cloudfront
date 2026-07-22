# Architecture — a component-by-component deep dive

This document explains **how the CDN is built and why**, component by component,
with a flow diagram for every non-trivial control path. It complements the
inline source comments (which explain the *code*) by explaining the *system*.

Read the [README](../README.md) first for the high-level picture. Read
[NOVEL_APPROACHES.md](NOVEL_APPROACHES.md) for the deep algorithmic detail on the
techniques summarised here.

## Contents

1. [The dependency graph & why it matters](#1-the-dependency-graph--why-it-matters)
2. [Data model (`models.py`)](#2-data-model-modelspy)
3. [The edge: cache, eviction, and the request lifecycle](#3-the-edge)
4. [The origin & the tiered-cache economics](#4-the-origin--tiered-cache-economics)
5. [Routing: proximity, health, and load balancing](#5-routing)
6. [Distribution: prediction & proactive pre-positioning](#6-distribution)
7. [Resilience: health checks & circuit breakers](#7-resilience)
8. [Invalidation](#8-invalidation)
9. [Observability](#9-observability)
10. [The cluster facade — how it all wires together](#10-the-cluster-facade)

---

## 1. The dependency graph & why it matters

The single most important architectural decision is that dependencies flow **one
way only**. `models.py` — the shared vocabulary — imports nothing else in the
package. Every higher layer builds on the ones beneath it, and the `CDNCluster`
facade sits on top wiring them together.

```mermaid
graph TD
    MODELS["models.py<br/>(vocabulary: Content, Request, Geo, latency)"]
    EVICT["edge/eviction.py"]
    CACHE["edge/cache.py"]
    ORIGIN["origin/origin_server.py"]
    EDGE["edge/edge_server.py"]
    LB["routing/load_balancer.py"]
    RING["routing/consistent_hashing.py"]
    ROUTER["routing/geo_router.py"]
    PRED["distribution/popularity_predictor.py"]
    FILL["distribution/proactive_filler.py"]
    HEALTH["health/health_checker.py"]
    INV["invalidation/invalidator.py"]
    METRICS["observability/metrics.py"]
    CLUSTER["cluster.py (facade)"]

    EVICT --> MODELS
    CACHE --> EVICT
    CACHE --> MODELS
    ORIGIN --> MODELS
    EDGE --> CACHE
    EDGE --> ORIGIN
    LB --> MODELS
    RING --> MODELS
    ROUTER --> LB
    PRED --> MODELS
    FILL --> EDGE
    FILL --> PRED
    HEALTH --> MODELS
    INV --> EDGE
    METRICS --> MODELS
    CLUSTER --> ROUTER
    CLUSTER --> EDGE
    CLUSTER --> HEALTH
    CLUSTER --> FILL
    CLUSTER --> INV
    CLUSTER --> METRICS
```

**Why this matters:** with an acyclic, one-way graph there are never import
cycles, every module can be unit-tested in isolation (you can test the cache
without a network, the router without a cache), and a reader can start at any
leaf and understand it completely without holding the whole system in their head.

---

## 2. Data model (`models.py`)

Every other module speaks in terms of the dataclasses defined here. The key ones:

- **`GeoPoint`** — an immutable lat/lon with a `distance_km_to` method using the
  **Haversine formula** (great-circle distance). We do *not* use flat Euclidean
  distance because latitude/longitude are angles on a sphere; treating them as a
  plane mis-routes users near the poles and across the antimeridian.
- **`ContentObject`** — a cacheable unit (a video segment, manifest, image). Its
  `version`/`etag` are the mechanism for both revalidation and versioned
  invalidation; `ttl_seconds` is the central freshness knob.
- **`Request` / `Response`** — a request carries the client's geography (so the
  router can find the nearest edge) and a timestamp (passed explicitly so
  simulations run on a virtual clock). A response carries rich diagnostics — the
  `status`, the `hop_path`, the `latency_ms` — because in a CDN the interesting
  question is always *where did the bytes come from and how long did it take*.

### The latency model — the physics that makes it all meaningful

```
latency(hop) = propagation + transfer + processing
             = distance_km × 0.01 ms/km          (round-trip, fibre @ ⅔c)
             + (size_bytes × 8) / bandwidth        (time to push the bytes)
             + processing_ms                       (fixed per-hop overhead)
```

Propagation is the **hard physical floor** — no engineering beats the speed of
light through the fibre between two points. A CDN attacks it by shrinking
`distance_km` (moving content to an edge near the user). Modelling this term
literally is what makes the ~5 ms edge hit vs. ~108 ms origin fetch in this
project *physically grounded* rather than arbitrary.

---

## 3. The edge

The edge (a "Point of Presence" / PoP) is where the CDN meets the user. It is
three cooperating pieces with a clean division of labour:

> **The cache knows *bytes and time*. The policy knows *value*. The edge knows
> *the network*.** This separation is the backbone of the whole design.

### 3a. Eviction & admission (`edge/eviction.py`)

A finite cache must decide **what to throw away** (eviction) and **whether a
newcomer even deserves to displace an incumbent** (admission). Four policies
implement one interface: `FIFO`, `LRU`, `LFU`, and the modern **W-TinyLFU**. The
last is the centrepiece and is explained fully in
[NOVEL_APPROACHES.md §1](NOVEL_APPROACHES.md#1-window-tinylfu).

### 3b. The cache (`edge/cache.py`)

A byte-budgeted store with TTL freshness and **stale-while-revalidate**. Its read
path is the hottest code in the system:

```mermaid
flowchart TD
    GET([cache.get id, now]) --> PRESENT{"Present in store?"}
    PRESENT -->|no| MISS([MISS])
    PRESENT -->|yes| FRESH{"now < expires_at?"}
    FRESH -->|yes| HIT([HIT — record access, serve])
    FRESH -->|no| STALEWIN{"within stale window<br/>AND stale-serving on?"}
    STALEWIN -->|yes| STALE([STALE — serve now,<br/>flag revalidate])
    STALEWIN -->|no| EXPIRED([EXPIRED — treat as miss,<br/>bytes kept for refresh])
```

The **write path** (`put`) is where the byte budget meets the admission policy:
it refreshes an existing key in place; rejects an object larger than the whole
cache; and otherwise evicts policy-chosen victims until the newcomer fits —
consulting `should_admit` before each eviction so a frequency-aware policy can
protect a valuable incumbent from a worthless newcomer.

### 3c. The request lifecycle (`edge/edge_server.py`)

The tiered cascade — local → peer → origin — each tier cheaper than the next:

```mermaid
sequenceDiagram
    participant C as Client
    participant E as Edge
    participant P as Peer edge
    participant O as Origin

    C->>E: request(content_id)
    Note over E: 1. Local cache lookup
    alt HIT (fresh)
        E-->>C: bytes (~5 ms) · HIT
    else STALE
        E-->>C: stale bytes (~5 ms) · STALE
        E->>O: async revalidate (off critical path)
    else MISS / EXPIRED
        Note over E: 2. Peer fill
        E->>P: does a sibling hold it fresh?
        alt Peer HIT
            P-->>E: bytes
            E->>E: store locally
            E-->>C: bytes (~11 ms) · PEER_HIT
        else No peer has it
            Note over E: 3. Origin fetch (behind the shield)
            E->>O: fetch (conditional if stale copy held)
            O-->>E: bytes (or 304 Not Modified)
            E->>E: store locally
            E-->>C: bytes (~108 ms) · MISS
        end
    end
```

Two production-grade touches live here:

- **Peer fill** — a miss asks sibling edges *before* the far origin. A fill from a
  peer 50 km away beats a fetch from an origin 8,000 km away. Crucially, a peer
  *probe* only asks "do you already have this fresh?" — it never asks the peer to
  go to origin on our behalf, which would turn one miss into a fan-out storm.
- **The origin shield** — see [§4](#4-the-origin--tiered-cache-economics) and
  [NOVEL_APPROACHES.md §4](NOVEL_APPROACHES.md#4-the-origin-shield).

---

## 4. The origin & tiered-cache economics

The origin is the authoritative home of the content and the part you want to talk
to *least*: it is far away (slow), expensive to scale (its egress bandwidth is the
cost a CDN exists to avoid), and a single point of contention. Every request the
edges absorb is money and latency saved here — which is why **hit ratio is the
headline metric** and **origin offload is the CDN's value stated in one number**.

The origin models three realistic behaviours the rest of the system must cope
with:

1. **Latency** proportional to distance and object size (so "going to origin"
   genuinely hurts).
2. **Conditional revalidation** — an edge sends its `etag`; if still current the
   origin returns a cheap **304 Not Modified** (no bytes shipped) instead of
   re-transferring the whole object. This is what makes long-lived-but-revalidated
   caching efficient.
3. **Versioning** — publishing a new version changes the `etag`, which is how
   content updates (and versioned invalidations) ripple outward pull-style.

---

## 5. Routing

The router is the CDN's front door: **which edge should serve this client?** A
three-stage filter, each stage narrowing the field:

```mermaid
flowchart LR
    REQ([Client request<br/>+ geography]) --> S1{"Stage 1:<br/>drop UNHEALTHY edges"}
    S1 --> S2["Stage 2:<br/>rank by great-circle<br/>distance, keep K nearest"]
    S2 --> S3["Stage 3:<br/>load balancer picks<br/>one of the K"]
    S3 --> OUT([Chosen edge<br/>+ first-mile latency])
```

- **Stage 1 (health)** reads a *live* health getter, never a stale snapshot, so
  routing always reflects the current verdict from the health subsystem.
- **Stage 2 (proximity)** is the dominant latency lever — propagation delay is
  bounded by distance, so nearest-is-best. But we keep the K nearest, not just
  the single closest, because…
- **Stage 3 (load balancing)** spreads across that small pool so one momentarily
  hot edge doesn't tank tail latency. The default is **power-of-two-choices**
  (see [NOVEL_APPROACHES.md §5](NOVEL_APPROACHES.md#5-power-of-two-choices)).

**Consistent hashing** (`routing/consistent_hashing.py`) is a separate routing
tool for *content sharding* — mapping a content id deterministically to an owning
node so that node becomes its natural cache owner. Its **bounded-load** variant is
covered in [NOVEL_APPROACHES.md §2](NOVEL_APPROACHES.md#2-bounded-load-consistent-hashing).

---

## 6. Distribution

This is the "Netflix-inspired" heart: making requests *not miss in the first
place* by pre-positioning content ahead of demand.

### The off-peak fill cycle

```mermaid
flowchart TD
    START([Off-peak trough<br/>e.g. 4am]) --> LOOP{"For each region"}
    LOOP --> TOPN["Predictor: top-N<br/>content ids for this region"]
    TOPN --> RESOLVE["Resolve ids → ContentObjects<br/>from origin catalogue"]
    RESOLVE --> PLAN{"For each edge in region"}
    PLAN --> CHECK{"Already fresh?<br/>Within fill budget?<br/>Region-affinity OK?"}
    CHECK -->|yes to all| PRELOAD["edge.preload(content)<br/>(zero client latency)"]
    CHECK -->|no| SKIP["Skip (record reason)"]
    PRELOAD --> PLAN
    SKIP --> PLAN
    PLAN --> LOOP
    LOOP --> REPORT([FillReport:<br/>what moved where])
```

Two pieces make it work:

- **`PopularityPredictor`** — a streaming estimator keeping two time-decayed
  EWMAs per content id (a *fast* one for bursts, a *slow* one for baseline),
  normalised by their half-lives to yield a comparable **trend** signal. O(1)
  memory per id, no history stored. Per-region *and* global, because popularity is
  geographic. Detail in
  [NOVEL_APPROACHES.md §3](NOVEL_APPROACHES.md#3-predictive-proactive-pre-positioning).
- **`ProactiveFiller`** — plans and executes the fill, guarded by a per-edge fill
  budget (don't starve the reactive tail), idempotence (skip what's already
  present), region-affinity, and optional trend gating.

---

## 7. Resilience

Two classic reliability patterns keep the router's view of "who can serve"
honest.

### Health checks with hysteresis

A *single* failed probe is a bad reason to evict an edge (transient blips happen).
So we require **N consecutive failures** to mark it down and **M consecutive
successes** to bring it back — different thresholds (hysteresis) to prevent
"flapping".

### The circuit breaker — a three-state machine

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN: failures ≥ threshold
    OPEN --> HALF_OPEN: cooldown elapsed
    HALF_OPEN --> CLOSED: successes ≥ threshold
    HALF_OPEN --> OPEN: a trial request fails
    note right of CLOSED: normal — requests flow
    note right of OPEN: tripped — edge out of rotation
    note right of HALF_OPEN: trial — a few requests test recovery
```

Health checks give a slow, steady "is it alive?" signal; the circuit breaker
gives a fast, reactive "is it failing *right now*?" signal from live request
outcomes. An edge is routable only when **both** agree it is good
(`HealthChecker.is_routable`).

---

## 8. Invalidation

> *"There are only two hard things in Computer Science: cache invalidation and
> naming things."*

Two strategies with opposite trade-offs, both implemented:

```mermaid
flowchart LR
    subgraph Active["Active PURGE — fast, costly"]
        CP["Control plane"] -->|"drop X now"| EA1["Edge 1"]
        CP -->|"drop X now"| EA2["Edge 2"]
        CP -->|"drop X now"| EA3["Edge N"]
    end
    subgraph Passive["VERSIONED — cheap, TTL-bounded"]
        OB["Origin: bump X → v7"] -.->|"edges learn on<br/>next revalidate"| EB1["Edge 1"]
        OB -.-> EB2["Edge 2"]
    end
```

- **Purge** — broadcast "drop this key" to every edge; effective in seconds but
  costs O(edges) *per key* and does not scale to millions of objects.
- **Versioned** — bump the version at the origin and touch **zero** edges; they
  discover the new bytes lazily on their next revalidation. Free to trigger,
  scales infinitely, but only as fast as the TTL.

The pragmatic rule the module encourages: **version everything, reserve active
purge for the rare urgent case.**

---

## 9. Observability

`MetricsCollector` folds every `Response` into the numbers that actually matter:

- **Hit ratio** (edge / peer / origin breakdown) — the master efficiency metric.
- **Origin offload** — the fraction kept off the origin; the CDN's value in one
  number.
- **Latency percentiles** (p50/p90/p99) — because averages lie. A CDN can have a
  great mean while the p99 (cold caches, distant origins) is miserable, and the
  tail is where user-perceived quality lives.

---

## 10. The cluster facade

`CDNCluster` is a thin coordinator that owns the origin, edges, router, health
checker, predictor, and metrics, and exposes one method — `process_request` —
that drives the whole stack in the correct order. `CDNCluster.build` performs all
the cross-wiring (peer mesh, router registration with live health getters, health
probes) once and correctly, so consumers just build a cluster and call
`process_request`.

```mermaid
sequenceDiagram
    participant App
    participant Cluster
    participant Router
    participant Health
    participant Pred as Predictor
    participant Edge
    participant Metrics

    App->>Cluster: process_request(id, client_geo, now)
    Cluster->>Router: route(request)
    Router-->>Cluster: RouteDecision (edge + first-mile latency)
    Cluster->>Health: is_routable(edge, now)?
    Health-->>Cluster: yes
    Cluster->>Pred: observe(id, region, now)
    Cluster->>Edge: handle_request(request)
    Edge-->>Cluster: Response (edge/peer/origin, latency)
    Cluster->>Cluster: latency += first-mile
    Cluster->>Health: record_request_result(success)
    Cluster->>Metrics: record(response)
    Cluster-->>App: Response
```

The subtle part is **latency composition**: the router owns the first mile
(client→edge) and the edge owns everything from itself upward (serve / peer-fill /
origin-fetch). The cluster adds the two so the client's reported latency reflects
the entire journey.

---

For the algorithms themselves — W-TinyLFU, bounded-load hashing, the predictor,
the shield, power-of-two, stale-while-revalidate — continue to
**[NOVEL_APPROACHES.md](NOVEL_APPROACHES.md)**.
