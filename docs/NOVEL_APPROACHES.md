# Novel Approaches — the techniques, in depth

This CDN goes well beyond a naive LRU cache behind a round-robin balancer. This
document explains the six techniques that make it interesting, each with: the
**problem** it solves, **how it works**, a **diagram**, and the **benchmark
evidence** from `examples/simulation.py`.

| # | Technique | Where | The one-line reason it matters |
|---|---|---|---|
| 1 | [Window-TinyLFU](#1-window-tinylfu) | `edge/eviction.py` | Scan resistance **and** adaptivity in one policy |
| 2 | [Bounded-load consistent hashing](#2-bounded-load-consistent-hashing) | `routing/consistent_hashing.py` | Stable sharding with a *guaranteed* load cap |
| 3 | [Predictive proactive pre-positioning](#3-predictive-proactive-pre-positioning) | `distribution/` | Warm the cache *before* demand arrives |
| 4 | [The origin shield](#4-the-origin-shield) | `edge/edge_server.py` | Collapse a thundering herd to one fetch |
| 5 | [Power-of-two-choices](#5-power-of-two-choices) | `routing/load_balancer.py` | Near-optimal balancing, near-zero cost |
| 6 | [Stale-while-revalidate](#6-stale-while-revalidate) | `edge/cache.py` | Instant serve now, refresh off the critical path |

---

## 1. Window-TinyLFU

### The problem

A finite cache must decide **which item to evict** and — more subtly — **whether a
newcomer even deserves to displace an incumbent** (admission). The classics each
have a fatal weakness:

- **LRU** exploits recency but is destroyed by a *scan*: a flood of unique,
  never-repeated requests (a crawler, a live event's long tail) walks straight
  through the cache and evicts the genuinely hot set.
- **LFU** exploits frequency and resists scans, but *never forgets*: yesterday's
  hero keeps its high count and squats in the cache long after interest has died
  ("cache pollution"), so it adapts terribly when popularity **shifts**.

### How W-TinyLFU works

W-TinyLFU (the algorithm behind Caffeine and Ristretto) combines a small **window
LRU**, a **Segmented-LRU** main cache, and a frequency-estimating **Count-Min
Sketch** with periodic aging, to get the best of both:

```
                    ┌──────────────── W-TinyLFU ────────────────┐
   new item ──────► │  WINDOW LRU (~1%)                          │
                    │       │ overflow → window-victim            │
                    │       ▼                                     │
                    │  ┌─ TinyLFU admission contest ─┐            │
                    │  │ sketch.freq(window-victim)  │            │
                    │  │        vs                    │            │
                    │  │ sketch.freq(main-victim)?    │            │
                    │  └──────────────┬───────────────┘           │
                    │   keep the more popular, evict the loser    │
                    │       │                                      │
                    │       ▼                                      │
                    │  MAIN cache = Segmented LRU (~99%):          │
                    │     probation (20%) ──hit──► protected (80%) │
                    └──────────────────────────────────────────────┘
```

- **New items always enter the window unconditionally.** This is the crucial fix
  over naive TinyLFU: a newcomer has ~zero observed frequency, so gating its entry
  on "beat an incumbent" would mean it could *never* get cached (the cold-start
  problem). The window is a low-stakes staging area.
- **The admission contest happens at eviction, not insertion.** When the window
  overflows, its LRU victim *challenges* the main cache's victim. The Count-Min
  Sketch estimates both frequencies; the more popular survives. This is what
  filters out one-hit-wonders before they can pollute the main cache.
- **The Count-Min Sketch ages.** Every ~`10×capacity` increments, all counters
  halve. This bounded decay is what lets the sketch track *current* demand rather
  than all-time demand — the mechanism LFU lacks. (Getting this cadence right
  matters: an early draft aged ~8× too slowly and crippled adaptivity.)
- **Segmented-LRU protects proven content.** An item that earns a *second* hit on
  probation graduates to *protected*, shielded from eviction until it falls back.

### The evidence

Isolated cache-level benchmark (Phase 3 of the simulation), hit ratio, higher is
better:

| Workload | FIFO | LRU | LFU | **W-TinyLFU** |
|---|---|---|---|---|
| STATIONARY (fixed hot set) | 63.7% | 68.8% | 73.1% | **73.3%** |
| SCAN (hot set + unique flood) | 41.5% | 47.4% | **61.1%** | 58.6% |
| SHIFT (hot set replaced midway) | 83.3% | 86.6% | 46.0% | **87.6%** |

Read the columns: **LFU collapses on SHIFT (46%)**; **LRU is wrecked by SCAN
(47%)**. W-TinyLFU is the *only* policy with no weak spot — it inherits LFU's scan
resistance and LRU's adaptivity simultaneously. That is why it is the recommended
default edge policy.

> Tested by `test_wtinylfu_resists_scan_better_than_lru` and
> `test_wtinylfu_adapts_to_shift_better_than_lfu`.

---

## 2. Bounded-load consistent hashing

### The problem

To make a node the natural cache owner of a content id, we need a mapping
`id → node` that is **deterministic** *and* **stable under churn** — adding or
removing a node should remap only a small fraction of keys. Plain `hash(id) % N`
fails catastrophically: changing `N` reshuffles almost every key, invalidating the
whole cache at once.

Consistent hashing solves stability by placing nodes and keys on a ring; a key is
owned by the next node clockwise, so adding/removing a node disturbs only O(K/N)
keys. **Virtual nodes** (many ring points per physical node) smooth the load. But
even then, a hot key or unlucky hash can *overload* one node.

### How bounded loads works (Google, 2017)

Add a hard cap: no node may exceed `(1+ε) × average` load. When a key's
first-choice node is at capacity, **keep walking the ring** to the next node with
spare room.

```
   ring position 0 ───────────────────────────────► wraps to 0
        ●A1        ○key        ●B1(full)   ●A2      ●C1
                    └─ owner would be B1, but B1 is at its cap →
                       walk on: A2 has room → assign to A2
```

This preserves consistent hashing's stability (still only O(K/N) remapped on
churn) while **guaranteeing** no node is ever more than `(1+ε)×` the average —
"usually balanced" becomes "provably bounded, even under an adversarial or hot-key
workload." Implemented in `HashRing.get_node_bounded`.

### The evidence

- `test_hash_ring_distributes_reasonably` — with 200 vnodes over 4 nodes, no node
  strays far from its 25% share.
- `test_removing_node_remaps_few_keys` — removing 1 of 4 nodes remaps well under
  half the keys (≈ the departed node's share), *not* almost all of them.
- `test_bounded_load_respects_capacity` — under bounded-load placement, **no node
  exceeds the `(1+ε)` cap**, asserted directly.

---

## 3. Predictive proactive pre-positioning

### The problem

Ordinary CDNs are **reactive**: content lands in an edge only *after* a user
requests it and eats a slow cold-origin miss. But watched traffic is
extraordinarily predictable at the population level, and networks have a strong
diurnal cycle (a nightly peak, a quiet 4am trough where bandwidth is nearly free).
Netflix Open Connect exploits both: **predict** tomorrow's hits and **push** them
to edges during the off-peak trough, *before* demand arrives.

### How it works — two cooperating pieces

**The popularity predictor** keeps two time-decayed EWMAs per content id:

```
   fast EWMA  ▁▁▂▅█▇▅▃▂   short half-life — reacts to bursts
   slow EWMA  ▁▁▁▂▃▄▅▅▅   long half-life  — captures the baseline
   trend = (fast / fast_hl) / (slow / slow_hl)   ← normalised → comparable rates
```

Each request adds a fixed increment; between events the value decays toward zero
(computed *lazily* on next touch, so there is no background "tick everything"
loop). This is an EWMA over an irregular event stream in **O(1) time and memory
per id** — no history stored. The two EWMAs are **normalised by their half-lives**
so they estimate the same underlying *rate*; their ratio is a genuine trend
signal (rising vs. cooling). Everything is tracked per-region as well as globally,
because popularity is geographic.

> Why decay instead of a sliding window? A window must store and expire every
> event in it (memory ∝ traffic). Exponential decay achieves the same
> "recent-matters-more" effect with a single float per id and a closed-form
> update — the standard choice for streaming popularity.

**The proactive filler** turns the predictor's top-N-per-region into concrete
pre-positioning actions during the off-peak trough (see the fill-cycle diagram in
[ARCHITECTURE.md §6](ARCHITECTURE.md#6-distribution)), guarded by a per-edge fill
budget, idempotence, region-affinity, and optional trend gating.

### The evidence

Pre-positioning's benefit is **concentrated at the cold-start moment** and in
**shifting peak bandwidth off-peak** — and the simulation is honest about the fact
that over a long steady peak, reactive caching catches up:

| Metric | Reactive (cold) | Proactive (pre-warmed) |
|---|---|---|
| Edge hit ratio — flash window (opening minutes) | 38.2% | **41.2%** (+3.0 pts) |
| Edge hit ratio — full peak (converged) | 52.0% | 51.9% |

The dramatic win shows up when a **new** title goes live (no cache history) — see
the origin shield below, where pre-positioning takes origin fetches to **zero**.

> Tested by `test_filler_preloads_popular_content`, `test_filler_is_idempotent`,
> `test_filler_respects_region_affinity`, `test_filler_respects_budget`, and the
> predictor by `test_predictor_detects_rising_trend`, `test_predictor_decays_over_time`.

---

## 4. The origin shield

### The problem

When a brand-new popular object appears (a premiere going live), thousands of
clients can miss **simultaneously**, within the few hundred milliseconds it takes
to fetch the object once. Without protection, every one of those concurrent misses
becomes an independent origin fetch — a **thundering herd** that can melt the
origin at the worst possible moment.

### How it works — request coalescing

The edge keeps an in-flight registry (`_inflight`). The *first* concurrent miss
for an id performs exactly one origin fetch; every other concurrent request for
that same id recognises the in-flight fill and **waits for and shares** its
result instead of launching its own fetch.

```mermaid
flowchart TD
    subgraph NoShield["NO shield — thundering herd"]
        R1["req 1"] --> O1["origin fetch"]
        R2["req 2"] --> O2["origin fetch"]
        R3["req N"] --> O3["origin fetch"]
    end
    subgraph Shield["Shield ON — coalesced"]
        S1["req 1"] --> SO["ONE origin fetch"]
        S2["req 2"] -.->|"wait & share"| SO
        S3["req N"] -.->|"wait & share"| SO
    end
```

### The evidence — the most dramatic result in the project

A new title goes live; 2,000 requests hit **each** of 6 edges at the same instant
(12,000 total), before any edge holds the bytes:

| Regime | Origin fetches (of 12,000) |
|---|---|
| Reactive, **no** shield (thundering herd) | **12,000** |
| Reactive, shield ON (coalescing) | **6** (one per edge) |
| Proactive (pre-positioned overnight) | **0** |

The shield collapses N concurrent misses per edge to 1; pre-positioning removes
them entirely. This is the difference between an origin that shrugs off a premiere
and one that falls over during it.

> Tested by `test_origin_shield_coalesces_burst`.

---

## 5. Power-of-two-choices

### The problem

Once the router narrows to a pool of nearby edges, something must pick one.
**Round-robin** is blind to load (a hot edge still gets its share).
**Least-connections** adapts but needs accurate, up-to-the-moment global load
counts — expensive to maintain and prone to herd effects where every router piles
onto the same momentarily-idle node.

### How it works

Pick **two** candidates at random; send the request to the **less loaded** of the
two. That's it. The math (Mitzenmacher) shows the maximum load drops from
Θ(log n / log log n) with a single random choice to **Θ(log log n)** with two — an
exponential improvement for one extra sample, with none of least-connections'
global-coordination cost. It is the default in NGINX ("random two") and HAProxy.

### The evidence

`test_power_of_two_prefers_less_loaded` asserts that of two sampled candidates the
less loaded is chosen; the router uses it by default over a small pool of the
nearest edges (`GeoRouter(candidate_pool=2)`).

---

## 6. Stale-while-revalidate

### The problem

When an object's TTL lapses, the strictly-correct thing is to block the client
while you revalidate with the origin — paying a full origin round-trip on the
critical path. But for content that changes rarely, that freshness is often not
worth the latency.

### How it works

Serve the **stale** copy *instantly* and kick off the refresh **asynchronously**,
off the client's critical path. The client pays only the ~5 ms local serve; the
revalidation cost is hidden. A bounded stale window caps how far past TTL an
object may be served this way, so staleness never grows unbounded.

```
   TTL expires
        │
        ▼
   ┌────────── stale window (e.g. 30 s) ──────────┐
   │ serve stale NOW (~5 ms) ─► client             │
   │ trigger async revalidate ─► origin (hidden)   │
   └───────────────────────────────────────────────┘
        beyond the window ─► treat as a hard miss (fetch before serving)
```

Combined with **conditional revalidation** (the edge sends its `etag`; the origin
answers a cheap **304** if nothing changed), a stale-but-popular object is kept
fresh at almost no cost.

### The evidence

`test_stale_while_revalidate_serves_stale` asserts a just-expired object is served
`STALE` with a revalidation flag (not counted as a miss), and that beyond the
stale window it correctly degrades to a hard miss.

---

## Putting it together

None of these techniques is exotic in isolation — but assembled into one coherent,
measured system they turn a toy cache into a faithful model of how CloudFront and
Open Connect actually behave. The
[simulation](../examples/simulation.py) exercises all six in one deterministic
run; the [test suite](../tests/) pins the behavioural claim behind each one.
