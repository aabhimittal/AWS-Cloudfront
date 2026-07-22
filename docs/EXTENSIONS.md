# Extensions — streaming, an async edge, and a live dashboard

This document covers the three extensions layered on top of the core CDN:

1. [Adaptive-bitrate (HLS) streaming](#1-adaptive-bitrate-streaming) — `cdn.streaming`
2. [A real asyncio edge with request coalescing](#2-the-asyncio-edge) — `cdn.aio`
3. [A live metrics dashboard](#3-the-live-dashboard) — `cdn.dashboard`

They reuse the core (caches, routing, origin, proactive filler) unchanged — the
whole point is that a good CDN core makes these fall out naturally. Everything is
still **pure standard library**.

Run them:

```bash
python examples/streaming_demo.py     # HLS + ABR + QoE
python examples/async_demo.py         # real concurrency + coalescing
python examples/dashboard.py          # then open http://127.0.0.1:8000
```

---

## 1. Adaptive-bitrate streaming

Real video CDNs don't serve one file per title — they serve an **ABR ladder**:
the same title encoded at several bitrates (240p…4K), each cut into short
**segments**, described by a text **manifest**. The player fetches the manifest,
then streams segments, switching quality mid-stream based on the bandwidth it
observes. **Every segment is just a `ContentObject`** in the CDN, so the whole
existing machinery (W-TinyLFU, tiered caching, proactive fills, the origin
shield) applies to video with no changes.

```mermaid
graph TD
    T["AdaptiveStream (title)"] --> R1["Rendition 240p"]
    T --> R2["Rendition 1080p"]
    T --> R3["Rendition 4K"]
    R2 --> S["MediaSegment<br/>title/1080p/seg0042"]
    S --> C["ContentObject<br/>(size = bitrate × duration / 8)"]
    C --> CDN["CDN edge cache<br/>(hot segments = hot cache entries)"]
```

### The ABR control loop

The player is a feedback controller: pick a rendition, download the segment,
measure throughput, update the buffer, repeat. Pick too high → the buffer drains
and the video **stalls** (the worst QoE outcome); too low → wasted bandwidth.

```mermaid
flowchart TD
    A["ABR: pick rendition from<br/>(bandwidth est, buffer level)"] --> B["fetch segment via CDN"]
    B --> C["download time =<br/>server latency + last-mile transfer"]
    C --> D{"buffer ≥ download time?"}
    D -->|yes| E["buffer -= download time<br/>(smooth playback)"]
    D -->|no| F["STALL for the shortfall<br/>(rebuffer event)"]
    E --> G["buffer += segment duration"]
    F --> G
    G --> H["update bandwidth estimate<br/>from measured throughput"]
    H --> A
```

### Three ABR philosophies (`cdn/streaming/abr.py`)

| Algorithm | Signal it trusts | Strength | Weakness |
|---|---|---|---|
| **Throughput** | recent measured bandwidth | responsive | noisy → can oscillate |
| **Buffer-based** (BBA) | buffer occupancy (measured exactly) | stable, stall-averse | can reach for an unsustainable top rung |
| **Hybrid** | buffer *vetoes* throughput | best all-round | one more knob |

The session also **rate-limits switches to one ladder rung per segment** — a
standard, algorithm-agnostic stabiliser that stops jarring 240p↔4K jumps.

### Quality of Experience

A session reports the metrics viewers actually feel, combined into the standard
linear QoE score (higher is better), normalised per segment:

```
QoE = mean_bitrate(Mbps)
      − 4.3 × rebuffer_seconds        (stalls dominate — viewers abandon)
      − 1.0 × Σ|bitrate switches|(Mbps)
      − 1.0 × startup_delay(seconds)   (all ÷ segments)
```

### What the CDN buys streaming (`examples/streaming_demo.py`, §4)

40 viewers of a new episode across six global edges. Reactive cold caches fetch
each needed segment from the origin; a proactively pre-positioned cluster serves
them all from the edge:

| Strategy | Peak origin egress |
|---|---|
| Reactive (cold caches) | 0.28 GB |
| Proactive (pre-positioned) | **0.00 GB** (−100%) |

Pre-positioning shifts the episode's bytes to the cheap off-peak window; at peak,
the origin serves almost nothing. This is the streaming form of the origin-offload
story from the core project.

---

## 2. The asyncio edge

The synchronous edge could only *count* the origin shield, because synchronous
requests never truly overlap — by the time request #2 runs, #1 has already filled
the cache. The dangerous real case (thousands of misses for the same brand-new
object arriving *while the first fetch is still in flight*) can't occur
synchronously. Under `asyncio` it can, and `cdn.aio` handles it correctly with
**single-flight request coalescing**.

```mermaid
sequenceDiagram
    participant R1 as coroutine 1
    participant R2 as coroutine 2..N
    participant E as AsyncEdgeServer
    participant O as AsyncOrigin

    R1->>E: handle_request(premiere)  [miss]
    E->>E: create Future F, store in _inflight[premiere]
    E->>O: await origin.fetch(premiere)   (ONE fetch)
    R2->>E: handle_request(premiere)  [miss]
    E->>E: _inflight[premiere] exists → await F
    O-->>E: bytes
    E->>E: cache.put(bytes); F.set_result(bytes); pop _inflight
    E-->>R1: serve
    E-->>R2: serve (shared F's result)
```

The in-flight future map is created **before** the first `await`, so any
coroutine that runs before the fetch completes sees it and coalesces. Because
everything runs on one event-loop thread, the cache dict needs no locks — but the
code re-checks state at each await boundary. Stale-while-revalidate becomes a real
`asyncio.create_task` running off the critical path.

### The evidence (`examples/async_demo.py`)

| Scenario | Origin fetches | Note |
|---|---|---|
| 2,000 concurrent requests, **same** new key | **1** | 1,999 coalesced, ~one fetch's wall time |
| 2,000 concurrent requests, 200 distinct keys | **200** | one fetch per distinct object |
| 5,000 concurrent cached requests | 0 | ~40,000 req/s on one thread |

> Verified by `tests/test_async.py`.

---

## 3. The live dashboard

`cdn.dashboard` runs a **continuously-updating CDN simulation in a background
thread** and serves its metrics over HTTP, so you can watch the CDN behave in
real time in a browser. Stdlib only: `http.server` for the web server, a
`threading.Thread` for the simulation, a `threading.Lock` guarding a single
JSON-able snapshot handed between them. The page is one self-contained HTML
document with inline CSS and vanilla JS (the sparkline is hand-rolled on a
`<canvas>` — no chart library), polling `/api/metrics` once a second.

```mermaid
graph LR
    subgraph sim["simulation thread"]
        direction TB
        A["drive Zipfian traffic"] --> B["periodic proactive fills"]
        B --> D["inject edge failures"]
        D --> E["run streaming sessions"]
        E --> F["write snapshot dict"]
    end
    F -->|"lock"| G["snapshot (plain numbers)"]
    subgraph http["HTTP server (threaded)"]
        H["GET / → HTML page"]
        I["GET /api/metrics → JSON"]
    end
    G --> I
    J["browser (polls 1s)"] --> I
    J --> H
```

The two threads share exactly one thing — a plain dict of numbers, swapped under
a lock. The simulation owns all the live CDN objects; the HTTP side only ever
sees the immutable snapshot. That tiny, explicit sharing surface is what keeps a
multi-threaded program easy to reason about.

The dashboard shows headline stat tiles (edge hit ratio, origin offload, p99
latency, requests/sec, origin egress saved), a live hit-ratio/throughput
sparkline, a per-edge table (region, health, cache fill, hit ratio), an adaptive
streaming QoE panel, and a scrolling event log (edge failures, proactive fills).

![CDN live dashboard](images/dashboard.png)

Start it with `python examples/dashboard.py` and open the printed URL.
