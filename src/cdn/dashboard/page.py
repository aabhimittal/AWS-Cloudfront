"""
The dashboard's HTML page.
==========================

A single self-contained HTML document — inline CSS and vanilla JavaScript, **no
external libraries or CDNs** (in keeping with the whole project's zero-dependency
ethos and so it works with no network). The page polls the server's
`/api/metrics` JSON endpoint once a second and repaints:

  * headline stat tiles (edge hit ratio, origin offload, p99 latency, req/s),
  * a live sparkline of hit ratio and requests/sec drawn on a `<canvas>`,
  * a per-edge table (region, health, cache fill, hit ratio),
  * a per-region hit-ratio breakdown,
  * a streaming Quality-of-Experience panel, and
  * a scrolling event log (edge failures, proactive fills).

The charting is hand-rolled on a canvas rather than pulled from a library —
a few dozen lines of `lineTo`, which keeps the page dependency-free and is a nice
demonstration that "live dashboard" need not mean "megabytes of framework".

`PAGE_HTML` is served verbatim by `dashboard/server.py`.
"""

PAGE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CDN Live Dashboard</title>
<style>
  :root {
    --bg: #0b0f19; --panel: #131a2a; --panel2: #1a2338; --line: #26304a;
    --text: #e6edf7; --muted: #8ea0c0; --accent: #63b3ed; --good: #68d391;
    --warn: #f6e05e; --bad: #fc8181; --peer: #f6ad55;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  header {
    padding: 18px 24px; border-bottom: 1px solid var(--line);
    display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap;
  }
  header h1 { font-size: 18px; margin: 0; font-weight: 650; }
  header .sub { color: var(--muted); font-size: 13px; }
  header .live {
    margin-left: auto; color: var(--good); font-size: 12px; font-weight: 600;
    display: flex; align-items: center; gap: 6px;
  }
  header .dot {
    width: 8px; height: 8px; border-radius: 50%; background: var(--good);
    animation: pulse 1.4s ease-in-out infinite;
  }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .3; } }
  main { padding: 20px 24px; max-width: 1200px; margin: 0 auto; }
  .tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px,1fr)); gap: 14px; }
  .tile {
    background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
    padding: 16px 18px;
  }
  .tile .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
  .tile .value { font-size: 30px; font-weight: 680; margin-top: 6px; font-variant-numeric: tabular-nums; }
  .tile .value small { font-size: 15px; color: var(--muted); font-weight: 500; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 18px; }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px;
  }
  .card h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin: 0 0 12px; }
  canvas { width: 100%; height: 140px; display: block; }
  table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--line); font-size: 13px; }
  th { color: var(--muted); font-weight: 600; }
  .pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .pill.up { background: rgba(104,211,145,.16); color: var(--good); }
  .pill.down { background: rgba(252,129,129,.16); color: var(--bad); }
  .bar { height: 7px; border-radius: 4px; background: var(--panel2); overflow: hidden; }
  .bar > span { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), var(--good)); }
  .events { max-height: 180px; overflow-y: auto; font-size: 12.5px; }
  .events div { padding: 3px 0; border-bottom: 1px dashed var(--line); color: var(--muted); }
  .events .t { color: var(--accent); }
  .legend { display: flex; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 8px; }
  .legend b { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:middle; }
  .footnote { color: var(--muted); font-size: 12px; margin-top: 18px; }
</style>
</head>
<body>
<header>
  <h1>🛰️ CDN Live Dashboard</h1>
  <span class="sub">Netflix-inspired CDN · edge caching · proactive fills · adaptive streaming</span>
  <span class="live"><span class="dot"></span> LIVE</span>
</header>
<main>
  <div class="tiles">
    <div class="tile"><div class="label">Edge hit ratio</div><div class="value" id="hitRatio">–</div></div>
    <div class="tile"><div class="label">Origin offload</div><div class="value" id="offload">–</div></div>
    <div class="tile"><div class="label">p99 latency</div><div class="value" id="p99">–</div></div>
    <div class="tile"><div class="label">Requests / sec</div><div class="value" id="rps">–</div></div>
    <div class="tile"><div class="label">Origin egress saved</div><div class="value" id="saved">–</div></div>
    <div class="tile"><div class="label">Total requests</div><div class="value" id="total">–</div></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Edge hit ratio &amp; throughput (live)</h2>
      <canvas id="spark" width="560" height="140"></canvas>
      <div class="legend">
        <span><b style="background:#68d391"></b>edge hit ratio</span>
        <span><b style="background:#63b3ed"></b>requests/sec (scaled)</span>
      </div>
    </div>
    <div class="card">
      <h2>Adaptive streaming — Quality of Experience</h2>
      <table id="qoe">
        <tr><th>metric</th><th>value</th></tr>
      </table>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Edges (points of presence)</h2>
      <table id="edges"><thead><tr>
        <th>edge</th><th>region</th><th>state</th><th>cache fill</th><th>hit%</th>
      </tr></thead><tbody></tbody></table>
    </div>
    <div class="card">
      <h2>Event log</h2>
      <div class="events" id="events"></div>
    </div>
  </div>

  <div class="footnote">
    Polling <code>/api/metrics</code> every second. All figures are produced by a
    live simulation running server-side — Zipfian traffic across six global edges,
    periodic off-peak proactive fills, injected edge failures, and adaptive-bitrate
    playback sessions.
  </div>
</main>

<script>
// ---- tiny helpers ---------------------------------------------------------
const $ = (id) => document.getElementById(id);
const pct = (x) => (x * 100).toFixed(1) + '%';
const hist = { hit: [], rps: [] };   // rolling series for the sparkline
const MAXPTS = 90;

function pushHist(hit, rps) {
  hist.hit.push(hit); hist.rps.push(rps);
  if (hist.hit.length > MAXPTS) { hist.hit.shift(); hist.rps.shift(); }
}

// ---- sparkline (hand-rolled on canvas, no libraries) ----------------------
function drawSpark() {
  const c = $('spark'), ctx = c.getContext('2d');
  const W = c.width, H = c.height, pad = 6;
  ctx.clearRect(0, 0, W, H);
  // gridlines
  ctx.strokeStyle = '#26304a'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad + (H - 2 * pad) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - pad, y); ctx.stroke();
  }
  const plot = (series, color, maxv) => {
    if (series.length < 2) return;
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    series.forEach((v, i) => {
      const x = pad + (W - 2 * pad) * i / (MAXPTS - 1);
      const y = H - pad - (H - 2 * pad) * Math.min(v / maxv, 1);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  };
  const maxRps = Math.max(1, ...hist.rps);
  plot(hist.hit, '#68d391', 1.0);        // hit ratio 0..1
  plot(hist.rps, '#63b3ed', maxRps);     // rps scaled to its own max
}

// ---- render ---------------------------------------------------------------
function render(m) {
  $('hitRatio').textContent = pct(m.window.edge_hit_ratio);
  $('offload').textContent = pct(m.window.origin_offload_ratio);
  $('p99').innerHTML = m.totals.latency_ms.p99.toFixed(1) + ' <small>ms</small>';
  $('rps').textContent = m.window.requests_per_s.toFixed(0);
  $('saved').innerHTML = m.origin.egress_saved_mb.toFixed(0) + ' <small>MB</small>';
  $('total').textContent = m.totals.requests.toLocaleString();

  pushHist(m.window.edge_hit_ratio, m.window.requests_per_s);
  drawSpark();

  // edges table
  const tb = $('edges').querySelector('tbody');
  tb.innerHTML = m.edges.map(e => `
    <tr>
      <td>${e.edge_id}</td>
      <td>${e.region}</td>
      <td><span class="pill ${e.healthy ? 'up' : 'down'}">${e.healthy ? 'UP' : 'DOWN'}</span>
          ${e.breaker !== 'CLOSED' ? '<span class="pill down">'+e.breaker+'</span>' : ''}</td>
      <td><div class="bar"><span style="width:${(e.fill_ratio*100).toFixed(0)}%"></span></div></td>
      <td>${pct(e.hit_ratio)}</td>
    </tr>`).join('');

  // streaming QoE
  const s = m.streaming;
  $('qoe').innerHTML = `<tr><th>metric</th><th>value</th></tr>` + (s.sessions ? `
    <tr><td>sessions played</td><td>${s.sessions}</td></tr>
    <tr><td>avg bitrate</td><td>${s.avg_bitrate_mbps.toFixed(2)} Mbps</td></tr>
    <tr><td>avg startup delay</td><td>${(s.avg_startup_s*1000).toFixed(0)} ms</td></tr>
    <tr><td>rebuffer ratio</td><td>${pct(s.rebuffer_ratio)}</td></tr>
    <tr><td>avg QoE score</td><td>${s.avg_qoe.toFixed(2)}</td></tr>
    <tr><td>last title / ABR</td><td>${s.last_title || '–'} / ${s.last_abr || '–'}</td></tr>`
    : `<tr><td colspan="2" style="color:var(--muted)">warming up…</td></tr>`);

  // events
  $('events').innerHTML = m.events.slice().reverse().map(ev =>
    `<div><span class="t">t=${ev.t.toFixed(0)}s</span> — ${ev.msg}</div>`).join('');
}

async function poll() {
  try {
    const r = await fetch('/api/metrics', { cache: 'no-store' });
    render(await r.json());
  } catch (e) { /* server warming up or momentarily busy */ }
}
poll();
setInterval(poll, 1000);
</script>
</body>
</html>
"""
