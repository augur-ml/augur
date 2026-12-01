# NYC subway anomaly map: design

Date: 2026-11-30. Status: approved for the detector library (2026-11-30); app sections reviewed.

## Intent

Make a compelling public use case for March and Augur: a live diagram of the
New York City subway that highlights, as they happen, places where service is
unusually bad, and lets you click any station to see what is going on there.
Past incidents can be explored locally.

It should show what March is good at, not just that it can do ML:

- a general, pure-March anomaly detection library anyone can add with Forge,
  with calibrated false-alarm rates and no native dependencies;
- the same detector code running natively over recorded history and as
  WebAssembly in the browser over the live feed;
- a long-running collector built on actors and supervision.

## Goals

1. **Detector library** (pure March, standalone Forge package): multivariate
   streaming anomaly detection over groups of related series, with calibrated
   p-values, explanations (which series, what kind), and state that can be
   exported to and restored from a snapshot.
2. **Local history**: a collector, run on the user's machine, that records the
   MTA subway feeds and service alerts continuously. A replay tool runs the
   detector over recorded history, writes incidents, scores them against MTA
   alerts, and exports the snapshot and data the live page needs. Past
   incidents are explored locally.
3. **Live map**: a static single-page app. In each visitor's browser it polls
   the MTA feeds, runs the detector compiled to WebAssembly, and draws a
   poster-style diagram with red highlights on current anomalies and a panel
   for any clicked station.

## Non-goals

- Predicting delays. The page reports what is unusual now.
- A server or database for the live map. The page is static files.
- Buses, LIRR, Metro-North, PATH.
- Public history browsing in the first version. History is explored locally.
- Running Chronos (or anything needing BLAS) in the browser or in the library.
  Augur may add a Chronos predictor to the library later.

## Anti-goals (would make this a failure even if it works)

- **Alarm floods.** If planned weekend work, late-night schedules or a
  missing feed light up the map, nobody will trust it.
- **Looking official.** No MTA map artwork, logo or wording that suggests the
  page is an MTA product. Line letters and colours are used only to identify
  lines, with a clear "not affiliated with the MTA" note and data attribution.
- **Numbers we can't defend.** False-alarm and detection figures are measured
  on recorded data and reported as measured, including where simple
  baselines do as well.
- **A library that only works for subways.** Transit-specific logic lives in
  the app.

## Constraints and facts

- **Live data.** The MTA's GTFS-realtime subway feeds (protobuf, one URL per
  line group, e.g. `https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-ace`)
  update about every 30 seconds. Checked 2026-11-30: HTTP 200 without an API
  key, and `Access-Control-Allow-Origin: *` on GET and OPTIONS, so a browser
  page can fetch them directly. Service alerts are a separate GTFS-realtime
  feed. The static schedule is GTFS; the MTA also publishes a "supplemented"
  static feed that includes planned service changes (to confirm).
- **No historical archive.** There is no official archive of the realtime
  subway feeds, and third-party archives have large gaps. History starts when
  our collector starts, so **the collector should start running as early as
  possible**; a few weeks of data is the minimum for a meaningful backtest.
- **Open delay datasets** on data.ny.gov are monthly counts by line (trains
  delayed, delay-causing incidents, major incidents). They are a monthly
  sanity check, not event labels.
- **Labels** are MTA service alerts recorded alongside the feed: timestamped,
  incomplete, written by people. They measure "do we catch what the MTA
  announces, and how much sooner", not recall against ground truth.
- **Terms.** Check the MTA's data feed terms of use before publishing the page
  or any recorded data.
- **March WebAssembly** is new: freestanding browser builds (march#1364) and
  the wasm tracing heap landed in late November 2026. WebAssembly is a hard
  requirement (decided): if March's wasm32 target blocks the page, fixing it
  in March is part of this work, as upstream PRs; no fallback to the JS
  target. The page needs a thin JavaScript layer for fetch, drawing and input.
- **Diagram layout** must be our own; the MTA poster artwork is licensed.
  LOOM (University of Freiburg, reportedly GPL-3.0; confirm) generates
  octilinear schematic layouts from GTFS. We run it offline to produce a file,
  so its licence does not apply to our code.
- **March toolchain**: v0.8.0 or later (capability model: checked operations
  return `Result(_, CapError)`). Library code must run unchanged in the
  interpreter, compiled native, and compiled to wasm32.

## Approaches considered

**App shape.** (1) One March server with Bastion, Depot and Postgres; (2) one
March program with the stdlib HTTP server and files; (3) a March data API
with a separately hosted static page. **Chosen by the user:** none of these
as such. History runs locally; the live map is a static single-page
WebAssembly app with no server. It keeps hosting trivial and makes the
"same detector, native and in the browser" story the centre of the demo.

**Detector.** (a) Independent per-series detectors combined into one group
score: simple and scalable, but blind to broken relationships between series.
(b) Two stages: per-series robust forecasts, then a multivariate stage on the
vector of forecast errors. (c) A learned multivariate model (Chronos or a
vector autoregression): heavier and not pure March. **Chosen: (b)**, with
groups of up to about 50 series; larger groups would need a low-rank variant
later.

**Diagram source.** LOOM-generated layout, hand-tuned; an openly licensed
Wikimedia diagram (needs 472 stations matched by hand, share-alike, may be
stale); drawing by hand (days of work). **Chosen: LOOM.**

## Design

### Repositories (proposed; names are the builder's call)

| Repository | Contents |
| --- | --- |
| `augur-ml/<detector>` | The detector library. Pure March, stdlib only. Published to the forge registry. |
| `augur-ml/<subway app>` | Collector, replay and backtest tools, diagram pipeline, live page. Depends on the detector library. |

### 1. Detector library

A group is a fixed list of series sampled on one regular time grid. Each
series has a role: **scored** (can raise anomalies) or **input** (helps
predict, never scored).

**Stage 1, per series.** A robust Holt-Winters model (level, optional trend,
one or more seasonal periods) predicts each scored series one step ahead.
Robust means each update caps how far a single observation can move the
state (Huber-style clipping of the one-step error, as in Gelper, Fried and
Croux 2010), so a spike does not distort later forecasts. A scored series may
name one input series as its **baseline**: the model then works on
`target - baseline` (for the subway, observed wait minus scheduled wait).
General covariates beyond a baseline are out of scope for the first version.

**Stage 2, per group.** The vector of standardized stage-1 errors goes into:

- an exponentially weighted, shrinkage-regularized covariance estimate
  (shrink toward the diagonal so it stays well conditioned with up to about
  50 series and limited history);
- a Mahalanobis distance of the current error vector, which is the group
  anomaly score, with each series' contribution to it reported as the
  explanation;
- per-series scores from the series' own standardized error.

**Calibration.** Group and per-series scores become p-values by conformal
prediction over a rolling window of recent scores, with adaptive conformal
inference (Gibbs and Candès 2021) adjusting the threshold so the realized
false-alarm rate tracks the configured target as conditions drift. *Amended
during implementation (measured):* every score enters the calibration window,
flagged or not, but only after a lag (default 120 steps). Excluding flagged
scores biased calibration (2–6% flags at a 1% target); the lag keeps an
anomaly from raising its own bar until it has lasted that long. The adaptive
threshold moves at alpha/20 within [alpha/4, 4·alpha], so a long anomaly cannot
switch detection off (this gives up the unbounded method's long-run
guarantee). Model state is what flagged points are kept out of: a flagged
series coasts, and the group covariance skips steps with a group p-value below
4·alpha and series that are flagged, stuck or warming up.

**Change detection.** A two-sided CUSUM per series on standardized errors
catches sustained level shifts that single-point scores miss. Its statistic is
calibrated conformally and counts against the same threshold, so
autocorrelated errors cannot add an uncalibrated stream of Shift alarms.

**Rules.** Stuck (the same value for a configured number of steps), gap
(missing steps on the grid), and warm-up (not enough history yet; never
alarms).

**Output** per step: for the group and each scored series, the expected
value and interval, p-value, and a kind: `Normal | High | Low | Shift |
Stuck | Gap | WarmingUp`; plus the group p-value and per-series
contributions. The library reports per-step verdicts; turning runs of them
into incidents is the caller's job, with an optional helper (merge flags
within a gap, minimum duration).

**API shape** (not final syntax):

```march
Detector.new(config) : Detector
Detector.observe(detector, step, values) : (Detector, Verdict)   -- pure; O(k^2) for k series
VigilSnapshot.snapshot(detector) : JsonValue        -- implemented in its own module
VigilSnapshot.restore(config, json) : Result(Detector, String)
Detector.replay(config, rows) : List(Verdict)
```

Pure functions, no capabilities. Refinement types on configuration where
they help (`0 < alpha < 1`, positive window and season lengths).

**Verification.**

- Stage-1 forecasts match statsmodels' Holt-Winters to rounding error on the
  same data, with robustness disabled (an opt-in Python check, like Augur's
  other reference checks).
- Property tests (`Check.all`): on anomaly-free simulated groups, including
  correlated series, the realized false-alarm rate is close to the target.
  A broken relationship injected between two series is detected by the group
  score while neither per-series score flags it.
- Snapshot round trip: replaying after `restore(snapshot(d))` gives the same
  verdicts as continuing `d`.
- The library builds and its tests pass in the interpreter, compiled native,
  and compiled to wasm32 (CI).

### 2. From feeds to series (app)

- **Topology** from static GTFS: stations, platforms, the routes serving
  each, and direction. **One scored series per platform and direction, all
  routes combined** (decided). A group is one direction of a line or shared
  trunk (e.g. Lexington Avenue 4/5/6 southbound): about 25–30 series, within
  the library's ~50-series design limit. The grouping is a data file in the
  app, reviewed by hand. Each route's own wait is still computed for the
  station panel, but it is not scored.
- **Signal: current wait.** On a regular grid (proposal: 1 minute), for each
  platform and direction, the time since the last train of any route
  departed. A
  delay shows up immediately as a wait that keeps growing, before any train
  arrives, which matters for a live map. Arrivals and departures come from
  GTFS-realtime trip updates: a train that was predicted at a stop and is
  then past it.
- **Baseline input:** the scheduled wait for the same station, route,
  direction and time of day, from the static schedule, using the
  supplemented feed where planned service changes are published. Planned
  work then counts as expected, not anomalous.
- **Planned work at run time** (author's call): the live page also reads the
  MTA alerts feed. A platform under an active planned-work alert is shown as
  "service changed" in grey and never red, so planned work posted after the
  last export cannot flood the map.
- **Feed health:** a feed that fails or goes stale marks its series as `Gap`;
  it is never read as "no trains".
- This code is shared: the collector and replay tools run it natively, and the
  live page runs it as WebAssembly.

### 3. Local collector, replay and backtest

- **Collector:** a compiled March program, run on the user's machine. One
  supervised actor per feed (the subway feeds and the alerts feed) polls
  every 30 seconds and appends raw responses, compressed, to daily files. It
  survives network errors and feed outages, resumes after a restart, and
  logs gaps. Raw data is kept so derived series can be recomputed when the
  pipeline changes.
- **Replay:** rebuilds the series from raw files for any period, runs the
  detector, and writes per-step verdicts and merged incidents.
- **Backtest report:** false alarms per day on periods without alerts, the
  share of delay alerts matched by an incident, and the lead time between our
  incident and the alert. Compared against two baselines: a rolling z-score
  per series, and the per-series stage-1 detector without stage 2.
- **Export for the live page:** the detector snapshot (one per group), the
  scheduled-wait tables, the topology and groups, and the diagram layout.
- **Local exploration:** the live page in a local history mode (it loads
  recorded incidents and series instead of polling), or a Scroll notebook.
  Builder's choice; the history mode is preferred because it reuses the
  diagram and panel.

### 4. Diagram

- LOOM generates an octilinear layout of the subway from the static GTFS.
- A converter turns LOOM's output into our layout file: each station's
  position keyed by GTFS stop ID, and each track segment's path with the
  order of the lines along it.
- A hand-maintained overrides file adjusts crowded areas (Midtown, downtown
  Brooklyn, Long Island City). Regenerating the layout reapplies the
  overrides.
- The page draws the diagram as SVG from the layout file.

### 5. Live page

- **Files:** `index.html`, the JavaScript layer, the WebAssembly module, and
  the exported data (layout, topology, schedule tables, snapshots). Hosted
  as static files; GitHub Pages under `augur-ml` is the default.
- **JavaScript layer:** fetches the feeds every 30 seconds, decodes the
  protobuf (with an existing GTFS-realtime decoder), and passes compact
  arrival data into the WebAssembly module; draws the SVG; handles clicks,
  hover and the panel. Decoding protobuf in March is a later option, not
  required.
- **WebAssembly module (March):** the feed-to-series code and the detector,
  restored from the snapshots at load, stepping once per grid minute.
- **What the visitor sees:**
  - The diagram in line colours. Stations and segments with a current anomaly
    turn red and pulse; stronger red for smaller p-values. Where a delay is
    moving down a line, the next stations are tinted lighter red.
  - A list of active anomalies: place, kind, how long, how far it has spread.
  - Clicking a station opens a panel: each route and direction serving it,
    current wait against scheduled and expected range, the last hour as a
    small chart, where an incident started and how it spread, the matching MTA
    alert if any.
  - A visible status line: last feed update, and any feeds that are down.
  - Attribution and a "not affiliated with the MTA" note.
- **Freshness:** the page shows the date of its snapshot. Snapshots are
  re-exported manually and redeployed weekly (author's call).
- **After load** (author's call): each series is `WarmingUp` until the
  browser has seen its first departure there (minutes on busy lines, longer
  on infrequent ones). The snapshot carries learned patterns, not train
  positions.

## Order of work

1. Collector, started first so history accumulates while the rest is built.
2. Detector library with its tests.
3. Feeds-to-series pipeline and replay over recorded data.
4. Diagram layout pipeline.
5. Backtest report; tune the configuration.
6. Live page; local history mode.

## Success criteria

- **At most 3 false incidents per day on the whole map** (decided), measured
  on recorded days with no MTA delay alerts. The library's per-step alpha is
  tuned to meet this; per-step calibration is how we get there, not the
  success criterion.
- Which MTA alerts count as "delay alerts" is written down before the first
  backtest is run (author's call), so the definition cannot be tuned to
  flatter the result.
- The report states, as measured, the share of MTA delay alerts we match and
  the median lead time, alongside both baselines.
- The live page runs for a day in a browser tab without reloading, with flat
  memory, and survives feed outages.
- The page loads and shows the diagram with live status within a few seconds
  on a normal connection.

## Left to the builder

- Package and repository names.
- Exact configuration values: grid size, alpha, window lengths, shrinkage,
  CUSUM thresholds, incident merge rules, colour scale.
- Visual details of the diagram and panel within the description above.
- Local history mode versus a Scroll notebook for exploration.
- File formats for raw data, series, incidents and snapshots.
