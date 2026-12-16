---
title: Bengaluru Waterlogging Early-Warning
emoji: 🌧️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Waterlogging Risk Modeling & Prototype Routing for Bengaluru

EL Phase-I/II, SDG 9, RVCE. This repo holds a **retrospective two-stage flood-risk modeling pipeline** trained on real OpenCity BBMP/KSRSAC records (Stage 1 GraphSAGE terrain-susceptibility map + Stage 2 LightGBM ward-day complaint model in `combined_models/`), alongside a **prototype hydraulic drain-graph dashboard with flood-aware routing** (`server.py`, `web/`).

**Start with [docs/final_plan.md](docs/final_plan.md)** and [combined_models/README.md](combined_models/README.md) for the latest verified results and honest limits. [docs/plan.md](docs/plan.md) has the field-visit protocol.

## Run it

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python run_terrain.py
.venv\Scripts\python run_stage1.py
.venv\Scripts\python run_stage2.py
.venv\Scripts\python run_network.py
.venv\Scripts\python run_gnn_graph.py
.venv\Scripts\python run_backtest.py
.venv\Scripts\python run_leadtime.py
.venv\Scripts\python server.py
```

`run_stage1.py` and `run_stage2.py` train the initial tabular baselines on the real labels in `data/opencity`
(399 BBMP flood points, 8,274 dated flood complaints) and the rain history in `data/rain`.
The full **Stage 1 Improved GraphSAGE** (`training/sage_improvements/train_final_improved_sage.py`) reaches
**0.6891 macro ROC-AUC** (`0.6844` pooled) and **43.09% pooled top-20% capture** under 8-fold Leave-One-Zone-Out
validation. The **Stage 2 & Combined pipeline** (`venv\Scripts\python.exe combined_models\run_all.py`) reaches
**0.8302 AUC** leak-free (`0.8323` full, `0.1481` AP, `0.7434` within-day AUC) on the 18-month test set
(Jan 2024–Jun 2025), and **0.703 city-wide street-day AUC** when combining Stage 2 × Stage 1 share (beating
Stage 1 alone at `0.678` and Stage 2 alone at `0.616`).

`server.py` starts the **web dashboard** at http://localhost:8000. It's a FastAPI JSON API (`/api/meta`,
`/api/assess`, `/api/drains`, plus `/api/ml_replay` serving the validated 19 May 2025 ML ward replay)
with a Leaflet frontend in `web/`. Note that `/api/assess` uses the hydraulic `DrainModel` prototype
(placeholder capacities), while `/api/ml_replay` and `combined_models/` hold the trained ML models.

`run_backtest.py` scores the methods on 2022–2025 hotspot-days against 24 news-documented flood days
(`data/events/flood_events.csv`). `run_leadtime.py` repeats the test on forecasts issued 0–3 days ahead
(2024–2025) and counts the alerts the dashboard would have raised. Results and caveats are in
[docs/backtest.md](docs/backtest.md).

`run_terrain.py` downloads two Copernicus GLO-30 tiles (~80 MB, public AWS bucket, no login) and takes about
a minute. `run_network.py` pulls OSM roads, drains and lakes through the Overpass API (a few minutes the first
time, then cached). All of it is free, with no API keys.
`run_gnn_graph.py` rebuilds the DEM drainage network without adding hand-listed hotspot nodes, downloads
the full drivable street graph on its first run, and writes a combined typed graph plus node/edge CSVs under
`data/processed/`. Road nodes within 75 m of drainage nodes get bidirectional spatial connector edges;
these indicate proximity, not verified culvert or hydraulic connections.

## Network layer and dashboard

| File | What it does |
|---|---|
| `pipeline/osm.py` | Arterial road graph for routing plus a full drivable graph for graph-learning candidates, 3k OSM waterways, 3.9k water bodies |
| `pipeline/drain_graph.py` | Directed drainage graph: DEM drainage lines merged into segments, each tagged with OSM drain overlap, lake, and the arterial roads that cross it (culverts). Nodes come from the DEM network, not the hotspot CSV. |
| `pipeline/combined_graph.py` | Namespaced road and drainage nodes, typed edges, proximity connectors and sampled DEM features; exports pickle and CSVs for ML preprocessing. |
| `pipeline/risk.py` | Rational-method runoff vs capacity per segment, giving a per-hotspot rain threshold, the bottleneck segment (min-cut on the flow tree), what-if blocking, and a "clear these first" ranking. Field log rows override the placeholder capacity. |
| `pipeline/routing.py` | Red and amber hotspot/street-risk segments are excluded from safe routes. It returns up to three dry alternatives, expanding beyond normal detour limits when needed. If no dry path exists, it can return up to three alternatives explicitly marked unsafe; the app shows a prominent warning and labels each fallback as unsafe. Search and routing stay within the configured Bengaluru coverage area. GO navigation refreshes from GPS after 150 m of movement. |
| `pipeline/live_traffic.py` | Crowdsourced live traffic: anonymous GPS probes are map-matched to the road they are driven on (heading-aware, so opposite carriageways do not leak into each other), fused per segment over a 10-minute window, blended with the time-of-day prior by how many distinct vehicles reported, and spilled back one hop behind a severe jam. |
| `pipeline/traffic_sim.py` | Optional, off by default: a simulated fleet so the live layer and the mid-journey rerouting can be demonstrated with one phone instead of a hundred. |
| `pipeline/rain.py` | Open-Meteo hourly forecast per hotspot: peak for each of the next four 24 h windows |
| `app.py` | Streamlit dashboard. **Red alert / amber / green** for the next 24 h, plus **watch** when the forecast 1–3 days out reaches a hotspot's threshold (dashed orange ring, outlook column). Also: rain sliders (today and later) or live forecast, blockage slider, culvert picker, route picker, map, threshold and priority tables. |

## Live traffic and step-by-step rerouting

While GO navigation is running, the app posts its position to `POST /api/navigation/step` every 4 s,
and that call is also the traffic probe: the server snaps the position to a road segment, keeps a
10-minute rolling window per segment, and only lets the live speed take over from the time-of-day
prior once several distinct vehicles have reported the same segment, so one parked car cannot paint
a road red. Every routing call then uses the fused live seconds instead of the static ones. A client
that only wants to contribute probes without navigating can use `POST /api/telemetry/ping`.

Mid-journey, `POST /api/navigation/step` takes the position, the destination and the route being
driven, and returns the remaining time, the congested segments ahead, and up to two alternatives
branching off the next junction at least 150 m ahead. It only recommends a switch when the saving is
real (at least 3 min and 12%, with a 90 s cooldown) or when a flooded segment is ahead, so the banner
does not flicker. The app shows it as a Switch / Keep banner and keeps the current route until the
driver taps Switch.

The simulated drive runs on the server's per-segment speed profile for the active route
(`Router.route_profile`): each segment's own road-class cap, the hour's congestion, rain, flood and
live penalties, so a motorway reads about 50 km/h late at night and 39 in the morning peak, while a
tertiary road reads about 20 and 15, instead of one constant crawl. Movement is integrated from
elapsed time with rate-limited acceleration and braking, so the marker neither steps nor stalls.

Demo without traffic: `POST /api/traffic/sim` with `{"action":"inject_route","edges":[[u,v,k],...]}`
jams a stretch of the route being shown, or `{"action":"start","n_vehicles":80}` runs a simulated
fleet. `GET /api/traffic/live` returns the current segments and bands for the map overlay.

**Placeholder capacities.** Until field data arrives, a segment draining 1 km² is assumed to cope with
50 mm/h, and capacity scales with A^0.85 (`I_REF`, `EXPONENT` in `risk.py`). This gives thresholds of
19–45 mm/h at 20% blockage. To replace them, copy `data/field/field_log_template.csv` to
`data/field/field_log.csv` and fill one row per measured drain. Set `local_catchment_km2` to the area that
reaches that roadside drain; if it's left blank, it defaults to the smaller of the DEM catchment and 0.5 km².

**Not modelled.** Water spreading along streets, pump stations in underpasses, and lake overflow. A road is
blocked by distance to a red hotspot, not by simulated flood extent.

## What it does

| Step | File | Output |
|---|---|---|
| 1. DEM | `pipeline/dem.py` | Mosaic, clip and reproject to a 30 m UTM 43N grid → `data/processed/dem_utm.tif` |
| 2. Terrain | `pipeline/hydrology.py` | Depression depth, slope, D8 flow direction and accumulation, upstream area, TWI, HAND, TPI (300 m, 1 km), drainage lines |
| 3. Hotspots | `pipeline/hotspots.py` | Features per hotspot, upstream catchment polygon, terrain-only baseline vs 600 random control points |
| 4. Maps | `pipeline/maps.py` | `outputs/terrain_overview.png`, `outputs/terrain_map.html` (Leaflet + OSM, no API key) |
| Field bridge | `pipeline/capacity.py` | Manning drain capacity, rational-method runoff, per-hotspot critical rain intensity |

Outputs in `outputs/`:
- `hotspot_terrain_features.csv`: one row per hotspot. `*_pctl` columns give the percentage of random control locations that look less flood-prone than the hotspot on that feature.
- `terrain_baseline_summary.csv`: AUC of each terrain feature at separating hotspots from controls.
- `hotspot_catchments.geojson`: area draining to each hotspot (the `A` in Q = C·i·A).

`run_gnn_graph.py` writes `data/processed/gnn_graph.pkl`, `gnn_graph_nodes.csv`, and
`gnn_graph_edges.csv`. These are a spatial graph and static node features, **not a training dataset**:
the repository does not yet contain complete time-indexed flood labels or graph-wide rainfall features
needed to train or validate a spatio-temporal GNN.

## First results (12 original hotspots, 600 controls)

The terrain-only score separates hotspots from random spots with **AUC 0.71**. The strongest single
features are depression depth (0.83) and local low-spot TPI-300 (0.74). Valley-floor hotspots score
93–100 (Silk Board, Madiwala, Koramangala, KR Circle, Manyata). **Underpasses do not show up** (HAL–Marathahalli 47,
Hebbal 50, Kadubeesanahalli 59), because a 30 m surface model cannot see a man-made dip under a road.
That gap is why we take field measurements, and it is the case for the full model over a terrain-only map.
These results describe the original 12 locations only. The terrain outputs have since been regenerated
for 18 listed locations; use `outputs/terrain_baseline_summary.csv` for that run's metrics. The six added
locations are approximate candidates, not field-verified positives. The original metrics are indicative,
not a result to report as final.

## Known limits

- Copernicus GLO-30 is a **surface** model (it includes buildings and trees). FABDEM (bare-earth, free for research) is a drop-in upgrade.
- Hotspot coordinates in `data/hotspots.csv` are approximate apart from MG Road. Replace them with GPS fixes from the field visit.
- The six newly added candidate locations are provisional monitoring points, not field-verified flood reports; confirm their exact low points and flood history before treating them as validated hotspots.
- Snapping looks for the highest-accumulation cell within a 150 m square window, so the snap distance can reach ~210 m (see `snap_dist_m`).
