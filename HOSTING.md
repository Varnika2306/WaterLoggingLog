# Hosting the demo

Checked on 16 December 2026, the night before the Sustain-a-thon evaluation. The question was
whether an evaluator can be handed a URL that just opens, without anyone running anything on their
machine.

Short answer: **not with the repo as it stands.** Three things stop a container built from this repo
from serving the app. Two are fixed on this branch. The third is a decision, not a patch.

## 1. `rasterio` was missing from the runtime requirements (fixed)

`server.py` imports `pipeline.drain_graph`, and `pipeline.drain_graph` imports `rasterio` at module
level. `requirements-server.txt` did not list it, so the container dies at import with
`ModuleNotFoundError: No module named 'rasterio'` before it binds a port. Added to
`requirements-server.txt`.

## 2. The Dockerfile copied a folder that is not in the repo (fixed)

`COPY export/ ./export/` referred to `export/`, which `.gitignore` excludes and which does not exist
in a fresh clone, so `docker build` failed at that layer. The line is gone; the Expo web bundle is
already copied in from the `web-builder` stage as `mobile/dist`.

## 3. The data layer the server loads is not in the image (open)

At import, the server builds two things that are not in git:

| What | Where it comes from | In git? |
|---|---|---|
| Arterial road graph | `pipeline/osm.roads()` → Overpass download → `data/raw/osm/roads_major.graphml` | no (`data/raw/` ignored) |
| Drain graph + hotspot thresholds | `run_terrain.py` (Copernicus DEM, ~80 MB) then `run_network.py` → `data/processed/drain_graph.pkl` | no (`data/processed/` ignored) |

So a container built from the repo boots into a live DEM and Overpass download. That is slow, it
depends on a third-party service staying friendly, and Overpass can simply refuse: a plain request
from a clean cloud IP returned HTTP 406 here. A demo that works on the team's laptops because
`data/raw` and `data/processed` are already there will not work for an evaluator.

Two ways to close it, both a team call:

**A. Build the data layer into the image.** Add a build stage before the runtime stage that installs
the pipeline-only dependencies (`rasterio pysheds folium matplotlib`) and runs
`python run_terrain.py && python run_network.py`. Costs about 10 minutes of build time and a few
hundred MB of image, and needs Overpass to answer at build time. After that the image is
self-contained.

**B. Commit a prepared bundle.** Run the pipeline once on a laptop and commit
`data/raw/osm/roads_major.graphml` and `data/processed/drain_graph.pkl` (or publish them as a release
asset the Dockerfile fetches). Fast builds, no Overpass in CI, at the price of generated binaries in
git.

Either way the container then serves the same app the laptops serve: the Expo web build at `/` and
the JSON API under `/api/`.

## Where it can run, and what it costs

Verified against the providers' own pages on 16 December 2026.

**Hugging Face Docker Space** — `.github/workflows/deploy-hf.yml` already pushes `main` there; it
needs `HF_TOKEN` and `HF_SPACE_REPO` set as repo secrets. Free hardware `cpu-basic` is 2 vCPU / 16 GB
RAM / 50 GB ephemeral disk, sleeps after 48 hours without a visitor and wakes on the next visit
(the visitor waits through the start). One catch: Hugging Face's docs now say Docker Spaces run on
compute and need a paid plan — PRO at $9/month for a personal account. So this route is really
$9/month, not free. Source: https://huggingface.co/docs/hub/spaces-overview

**Google Cloud Run** — usage-billed with a monthly free allowance of 180,000 vCPU-seconds,
360,000 GiB-seconds and 2 million requests on request-based billing, which a demo like this fits
inside easily. It scales to zero, so the evaluator's first hit pays a cold start while the image
pulls and the graph loads. Needs a billing account and a container registry.
Source: https://cloud.google.com/run/pricing

**A laptop plus localtunnel or ngrok** — what the team uses now. Free, but only while that laptop is
awake and online, and the URL changes each time it restarts. Fine for the in-person demo on 17-18
December. Not something to send an external evaluator.

## What "it works for anyone" actually requires

1. The image carries the data layer (item 3 above), so boot does not depend on Overpass.
2. The service stays reachable through the evaluation window; a 48-hour sleep is fine as long as
   someone opens the URL the morning of the demo.
3. `WL_CORS_ORIGINS` is left permissive (`*`, the default) or set to the deployed origin.
