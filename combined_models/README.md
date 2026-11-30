# Combined waterlogging model (Stage 1 terrain/drain + Stage 2 ward-day)

Part of the main `WaterLoggingLog` repository (`combined_models/`). Uses `training/sage_improvements/results/oof_node_predictions.csv` (Improved GraphSAGE) by default, falling back to `data_small/*stage1_node_risk_scores.csv` if absent. Run the full pipeline from the repo root with:

```bash
venv\Scripts\python.exe combined_models\run_all.py
```

## Question
Which of Bengaluru's 198 wards gets a water-stagnation complaint on a given day? Same split as the team repo: train 2020-2023, test Jan 2024 to Jun 2025 (18 months: one full monsoon + pre-monsoon). Hyper-parameters tuned on 2023 only (train 2020-2022); the test period is scored once.

## Trivial baselines & temporally leak-free Stage 2 check (`exp_baselines_leakfree.py`)
To verify that Model E beats simple heuristics and is not inflated by static 2026 BBMP flood-point counts (`n_flood_pts`, `flood_pts_per_km2`, `n_flood_*`, `n_low_*`, `rain_x_pts`), we compare on the same Jan 2024–Jun 2025 test set (`outputs/baselines_and_leakfree.csv`):

| model | auc | avg_precision | recall_at_5pct_far | precision_at_5pct_far | within_day_auc | n_features |
|---|---|---|---|---|---|---|
| Baseline: Month climatology | 0.6673 | 0.0342 | 0.0000 | — | 0.5000 | 1 |
| Baseline: Ward historical rate (usual suspects) | 0.7163 | 0.0540 | 0.1876 | 0.0778 | 0.7212 | 1 |
| Baseline: Persistence only (prev-day complaints) | 0.7254 | 0.0960 | 0.2672 | 0.1068 | 0.5963 | 3 |
| **Model E (leak-free: no static flood-point snapshot)** | **0.8302** | **0.1481** | **0.3810** | **0.1402** | **0.7434** | 53 |
| Model E (full) | 0.8323 | 0.1481 | 0.3954 | 0.1447 | 0.7427 | 59 |

Key takeaways:
- Removing all 6 static flood-point snapshot features changes AUC by only -0.002 (0.8323 → 0.8302) with identical AP (0.1481) and slightly higher within-day AUC (0.7434).
- Model E substantially outperforms persistence (+0.105 AUC, +0.052 AP) and ward historical rate (+0.114 AUC, +0.094 AP), though ward historical rate alone already reaches 0.7212 within-day AUC (Model E adds +0.022).

## Results (test set, 106,128 ward-days, 2,223 flood ward-days)
| model | auc | avg_precision | recall_at_5pct_far | precision_at_5pct_far | within_day_auc | n_features |
|---|---|---|---|---|---|---|
| A. repo best (stage2 baseline features) | 0.808 | 0.106 | 0.331 | 0.124 | 0.722 | 17 |
| B. A + rain history (lags 1-7, 14/30d totals) | 0.807 | 0.108 | 0.327 | 0.123 | 0.723 | 32 |
| C. B + richer terrain/drain (Stage-1-style) | 0.807 | 0.109 | 0.324 | 0.122 | 0.724 | 45 |
| D. C + ward complaint history (past only) | 0.82 | 0.121 | 0.339 | 0.127 | 0.74 | 54 |
| E. D + neighbour wards + city-wide previous day | 0.832 | 0.148 | 0.395 | 0.145 | 0.743 | 59 |

A is the team repo's best Stage 2 feature set (our rerun: AUC 0.808, repo CSV says 0.806). E is the combined model.
precision_at_5pct_far = share of alerts that are real when alarms are set to fire on 5% of non-flood ward-days.

## What each step adds
- B rain history: nothing. Lags and 14/30 day totals do not help beyond what A has.
- C richer terrain and drain features (slope, TPI, upstream area, drain length per km2, per-layer flood points): nothing.
- D each ward's own past complaints (flood 7/30/90/365 days, drain, other, days since last flood, all shifted one day): +0.013 AUC.
- E previous-day flood complaints in neighbouring wards and city-wide: +0.012 AUC, AP 0.121 to 0.148, recall at 5% false alarms 34% to 40%.

## Stage 1 (GraphSAGE node scores) + Stage 2 ensemble
Stage 1 input: `data_small/*stage1_node_risk_scores.csv` (the file name carries an `N-` prefix from the web upload; the scripts glob for it) (157,533 nodes in the 8 BBMP zones: node_id, lon, lat, risk_score; out-of-fold, 8-fold leave-one-zone-out GraphSAGE, 45 epochs, hidden 64, seed 42). It is a retrain of the team notebook's GraphSAGE part, so it may differ slightly from Krishna's own run. Per-zone AUC of the scores: 0.56 to 0.73.
Each node is assigned to its ward, then four ward features are made (mean, max, 90th percentile, share of nodes in the city's top 10%). Same split and tuning as above. Run: `WL_DATA_ROOT=/path/to/team/repo python run_ensemble.py` then `python make_figs.py`.

| model | auc | avg_precision | recall_at_5pct_far | precision_at_5pct_far | within_day_auc |
|---|---|---|---|---|---|
| Stage 1 alone (ward mean GraphSAGE score, static) | 0.534 | 0.022 | 0.027 | 0.013 | 0.544 |
| Stage 2 alone (model E above) | 0.832 | 0.148 | 0.395 | 0.145 | 0.743 |
| Blend, rank average (weight on Stage 2 picked on 2023: 1.0) | 0.832 | 0.148 | 0.395 | 0.145 | 0.743 |
| Stacked: model E + Stage 1 ward features | 0.831 | 0.146 | 0.383 | 0.141 | 0.741 |

Result: **adding Stage 1 does not improve the ward-day model.** The blend picks zero weight for Stage 1. Stacking is slightly worse (paired bootstrap over test months, stacked minus Stage 2, AUC: -0.003 to -0.0002). The same holds in every zone (`outputs/ensemble_by_zone.csv`).
Why: Stage 1 is a static "where" score. Across wards it is only weakly linked to where complaints actually happened (Spearman 0.16 with each ward's test-period flood days, versus 0.87 for the Stage 2 average score), and it has no information about "when". Ward complaint history already carries the where.
Maps and charts are made by `make_figs.py` and `make_figs2.py` and are committed under `outputs/`. Stage 1 may still be useful at node level (street/road routing), which a ward-day label cannot measure.
Caveat: zones with few flood days (e.g. Dasarahalli) have noisy per-zone numbers.


## Improvement experiments (2026-11-29)
Everything here was selected on the 2023 validation year (train 2020-2022); the test period was scored once at the end. Scripts: `exp_common.py`, `exp_val.py`, `exp_val2.py`, `exp_perm2.py`, `final_eval.py`, figures via `make_figs2.py`.

Tried and rejected (validation numbers in `outputs/`):
- Class-imbalance weighting (`scale_pos_weight` 3/10/25/50): lowers validation average precision (0.079 -> 0.065-0.073).
- More neighbour/city smoothing (city 3d/7d, neighbour 7d/30d flood history, neighbour rain): no validation gain over E.
- Stage 1 x rain interactions (rain_3d x node-risk mean, etc.): lowers validation AP (0.074-0.076). Second line of evidence that Stage 1 adds nothing at ward-day level; its static "where" is already in the complaint history.
- Isotonic calibration fitted on 2023: ranking metrics unchanged by construction, test Brier slightly worse (0.01927 -> 0.01945), so raw scores stay.

Closest candidate: E + each ward's own previous-day flood count (`own_fl_prev`), then permutation-pruned to 33 features (`outputs/permutation_importance_val.csv`). Validation AP improved 0.0794 -> 0.0877, but on the test period it did NOT hold up: AUC 0.8306 vs E's 0.8323, AP 0.1486 vs 0.1481, and the paired-bootstrap 95% CI for the AUC difference includes 0 (-0.006 to +0.002). **E stays the model.**

New diagnostics in `outputs/`:
| file | what |
|---|---|
| `permutation_importance_val.csv`, `feature_importance.png` | validation permutation importance; `city_fl_prev` dominates, then `dr_90d`, `sm_change`, `own_fl_prev` |
| `alert_topk.csv` | top-k wards per day: k=10 catches ~20% of test flood ward-days, k=20 ~33% |
| `improvements_metrics.csv`, `improvements_by_zone.csv/.png` | E vs the candidate, overall and per zone |
| `calibration_bins.csv`, `calibration.png` | reliability of the predicted probabilities |
| `test_timeline.png` | weekly predicted vs actual flood ward-days on the test period |
| `ward_risk_maps.png` | Stage 1 map, Stage 2 map, actual test flood-days map |


## Stage 1 at street/node level (2026-11-29)
The ward-day tests say Stage 1 adds nothing to "which ward, which day". This tests what it is actually for: "which spots inside a ward", and whether combining Stage 1 + Stage 2 helps rank streets city-wide on flood days. Node label: within 150 m of an official BBMP/KSRSAC flood point (8,428 of 157,533 nodes, 5.3%). The scores are out-of-fold by zone (Improved GraphSAGE), so the check is fair. Script: `node_level.py`, results in `outputs/node_level_metrics.json`, `outputs/node_level_within_ward.csv`.
- Within-ward ranking: mean AUC 0.654, median 0.683 over 166 wards with enough labelled nodes; 77% of wards beat chance. Per zone 0.574 (East) to 0.780 (Yelahanka).
- Within flooded wards on flood days (`1,991` ward-days): mean AUC 0.674 (median 0.690). Note: within a single ward on one day, Stage 2 is constant across all streets, so this measures Stage 1's within-ward ranking on flood days.
- **City-wide street-day test (`134` test days with >=5 flood wards):** ranking all 157,533 streets across the city against official flood-point nodes in flooded wards:
  - Stage 1 alone: mean AUC **0.678**, top-5% capture **12.5%**
  - Stage 2 alone: mean AUC **0.616**, top-5% capture **11.3%**
  - **Combined (Stage 2 × Stage 1 share): mean AUC 0.703, top-5% capture 15.6%**

Bottom line: the stages are complementary, not redundant. Stage 2 says when and which ward; Stage 1 says where inside it—and combining them beats both stages alone when ranking streets city-wide on flood days.

## Honest limits
- Stage 1 scores are now included (see above). They come from a retrain of the team notebook's GraphSAGE code, not Krishna's exact saved run.
- E uses complaints from the previous day, so it needs the complaint feed to be current at prediction time.
- Still a weak alert system: about 1 in 7 alerts is real at 5% false alarms. Complaints are a noisy label for flooding.
- Ward-level mean features hide spots, and one test period (18 months) has few flood days.

## Run
1. Clone the team repo and run its run_terrain.py (builds data/processed rasters).
2. WL_DATA_ROOT=/path/to/team/repo python run.py N for N in 0..4 (one feature set each), results in outputs/metrics_N.json.
Needs: pandas numpy geopandas rasterio scikit-learn lightgbm shapely.


## Flood-aware routing demo (2026-11-29)
Question: on a flood-risk day, can the two stages together pick a safer road route than the fastest one, and at what cost in time? Script: `route_demo.py` (`WL_DATA_ROOT=/path/to/team/repo python route_demo.py`; needs osmnx, networkx, geopandas, lightgbm). Outputs: `outputs/route_demo.png`, `route_demo_summary.json`, `route_demo_showcase.json`, `route_demo_pairs.csv`.

How it works
- Study area: a 11 x 11 km box (Koramangala, HSR, Silk Board, Indiranagar, Domlur), OpenStreetMap drive network, 20,861 nodes.
- Ward-day risk: a light version of model E (complaint history, neighbours, rain, soil moisture, flood points per km2; no terrain rasters, which added nothing earlier). Test AUC 0.831 on the same 2024-Jan to 2025-Jun test set. Trained on 2020-2023 only.
- Street share: each road node takes the Stage 1 score of the nearest Stage 1 node (within about 200 m) divided by its ward's mean Stage 1 score. Node risk = ward-day risk x that share (the same product as `node_level.py`). Krishna's own edge file was too large to download here, so the road graph is OSM, not his graph.
- Edge cost = travel time x (1 + 3 x relative risk). Relative risk = node risk divided by one fixed scale, the 95th percentile on the flood day. "Fastest" ignores risk. "Safer" uses the cost.
- Demo day: 2025-05-19, the test day with the most flood complaints in the study area (36 wards, picked after the fact). Dry day for comparison: 2024-01-01.

Results (120 random start/end pairs 4 to 9 km apart, flood day)
- The safer route differs from the fastest on 88 of 119 pairs. Median extra time is 0.2 min (1.7%).
- Road length above the high-risk line: 0.70 km per trip on the fastest route, 0.50 km on the safer one.
- On the dry day the same rule changes the route on only 2 of 60 pairs, so it does not detour when nothing is forecast.
- The figure shows the pair with the biggest cut in high-risk road within +25% time: 21.7 min fastest with 3.4 km of high-risk road, 24.4 min safer with 0 km.

Check against an independent label (the 399 official flood points, counted within 100 m of each route)
- Fastest 2.79 points per trip, safer 2.50. Fewer on 26% of pairs, more on 16%, equal on the rest. So the safer route avoids official flood points only slightly. In the showcase pair it passes 3 official points against 2 on the fastest route.

Limits
- Street labels are static (a retrain of GraphSAGE on flood-point proximity). They mark terrain and drain risk, not live water on a street.
- Ward-day risk is a ward-wide number from complaint counts, a noisy proxy for flooding. Street-level truth does not exist in this data.
- The day was picked because it was a bad day, and the showcase pair was picked from the sample because it looks good. The aggregate numbers above are the fair ones.
- Stage 1 labels are within 150 m of the same flood points used in the check above, so that check is not fully independent.
- Retrospective only. No traffic, no road closures, no real water-depth data, one study area. It is a demo of the idea, not a validated routing product.
