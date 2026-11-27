# Phase 2 demo: step by step

About 10 minutes. Run everything from the project folder on Rohan's laptop:

```bash
cd C:\Users\rohan\OneDrive\Desktop\cursorOP\water
```

Do not switch git branches before the demo. The Stage 1 results are shown from GitHub, and the dashboard runs
from the code already on this laptop.

## Before the demo (10 minutes, once)

1. Start the dashboard and leave it running in its own terminal:

   ```bash
   .venv\Scripts\python server.py
   ```

   Open http://localhost:8000. If the map is blank, wait 20 seconds and refresh (it loads the road and drain
   graphs on start).
2. Open these browser tabs in order:
   - GitHub, Stage 1 branch: https://github.com/nishachari-here/WaterLoggingLog/tree/stage1-preprocessing
   - `training/README.md` on that branch (sections 5 to 7)
   - The Colab notebook: https://colab.research.google.com/drive/1z3HFeoeAyYQq7-j6szmXGZM-WKc8uoZQ
   - The GCN prediction map: double-click `outputs\stage2_gcn_ward_predictions.html`
   - The dashboard: http://localhost:8000
3. Open a second terminal in the project folder for the live training run in step 3.

## 1. The data (1 minute)

- Open `data\opencity\README.md`. Every label is a BBMP or KSRSAC record from the OpenCity portal: 399 flood
  records (388 distinct locations) and 8,274 dated flood complaints across 198 wards. Nothing is synthetic.
- Optional picture: `outputs\terrain_overview.png` (elevation, drainage, height above drainage).

## 2. Stage 1, where it floods (2 minutes)

On GitHub, `stage1-preprocessing` branch:

1. `stage1/labels_map.png`: road and drain graph nodes labelled from the official flood points.
2. `training/README.md`, section 2: leave-one-zone-out validation, the graph edges cut between zones so the
   GNN cannot see the held-out zone.
3. Section 5, the comparison table: logistic regression, Random Forest and GraphSAGE.
4. `training/results/top20_capture_comparison.png` and `roc_curves.png`.
5. Section 7, feature importance: valley position (`tpi1000_m`), elevation and height above drainage matter
   most.

What to say: GraphSAGE is slightly better on most measures, the margin varies by zone, and terrain alone cannot
see blocked drains or underpasses (Dasarahalli is the weak zone).

## 3. Stage 2, when it floods (3 minutes)

1. In the second terminal, train the baseline models live (about 1 to 2 minutes):

   ```bash
   .venv\Scripts\python run_stage2.py
   ```

   It trains on 2020 to 2023 and tests on 2024 to June 2025. Point at the last column: rainfall alone cannot
   tell which wards flood on a flood day; ward features can.
2. Colab notebook: scroll through the cells that already ran. Do not press Run (the data files are in one team
   member's Google Drive, and training takes several minutes).
   - Cell 0: the five input tables, 198 wards and 387,882 ward-days.
   - Cell 2: the first GCN predicted no floods at all. Its "97.9% accuracy" only reflects that floods are
     rare. This is a good point to show you understand why accuracy is the wrong measure.
   - Cell 3: the fixed model, with class weighting, dropout and a 2023 tuning year.
   - Cell 5: saves the model, the test predictions and the ward GeoJSON.
3. Open `outputs\stage2_gcn_ward_predictions.html`: wards coloured by how many test days the GCN flagged them.
   Hover a ward to compare "days flagged" with "days with a flood complaint". The north-east (Horamavu, Jakkur,
   Thanisandra) stands out, which matches where complaints concentrate.

## 4. The dashboard (4 minutes)

At http://localhost:8000, Scenario mode:

1. Rain today 30 mm/h, From Koramangala (Forum), To Marathahalli. The usual route crosses three red hotspots
   (Silk Board, Bellandur, Madiwala). The suggested green route avoids them for 4 extra minutes.
2. Hotspots tab: each hotspot's rain against its threshold. Click one and the map flies to it.
3. "What if this culvert is blocked?": pick the 80 Feet Road culvert and Koramangala turns red.
4. Clear first tab: drains ranked by how much clearing them helps.
5. Rain today 10, rain later 45 in 2 days: everything clear today, dashed "watch" rings appear.
6. Live forecast: real Open-Meteo forecast for the next four days.

What to say: the dashboard currently uses the physics-based thresholds. Phase 3 replaces them with the trained
model's predictions.

## 5. Phase 3 plan (30 seconds)

- Feed the trained model's predictions into the dashboard in place of the physics thresholds.
- Mobile app with GPS and the replay of the 19 May 2025 storm.

## Do not claim

- The accuracy figures (93% or 97.9%). Floods are 2% of ward-days, so a model that never predicts a flood
  scores 98%.
- That the GCN beats the baselines. On the same test it performs on par with gradient boosting.
- That the dashboard already uses the trained model. It uses the physics thresholds.

## Known issues in the Colab Stage 2 notebook (fix in Phase 3, be ready if asked)

1. `n_other` (other complaints filed the same day) is a model input. It is only known after the day ends, so a
   true forecast cannot use it. Drop it and retrain.
2. `best_model_state = model.state_dict().copy()` is a shallow copy, so the "best" checkpoint is overwritten
   by later epochs; the saved model is the last epoch while the threshold came from the best one. Use
   `copy.deepcopy(model.state_dict())`.
3. Feature standardisation uses the mean and spread of all dates, including the test period. Compute them on
   the training dates only.
4. The threshold search stops at 0.7, which is the value it chose. Extend the range.
5. The GeoJSON is a summary of the test period (days flagged per ward, at ward centres). To drive the
   dashboard, the model must output a probability per ward for a given day's forecast, and each hotspot then
   takes its ward's value.
