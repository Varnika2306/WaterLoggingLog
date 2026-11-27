"""Map of the Stage 2 GCN's ward predictions (from the team's Colab run) for the Phase 2 demo.

Reads data/models/stage2_gcn/ward_waterlogging_predictions.geojson: one point per ward with the number of
days in the 2024-25 test period on which the GCN flagged that ward. Draws the real ward shapes coloured by
that count, so it reads as a map rather than 198 dots.

    .venv\\Scripts\\python docs\\demo\\make_prediction_map.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import folium
import numpy as np

import config
from pipeline import labels

PRED = ROOT / "data" / "models" / "stage2_gcn" / "ward_waterlogging_predictions.geojson"
RESULTS = ROOT / "data" / "models" / "stage2_gcn" / "model_test_results.npz"
OUT = config.OUT_DIR / "stage2_gcn_ward_predictions.html"


def main():
    pred = json.loads(PRED.read_text())
    alerts = {f["properties"]["ward_id"]: f["properties"]["test_waterlogging_alerts"] for f in pred["features"]}
    days = np.load(RESULTS)["preds"].shape[0]
    reported = np.load(RESULTS)["targets"].sum(axis=0)  # same ward order as the GeoJSON (sorted ward_id)

    wards = labels.wards()
    wards["ward_id"] = range(1, len(wards) + 1)  # Colab ward_id = order in the 2015 ward map
    names = {f["properties"]["ward_id"]: f["properties"]["ward_name"] for f in pred["features"]}
    mismatched = [w for w, n in zip(wards.ward_id, wards.ward) if names.get(w) != n]
    if mismatched:
        sys.exit(f"ward ids do not line up with the ward map: {mismatched[:5]}")
    wards["alert_days"] = wards.ward_id.map(alerts)
    wards["reported_days"] = [int(reported[i - 1]) for i in wards.ward_id]

    m = folium.Map(location=[12.97, 77.59], zoom_start=11, tiles="OpenStreetMap")  # CARTO tiles now need a key
    folium.Choropleth(
        geo_data=wards[["ward", "geometry"]].to_json(), data=wards, columns=["ward", "alert_days"],
        key_on="feature.properties.ward", fill_color="YlOrRd", fill_opacity=0.75, line_opacity=0.4,
        legend_name=f"Days the GCN flagged the ward (out of {days} test days, Jan 2024 to Jun 2025)",
    ).add_to(m)
    folium.GeoJson(
        wards[["ward", "zone", "alert_days", "reported_days", "geometry"]].to_json(),
        style_function=lambda f: {"fillOpacity": 0, "weight": 0},
        tooltip=folium.GeoJsonTooltip(["ward", "zone", "alert_days", "reported_days"],
                                      aliases=["Ward", "Zone", "Days flagged by GCN", "Days with a flood complaint"]),
    ).add_to(m)
    m.save(OUT)
    top = wards.nlargest(5, "alert_days")[["ward", "alert_days", "reported_days"]]
    print(top.to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
