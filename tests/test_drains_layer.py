"""The drain-edges GeoJSON both clients read must never crash a client when it is missing.

Run: python -m pytest tests/test_drains_layer.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import drain_graph  # noqa: E402

EMPTY = {"type": "FeatureCollection", "features": []}


def test_missing_file_returns_an_empty_collection(monkeypatch, tmp_path):
    """A fresh clone has no pipeline outputs: /api/drains used to answer 500 and the dashboard crashed."""
    monkeypatch.setattr(drain_graph, "EDGES_GEOJSON", tmp_path / "not_built_yet.geojson")
    assert drain_graph.edges_geojson() == EMPTY


def test_existing_file_is_returned_unchanged(monkeypatch, tmp_path):
    payload = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"area_km2": 1.2, "culverts": "Hosur Road"},
            "geometry": {"type": "LineString", "coordinates": [[77.60, 12.90], [77.61, 12.90]]},
        }],
    }
    path = tmp_path / "drain_graph_edges.geojson"
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(drain_graph, "EDGES_GEOJSON", path)
    assert drain_graph.edges_geojson() == payload
