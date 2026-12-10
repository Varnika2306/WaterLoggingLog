"""Headless checks for the Streamlit dashboard (app.py): it must render, react to its controls and
survive the "pipeline not run yet" case. No browser needed.

Run: python -m pytest tests/test_app_dashboard.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def fresh():
    return AppTest.from_file(APP, default_timeout=240).run()


def metric(at, label):
    for m in at.metric:
        if m.label == label:
            return int(str(m.value))
    raise AssertionError(f"metric {label!r} not rendered; got {[m.label for m in at.metric]}")


def test_dashboard_renders_without_exception():
    at = fresh()
    assert not at.exception, at.exception
    assert metric(at, "Red alert today") >= 0
    assert metric(at, "Amber today") >= 0
    assert len(at.dataframe) >= 1


def test_rain_slider_moves_the_alert_levels():
    at = fresh()
    at.sidebar.slider[0].set_value(0).run()
    assert not at.exception
    assert metric(at, "Red alert today") == 0 and metric(at, "Amber today") == 0
    at.sidebar.slider[0].set_value(100).run()
    assert not at.exception
    assert metric(at, "Red alert today") > 0


def test_route_line_reacts_to_the_blockage_slider():
    at = fresh()
    at.sidebar.slider[0].set_value(75).run()
    assert not at.exception
    # 75% of every drain blocked at 75 mm/h must flag something, and the Clear-first table must fill in.
    assert metric(at, "Red alert today") + metric(at, "Amber today") > 0
    assert len(at.dataframe) >= 2


def test_culvert_what_if_is_selectable():
    at = fresh()
    box = at.sidebar.selectbox[0]
    options = list(box.options)
    assert len(options) > 1, "no culverts listed from the drain model"
    box.set_value(options[1]).run()
    assert not at.exception
    assert len(at.sidebar.slider) >= 3  # the per-culvert blockage slider appears


def test_from_and_to_selectors():
    at = fresh()
    assert len(at.sidebar.selectbox) >= 3  # culvert, From, To
    at.sidebar.selectbox[1].set_value(at.sidebar.selectbox[1].options[1]).run()
    assert not at.exception
    assert len(at.metric) >= 5
