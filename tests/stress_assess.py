"""Stress test for the running server: python tests/stress_assess.py [--url http://127.0.0.1:8000] [--pairs 12]
Use --all-pairs --weather 0 30 50 100 300 for every ordered built-in place pair at each rain level.

Start the server first (python server.py). Uses only the Python standard library.
It sends normal, odd and hostile requests to /api/assess and the helper endpoints and prints one line
per check: PASS, WARN (works, but looks wrong) or FAIL (crash, 5xx, bad number, missing field).
Results are also saved to tests/output/stress_results.json. Send that file or the printed summary back.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--pairs", type=int, default=12, help="how many place pairs to sweep")
ap.add_argument("--all-pairs", action="store_true", help="sweep every ordered non-self place pair")
ap.add_argument("--weather", type=float, nargs="+", default=[30], help="scenario rain values in mm/h")
ap.add_argument("--slow", type=float, default=25.0, help="seconds before a request counts as slow")
ARGS = ap.parse_args()

RESULTS = []
NO_DRY_ROUTE_CASES = []
EXTENDED_DETOUR_CASES = []


def call(method, path, body=None, raw=None, timeout=120):
    """Returns (status, parsed_json_or_text, seconds). Never raises."""
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(ARGS.url + path, data=data, method=method, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode("utf-8", "replace")
            status = r.status
    except urllib.error.HTTPError as e:
        txt, status = e.read().decode("utf-8", "replace"), e.code
    except Exception as e:  # connection refused, timeout, reset
        return 0, f"{e.__class__.__name__}: {e}", time.time() - t0
    try:
        return status, json.loads(txt), time.time() - t0
    except ValueError:
        return status, txt, time.time() - t0


def record(name, level, detail=""):
    RESULTS.append({"check": name, "level": level, "detail": str(detail)[:300]})
    print(f"{level:4}  {name}" + (f"  -> {str(detail)[:200]}" if detail else ""), flush=True)


def expect_status(name, got, want, body, secs):
    """want: an int or a tuple of acceptable codes."""
    want = want if isinstance(want, tuple) else (want,)
    if got in want:
        record(name, "PASS", f"{got} in {secs:.1f}s")
    elif got >= 500 or got == 0:
        record(name, "FAIL", f"server error {got}: {str(body)[:160]}")
    else:
        record(name, "WARN", f"got {got}, expected {want}: {str(body)[:120]}")


def bad_number(x):
    return isinstance(x, float) and (math.isnan(x) or math.isinf(x))


def walk_numbers(obj, path=""):
    """Yield the path of every NaN/inf/negative-time number in a response."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk_numbers(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:50]):
            yield from walk_numbers(v, f"{path}[{i}]")
    elif bad_number(obj):
        yield path


def route_checks(name, resp, secs):
    """Checks every route in a good /api/assess response. Returns True if all passed."""
    global NO_DRY_ROUTE_CASES, EXTENDED_DETOUR_CASES
    ok = True
    r = resp.get("route") if isinstance(resp, dict) else None
    if not r:
        record(name, "FAIL", "no route in response")
        return False
    if r.get("usual_crosses_waterlogging") and r.get("usual") is not None:
        record(name + " unsafe usual route", "FAIL", "waterlogging route was exposed as usual")
        ok = False
    options = r.get("options") or []
    unsafe_options = r.get("unsafe_options") or []
    if not options and r.get("usual_crosses_waterlogging"):
        NO_DRY_ROUTE_CASES.append(name)
        if not unsafe_options:
            record(name + " unsafe fallback", "FAIL", "no safe route and no unsafe fallback was returned")
            ok = False
    if options and unsafe_options:
        record(name + " route fallback", "FAIL", "unsafe routes were returned despite safe options")
        ok = False
    for option in unsafe_options:
        if not option.get("unsafe"):
            record(name + " unsafe fallback", "FAIL", f"{option.get('label')} was not marked unsafe")
            ok = False
    if unsafe_options and all(option.get("unsafe") for option in unsafe_options):
        record(name + " unsafe fallback", "PASS", f"{len(unsafe_options)} route(s) explicitly marked unsafe")
    if any(option.get("extended_detour") for option in options):
        EXTENDED_DETOUR_CASES.append(name)
    bad = list(walk_numbers(resp))
    if bad:
        record(name + " numbers", "FAIL", f"NaN/inf at {bad[:3]}")
        ok = False
    routes = [
        ("usual", r.get("usual"), True),
        ("safe", r.get("safe"), True),
        *[(f"opt{o.get('label')}", o, True) for o in options],
        *[(f"unsafe-{o.get('label')}", o, False) for o in unsafe_options],
    ]
    for label, rt, must_be_safe in routes:
        if not rt:
            continue
        risky = [c for c in rt.get("crosses", []) if "(red)" in c.lower() or "(amber)" in c.lower()]
        if risky and must_be_safe:
            record(f"{name} {label} safe zones", "FAIL", f"route crosses {risky[:3]}")
            ok = False
        if not must_be_safe and not rt.get("unsafe"):
            record(f"{name} {label} unsafe flag", "FAIL", "unsafe route is missing its warning flag")
            ok = False
        km, mn = rt.get("km"), rt.get("min")
        if not isinstance(km, (int, float)) or not isinstance(mn, (int, float)) or km <= 0 or mn <= 0:
            record(f"{name} {label} km/min", "FAIL", f"km={km} min={mn}")
            ok = False
            continue
        speed = km / (mn / 60)
        if speed > 60 or speed < 6:
            record(f"{name} {label} speed", "WARN", f"{km} km in {mn} min = {speed:.0f} km/h")
            ok = False
        if rt.get("min_free") is not None and mn + 0.6 < rt["min_free"]:
            record(f"{name} {label} typical<free", "FAIL", f"min={mn} min_free={rt['min_free']}")
            ok = False
        lo, hi = rt.get("min_low"), rt.get("min_high")
        if lo is not None and hi is not None and not (lo <= mn <= hi):
            record(f"{name} {label} range", "WARN", f"min={mn} not within {lo}-{hi}")
            ok = False
        if not rt.get("latlon"):
            record(f"{name} {label} geometry", "FAIL", "empty latlon")
            ok = False
        else:
            b = config.BBOX
            outside = [
                (lat, lon) for lat, lon in rt["latlon"]
                if not (b["south"] <= lat <= b["north"] and b["west"] <= lon <= b["east"])
            ]
            if outside:
                record(f"{name} {label} Bengaluru bounds", "FAIL", f"route leaves configured coverage at {outside[:2]}")
                ok = False
    if secs > ARGS.slow:
        record(name + " speed", "WARN", f"took {secs:.0f}s")
        ok = False
    return ok


def assess(body=None, raw=None):
    return call("POST", "/api/assess", body=body, raw=raw)


def section(title):
    print(f"\n== {title}", flush=True)


def part1_basics():
    section("1. Server and basic route")
    st, body, secs = call("GET", "/api/health")
    if st != 200:
        record("health", "FAIL", f"{st} {body}  (is server.py running at {ARGS.url}?)")
        finish()
    record("health", "PASS", body)
    st, meta, secs = call("GET", "/api/meta")
    expect_status("meta", st, 200, meta, secs)
    global PLACES, META
    META = meta if isinstance(meta, dict) else {}
    PLACES = [p["name"] for p in META.get("places", [])]
    st, body, secs = assess({})
    expect_status("default route", st, 200, body, secs)
    if st == 200 and route_checks("default route", body, secs):
        route = body["route"]
        primary = (
            route.get("safe")
            or next(iter(route.get("options") or []), None)
            or next(iter(route.get("unsafe_options") or []), None)
            or route.get("usual")
        )
        if primary:
            warning = "UNSAFE · " if primary.get("unsafe") else ""
            record("default route sane", "PASS", f"{warning}{primary['km']} km, {primary['min']} min")
        elif route.get("usual_crosses_waterlogging"):
            record("default route", "PASS", "no unsafe route could be found in the mapped network")
        else:
            record("default route", "FAIL", "response has no route and no unsafe-usual explanation")


def part2_inputs():
    section("2. Odd inputs (should be refused politely, never a 500)")
    ok = (400, 422)
    for name, body in [
        ("same place by name", {"origin": "HSR Layout", "dest": "HSR Layout"}),
        ("same coords", {"origin_coords": [12.93, 77.6], "dest_coords": [12.93, 77.6]}),
        ("coords 1 metre apart", {"origin_coords": [12.93, 77.6], "dest_coords": [12.930005, 77.600005]}),
        ("origin in Mumbai", {"origin_coords": [19.07, 72.87], "dest": "Marathahalli"}),
        ("dest in Chennai", {"dest_coords": [13.08, 80.27]}),
        ("coords at 0,0", {"origin_coords": [0, 0]}),
        ("coords swapped lat/lon", {"origin_coords": [77.6, 12.93]}),
        ("huge coords", {"origin_coords": [1e308, -1e308]}),
        ("unknown origin place", {"origin": "Atlantis"}),
        ("unknown dest place", {"dest": ""}),
        ("very long place name", {"origin": "x" * 5000}),
        ("unicode place name", {"origin": "ಬೆಂಗಳೂರು 🌧"}),
        ("coords as strings", {"origin_coords": ["a", "b"]}),
        ("coords with 3 numbers", {"origin_coords": [12.9, 77.6, 1]}),
        ("coords null items", {"origin_coords": [None, None]}),
        ("unknown culvert", {"culvert": "nope"}),
        ("bad mode", {"mode": "teleport"}),
        ("demand -1", {"demand": -1}),
        ("demand 10001", {"demand": 10001}),
        ("rain -1", {"rain_today": -1}),
        ("rain 301", {"rain_today": 301}),
        ("blockage 2", {"blockage": 2}),
        ("ml_day 4", {"ml_day": 4}),
        ("replay without date", {"mode": "replay"}),
        ("replay bad date", {"mode": "replay", "ml_date": "not-a-date"}),
        ("replay date far past", {"mode": "replay", "ml_date": "1999-01-01"}),
        ("replay date injection chars", {"mode": "replay", "ml_date": "2024-01-01'; --"}),
    ]:
        st, resp, secs = assess(body)
        expect_status(name, st, ok, resp, secs)
    for name, raw in [
        ("empty body", b""),
        ("not JSON", b"hello"),
        ("JSON list", b"[1,2,3]"),
        ("NaN coords", b'{"origin_coords":[NaN,NaN]}'),
        ("deeply nested", b'{"a":' * 200 + b"1" + b"}" * 200),
    ]:
        st, resp, secs = assess(raw=raw)
        expect_status(name, st, ok, resp, secs)
    st, resp, secs = call("GET", "/api/assess")
    expect_status("GET on a POST route", st, (405,), resp, secs)
    for name, path in [
        ("geocode empty", "/api/geocode?q="),
        ("geocode 1 char", "/api/geocode?q=a"),
        ("geocode limit 0", "/api/geocode?q=hsr&limit=0"),
        ("geocode limit 999999", "/api/geocode?q=hsr&limit=999999"),
        ("geocode missing q", "/api/geocode"),
        ("geocode very long", "/api/geocode?q=" + "a" * 4000),
        ("reverse outside city", "/api/reverse?lat=19.07&lon=72.87"),
        ("reverse lat=abc", "/api/reverse?lat=abc&lon=1"),
        ("reverse nan", "/api/reverse?lat=nan&lon=nan"),
    ]:
        st, resp, secs = call("GET", path)
        expect_status(name, st, (200, 400, 422), resp, secs)

    section("3. Extreme but valid inputs (must still give a sane route)")
    for name, body in [
        ("demand 0", {"demand": 0}),
        ("demand 10000", {"demand": 10000}),
        ("no rain", {"rain_today": 0, "rain_later": 0}),
        ("rain 300 mm/h", {"rain_today": 300, "rain_later": 300}),
        ("blockage 1.0", {"blockage": 1.0}),
        ("blockage 0", {"blockage": 0}),
        ("tiny trip (~100 m)", {"origin_coords": [12.9237, 77.4987], "dest_coords": [12.9246, 77.4987]}),
        ("tiny trip (~11 m)", {"origin_coords": [12.9237, 77.4987], "dest_coords": [12.92371, 77.4987]}),
    ]:
        st, resp, secs = assess(body)
        expect_status(name, st, (200, 400), resp, secs)
        if st == 200:
            route_checks(name, resp, secs)


def part3_sweep():
    section("4. Place-pair sweep (route time sanity, typical >= free-flow, range brackets typical)")
    if ARGS.all_pairs:
        pairs = [(a, b) for a in PLACES for b in PLACES if a != b]
    else:
        names = PLACES[: max(2, ARGS.pairs + 1)]
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]][: ARGS.pairs]
    if len(PLACES) < 2:
        record("place pairs", "FAIL", "/api/meta returned fewer than 2 places")
    for a, b in pairs:
        for rain in ARGS.weather:
            st, resp, secs = assess({"origin": a, "dest": b, "mode": "scenario", "rain_today": rain})
            name = f"{a} -> {b} at {rain:g} mm/h"
            expect_status(name, st, 200, resp, secs)
            if st == 200:
                route_checks(name, resp, secs)
    section("5. Reverse direction should take a similar time (within 40%)")
    for a, b in pairs[:4]:
        s1, r1, _ = assess({"origin": a, "dest": b})
        s2, r2, _ = assess({"origin": b, "dest": a})
        if s1 == s2 == 200 and r1["route"].get("safe") and r2["route"].get("safe"):
            m1, m2 = r1["route"]["safe"]["min"], r2["route"]["safe"]["min"]
            ratio = max(m1, m2) / max(1, min(m1, m2))
            record(f"{a} <-> {b}", "PASS" if ratio <= 1.4 else "WARN", f"{m1} min vs {m2} min")


def part4_modes():
    section("6. Modes: live forecast, ML days, replay")
    for d in range(4):
        st, resp, secs = assess({"mode": "live", "risk_source": "ml", "ml_day": d})
        expect_status(f"live ML day {d}", st, (200, 503), resp, secs)
        if st == 200:
            route_checks(f"live ML day {d}", resp, secs)
    st, resp, secs = assess({"mode": "live", "risk_source": "physics"})
    expect_status("live physics", st, (200, 503), resp, secs)
    rep = META.get("replay") or {}
    for label, date in [("replay first day", rep.get("min")), ("replay last day", rep.get("max"))]:
        if date:
            st, resp, secs = assess({"mode": "replay", "ml_date": date})
            expect_status(f"{label} {date}", st, 200, resp, secs)
            if st == 200:
                route_checks(label, resp, secs)
        else:
            record(label, "WARN", "no replay dates on this machine (ML files missing?)")
    for path in ["/api/ml_live", "/api/wards", "/api/drains"]:
        st, resp, secs = call("GET", path)
        expect_status(path, st, (200, 404, 503), resp, secs)
        if st == 200 and list(walk_numbers(resp)):
            record(path + " numbers", "FAIL", "NaN/inf in response")


def part5_load():
    section("7. Repeat and parallel requests")
    import concurrent.futures as cf
    times = []
    for _ in range(3):
        st, resp, secs = assess({})
        times.append(secs)
    record("same request x3", "PASS" if max(times) < ARGS.slow else "WARN", ", ".join(f"{t:.1f}s" for t in times))
    st0, base, _ = assess({})
    with cf.ThreadPoolExecutor(6) as ex:
        outs = list(ex.map(lambda _i: assess({}), range(6)))
    codes = [o[0] for o in outs]
    mins = {round(o[1]["route"]["usual"]["min"]) for o in outs if o[0] == 200 and o[1].get("route", {}).get("usual")}
    if any(c >= 500 or c == 0 for c in codes):
        record("6 parallel requests", "FAIL", f"status codes {codes}")
    elif len(mins) > 1:
        record("6 parallel requests", "WARN", f"same request gave different times {sorted(mins)}")
    else:
        record("6 parallel requests", "PASS", f"{codes}, max {max(o[2] for o in outs):.1f}s")


def part6_hours():
    section("8. Time of day (offline check of pipeline/travel_time.py, run from the repo folder)")
    try:
        sys.path.insert(0, ".")
        from pipeline import travel_time as tt
    except Exception as e:
        record("import travel_time", "WARN", f"run this from the repo root: {e}")
        return
    for road in ("motorway", "primary", "secondary", "residential", None):
        night, nine, six = (tt.slowdown(road, h) for h in (2, 9, 18))
        good = 1.0 <= night <= nine and nine < 3 and six < 3
        record(f"slowdown {road}", "PASS" if good else "FAIL", f"2am x{night}, 9am x{nine}, 6pm x{six}")
    for h in (-1, 0, 23, 24, 99, 8.5):
        try:
            tt.slowdown("primary", h)
            record(f"hour {h}", "PASS")
        except Exception as e:
            record(f"hour {h}", "FAIL", e)
    record("now_hour", "PASS" if 0 <= tt.now_hour() <= 23 else "FAIL", tt.now_hour())


def finish():
    counts = {k: sum(r["level"] == k for r in RESULTS) for k in ("PASS", "WARN", "FAIL")}
    print(f"\nSUMMARY  PASS {counts['PASS']}  WARN {counts['WARN']}  FAIL {counts['FAIL']}")
    out = Path(__file__).resolve().parent / "output" / "stress_results.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "url": ARGS.url,
            "counts": counts,
            "no_dry_route_cases": NO_DRY_ROUTE_CASES,
            "extended_detour_cases": EXTENDED_DETOUR_CASES,
            "results": RESULTS,
        }, f, indent=1)
    print(f"safe-route metrics: extended detours {len(EXTENDED_DETOUR_CASES)}, no dry path {len(NO_DRY_ROUTE_CASES)}")
    print(f"saved {out}")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    PLACES, META = [], {}
    part1_basics()
    part2_inputs()
    part3_sweep()
    part4_modes()
    part5_load()
    part6_hours()
    finish()
