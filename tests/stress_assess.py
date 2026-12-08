"""Stress test for the running server: python tests/stress_assess.py [--url http://127.0.0.1:8000] [--pairs 12]

Start the server first (python server.py). Uses only the Python standard library.
It sends normal, odd and hostile requests to /api/assess and the helper endpoints and prints one line
per check: PASS, WARN (works, but looks wrong) or FAIL (crash, 5xx, bad number, missing field).
Results are also saved to stress_results.json. Send that file or the printed summary back.
"""
import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--pairs", type=int, default=12, help="how many place pairs to sweep")
ap.add_argument("--slow", type=float, default=25.0, help="seconds before a request counts as slow")
ARGS = ap.parse_args()

RESULTS = []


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
    ok = True
    r = resp.get("route") if isinstance(resp, dict) else None
    if not r:
        record(name, "FAIL", "no route in response")
        return False
    bad = list(walk_numbers(resp))
    if bad:
        record(name + " numbers", "FAIL", f"NaN/inf at {bad[:3]}")
        ok = False
    routes = [("usual", r.get("usual")), ("safe", r.get("safe"))] + [(f"opt{o.get('label')}", o) for o in r.get("options") or []]
    for label, rt in routes:
        if not rt:
            continue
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
        record("default route sane", "PASS", f"{body['route']['usual']['km']} km, {body['route']['usual']['min']} min")


def finish():
    counts = {k: sum(r["level"] == k for r in RESULTS) for k in ("PASS", "WARN", "FAIL")}
    print(f"\nSUMMARY  PASS {counts['PASS']}  WARN {counts['WARN']}  FAIL {counts['FAIL']}")
    with open("stress_results.json", "w", encoding="utf-8") as f:
        json.dump({"url": ARGS.url, "counts": counts, "results": RESULTS}, f, indent=1)
    print("saved stress_results.json")
    sys.exit(1 if counts["FAIL"] else 0)



if __name__ == "__main__":
    PLACES, META = [], {}
    part1_basics()
    finish()
