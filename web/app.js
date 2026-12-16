"use strict";

const STATUS = {
  red: { label: "Red alert", color: "var(--red)" },
  amber: { label: "Amber", color: "var(--amber)" },
  green: { label: "Clear", color: "var(--green)" },
};
const KIND = { underpass: "Underpass", junction: "Junction", low_lying: "Low-lying" };

const state = {
  mode: "scenario",
  risk_source: "physics",
  ml_day: 0,
  ml_date: "2025-05-19",
  demand: 2500,
  traffic_period: "current",
  traffic_level: "typical",
  max_routes: 3,
  max_route_share: 0.8,
  rain_today: 30,
  rain_later: 0,
  later_day: 2,
  correct_bias: true,
  blockage: 0.2,
  culvert: "",
  culvert_blockage: 0.9,
  origin: "Koramangala (Forum)",
  dest: "Marathahalli",
};
let meta = null;
let last = null;
let selected = null;
let fitPending = true;
let controller = null;
let timer = null;

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ---------------- theme ----------------
function storedTheme() {
  try { return localStorage.getItem("theme"); } catch { return null; }
}
function effectiveTheme() {
  const t = document.documentElement.dataset.theme;
  if (t) return t;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
// ?theme=light or ?theme=dark pins the theme for one visit (used for screenshots).
const forcedTheme = new URLSearchParams(location.search).get("theme");
if (forcedTheme === "light" || forcedTheme === "dark") document.documentElement.dataset.theme = forcedTheme;
else if (storedTheme()) document.documentElement.dataset.theme = storedTheme();

// ---------------- map ----------------
const map = L.map("map", { zoomControl: true, attributionControl: true }).setView([12.965, 77.63], 12);
// Standard OSM tiles (no key); styles.css tints them per theme via the .basemap class.
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  className: "basemap",
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
}).addTo(map);

const drainRenderer = L.canvas({ padding: 0.5 });

const layers = {
  drains: L.layerGroup(),
  mlWards: L.layerGroup(),
  zones: L.layerGroup().addTo(map),
  routes: L.layerGroup().addTo(map),
  blocked: L.layerGroup().addTo(map),
  hotspots: L.layerGroup().addTo(map),
  endpoints: L.layerGroup().addTo(map),
};
let drainsLoaded = false;
let drainsLoading = false;
let mlLoaded = false;
let mlLoading = false;
let mlData = null;
const wardLayers = {};
const markers = {};

$("theme").addEventListener("click", () => {
  const next = effectiveTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch { /* private mode */ }
  if (last) render(last);
});

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// ---------------- controls ----------------
function intensity(mm) {
  if (mm === 0) return ["No rain", "var(--surface-2)", "var(--muted)"];
  if (mm < 10) return ["Moderate", "color-mix(in srgb, var(--green) 15%, var(--surface))", "var(--green)"];
  if (mm < 30) return ["Heavy", "color-mix(in srgb, var(--amber) 18%, var(--surface))", "var(--amber)"];
  if (mm < 50) return ["Very heavy", "color-mix(in srgb, var(--red) 15%, var(--surface))", "var(--red)"];
  return ["Extreme", "var(--red)", "#fff"];
}

function paintRange(input) {
  const pct = ((input.value - input.min) / (input.max - input.min)) * 100;
  input.style.setProperty("--fill", pct + "%");
}

function syncOutputs() {
  $("o-today").textContent = `${state.rain_today} mm/h`;
  $("o-later").textContent = state.rain_later ? `${state.rain_later} mm/h` : "none";
  $("o-block").textContent = `${Math.round(state.blockage * 100)}%`;
  $("o-cblock").textContent = `${Math.round(state.culvert_blockage * 100)}%`;
  $("o-demand").textContent = `${state.demand.toLocaleString("en-IN")} per hour`;
  const [label, bg, fg] = intensity(state.rain_today);
  const it = $("i-today");
  it.textContent = label;
  it.style.background = bg;
  it.style.color = fg;
  document.querySelectorAll('input[type="range"]').forEach(paintRange);
}

function schedule(delay = 160) {
  clearTimeout(timer);
  timer = setTimeout(assess, delay);
}

function bindRange(id, key, scale = 1) {
  $(id).addEventListener("input", (e) => {
    state[key] = Number(e.target.value) / scale;
    syncOutputs();
    schedule();
  });
}
bindRange("rain-today", "rain_today");
bindRange("rain-later", "rain_later");
bindRange("blockage", "blockage", 100);
bindRange("culvert-block", "culvert_blockage", 100);
bindRange("demand", "demand");
["traffic-period", "traffic-level"].forEach((id) =>
  $(id).addEventListener("change", (e) => {
    state[id.replace("-", "_")] = e.target.value;
    schedule(0);
  }),
);
$("max-routes").addEventListener("change", (e) => {
  state.max_routes = Number(e.target.value);
  schedule(0);
});
$("max-route-share").addEventListener("change", (e) => {
  state.max_route_share = Number(e.target.value);
  schedule(0);
});

document.querySelectorAll(".segmented button").forEach((b) =>
  b.addEventListener("click", () => {
    state.mode = b.dataset.mode;
    document.querySelectorAll(".segmented button").forEach((x) => x.setAttribute("aria-selected", x === b));
    $("scenario-controls").hidden = state.mode !== "scenario";
    $("live-controls").hidden = state.mode !== "live";
    $("replay-controls").hidden = state.mode !== "replay";
    $("drains-section").hidden = state.mode === "replay";  // ML sets every level on past days
    schedule(0);
  }),
);

// ---- which ML day the route is planned on: live forecast day (0-3) or a past replay date ----
function setRouteDay(day) {
  state.ml_day = day;
  document.querySelectorAll("#ml-day-chips button").forEach((x) => x.setAttribute("aria-checked", Number(x.dataset.day) === day));
}
document.querySelectorAll("#ml-day-chips button").forEach((b) =>
  b.addEventListener("click", () => { setRouteDay(Number(b.dataset.day)); schedule(0); }),
);

function setRouteDate(date) {
  const r = meta?.replay;
  if (!date || (r && (date < r.min || date > r.max))) return false;
  state.ml_date = date;
  $("route-date").value = date;
  document.querySelectorAll("#route-storms button").forEach((x) => x.setAttribute("aria-pressed", x.dataset.day === date));
  if (r) {
    $("route-prev").disabled = date <= r.min;
    $("route-next").disabled = date >= r.max;
  }
  return true;
}
const pickRouteDate = (date) => { if (date !== state.ml_date && setRouteDate(date)) schedule(0); };
$("route-date").addEventListener("change", (e) => pickRouteDate(e.target.value));
$("route-prev").addEventListener("click", () => pickRouteDate(shiftDay(state.ml_date, -1)));
$("route-next").addEventListener("click", () => pickRouteDate(shiftDay(state.ml_date, 1)));

document.querySelectorAll("#later-day button").forEach((b) =>
  b.addEventListener("click", () => {
    state.later_day = Number(b.dataset.day);
    document.querySelectorAll("#later-day button").forEach((x) => x.setAttribute("aria-checked", x === b));
    schedule(0);
  }),
);

document.querySelectorAll("#risk-source button").forEach((b) =>
  b.addEventListener("click", () => {
    state.risk_source = b.dataset.source;
    document.querySelectorAll("#risk-source button").forEach((x) => x.setAttribute("aria-checked", x === b));
    $("ml-day-chips").hidden = state.risk_source !== "ml";
    schedule(0);
  }),
);

$("bias").addEventListener("change", (e) => { state.correct_bias = e.target.checked; schedule(0); });
$("culvert").addEventListener("change", (e) => {
  state.culvert = e.target.value;
  $("culvert-block-field").hidden = !state.culvert;
  schedule(0);
});
$("origin").addEventListener("change", (e) => { state.origin = e.target.value; fitPending = true; schedule(0); });
$("dest").addEventListener("change", (e) => { state.dest = e.target.value; fitPending = true; schedule(0); });
$("swap").addEventListener("click", () => {
  [state.origin, state.dest] = [state.dest, state.origin];
  $("origin").value = state.origin;
  $("dest").value = state.dest;
  fitPending = true;
  schedule(0);
});

let mlAutoShown = false;  // the ML ward layer was switched on by an ML mode, not by the user

document.querySelectorAll("[data-layer]").forEach((cb) =>
  cb.addEventListener("change", async () => {
    if (cb.dataset.layer === "mlWards") mlAutoShown = false;  // the user's own choice wins
    const layer = layers[cb.dataset.layer];
    if (cb.dataset.layer === "drains" && cb.checked && !drainsLoaded) {
      if (drainsLoading) return;
      cb.disabled = true;
      const ok = await loadDrains();
      cb.disabled = false;
      if (!ok) { cb.checked = false; return; }
    }
    if (cb.dataset.layer === "mlWards" && cb.checked && !mlLoaded) {
      if (mlLoading) return;
      cb.disabled = true;
      const ok = await loadMlReplay();
      cb.disabled = false;
      if (!ok) { cb.checked = false; return; }
    }
    cb.checked ? layer.addTo(map) : map.removeLayer(layer);
  }),
);

document.querySelectorAll(".tabs button").forEach((b) =>
  b.addEventListener("click", () => showTab(b.dataset.tab)),
);
async function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", x.dataset.tab === name));
  ["route", "hotspots", "priorities", "ml"].forEach((t) => ($(`tab-${t}`).hidden = t !== name));
  if (name === "ml") {
    const cb = document.querySelector('[data-layer="mlWards"]');
    if (!mlLoaded && !mlLoading) await loadMlReplay();
    if (mlLoaded && cb && !cb.checked) {
      cb.checked = true;
      layers.mlWards.addTo(map);
    }
  }
}

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => (t.hidden = true), 4000);
}

function progress(on) {
  const p = $("progress");
  if (on) { p.className = "progress"; void p.offsetWidth; p.className = "progress on"; }
  else { p.className = "progress done"; }
}

// ---------------- data ----------------
async function loadDrains() {
  drainsLoading = true;
  progress(true);
  try {
    const r = await fetch("/api/drains");
    if (!r.ok) throw new Error(r.statusText);
    const gj = await r.json();
    L.geoJSON(gj, {
      renderer: drainRenderer,
      style: (f) => ({
        color: css("--accent"),
        weight: 1 + Math.min(Number(f.properties?.area_km2 || 0), 60) / 16,
        opacity: 0.6,
      }),
      onEachFeature: (f, l) => {
        const area = Number(f.properties?.area_km2 || 0).toFixed(1);
        const culv = f.properties?.culverts ? `<br>Crosses: ${esc(f.properties.culverts)}` : "";
        l.bindTooltip(`Upstream ${area} km²${culv}`, { sticky: true });
      },
    }).addTo(layers.drains);
    drainsLoaded = true;
    return true;
  } catch (e) {
    toast("Could not load drain network.");
    return false;
  } finally {
    drainsLoading = false;
    progress(false);
  }
}

const ML_DEFAULT_DAY = "2025-05-19";

async function fetchMlDay(date) {
  const r = await fetch(`/api/ml_replay?date=${encodeURIComponent(date)}`);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

async function loadMlReplay() {
  mlLoading = true;
  progress(true);
  try {
    const [day, wardRes] = await Promise.all([fetchMlDay(ML_DEFAULT_DAY), fetch("/api/wards")]);
    if (!wardRes.ok) throw new Error("ward shapes not available");
    const wardsGj = await wardRes.json();
    layers.mlWards.clearLayers();
    L.geoJSON(wardsGj, {
      onEachFeature: (f, l) => { wardLayers[f.properties.ward] = l; },
    }).addTo(layers.mlWards);
    showMlDay(day);
    mlLoaded = true;
    return true;
  } catch (e) {
    toast("Could not load ML Replay data.");
    return false;
  } finally {
    mlLoading = false;
    progress(false);
  }
}

// ---------------- ML tab: replay of past test days, or the live forecast ----------------
let mlMode = "replay";
let mlLive = null;
let mlLiveDay = 0;
const LEVEL_COLOR = { high: "var(--red)", medium: "var(--amber)", low: "var(--green)" };
const pct = (p) => `${(p * 100).toFixed(1)}%`;

// Recolour the ward polygons for one day's predictions.
function paintWards(wards, live) {
  const byWard = Object.fromEntries(wards.map((w) => [w.ward, w]));
  const colorMap = { high: css("--red"), medium: css("--amber"), low: css("--green") };
  for (const [name, l] of Object.entries(wardLayers)) {
    const w = byWard[name];
    const c = w ? colorMap[w.risk_level] : css("--muted");
    l.setStyle({ color: c, weight: 1, opacity: 0.75, fillColor: c, fillOpacity: w?.risk_level === "high" ? 0.28 : 0.14 });
    l.unbindTooltip();
    if (!w) continue;
    const head = `<b>${esc(w.ward)}</b> (${esc(w.zone)})<br>ML risk <b>${ML_LABEL[w.risk_level]}</b> · ` +
      (live ? `${w.times_usual}× a typical day's risk of a flood complaint` : `${pct(w.prob_stage2)} chance of a flood complaint`);
    l.bindTooltip(live
      ? `${head}<br>Forecast rain: ${w.rain_mm} mm · with the 2 days before: ${w.rain_3d_mm} mm`
      : `${head}<br>Rain that day: ${w.rain_mm} mm · last 3 days: ${w.rain_3d_mm} mm<br>Actual complaint: ${w.actual_complaint ? "Yes" : "No"}`,
    { sticky: true });
  }
}

function showMlDay(d) {
  mlData = d;
  paintWards(d.wards, false);
  renderMlTab(d);
}

// When the route is planned on an ML day, show the same day's wards on the map and in the ML tab.
async function syncMlView(m) {
  if (!mlLoaded) {
    if (mlLoading || !(await loadMlReplay())) return;
  }
  const cb = document.querySelector('[data-layer="mlWards"]');
  if (cb && !cb.checked) {
    cb.checked = true;
    layers.mlWards.addTo(map);
    mlAutoShown = true;
  }
  if (m.source === "replay") {
    if (mlMode !== "replay" || mlData?.date !== m.date) {
      mlMode = "replay";
      try { showMlDay(await fetchMlDay(m.date)); } catch { /* the tab keeps the day it had */ }
    }
  } else {
    if (!mlLive) await setMlMode("live");
    if (!mlLive) return;
    mlMode = "live";
    showMlLive(Math.min(m.day, mlLive.days.length - 1));
  }
}

function showMlLive(i) {
  mlLiveDay = i;
  paintWards(mlLive.days[i].wards, true);
  renderMlLiveTab();
}

async function setMlMode(mode) {
  if (mode === "live" && !mlLive) {
    progress(true);
    try {
      const r = await fetch("/api/ml_live");
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
      mlLive = await r.json();
    } catch (e) {
      toast(`Live ML forecast unavailable: ${e.message}`);
      return;
    } finally {
      progress(false);
    }
  }
  mlMode = mode;
  if (mode === "live") showMlLive(mlLiveDay);
  else showMlDay(mlData);
}

function mlModeHtml() {
  return `<div class="chips ml-mode" role="radiogroup" aria-label="ML view">
      <button data-ml-mode="replay" role="radio" aria-checked="${mlMode === "replay"}">Replay past days</button>
      <button data-ml-mode="live" role="radio" aria-checked="${mlMode === "live"}">Live forecast</button>
    </div>`;
}

function wardRowsHtml(wards, live) {
  return wards.slice(0, 60).map((w, i) => `<div class="hs ml-ward" data-ward="${esc(w.ward)}" role="button" tabindex="0">
      <span class="sdot" style="background:${LEVEL_COLOR[w.risk_level]}"></span>
      <span class="name">${i + 1}. ${esc(w.ward)}</span>
      <span class="nums"><b>${live ? `${w.times_usual}×` : pct(w.prob_stage2)}</b></span>
      <span></span>
      <div class="tags">
        <span class="tag">${esc(w.zone)}</span>
        <span class="tag">${live ? `forecast rain ${w.rain_mm}` : `3d rain ${w.rain_3d_mm}`} mm</span>
        ${w.actual_complaint ? '<span class="tag watch">Reported</span>' : ""}
      </div>
    </div>`).join("");
}

function bindMlTab() {
  $("tab-ml").querySelectorAll("[data-ml-mode]").forEach((b) => b.addEventListener("click", () => setMlMode(b.dataset.mlMode)));
  $("tab-ml").querySelectorAll(".ml-ward").forEach((el) => {
    const go = () => {
      const layer = wardLayers[el.dataset.ward];
      if (layer) {
        map.fitBounds(layer.getBounds(), { padding: [60, 60], maxZoom: 14 });
        layer.openTooltip();
      }
    };
    el.addEventListener("click", go);
    el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
  });
}

async function changeMlDay(date) {
  if (!date || date === mlData?.date) return;
  progress(true);
  try {
    showMlDay(await fetchMlDay(date));
    if (state.mode === "replay") pickRouteDate(date);  // the route follows the day shown in the ML tab
  } catch (e) {
    toast(`No ML predictions for that day: ${e.message}`);
    renderMlTab(mlData);  // put the picker back on the day still shown
  } finally {
    progress(false);
  }
}

function shiftDay(date, n) {
  const t = new Date(`${date}T00:00:00Z`);
  t.setUTCDate(t.getUTCDate() + n);
  return t.toISOString().slice(0, 10);
}

function fmtDay(date, year = true) {
  return new Date(`${date}T00:00:00Z`).toLocaleDateString("en-GB",
    { day: "numeric", month: "short", ...(year ? { year: "numeric" } : {}), timeZone: "UTC" });
}

function renderMlTab(d) {
  const s = d.summary;
  const range = d.dates;
  const chips = range.flood_days.map((f) =>
    `<button data-day="${esc(f.date)}" aria-pressed="${f.date === d.date}" title="${f.wards_reported} wards reported flooding">${esc(fmtDay(f.date))}</button>`,
  ).join("");
  const overall = range.test_auc
    ? ` Over all ${range.n_days} test days: AUC ${range.test_auc.toFixed(2)}, picking the right wards ${range.test_within_day_auc.toFixed(2)}.`
    : "";

  $("tab-ml").innerHTML = `${mlModeHtml()}
    <p class="list-note">Replay of the trained ward model (leak-free Stage 2 LightGBM) on test days it never saw,
      ${esc(fmtDay(range.min))} to ${esc(fmtDay(range.max))}. It uses the rain recorded that day (Open-Meteo archive)
      and each ward's complaints up to the day before, so it is a replay, not a forecast.</p>
    <div class="ml-date">
      <button class="icon-btn" id="ml-prev" aria-label="Previous day" ${d.date <= range.min ? "disabled" : ""}>‹</button>
      <input type="date" id="ml-date" value="${esc(d.date)}" min="${esc(range.min)}" max="${esc(range.max)}" aria-label="Replay date">
      <button class="icon-btn" id="ml-next" aria-label="Next day" ${d.date >= range.max ? "disabled" : ""}>›</button>
    </div>
    <div class="ml-chips" aria-label="Biggest flood days">${chips}</div>
    <div class="ml-summary">
      <div><b>${s.high_risk_wards}</b><small>High-risk wards${s.high_risk_wards ? ` · ${s.high_wards_reported} reported` : ""}</small></div>
      <div><b>${s.actual_flood_wards}</b><small>Wards that reported flooding</small></div>
      <div><b>${s.day_auc ?? "–"}</b><small>Ranking score this day</small></div>
    </div>
    <p class="list-note">Ranking score: how well the model put the wards that reported flooding above the rest on this day
      (0.5 = guessing, 1 = perfect; needs at least one report).${overall}</p>
    <p class="list-note">Top 60 wards by probability. Click a ward to zoom on map.</p>
    ${wardRowsHtml(d.wards, false)}`;

  $("ml-date").addEventListener("change", (e) => changeMlDay(e.target.value));
  $("ml-prev").addEventListener("click", () => changeMlDay(shiftDay(d.date, -1)));
  $("ml-next").addEventListener("click", () => changeMlDay(shiftDay(d.date, 1)));
  $("tab-ml").querySelectorAll(".ml-chips button").forEach((b) => b.addEventListener("click", () => changeMlDay(b.dataset.day)));
  bindMlTab();
}

function renderMlLiveTab() {
  const d = mlLive.days[mlLiveDay];
  const s = d.summary;
  const dayChips = mlLive.days.map((x, i) =>
    `<button data-live-day="${i}" role="radio" aria-checked="${i === mlLiveDay}">${esc(x.label)}<br><small>${esc(fmtDay(x.date, false))}</small></button>`,
  ).join("");
  const one = mlLive.skill.find((k) => k.lead === 1);
  const skill = one
    ? `Tested on the forecasts actually issued in 2024–25: one day ahead, AUC ${one.auc.toFixed(2)}; High caught
       ${Math.round(one.high_recall * 100)}% of ward-days with a flood complaint, with ${(one.high_false_alarm * 100).toFixed(1)}% false alarms.`
    : "";
  $("tab-ml").innerHTML = `${mlModeHtml()}
    <p class="list-note">Live ML forecast (Open-Meteo, fetched ${esc(mlLive.fetched_at)}). It uses only inputs known in
      advance: forecast rain, season, ward terrain and each ward's 2020–23 flood history. ${skill}</p>
    <div class="chips ml-days" role="radiogroup" aria-label="Forecast day">${dayChips}</div>
    <div class="ml-summary">
      <div><b>${s.high_risk_wards}</b><small>High-risk wards</small></div>
      <div><b>${s.medium_risk_wards}</b><small>Medium-risk wards</small></div>
      <div><b>${s.max_rain_mm} mm</b><small>Heaviest ward rain forecast</small></div>
    </div>
    <p class="list-note">High = a risk level that gave 5% false alarms in 2023, and never without rain. Top 60 wards by
      risk (× a typical day). Click a ward to zoom on map.</p>
    ${wardRowsHtml(d.wards, true)}`;
  $("tab-ml").querySelectorAll("[data-live-day]").forEach((b) => b.addEventListener("click", () => {
    const i = Number(b.dataset.liveDay);
    showMlLive(i);
    if (state.mode === "live" && state.risk_source === "ml" && state.ml_day !== i) {  // the route follows it
      setRouteDay(i);
      schedule(0);
    }
  }));
  bindMlTab();
}

async function init() {
  meta = await (await fetch("/api/meta")).json();
  const opts = meta.places.map((p) => `<option>${esc(p.name)}</option>`).join("");
  $("origin").innerHTML = opts;
  $("dest").innerHTML = opts;
  $("origin").value = state.origin;
  $("dest").value = state.dest;
  $("culvert").innerHTML += meta.culverts.map((c) => `<option value="${esc(c.id)}">${esc(c.label)}</option>`).join("");
  $("bias-x").textContent = `×${meta.bias_factor}`;
  if (meta.replay) {
    $("route-date").min = meta.replay.min;
    $("route-date").max = meta.replay.max;
    $("route-storms").innerHTML = meta.replay.flood_days.map((f) =>
      `<button data-day="${esc(f.date)}" title="${f.wards_reported} wards reported flooding">${esc(fmtDay(f.date))}</button>`).join("");
    $("route-storms").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => pickRouteDate(b.dataset.day)));
    setRouteDate(state.ml_date);
  } else {
    document.querySelector('.segmented [data-mode="replay"]').disabled = true;  // no ML outputs on this machine
  }
  syncOutputs();
  assess();
}

async function assess() {
  if (state.origin === state.dest) {
    toast("Start and destination are the same: pick a different destination.");
    return;
  }
  if (controller) controller.abort();
  controller = new AbortController();
  progress(true);
  try {
    const r = await fetch("/api/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...state, culvert: state.culvert || null }),
      signal: controller.signal,
    });
    if (!r.ok) {
      let detail = (await r.json().catch(() => ({}))).detail || r.statusText;
      if (Array.isArray(detail)) detail = detail.map((x) => x.msg).join("; ");
      toast(`Couldn't update: ${detail}`);
      if (state.mode === "live") $("fc-title").textContent = "Forecast unavailable";
      return;
    }
    last = await r.json();
    render(last);
  } catch (e) {
    if (e.name !== "AbortError") toast("Server not reachable. Is server.py running?");
  } finally {
    progress(false);
  }
}

// ---------------- rendering ----------------
function render(d) {
  $("k-red").textContent = d.counts.red;
  $("k-amber").textContent = d.counts.amber;
  $("k-green").textContent = d.counts.green;
  $("k-watch").textContent = d.watch_count;
  $("k-rule").textContent = `${d.rule_alerts}/${d.hotspots.length}`;

  renderHotspotMarkers(d);
  renderZones(d);
  renderRoutes(d);
  renderBlocked(d);
  renderRouteTab(d);
  renderHotspotTab(d);
  renderPriorities(d);
  if (d.forecast) renderForecast(d.forecast);
  const m = d.ml;
  const streets = m ? `${m.high_wards} High and ${m.medium_wards} Medium wards: ${m.street_spots_red} flood-prone street spots closed, ${m.street_spots_amber} slowed.` : "";
  $("risk-note").textContent = m && m.source === "live"
    ? `${m.label} (${fmtDay(m.date)}), ML forecast from ${m.fetched_at}. Each hotspot takes its ward's level; ${streets} High = a level that gave 5% false alarms in 2023, never without rain.`
    : "";
  if (m && m.source === "replay") {
    $("replay-note").textContent = `${fmtDay(m.date)}: ${streets} Ward levels from the leak-free ML model with the rain recorded that day; routes avoid red hotspots and closed streets.`;
  }
  if (m) syncMlView(m);
  else if (mlAutoShown) {  // left the ML modes: take down the ward colours they put up
    const cb = document.querySelector('[data-layer="mlWards"]');
    if (cb) cb.checked = false;
    map.removeLayer(layers.mlWards);
    mlAutoShown = false;
  }
}

function watchText(days) {
  return days.length ? `Watch · in ${days.join(", ")} day${days.length > 1 || days[0] > 1 ? "s" : ""}` : "";
}

const ML_LABEL = { high: "High", medium: "Medium", low: "Low" };

function popupHtml(h) {
  const basis = h.ml
    ? `<div>ML risk <b>${ML_LABEL[h.ml.level]}</b> for ${esc(h.ml.ward)} ward: ${h.ml.times_usual}× a typical day's risk of a flood complaint</div>`
    : `<div>Rain <b>${h.rain}</b> mm/h vs threshold <b>${h.threshold}</b> mm/h</div>`;
  return `<h3>${esc(h.name)}</h3>
    <div><b style="color:${STATUS[h.status].color}">${STATUS[h.status].label}</b> · ${KIND[h.kind] || ""}</div>
    ${basis}
    <div class="muted">Bottleneck: ${esc(h.bottleneck)}</div>
    <div class="muted">Capacity: ${esc(h.capacity_source)}</div>
    ${h.watch.length ? `<div style="color:var(--watch);font-weight:600">${watchText(h.watch)}</div>` : ""}`;
}

function renderHotspotMarkers(d) {
  layers.hotspots.clearLayers();
  for (const h of d.hotspots) {
    const icon = L.divIcon({
      className: "",
      iconSize: [22, 22],
      iconAnchor: [11, 11],
      html: `<div class="hs-marker ${h.status}">${h.status === "red" ? '<span class="pulse"></span>' : ""}${h.watch.length ? '<span class="watch-ring"></span>' : ""}<span class="core"></span></div>`,
    });
    const m = L.marker([h.lat, h.lon], { icon, riseOnHover: true, zIndexOffset: h.status === "red" ? 300 : 0 })
      .bindPopup(popupHtml(h))
      .bindTooltip(esc(h.name), { direction: "top", offset: [0, -10] })
      .on("click", () => select(h.id, false));
    m.addTo(layers.hotspots);
    markers[h.id] = m;
  }
  if (selected && markers[selected]) markers[selected].openPopup();
}

const spotRenderer = L.canvas({ padding: 0.5 });

function renderZones(d) {
  layers.zones.clearLayers();
  // Flood-prone streets (Stage 1) in High wards = closed (red), in Medium wards = slowed (amber); ML days only.
  for (const p of d.street_spots || []) {
    const c = css(p.status === "red" ? "--red" : "--amber");
    L.circle([p.lat, p.lon], { radius: 60, renderer: spotRenderer, color: c, weight: 0.6, fillColor: c,
      fillOpacity: p.status === "red" ? 0.45 : 0.25, interactive: false }).addTo(layers.zones);
  }
  if (!d.zones) return;
  L.geoJSON(d.zones, {
    style: (f) => {
      const c = css(f.properties.status === "red" ? "--red" : "--amber");
      return { color: c, weight: 1.5, fillColor: c, fillOpacity: 0.16, dashArray: f.properties.status === "amber" ? "4 4" : null };
    },
    interactive: false,
  }).addTo(layers.zones);
}

function renderRoutes(d) {
  layers.routes.clearLayers();
  layers.endpoints.clearLayers();
  const { usual, safe, options = [] } = d.route;
  const detour = usual && safe && usual.crosses.length;
  if (usual && detour) {
    L.polyline(usual.latlon, { color: css("--route-usual"), weight: 5, opacity: 0.75, dashArray: "2 10", lineCap: "round" })
      .bindTooltip(`Usual route · ${usual.min} min · ${usual.km} km`, { sticky: true })
      .addTo(layers.routes);
  }
  // Route options, thicker the more drivers they carry; the busiest drawn last (on top).
  const order = options.map((o, i) => i).sort((a, b) => options[a].share - options[b].share);
  for (const i of order) {
    const o = options[i];
    const assigned = Number(o.vehicles_per_hour || 0);
    const used = assigned > 0;
    const c = css(used ? TRAFFIC_COLOR[o.traffic_status || "green"] : "--muted");
    const w = used ? 3 + 8 * o.share : 2.5;
    if (used) L.polyline(o.latlon, { color: "#fff", weight: w + 4, opacity: 0.85, lineCap: "round" }).addTo(layers.routes);
    L.polyline(o.latlon, { color: c, weight: w, opacity: used ? 1 : 0.55, dashArray: used ? null : "6 8", lineCap: "round" })
      .bindTooltip(`Route ${i + 1} · ${assigned.toLocaleString("en-IN")} vehicles/hour · ${used ? o.traffic_status : "no assignment"} · congestion index ${o.congestion_index || 0} · ${Math.round(o.min_split)} min`, { sticky: true })
      .addTo(layers.routes);
    const mid = o.latlon[Math.floor(o.latlon.length * (0.35 + 0.15 * i))];
    if (mid) {
      L.marker(mid, { icon: L.divIcon({ className: "", iconSize: [92, 24], iconAnchor: [46, 12],
        html: `<div class="route-label" style="background:${c}"><b>${i + 1}</b><span>${assigned.toLocaleString("en-IN")}/h</span></div>` }), interactive: false, zIndexOffset: 500 })
        .addTo(layers.routes);
    }
  }
  const unsafeOpts = d.route.unsafe_options || [];
  if (!options.length && unsafeOpts.length) {
    unsafeOpts.forEach((u, i) => {
      L.polyline(u.latlon, { color: css("--red"), weight: 4, opacity: 0.85, dashArray: "8 8", lineCap: "round" })
        .bindTooltip(`Unsafe route ${i + 1} · ${u.min} min · crosses flooding`, { sticky: true })
        .addTo(layers.routes);
    });
  } else if (!options.length && usual) {
    L.polyline(usual.latlon, { color: css("--route-usual"), weight: 5, opacity: 0.9, lineCap: "round" }).addTo(layers.routes);
  }
  const pin = (cls, letter) => L.divIcon({ className: "", iconSize: [26, 26], iconAnchor: [13, 26], html: `<div class="pin ${cls}"><span>${letter}</span></div>` });
  const o = meta.places.find((p) => p.name === state.origin);
  const t = meta.places.find((p) => p.name === state.dest);
  L.marker([o.lat, o.lon], { icon: pin("a", "A"), zIndexOffset: 1000 }).bindTooltip(esc(o.name)).addTo(layers.endpoints);
  L.marker([t.lat, t.lon], { icon: pin("b", "B"), zIndexOffset: 1000 }).bindTooltip(esc(t.name)).addTo(layers.endpoints);

  const fitPts = (usual ? usual.latlon : []).concat(...options.map((o) => o.latlon), ...unsafeOpts.map((u) => u.latlon));
  if (fitPending && fitPts.length > 1) {
    const pts = fitPts;
    const wide = matchMedia("(min-width: 1101px)").matches;
    map.fitBounds(L.latLngBounds(pts), wide ? { paddingTopLeft: [380, 90], paddingBottomRight: [420, 40] } : { padding: [24, 24] });
    fitPending = false;
  }
}

function renderBlocked(d) {
  layers.blocked.clearLayers();
  if (!d.blocked_segment) return;
  L.polyline(d.blocked_segment, { color: "#0f172a", weight: 9, opacity: 0.85, lineCap: "round" }).addTo(layers.blocked);
  L.polyline(d.blocked_segment, { color: css("--red"), weight: 4, dashArray: "6 6" })
    .bindTooltip("Blocked culvert segment").addTo(layers.blocked);
}

const ICON = {
  ok: '<svg viewBox="0 0 24 24"><path d="M20 6 9 17l-5-5" stroke="currentColor" stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  bad: '<svg viewBox="0 0 24 24"><path d="M12 3 2 21h20L12 3zm0 6v5m0 3v.5" stroke="currentColor" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  eye: '<svg viewBox="0 0 24 24"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z" stroke="currentColor" stroke-width="2" fill="none"/><circle cx="12" cy="12" r="3" fill="currentColor"/></svg>',
};

function hotspotPill(text) {
  const name = text.replace(/ \((red|amber)\)$/, "");
  const status = text.endsWith("(red)") ? "red" : "amber";
  return `<span class="pill"><i style="background:${STATUS[status].color}"></i>${esc(name)}</span>`;
}

function routeCard(kind, r, extra = "") {
  const color = kind === "safe" ? "var(--route-safe)" : "var(--route-usual)";
  const title = kind === "safe" ? "Suggested route" : "Usual route";
  return `<div class="route-card ${kind}">
    <header><i style="background:${color}"></i>${title}</header>
    <div class="big"><b>${r.min} min</b><span>${r.km} km</span>${extra}</div>
    ${r.crosses.length ? `<div class="crosses">${r.crosses.map(hotspotPill).join("")}</div>` : ""}
  </div>`;
}

// Route options, numbered 1 / 2 / 3 so they cannot be read as the A (start) and B (destination) pins:
// colour per option, the share of drivers sent on it, minutes at that split.
const TRAFFIC_COLOR = { green: "--green", amber: "--amber", red: "--red" };

function splitHtml(route) {
  const { options, split } = route;
  if (!options?.length) return "";
  const many = split.routes_used > 1;
  const head = many
    ? `<div class="split-head"><b>${Math.round(split.min_split)} min</b><span>for everyone, spread over ${split.routes_used} routes</span></div>
       <p class="split-sub">If all ${split.demand.toLocaleString("en-IN")} drivers took Route 1: ${Math.round(split.min_all_first)} min.</p>`
    : `<div class="split-head"><b>${Math.round(split.min_split)} min</b><span>one route in use</span></div>
       <p class="split-sub">${split.demand
         ? route.options.length === 1
           ? "Only one safe practical route is available, so all simulated demand uses it."
           : split.max_route_share >= 1
           ? "Route balancing is uncapped, so the model assigned all vehicles to the fastest route."
           : "No second route received a vehicle under these demand and route conditions."
         : "Set how many drivers make this trip."}</p>`;
  const rows = options.map((o, i) => {
    const pct = Math.round(o.share * 100);
    const assigned = Number(o.vehicles_per_hour || 0);
    const pctLabel = pct === 0 && assigned > 0 ? "<1%" : `${pct}%`;
    const barPct = Math.max(pct, assigned > 0 ? 1 : 0);
    const color = assigned > 0 ? (TRAFFIC_COLOR[o.traffic_status] || "--muted") : "--muted";
    const risk = o.crosses.length ? `<div class="crosses">${o.crosses.map(hotspotPill).join("")}</div>` : "";
    return `<div class="opt ${assigned === 0 ? "unused" : ""}">
      <span class="opt-tag" style="background:var(${color})">${i + 1}</span>
      <div class="opt-main">
        <div class="opt-line"><b>${Math.round(o.min_split)} min</b><span>${o.km} km · ${Math.round(o.min_free ?? o.min)} min when empty</span><em>${pctLabel}</em></div>
        <div class="vehicle-assignment" style="color:var(${color})">${assigned.toLocaleString("en-IN")} vehicles/hour · ${assigned ? `${o.traffic_status} · index ${o.congestion_index}` : "not assigned"}</div>
        <div class="opt-bar"><i style="width:${barPct}%;background:var(${color})"></i></div>
        ${risk}
      </div>
    </div>`;
  }).join("");
  return `<section class="split-card">${head}${rows}
    <p class="split-note">Assignments use the BPR model and a ${Math.round(split.max_route_share * 100)}% max share per route when multiple safe routes exist. Color reflects the route's highest estimated segment load, based on v/c and selected severity. Counts are aggregate vehicles/hour, not individual vehicle tracking.</p></section>`;
}

function renderRouteTab(d) {
  const { usual, safe } = d.route;
  const unsafeOpts = d.route.unsafe_options || [];
  // The server leaves out the usual route when it crosses flooding (usual_crosses_waterlogging).
  const usualFlooded = !usual && d.route.usual_crosses_waterlogging;
  let html = "";
  if (!usual && !safe && !unsafeOpts.length) {
    html = `<div class="callout bad">${ICON.bad}<div>No road route between these places.</div></div>`;
  } else if (!safe) {
    html = `<div class="callout bad">${ICON.bad}<div><b>No safe route right now.</b><br>Every way crosses a flood-risk area.
      The routes below are marked unsafe; consider delaying the trip.</div></div>`
      + unsafeOpts.map((o, i) => routeCard("usual", { ...o, crosses: o.crosses || [] }, `<span class="delta">Unsafe ${i + 1}</span>`)).join("")
      + (usual ? routeCard("usual", usual) : "");
  } else if (usualFlooded) {
    html = `<div class="callout bad">${ICON.bad}<div><b>Your usual route goes through flooding.</b><br>Use the routes below; drivers are spread so the detour doesn't jam.</div></div>`
      + splitHtml(d.route);
  } else {
    const n = usual.crosses.length;
    const z = d.route.inside_red_zone || {};
    const where = z.end && z.start ? `Both your start and destination are inside red flood zones (${esc(z.start)}, ${esc(z.end)})`
      : z.end ? `Your destination is inside the red flood zone at ${esc(z.end)}`
        : z.start ? `Your start is inside the red flood zone at ${esc(z.start)}` : "";
    const callout = safe.fallback
      ? `<div class="callout bad">${ICON.bad}<div><b>No fully dry route.</b><br>${where
        ? `${where}, so the last stretch can't be avoided. These routes keep the rest of the trip as dry as possible; drive carefully or delay the trip.`
        : "Every way in crosses a closed flood-prone stretch. These routes cross the fewest; drive carefully or delay the trip."}</div></div>`
      : where
        ? `<div class="callout bad">${ICON.bad}<div><b>${where}.</b><br>The routes below keep the rest of the trip dry; expect water near the ${z.end ? "end" : "start"}.</div></div>`
        : n
        ? `<div class="callout bad">${ICON.bad}<div><b>Your usual route crosses ${n} flood-risk ${n > 1 ? "areas" : "area"}.</b><br>Use the routes below; drivers are spread so the detour doesn't jam.</div></div>`
        : `<div class="callout ok">${ICON.ok}<div><b>Your usual route is clear.</b><br>It avoids every flagged area.</div></div>`;
    html = callout + splitHtml(d.route) + (n ? routeCard("usual", usual) : "");
  }
  const watching = d.hotspots.filter((h) => h.watch.length);
  if (watching.length) {
    html += `<div class="callout watch">${ICON.eye}<div><b>Watch: ${watching.length} hotspot${watching.length > 1 ? "s" : ""} may flood in the next 1–3 days.</b><br>
      A heads-up, not a warning. Forecasts this far out change between runs.</div></div>`;
  }
  $("route-body").innerHTML = html;
}

function renderHotspotTab(d) {
  const ml = d.hotspots.some((h) => h.ml);
  const rows = d.hotspots.map((h) => {
    const pct = h.ml ? Math.min(h.ml.times_usual / 6, 1) * 100 : Math.min(h.ratio / 1.5, 1) * 100;
    const open = h.id === selected;
    const nums = h.ml ? `<b>${h.ml.times_usual}×</b> usual · ${esc(h.ml.ward)}` : `<b>${h.rain}</b> / ${h.threshold} mm/h`;
    const meterTitle = h.ml ? "Ward's chance of a flood complaint today, relative to a typical day" : "Rain as a share of the flood threshold (tick = threshold)";
    return `<div class="hs ${open ? "active" : ""}" data-id="${esc(h.id)}" role="button" tabindex="0" aria-expanded="${open}">
      <span class="sdot" style="background:${STATUS[h.status].color}"></span>
      <span class="name">${esc(h.name)}</span>
      <span class="nums">${nums}</span>
      <span></span>
      <div class="meter" title="${meterTitle}"><i style="width:${pct}%;background:${STATUS[h.status].color}"></i></div>
      <span></span>
      <div class="tags"><span class="tag">${KIND[h.kind] || h.kind}</span>${h.watch.length ? `<span class="tag watch">${watchText(h.watch)}</span>` : ""}${h.capacity_source.startsWith("field") ? '<span class="tag">Field-measured</span>' : ""}</div>
      ${open ? `<span></span><div class="detail">Bottleneck: ${esc(h.bottleneck)}</div>` : ""}
    </div>`;
  }).join("");
  const note = ml
    ? "Risk from the ML model: each hotspot takes its ward's level for today. Sorted by that risk. Tap one to find it on the map."
    : "Sorted by how close rain is to each hotspot's flood threshold. Tap one to find it on the map.";
  $("tab-hotspots").innerHTML = `<p class="list-note">${note}</p>${rows}`;
  $("tab-hotspots").querySelectorAll(".hs").forEach((el) => {
    const go = () => select(el.dataset.id, true);
    el.addEventListener("click", go);
    el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
  });
}

function select(id, fly) {
  selected = id;
  showTab("hotspots");
  if (last) renderHotspotTab(last);
  const m = markers[id];
  if (m) {
    if (fly) map.flyTo(m.getLatLng(), Math.max(map.getZoom(), 14), { duration: 0.6 });
    m.openPopup();
  }
}

function renderPriorities(d) {
  if (!d.clear_first.length) {
    $("tab-priorities").innerHTML = `<p class="list-note">No blockage is limiting any hotspot right now. Raise the typical blockage to see where clearing helps.</p>`;
    return;
  }
  $("tab-priorities").innerHTML =
    `<p class="list-note">Drain segments where clearing silt and garbage raises hotspot flood thresholds the most. Hand this to BBMP maintenance.</p>` +
    d.clear_first.map((c, i) => `<div class="prio">
      <span class="rank">${i + 1}</span>
      <span class="t">${esc(c.label)}</span>
      <span class="gain">+${c.threshold_gain_mm_h} mm/h</span>
      <span></span>
      <span class="s">Helps ${esc(c.hotspots_helped)} · drains ${c.upstream_km2} km²</span>
    </div>`).join("");
}

function renderForecast(f) {
  const max = Math.max(10, ...f.daily_peaks.map((p) => p.max_mm_h));
  const names = ["Today", "Tomorrow", "In 2 days", "In 3 days"];
  $("fc-title").textContent = f.peak_time ? `Peak ${f.peak_raw_mm_h.toFixed(1)} mm/h · ${f.peak_hotspot}` : "No rain in the next 24 h";
  $("fc-time").textContent = `updated ${f.fetched_at}`;
  $("fc-bars").innerHTML = f.daily_peaks.map((p) => {
    const [, , fg] = intensity(p.max_mm_h);
    return `<div class="bar"><b>${p.max_mm_h}</b><i style="height:${Math.max(3, (p.max_mm_h / max) * 56)}px;background:${p.max_mm_h ? fg : "var(--border)"}"></i>${names[p.day]}</div>`;
  }).join("");
  $("fc-note").textContent = f.factor !== 1
    ? `Peak hourly rain per day, scaled ×${f.factor} because model rain is smoother than gauge rain.`
    : "Peak hourly rain per day, as forecast (no correction).";
}

init().catch(() => toast("Could not load data. Is server.py running?"));
