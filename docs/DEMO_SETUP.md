# Run the project and test it on a phone (integration/phase3)

Tested on a completely fresh copy on Windows (Python 3.13, Node 20+): all Python packages install, the
server runs in all three modes, all 48 tests pass, and the phone app's packages install and type-check.

## 0. What you need

- **Git**, **Python 3.11 or newer**, **Node.js 20 LTS or newer** on the laptop
- **Expo Go** on the phone (Play Store / App Store), latest version (the app uses Expo SDK 58)
- Phone and laptop on the **same network**. College Wi-Fi often blocks devices from talking to each
  other, so turn on the **phone's hotspot** and connect the laptop to it.

## 1. Get the code (use a NEW folder; do not pull into an old copy)

```powershell
git clone --branch integration/phase3 https://github.com/nishachari-here/WaterLoggingLog.git WaterLoggingLog-demo
cd WaterLoggingLog-demo
```

## 2. Install the Python side (one time, a few minutes)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## 3. Build the web version of the app (one time; needed for the laptop browser)

```powershell
cd mobile
npm ci
npx expo export --platform web --output-dir dist
cd ..
```

## 4. Start the server (every time)

```powershell
.venv\Scripts\python server.py
```

Leave this window open. The first start takes 20-30 s while the models load.
Open **http://localhost:8000** in Chrome on the laptop: this is the full app (use it on the projector).

If Windows asks whether Python may use the network, tick **Private networks** and click **Allow**
(otherwise the phone cannot reach the laptop).

## 5. Run the app on the phone with Expo Go

1. Find the laptop's IP: run `ipconfig` and take the **IPv4 Address** of the Wi-Fi adapter
   (for example 192.168.43.25).
2. On the phone's browser open `http://<laptop-IP>:8000/api/health`. You should see a short JSON reply.
   If it does not load: same hotspot? Firewall allowed (step 4)?
3. In a **second** PowerShell window:
   ```powershell
   cd mobile
   npx expo start
   ```
   A QR code appears.
4. Android: open Expo Go and tap **Scan QR code**. iPhone: scan the QR code with the Camera app.
5. Allow **location** when the app asks.
6. The app finds the server by itself. If it shows a connection error, open **Settings** (gear icon)
   and set the server URL to `http://<laptop-IP>:8000`.

## 6. What to test before the presentation

| # | Test | Expected |
|---|------|----------|
| 1 | **19 May** tab, Koramangala (Forum) to Marathahalli | 14 red hotspots, Alerts list, usual route hidden, 2-3 safe routes with times |
| 2 | Same trip, look at route cards | Vehicles/hour and % per route (e.g. 60% / 40%), routes coloured by congestion |
| 3 | **Traffic** chip: PM peak, Heavy | Times and the split change |
| 4 | **Scenario** tab: rain 0, 30, 60 mm/h | Hotspots go green, amber, red; routes change |
| 5 | **Live ML** tab | Today's forecast; in a dry month mostly amber/green (correct, not a bug). Try the next days |
| 6 | **Layers** (top right): Live traffic + Fleet simulator ON | 80 simulated vehicles; roads coloured by live speed |
| 7 | Press **GO** on a route, then **Simulate drive** | Car moves along the route, time counts down |
| 8 | While driving: **Jam ahead** | Red jam ahead, then "Faster route - Save X min" with Keep / Switch |
| 9 | Tap **Switch** | Trip moves to the new route, shorter time |
| 10 | Destination **HAL Airport** (search) | Route ends on the main road; card says how far the airport is from it; no line across the runway |
| 11 | Phone only: GO with real GPS (walk/drive a short way) | Blue dot follows you; the phone's GPS feeds live traffic |
| 12 | Turn the laptop's internet off, refresh, **Live ML** | Still works from the last saved forecast |

## 7. The demo (about 10 minutes)

1. **Storm day (19 May 2025)**: real flood day; the model, tested only on days it never saw, flags the
   wards; the usual route is hidden because it is flooded; safe routes are offered.
2. **Traffic split**: drivers are spread over safe routes so the detour itself does not jam.
3. **Scenario**: "what if it rains X mm" with the physics drainage model.
4. **Live GPS traffic and rerouting at every step**: fleet simulator, GO, Simulate drive, Jam ahead, Switch.
5. **Live ML today + the phone**: today's forecast; the same app running on a real phone with real GPS.

Say openly: the GPS engine accepts real phone pings; the 80-vehicle fleet is simulated because we have
no real fleet data. Flooding comes from the forecast + models (refreshed every 30 min); traffic jams come
from GPS in real time.

**Models**: Stage 1 GraphSAGE (Krishna) finds *where* streets flood; Stage 2 LightGBM (Varnika) predicts
*when*, per ward, from rain. Live mode uses the live LightGBM (AUC 0.80); 19 May replay uses the leak-free
LightGBM on unseen test days (AUC 0.83). Scenario uses the physics drainage model.

**Backup**: record a screen video of runs 1-4 the day before, in case anything fails on the day.

## 8. If something goes wrong

| Problem | Fix |
|---|---|
| Phone: "Timed out reaching http://...:8000" | Same hotspot? Firewall allowed? Set the URL in Settings |
| Expo Go: "project is incompatible with this version of Expo Go" | Update Expo Go from the store |
| `npx expo start` QR does not connect | Same network; or try `npx expo start --lan` |
| Laptop browser shows the old dashboard | Run step 3 (web build), then restart the server |
| Live ML shows "forecast unavailable" | Weather service is down and nothing is saved yet: use 19 May / Scenario |
