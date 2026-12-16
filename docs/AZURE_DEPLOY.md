# Deploying to Azure Container Apps (Production Guide)

This project ships as a single multi-stage [Dockerfile](../Dockerfile) that builds the unified Expo Web UI (`mobile/dist/`) and serves it alongside the FastAPI ML/routing backend (`server.py`) on port `8000` (with automatic HTTPS on Azure Container Apps).

> **RVCE Students:** Activate **Azure for Students** (\$100 free credit, no credit card required) with your `@rvce.edu.in` email at [azure.microsoft.com/free/students](https://azure.microsoft.com/free/students/).

---

## 1. Prerequisites
Install the Azure CLI (`winget install Microsoft.AzureCLI`) and sign in:
```powershell
az login
az extension add --name containerapp --upgrade
```

---

## 2. Deploy in One Command (`az containerapp up`)
From the repository root (`e:\College\RVCE\EL\WaterLoggingLog`):
```powershell
az containerapp up `
  --name bengaluru-flood-router `
  --resource-group waterlogging-rg `
  --location centralindia `
  --source . `
  --ingress external `
  --target-port 8000 `
  --env-vars WL_ENV=production WL_SHOW_SIMULATE_DRIVE=0 WL_RATE_LIMIT_RPM=60
```

Then set **2 GB RAM / 1 vCPU** and **1 min replica** (so the Bengaluru road graph stays warm with zero cold-starts):
```powershell
az containerapp update `
  --name bengaluru-flood-router `
  --resource-group waterlogging-rg `
  --cpu 1.0 `
  --memory 2.0Gi `
  --min-replicas 1 `
  --max-replicas 3
```

---

## 3. Lock Down CORS After First Deploy
Copy the generated `https://bengaluru-flood-router.<region>.azurecontainerapps.io` URL from the output above, then lock CORS to your production origin:
```powershell
az containerapp update `
  --name bengaluru-flood-router `
  --resource-group waterlogging-rg `
  --set-env-vars "WL_CORS_ORIGINS=https://bengaluru-flood-router.<your-region>.azurecontainerapps.io"
```
*(If you also connect Expo Go from phones over the internet, you can keep `WL_CORS_ORIGINS=*` or leave it unset, since native mobile `fetch` does not enforce browser CORS.)*

---

## 4. Verify Production Deployment
- **Web App:** `https://<your-app>.azurecontainerapps.io/`
- **Health Check:** `https://<your-app>.azurecontainerapps.io/api/health`
  - Confirms `"ready": true`, `"env": "production"`, `"show_simulate_drive": false`.
- **Expo Go on Phone:** Open **Settings** in the app, paste `https://<your-app>.azurecontainerapps.io`, and tap **Save & Test**.
- **Optional Uptime Monitoring:** Add `https://<your-app>.azurecontainerapps.io/api/health` to **UptimeRobot** (free) for 5-minute downtime alerts.
