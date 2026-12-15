# ABSA Studio launcher: starts the API and the web app, then opens the browser.
# Put this file in D:\project\absa-app and run:  .\start.ps1
$root    = $PSScriptRoot
$backend = Join-Path $root "backend"
$front   = Join-Path $root "frontend"

if (-not (Test-Path (Join-Path $backend "models\overall_v2.joblib"))) {
    Write-Host "Models not found in backend\models. Run train.py first." -ForegroundColor Red
    exit 1
}

# Frontend one-time setup
if (-not (Test-Path (Join-Path $front ".env.local"))) {
    Copy-Item (Join-Path $front ".env.example") (Join-Path $front ".env.local")
}
if (-not (Test-Path (Join-Path $front "node_modules"))) {
    Write-Host "Installing frontend packages (first run only)..." -ForegroundColor Yellow
    Push-Location $front; npm install; Pop-Location
}

# Backend window
$apiCmd = "`$env:MODEL_DIR='models'; `$env:ALLOWED_ORIGINS='http://localhost:3000'; Set-Location '$backend'; python -m uvicorn main:app --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $apiCmd

# Frontend window
$webCmd = "Set-Location '$front'; npm run dev"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $webCmd

# Wait for the API to report models loaded
Write-Host "Waiting for the API..." -ForegroundColor Yellow
$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    try {
        $h = Invoke-RestMethod "http://localhost:8000/health" -TimeoutSec 2
        if ($h.models_loaded) { $ready = $true; break }
    } catch { }
    Start-Sleep -Seconds 2
}
if ($ready) { Write-Host "API ready." -ForegroundColor Green }
else { Write-Host "API did not come up. Check the backend window for errors." -ForegroundColor Red }

Start-Sleep -Seconds 4
Start-Process "http://localhost:3000"
Write-Host "Done. Close the two server windows to stop the app."
