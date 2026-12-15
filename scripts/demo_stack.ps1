<#
.SYNOPSIS
  Démonstration de bout en bout : API, flows Prefect, trafic simulé, dérive, métriques.

.DESCRIPTION
  -Mode local  : lance l'API avec uvicorn (sans Docker), exécute les flows, simule du trafic propre
                 puis dérivé, et affiche les métriques.
  -Mode docker : lance la pile Docker Compose (api, frontend, prometheus, grafana, prefect) puis
                 exécute les mêmes flows et le trafic simulé contre l'API conteneurisée.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts/demo_stack.ps1 -Mode local
#>
param(
    [ValidateSet("local", "docker")] [string]$Mode = "local",
    [int]$Requetes = 100,
    [double]$Debit = 2.0
)

$ErrorActionPreference = "Stop"
$Racine = Split-Path -Parent $PSScriptRoot
Set-Location $Racine
$Python = Join-Path $Racine "venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "venv introuvable : créer l'environnement (voir README)" }

# Le suivi MLflow local ne touche jamais au serveur partagé : sqlite par défaut
if (-not $env:MLFLOW_TRACKING_URI) { $env:MLFLOW_TRACKING_URI = "sqlite:///D:/dev/projet-olivier/mlflow.db" }

if ($Mode -eq "docker") {
    $Url = "http://127.0.0.1:8000"
    docker compose --profile app --profile monitoring --profile orchestration up -d --build
    if ($LASTEXITCODE -ne 0) { throw "docker compose a échoué" }
    $Api = $null
} else {
    $Url = "http://127.0.0.1:8000"
    $Api = Start-Process -FilePath $Python -ArgumentList "-m", "uvicorn", "api.main:app", "--port", "8000" `
        -PassThru -WindowStyle Hidden
    $pret = $false
    for ($i = 0; $i -lt 60 -and -not $pret; $i++) {
        Start-Sleep -Seconds 2
        try { Invoke-RestMethod "$Url/health" | Out-Null; $pret = $true } catch { }
    }
    if (-not $pret) { if ($Api) { Stop-Process -Id $Api.Id -Force }; throw "l'API ne répond pas sur $Url" }
}

try {
    Write-Host "== 1. Ingestion (contrôle des données)"
    & $Python flows/ingestion_flow.py
    Write-Host "== 2. Entraînement continu (dry-run : liste les étapes obsolètes)"
    & $Python flows/entrainement_flow.py --dry-run
    Write-Host "== 3. Trafic propre"
    & $Python scripts/simulate_traffic.py --scenario clean --rate $Debit --n $Requetes --url $Url
    Write-Host "== 4. Trafic dérivé (sévérité croissante)"
    & $Python scripts/simulate_traffic.py --scenario drift --rate $Debit --n $Requetes --url $Url
    Write-Host "== 5. Suivi de dérive"
    & $Python flows/monitoring_flow.py
    Write-Host "== 6. Métriques Prometheus (extrait)"
    (Invoke-WebRequest "$Url/metrics" -UseBasicParsing).Content -split "`n" |
        Where-Object { $_ -match "^olive_" } | Select-Object -First 30
}
finally {
    if ($Api) { Stop-Process -Id $Api.Id -Force -ErrorAction SilentlyContinue }
}
