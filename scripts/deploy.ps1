# Déploiement d'une version (appelé par cd.yml, ou à la main) : staging (8001) ou prod (8000).
#
#   .\scripts\deploy.ps1 -Environnement staging -Tag sha-1a2b3c4
#
# Étapes : connexion à GHCR -> docker compose up de la nouvelle image -> smoke test sur /health
# -> en cas d'échec, retour automatique à la version précédente (deploy/state/<env>.tag).
param(
    [Parameter(Mandatory = $true)][ValidateSet("staging", "prod")][string]$Environnement,
    [Parameter(Mandatory = $true)][string]$Tag,
    [int]$DelaiSecondes = 120
)

$ErrorActionPreference = "Stop"
$racine = Split-Path -Parent $PSScriptRoot
Set-Location $racine

$config = @{
    staging = @{ Projet = "olivier-staging"; Port = 8001; PortFront = 8081; EnvFile = "env/staging.env" }
    prod    = @{ Projet = "olivier-prod";    Port = 8000; PortFront = 8080; EnvFile = "env/prod.env" }
}[$Environnement]

if (-not (Test-Path $config.EnvFile)) {
    throw "Fichier d'environnement absent : $($config.EnvFile) (voir env/$Environnement.env.example)"
}

$etat = "deploy/state"
New-Item -ItemType Directory -Force -Path $etat | Out-Null
$fichierEtat = Join-Path $etat "$Environnement.tag"
$precedent = if (Test-Path $fichierEtat) { (Get-Content $fichierEtat -Raw).Trim() } else { $null }

# Variables lues par docker-compose.yml
$env:IMAGE_TAG = $Tag
$env:API_PORT = "$($config.Port)"
$env:FRONT_PORT = "$($config.PortFront)"
$env:ENV_FILE = $config.EnvFile

function Invoke-Compose([string[]]$arguments) {
    & docker compose -p $config.Projet --env-file $config.EnvFile --profile app @arguments
    if ($LASTEXITCODE -ne 0) { throw "docker compose a échoué ($($arguments -join ' '))" }
}

function Test-Sante {
    $url = "http://localhost:$($config.Port)/health"
    $fin = (Get-Date).AddSeconds($DelaiSecondes)
    while ((Get-Date) -lt $fin) {
        try {
            $sante = Invoke-RestMethod -Uri $url -TimeoutSec 5
            if ($sante.statut -eq "ok" -and $sante.modele_charge) {
                Write-Host "Smoke test OK : $url"
                return $true
            }
        } catch {
            # l'API démarre : on réessaie
        }
        Start-Sleep -Seconds 5
    }
    return $false
}

Write-Host "Déploiement de $Tag en $Environnement (projet $($config.Projet), port $($config.Port))"
if ($env:GHCR_TOKEN) {
    $env:GHCR_TOKEN | & docker login ghcr.io -u $env:GHCR_USER --password-stdin | Out-Null
}

# Propriétaire des images sur GHCR (GHCR_OWNER, fourni par cd.yml ; « olive » en local)
$proprietaire = if ($env:GHCR_OWNER) { $env:GHCR_OWNER.ToLower() } else { "olive" }
$env:IMAGE_API = "ghcr.io/$proprietaire/olive-api"
$env:IMAGE_FRONT = "ghcr.io/$proprietaire/olive-frontend"
try {
    Invoke-Compose @("pull", "api", "frontend")
    Invoke-Compose @("up", "-d", "api", "frontend")
    if (-not (Test-Sante)) { throw "Smoke test en échec après $DelaiSecondes s" }
    Set-Content -Path $fichierEtat -Value $Tag -Encoding ascii
    Write-Host "OK : $Tag déployé en $Environnement"
} catch {
    Write-Warning "Échec du déploiement : $($_.Exception.Message)"
    if ($precedent) {
        Write-Warning "Retour à la version précédente : $precedent"
        $env:IMAGE_TAG = $precedent
        Invoke-Compose @("up", "-d", "api", "frontend")
        if (Test-Sante) { Write-Warning "Version précédente restaurée et saine." }
        else { Write-Warning "La version précédente ne répond pas non plus : intervention manuelle." }
    } else {
        Write-Warning "Aucune version précédente connue : rien à restaurer."
    }
    exit 1
}
