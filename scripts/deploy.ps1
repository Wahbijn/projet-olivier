# Déploiement d'une version (appelé par cd.yml, ou à la main) : staging (8001) ou prod (8000).
#
#   .\scripts\deploy.ps1 -Environnement staging -Tag sha-1a2b3c4
#
# Étapes : connexion à GHCR -> docker compose up de la nouvelle image -> smoke test sur /health
# -> en cas d'échec, retour automatique à la version précédente (deploy/state/<env>.tag).
param(
    [Parameter(Mandatory = $true)][ValidateSet("staging", "prod")][string]$Environnement,
    [Parameter(Mandatory = $true)][string]$Tag,
    [int]$DelaiSecondes = 240
)

$ErrorActionPreference = "Stop"
$racine = Split-Path -Parent $PSScriptRoot
Set-Location $racine

# Dossier des données locales montées par docker-compose.yml (models/, mlflow.db, logs/, reports/) et de
# l'état des déploiements. En local, c'est la racine du dépôt. Sur le runner GitHub, le workspace est un
# checkout neuf, sans modèles : cd.yml fournit OLIVE_PROJECT_DIR, le dossier fixe du projet sur le PC.
$donnees = if ($env:OLIVE_PROJECT_DIR) { $env:OLIVE_PROJECT_DIR } else { $racine }
if (-not (Test-Path -LiteralPath $donnees -PathType Container)) {
    throw "Dossier du projet introuvable : $donnees (variable OLIVE_PROJECT_DIR)"
}
$donnees = (Resolve-Path -LiteralPath $donnees).Path

$config = @{
    staging = @{ Projet = "olivier-staging"; Port = 8001; PortFront = 8081; EnvFile = "env/staging.env" }
    prod    = @{ Projet = "olivier-prod";    Port = 8000; PortFront = 8080; EnvFile = "env/prod.env" }
}[$Environnement]

# Fichier d'environnement : celui du checkout s'il existe, sinon celui du dossier du projet.
$fichierEnv = Join-Path $racine $config.EnvFile
if (-not (Test-Path -LiteralPath $fichierEnv -PathType Leaf)) { $fichierEnv = Join-Path $donnees $config.EnvFile }
if (-not (Test-Path -LiteralPath $fichierEnv -PathType Leaf)) {
    throw "Fichier d'environnement absent : $($config.EnvFile) (voir env/$Environnement.env.example)"
}

if (-not (Get-ChildItem -Path (Join-Path $donnees "models") -Filter "*.pt" -ErrorAction SilentlyContinue)) {
    throw "Aucun modèle (*.pt) dans $donnees\models : lancer dvc pull dans ce dossier avant de déployer"
}

# docker-compose.yml monte ./mlflow.db comme un fichier. S'il est absent, Docker crée un DOSSIER à sa
# place : MLflow réessaie alors d'ouvrir la base pendant plus de 100 s avant le repli sur models/.
# Un fichier vide suffit : MLflow y crée ses tables, ne trouve pas d'alias et bascule tout de suite.
$baseMlflow = Join-Path $donnees "mlflow.db"
if (Test-Path -LiteralPath $baseMlflow -PathType Container) {
    if (Get-ChildItem -LiteralPath $baseMlflow -Force) { throw "$baseMlflow est un dossier non vide : le déplacer à la main" }
    Remove-Item -LiteralPath $baseMlflow -Force
}
if (-not (Test-Path -LiteralPath $baseMlflow)) {
    New-Item -ItemType File -Path $baseMlflow | Out-Null
    Write-Host "mlflow.db absent : fichier vide créé (l'API utilisera les modèles de models/)"
}

# Docker doit répondre avant toute chose (Docker Desktop démarré sur ce PC).
$ErrorActionPreference = "Continue"      # la sortie d'erreur de docker ne doit pas interrompre le test
& docker info *> $null
$dockerRepond = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"
if (-not $dockerRepond) {
    throw "Le moteur Docker ne répond pas : démarrer Docker Desktop sur le runner, attendre « Engine running », puis relancer le job"
}

# L'état est gardé hors du workspace du runner, qui est nettoyé à chaque checkout.
$etat = Join-Path $donnees "deploy/state"
New-Item -ItemType Directory -Force -Path $etat | Out-Null
$fichierEtat = Join-Path $etat "$Environnement.tag"
$precedent = if (Test-Path $fichierEtat) { (Get-Content $fichierEtat -Raw).Trim() } else { $null }

# Variables lues par docker-compose.yml
$env:IMAGE_TAG = $Tag
$env:API_PORT = "$($config.Port)"
$env:FRONT_PORT = "$($config.PortFront)"
$env:ENV_FILE = $fichierEnv

# Le fichier compose vient de la version déployée ; les chemins relatifs (./models, ./mlflow.db...)
# sont résolus dans le dossier des données.
$fichierCompose = Join-Path $racine "docker-compose.yml"
function Invoke-Compose([string[]]$arguments) {
    & docker compose -p $config.Projet -f $fichierCompose --project-directory $donnees --env-file $fichierEnv --profile app @arguments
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
    if ($LASTEXITCODE -ne 0) { throw "Connexion à ghcr.io refusée : vérifier le secret GHCR_TOKEN (permission read:packages)" }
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
