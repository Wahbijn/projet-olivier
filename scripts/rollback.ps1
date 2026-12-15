# Retour arrière manuel : remet une version précédente de l'API (image Docker) ET l'alias MLflow « champion ».
#
#   .\scripts\rollback.ps1 -Environnement prod -Tag sha-1a2b3c4 -Modele olive-classifier
#   .\scripts\rollback.ps1 -Environnement prod -Tag sha-1a2b3c4 -SansModele   # image seule
#
# Le retour du modèle passe par src/models/rollback.py (alias champion -> version précédente,
# enregistrée à chaque promotion). Sans -SansModele, il est appliqué avant le redéploiement.
param(
    [Parameter(Mandatory = $true)][ValidateSet("staging", "prod")][string]$Environnement,
    [Parameter(Mandatory = $true)][string]$Tag,
    [string]$Modele = "olive-classifier",
    [switch]$SansModele
)

$ErrorActionPreference = "Stop"
$racine = Split-Path -Parent $PSScriptRoot
Set-Location $racine
$python = Join-Path $racine "venv\Scripts\python.exe"

if (-not $SansModele) {
    Write-Host "Retour de l'alias champion de $Modele à la version précédente (MLflow)"
    & $python -m src.models.rollback --modele $Modele
    if ($LASTEXITCODE -ne 0) { throw "src/models/rollback.py a échoué : l'alias n'a pas été modifié" }
}

Write-Host "Redéploiement de l'image $Tag en $Environnement"
& "$racine\scripts\deploy.ps1" -Environnement $Environnement -Tag $Tag
exit $LASTEXITCODE
