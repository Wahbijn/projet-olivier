"""Registre MLflow : noms des modèles, alias, suivi local par défaut, aides communes.

Conventions :
    - modèles enregistrés : « olive-classifier » (classifieur) et « olive-detector » (YOLO) ;
    - alias : « champion » (en service), « challenger » (candidat en attente de promotion) ;
    - tags de chaque version : version des données (md5 du manifest), commit Git, métriques clés ;
    - tag « precedent_champion » sur la version promue : version remplacée, pour le retour arrière.

Suivi : MLFLOW_TRACKING_URI si défini (fichier .env ou variable d'environnement), sinon
sqlite:///<racine>/mlflow.db. Les artefacts des nouvelles expériences vont dans <racine>/mlartifacts.
"""
import os

import mlflow
from mlflow.tracking import MlflowClient

from src.utils import RACINE, commit_git, empreinte_fichier

NOM_CLASSIFIEUR = "olive-classifier"
NOM_DETECTEUR = "olive-detector"
ALIAS_CHAMPION = "champion"
ALIAS_CHALLENGER = "challenger"
TAG_PRECEDENT = "precedent_champion"
MANIFEST = RACINE / "data" / "interim" / "detection_manifest.csv"
DOSSIER_ARTEFACTS = RACINE / "mlartifacts"


def configurer_suivi() -> str:
    """Fixe l'URI de suivi (défaut : fichier SQLite local) et renvoie l'URI utilisée."""
    uri = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(RACINE / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    return uri


def definir_experience(nom: str):
    """Crée l'expérience si besoin (artefacts dans ./mlartifacts) et la sélectionne."""
    if mlflow.get_experiment_by_name(nom) is None:
        DOSSIER_ARTEFACTS.mkdir(exist_ok=True)
        mlflow.create_experiment(nom, artifact_location=(DOSSIER_ARTEFACTS / nom).as_uri())
    mlflow.set_experiment(nom)


def empreinte_donnees() -> str:
    """Version des données : md5 du manifest de découpage (le même que dans les runs)."""
    return empreinte_fichier(MANIFEST)[:12]


def assurer_modele(client: MlflowClient, nom: str):
    """Crée le modèle enregistré s'il n'existe pas encore."""
    try:
        client.get_registered_model(nom)
    except mlflow.exceptions.MlflowException:
        client.create_registered_model(nom, description=_description(nom))


def _description(nom: str) -> str:
    if nom == NOM_CLASSIFIEUR:
        return "Classifieur des feuilles d'olivier (saine, aculus, œil de paon), entrée : crop YOLO 224 px."
    return "Détecteur YOLO11n des feuilles d'olivier, sortie : boîtes et classe de la feuille."


def version_alias(client: MlflowClient, nom: str, alias: str):
    """Version pointée par l'alias, ou None s'il n'existe pas."""
    try:
        return client.get_model_version_by_alias(nom, alias)
    except mlflow.exceptions.MlflowException:
        return None


def score_version(client: MlflowClient, version) -> float | None:
    """Métrique de sélection de la version (lue sur son run source)."""
    cle = METRIQUE_SELECTION[version.name]
    run = client.get_run(version.run_id)
    return run.data.metrics.get(cle)


# Métrique qui décide des promotions, par modèle
METRIQUE_SELECTION = {
    NOM_CLASSIFIEUR: "robustesse_f1",   # selection.json : robustesse sous corruptions
    NOM_DETECTEUR: "test_map50_95",     # reports/metrics_yolo.json : précision à IoU 0,5:0,95
}


def tags_communs(extra: dict | None = None) -> dict:
    """Tags posés sur chaque version : données, code et métriques clés."""
    tags = {"donnees_md5": empreinte_donnees(), "commit_git": commit_git()}
    if extra:
        tags.update({k: str(v) for k, v in extra.items()})
    return tags
