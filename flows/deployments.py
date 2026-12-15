"""Déploiements Prefect des trois flows, sur le pool de travail « olive-pool ».

Préparation (une fois, serveur Prefect et worker dans deux fenêtres, depuis la racine du projet) :
    venv\\Scripts\\prefect.exe server start --host 127.0.0.1 --port 4200
    venv\\Scripts\\prefect.exe work-pool create olive-pool --type process
    venv\\Scripts\\prefect.exe worker start --pool olive-pool

Déploiement (avec PREFECT_API_URL=http://127.0.0.1:4200/api) :
    venv\\Scripts\\python.exe flows\\deployments.py

Planification :
- entrainement-hebdo   : chaque lundi à 03:00 (étapes obsolètes seulement ; validation croisée jamais)
- ingestion-quotidienne: chaque jour à 02:00
- suivi-horaire        : toutes les heures (déclenche l'entraînement en dry-run si dérive détectée)
"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

POOL = "olive-pool"


def main() -> None:

    from flows.entrainement_flow import entrainement_flow
    from flows.ingestion_flow import ingestion_flow
    from flows.monitoring_flow import monitoring_flow

    source = str(RACINE)
    entrainement_flow.from_source(source, "flows/entrainement_flow.py:entrainement_flow").deploy(
        name="entrainement-hebdo", work_pool_name=POOL, cron="0 3 * * 1",
        parameters={"declencheur": "cron"}, build=False, push=False)
    ingestion_flow.from_source(source, "flows/ingestion_flow.py:ingestion_flow").deploy(
        name="ingestion-quotidienne", work_pool_name=POOL, cron="0 2 * * *", build=False, push=False)
    monitoring_flow.from_source(source, "flows/monitoring_flow.py:monitoring_flow").deploy(
        name="suivi-horaire", work_pool_name=POOL, cron="0 * * * *", build=False, push=False)
    print("Déploiements créés : entrainement-continu/entrainement-hebdo, ingestion-donnees/"
          "ingestion-quotidienne, suivi-derive/suivi-horaire")


if __name__ == "__main__":
    main()
