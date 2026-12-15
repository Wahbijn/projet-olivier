"""Déploiements Prefect avec planification. Lancer une fois, il reste actif et exécute les flows :

    python flows/deployments.py

- entrainement-continu : chaque lundi à 03:00 (étapes obsolètes seulement ; validation croisée jamais)
- ingestion-donnees    : chaque jour à 02:00
- suivi-derive         : toutes les heures
Le serveur Prefect est celui de PREFECT_API_URL (docker compose --profile orchestration) ou un
serveur éphémère local si la variable est absente.
"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from prefect import serve  # noqa: E402

from flows.entrainement_flow import entrainement_flow  # noqa: E402
from flows.ingestion_flow import ingestion_flow  # noqa: E402
from flows.monitoring_flow import monitoring_flow  # noqa: E402


def main() -> None:
    serve(
        entrainement_flow.to_deployment(name="entrainement-hebdo", cron="0 3 * * 1",
                                        parameters={"declencheur": "cron"}),
        ingestion_flow.to_deployment(name="ingestion-quotidienne", cron="0 2 * * *"),
        monitoring_flow.to_deployment(name="suivi-horaire", cron="0 * * * *"),
    )


if __name__ == "__main__":
    main()
