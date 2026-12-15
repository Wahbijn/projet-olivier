"""Flow d'ingestion : vérifie les données avant tout entraînement.

Contrôles : nombre d'images brutes, présence du manifeste, empreinte des données (md5 du manifeste)
comparée à celle enregistrée sur le champion du registre. Le rapport est écrit dans
reports/monitoring/ingestion.json. Aucune donnée n'est modifiée.
"""
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import pandas as pd  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402
from prefect import flow, task  # noqa: E402
from prefect.logging import get_run_logger  # noqa: E402

from flows.erreurs import journaliser_echec  # noqa: E402
from src.models.registre import NOM_CLASSIFIEUR, empreinte_donnees  # noqa: E402
from src.utils import RACINE as RACINE_PROJET  # noqa: E402

RAPPORT = RACINE_PROJET / "reports" / "monitoring" / "ingestion.json"
MANIFESTE = RACINE_PROJET / "data" / "interim" / "detection_manifest.csv"
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def verifier_image(chemin: Path) -> str | None:
    """Motif de rejet d'une image illisible, ou None si elle s'ouvre. Ne décode pas toute l'image (verify)."""
    try:
        with Image.open(chemin) as img:
            img.verify()
    except UnidentifiedImageError as e:
        return f"format non reconnu : {e}"
    except (OSError, SyntaxError) as e:  # fichier tronqué ou chunk PNG invalide ; toute autre erreur remonte
        return f"fichier corrompu : {e}"
    return None


@task(name="inventaire-donnees", retries=2, retry_delay_seconds=10, timeout_seconds=900,
      on_failure=[journaliser_echec])
def inventaire() -> dict:
    logger = get_run_logger()
    images = [p for p in (RACINE_PROJET / "data" / "raw").rglob("*") if p.suffix.lower() in EXTENSIONS]
    rejetees = {}
    for p in images:
        motif = verifier_image(p)
        if motif is not None:
            rejetees[str(p.relative_to(RACINE_PROJET))] = motif
            logger.warning("Image rejetée : %s — %s", p, motif)
    manifeste = pd.read_csv(MANIFESTE) if MANIFESTE.exists() else None
    return {
        "images_brutes": len(images),
        "images_rejetees": rejetees,
        "lignes_manifeste": 0 if manifeste is None else int(len(manifeste)),
        "repartition": {} if manifeste is None else manifeste["split"].value_counts().to_dict(),
    }


@task(name="empreinte-donnees", retries=2, retry_delay_seconds=10, timeout_seconds=300,
      on_failure=[journaliser_echec])
def empreinte() -> dict:
    actuelle = empreinte_donnees()
    enregistree = None
    try:
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient

        from src.models.registre import ALIAS_CHAMPION
        version = MlflowClient().get_model_version_by_alias(NOM_CLASSIFIEUR, ALIAS_CHAMPION)
        enregistree = version.tags.get("donnees_md5")
    except MlflowException as e:  # registre absent ou sans champion : comparaison marquée « inconnue »
        get_run_logger().warning("Empreinte du champion inconnue (registre absent ou sans champion) : %s", e)
    return {"empreinte_actuelle": actuelle, "empreinte_champion": enregistree,
            "coherente": None if enregistree is None else actuelle == enregistree}


@flow(name="ingestion-donnees", log_prints=True, on_failure=[journaliser_echec])
def ingestion_flow() -> dict:
    rapport = {
        "horodatage": datetime.now(UTC).isoformat(timespec="seconds"),
        **inventaire(),
        **empreinte(),
    }
    RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    RAPPORT.write_text(json.dumps(rapport, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(rapport, ensure_ascii=False, default=str))
    return rapport


if __name__ == "__main__":
    ingestion_flow()
