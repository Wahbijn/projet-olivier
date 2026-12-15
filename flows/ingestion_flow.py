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
from prefect import flow, task  # noqa: E402

from src.models.registre import NOM_CLASSIFIEUR, empreinte_donnees  # noqa: E402
from src.utils import RACINE as RACINE_PROJET  # noqa: E402

RAPPORT = RACINE_PROJET / "reports" / "monitoring" / "ingestion.json"
MANIFESTE = RACINE_PROJET / "data" / "interim" / "detection_manifest.csv"
EXTENSIONS = {".jpg", ".jpeg", ".png"}


@task(name="inventaire-donnees")
def inventaire() -> dict:
    images = [p for p in (RACINE_PROJET / "data" / "raw").rglob("*") if p.suffix.lower() in EXTENSIONS]
    manifeste = pd.read_csv(MANIFESTE) if MANIFESTE.exists() else None
    return {
        "images_brutes": len(images),
        "lignes_manifeste": 0 if manifeste is None else int(len(manifeste)),
        "repartition": {} if manifeste is None else manifeste["split"].value_counts().to_dict(),
    }


@task(name="empreinte-donnees")
def empreinte() -> dict:
    actuelle = empreinte_donnees()
    enregistree = None
    try:
        from mlflow.tracking import MlflowClient

        from src.models.registre import ALIAS_CHAMPION
        version = MlflowClient().get_model_version_by_alias(NOM_CLASSIFIEUR, ALIAS_CHAMPION)
        enregistree = version.tags.get("donnees_md5")
    except Exception:
        pass  # registre absent : la comparaison est marquée « inconnue »
    return {"empreinte_actuelle": actuelle, "empreinte_champion": enregistree,
            "coherente": None if enregistree is None else actuelle == enregistree}


@flow(name="ingestion-donnees")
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
