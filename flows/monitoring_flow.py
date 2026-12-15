"""Flow de suivi : compare les prédictions récentes de l'API à la référence et écrit
reports/monitoring/latest.json (lu par Prometheus via olive_drift_share, et par le tableau de bord)."""
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from prefect import flow, task  # noqa: E402

from src.monitoring import drift, journal  # noqa: E402
from src.utils import charger_params  # noqa: E402

MIN_PREDICTIONS = 30


@task(name="charger-journal")
def charger(fenetre: int):
    import pandas as pd

    lignes = journal.lire_predictions(dernieres=fenetre)
    total = len(journal.lire_predictions())
    return pd.DataFrame(lignes), total


@task(name="calculer-derive")
def calculer(courant, total: int) -> dict:
    if not drift.REFERENCE.exists():
        return {"statut": "reference_absente", "derive": None,
                "conseil": "lancer dvc repro reference_monitoring"}
    if len(courant) < MIN_PREDICTIONS:
        return {"statut": "pas_assez_de_predictions", "n_courant": int(len(courant)),
                "minimum": MIN_PREDICTIONS, "derive": None}
    reference = drift.charger_reference()
    taux = float(courant["incertain"].mean()) if "incertain" in courant else None
    rapport = drift.produire_rapport(reference, courant, total, taux)
    rapport["statut"] = "ok"
    return rapport


@flow(name="suivi-derive")
def monitoring_flow() -> dict:
    fenetre = charger_params()["monitoring"]["fenetre_predictions"]
    courant, total = charger(fenetre)
    rapport = calculer(courant, total)
    print(json.dumps({k: rapport.get(k) for k in ("statut", "part_derive", "derive")}, ensure_ascii=False))
    return rapport


if __name__ == "__main__":
    monitoring_flow()
