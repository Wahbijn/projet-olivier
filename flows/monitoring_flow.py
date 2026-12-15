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
    # Lignes écrites avant l'ajout d'une variable (contraste, netteté) : exclues, pour ne pas fausser la comparaison
    for v in drift.VARIABLES:
        if v not in courant:
            courant[v] = float("nan")
    courant = courant.dropna(subset=drift.VARIABLES)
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


@task(name="historique-derive")
def historiser(rapport: dict) -> None:
    """Une ligne par exécution : permet de voir la dérive monter au fil d'un scénario progressif."""
    if rapport.get("part_derive") is None:
        return
    ligne = {k: rapport.get(k) for k in ("horodatage", "n_courant", "part_derive", "derive", "taux_incertain")}
    chemin = drift.DOSSIER_RAPPORTS / "historique.jsonl"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")


@task(name="declencher-entrainement")
def declencher_entrainement(rapport: dict) -> str:
    """Dérive détectée : déclenche le flow d'entraînement en mode contrôle (dry-run).

    Il liste seulement les étapes obsolètes. Aucun réentraînement n'est lancé automatiquement :
    un modèle terminé ne se réentraîne qu'après décision humaine (entrainement_flow --forcer)."""
    if not rapport.get("derive"):
        return "non_declenche : pas de dérive"
    try:
        from prefect.deployments import run_deployment
        run = run_deployment(name="entrainement-continu/entrainement-hebdo",
                             parameters={"declencheur": "derive", "dry_run": True}, timeout=0)
        return f"declenche : {run.id}"
    except Exception as e:  # serveur Prefect absent : la dérive est tout de même enregistrée
        return f"non_declenche : {e}"


@flow(name="suivi-derive")
def monitoring_flow() -> dict:
    fenetre = charger_params()["monitoring"]["fenetre_predictions"]
    courant, total = charger(fenetre)
    rapport = calculer(courant, total)
    historiser(rapport)
    rapport["entrainement"] = declencher_entrainement(rapport)
    print(json.dumps({k: rapport.get(k) for k in ("statut", "part_derive", "derive", "entrainement")},
                     ensure_ascii=False))
    return rapport


if __name__ == "__main__":
    monitoring_flow()
