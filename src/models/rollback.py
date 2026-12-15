"""Retour arrière : remet le champion précédent (mémorisé par promote.py) sur l'alias « champion ».

Lancement :
    python -m src.models.rollback --modele olive-classifier

La version retirée garde le tag « retire_le » ; la décision est ajoutée à reports/registre/decisions.json.
"""
import argparse
import json
from datetime import datetime

from mlflow.tracking import MlflowClient

from src.models.promote import RAPPORT, enregistrer_decision
from src.models.registre import ALIAS_CHAMPION, TAG_PRECEDENT, configurer_suivi, version_alias


def revenir(modele: str, client: MlflowClient | None = None, rapport=RAPPORT) -> dict:
    client = client or MlflowClient()
    actuel = version_alias(client, modele, ALIAS_CHAMPION)
    if actuel is None:
        raise SystemExit(f"{modele} : aucun champion : retour arrière impossible")
    precedent = actuel.tags.get(TAG_PRECEDENT)
    if not precedent:
        raise SystemExit(f"{modele} : le champion v{actuel.version} n'a pas de version précédente enregistrée")

    client.set_registered_model_alias(modele, ALIAS_CHAMPION, precedent)
    client.set_model_version_tag(modele, actuel.version, "retire_le", datetime.now().isoformat(timespec="seconds"))
    decision = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "action": "retour_arriere",
        "modele": modele,
        "champion_retire": actuel.version,
        "champion_actuel": precedent,
        "raison": f"retour à la version v{precedent} (champion précédent de v{actuel.version})",
    }
    enregistrer_decision(decision, rapport)
    return decision


def main():
    parser = argparse.ArgumentParser(description="Revenir au champion précédent (MLflow Model Registry).")
    parser.add_argument("--modele", required=True, choices=["olive-classifier", "olive-detector"])
    args = parser.parse_args()
    print("Suivi :", configurer_suivi())
    print(json.dumps(revenir(args.modele), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
