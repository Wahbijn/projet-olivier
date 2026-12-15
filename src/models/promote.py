"""Promotion : le challenger remplace le champion si sa métrique de sélection dépasse la sienne d'une marge.

Lancement :
    python -m src.models.promote --modele olive-classifier            # marge : params.yaml > selection.marge_promotion
    python -m src.models.promote --modele olive-detector --marge 0.01

Règle : sans champion, le challenger est promu. Sinon il faut
    score_challenger >= score_champion + marge.
La version remplacée est mémorisée (tag « precedent_champion » sur la nouvelle version) pour rollback.py.
Chaque décision (promue ou non) est ajoutée à reports/registre/decisions.json.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from mlflow.tracking import MlflowClient

from src.models.registre import (
    ALIAS_CHALLENGER,
    ALIAS_CHAMPION,
    METRIQUE_SELECTION,
    TAG_PRECEDENT,
    configurer_suivi,
    score_version,
    version_alias,
)
from src.utils import RACINE, charger_params

RAPPORT = RACINE / "reports" / "registre" / "decisions.json"


class AucunChallenger(SystemExit):
    """Le modèle n'a pas d'alias challenger : rien à promouvoir.

    Sous-classe de SystemExit : le comportement en ligne de commande est inchangé, et les appelants
    (ex. flows/entrainement_flow.py) peuvent l'attraper précisément sans masquer d'autres erreurs."""


def decider(score_challenger: float | None, score_champion: float | None, marge: float) -> tuple[bool, str]:
    """Pure : décide la promotion et écrit la raison en clair."""
    if score_challenger is None:
        return False, "le challenger n'a pas de métrique de sélection : rien promu"
    if score_champion is None:
        return True, "aucun champion en place : le challenger devient champion"
    ecart = score_challenger - score_champion
    if ecart >= marge:
        return True, f"challenger {score_challenger:.4f} >= champion {score_champion:.4f} + marge {marge}"
    return False, (f"challenger {score_challenger:.4f} ne dépasse pas champion {score_champion:.4f} "
                   f"de la marge {marge} (écart {ecart:+.4f})")


def enregistrer_decision(entree: dict, rapport: Path = RAPPORT):
    """Ajoute une décision à l'historique (fichier JSON lisible par Git et par les humains)."""
    rapport.parent.mkdir(parents=True, exist_ok=True)
    historique = json.loads(rapport.read_text(encoding="utf-8")) if rapport.exists() else []
    historique.append(entree)
    rapport.write_text(json.dumps(historique, indent=2, ensure_ascii=False), encoding="utf-8")


def promouvoir(modele: str, marge: float | None = None, client: MlflowClient | None = None,
               rapport: Path = RAPPORT) -> dict:
    client = client or MlflowClient()
    marge = charger_params()["selection"]["marge_promotion"] if marge is None else marge
    challenger = version_alias(client, modele, ALIAS_CHALLENGER)
    if challenger is None:
        raise AucunChallenger(f"{modele} : aucun alias « {ALIAS_CHALLENGER} » : rien à promouvoir")
    champion = version_alias(client, modele, ALIAS_CHAMPION)

    s_challenger = score_version(client, challenger)
    s_champion = score_version(client, champion) if champion else None
    promue, raison = decider(s_challenger, s_champion, marge)

    if promue:
        if champion:
            client.set_model_version_tag(modele, challenger.version, TAG_PRECEDENT, champion.version)
        client.set_registered_model_alias(modele, ALIAS_CHAMPION, challenger.version)
        client.delete_registered_model_alias(modele, ALIAS_CHALLENGER)

    decision = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "action": "promotion" if promue else "conserve",
        "modele": modele,
        "metrique": METRIQUE_SELECTION[modele],
        "marge": marge,
        "challenger": {"version": challenger.version, "score": s_challenger},
        "champion_precedent": {"version": champion.version if champion else None, "score": s_champion},
        "champion_actuel": challenger.version if promue else (champion.version if champion else None),
        "raison": raison,
    }
    enregistrer_decision(decision, rapport)
    return decision


def main():
    parser = argparse.ArgumentParser(description="Promouvoir le challenger en champion (MLflow Model Registry).")
    parser.add_argument("--modele", required=True, choices=["olive-classifier", "olive-detector"])
    parser.add_argument("--marge", type=float, default=None, help="écart minimal (défaut : params.yaml)")
    args = parser.parse_args()
    print("Suivi :", configurer_suivi())
    decision = promouvoir(args.modele, args.marge)
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
