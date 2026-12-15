"""Flow d'entraînement continu (CT) : relance uniquement les étapes DVC devenues obsolètes.

Exemples (depuis la racine du projet) :
    python flows/entrainement_flow.py --dry-run          # liste les étapes obsolètes, ne lance rien
    python flows/entrainement_flow.py --declencheur manuel
    python flows/entrainement_flow.py --forcer           # relance les étapes d'entraînement même à jour

La validation croisée (validation_croisee) n'est jamais lancée ici : elle est longue et se lance à la main.
Avec rien de modifié, le flow ne relance aucune étape et ne réentraîne aucun modèle.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from prefect import flow, task  # noqa: E402

ETAPES_CT = ["detection_dataset", "annotation", "entrainement_yolo", "recadrage", "preparation",
             "entrainement", "evaluation"]
ETAPES_ENTRAINEMENT = ["entrainement_yolo", "entrainement"]


def _dvc(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "dvc", *args], cwd=RACINE, capture_output=True,
                          text=True, check=False)


@task(name="etapes-obsoletes")
def etapes_obsoletes() -> list[str]:
    """Étapes CT dont les dépendances ou paramètres ont changé (dvc status --json)."""
    sortie = _dvc("status", "--json")
    if sortie.returncode != 0:
        raise RuntimeError(f"dvc status a échoué : {sortie.stderr.strip()}")
    etat = json.loads(sortie.stdout or "{}")
    return [e for e in ETAPES_CT if e in etat]


@task(name="reproduire-dvc")
def reproduire(etapes: list[str], forcer: bool) -> int:
    """dvc repro sur les étapes données (les étapes amont obsolètes sont relancées par DVC)."""
    if not etapes:
        return 0
    args = ["repro"] + (["--force"] if forcer else []) + etapes
    sortie = _dvc(*args)
    print(sortie.stdout[-2000:])
    if sortie.returncode != 0:
        raise RuntimeError(f"dvc {' '.join(args)} a échoué :\n{sortie.stderr[-2000:]}")
    return sortie.returncode


@task(name="promouvoir-challengers")
def promouvoir_challengers() -> dict:
    """Promeut les challengers s'ils battent le champion d'une marge (src/models/promote.py)."""
    from src.models.promote import AucunChallenger, promouvoir
    from src.models.registre import NOM_CLASSIFIEUR, NOM_DETECTEUR

    resultats = {}
    for modele in (NOM_CLASSIFIEUR, NOM_DETECTEUR):
        try:
            resultats[modele] = promouvoir(modele)
        except AucunChallenger as e:  # seul cas attendu : pas de challenger, rien à promouvoir
            resultats[modele] = f"ignoré : {e}"
    return {k: str(v) for k, v in resultats.items()}


@flow(name="entrainement-continu")
def entrainement_flow(declencheur: str = "manuel", forcer: bool = False, dry_run: bool = False) -> dict:
    a_relancer = etapes_obsoletes()
    if forcer:
        a_relancer = [e for e in ETAPES_CT if e in ETAPES_ENTRAINEMENT or e in a_relancer]
    resume = {"declencheur": declencheur, "etapes_obsoletes": a_relancer, "dry_run": dry_run}
    if dry_run:
        print(json.dumps(resume, ensure_ascii=False))
        return resume
    if not a_relancer:
        resume["statut"] = "a_jour : aucune étape relancée"
        print(json.dumps(resume, ensure_ascii=False))
        return resume
    reproduire(a_relancer, forcer)
    resume["promotion"] = promouvoir_challengers()
    resume["statut"] = "relancé"
    print(json.dumps(resume, ensure_ascii=False))
    return resume


def main() -> None:
    parser = argparse.ArgumentParser(description="Flow d'entraînement continu (CT)")
    parser.add_argument("--declencheur", default="manuel", help="origine du lancement (ci, cron, manuel)")
    parser.add_argument("--forcer", action="store_true", help="relancer les étapes d'entraînement même à jour")
    parser.add_argument("--dry-run", action="store_true", help="lister les étapes obsolètes sans rien lancer")
    args = parser.parse_args()
    entrainement_flow(declencheur=args.declencheur, forcer=args.forcer, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
