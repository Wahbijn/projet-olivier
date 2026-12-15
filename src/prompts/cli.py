"""Ligne de commande du registre de prompts.

    python -m src.prompts.cli lister
    python -m src.prompts.cli historique systeme_rag
    python -m src.prompts.cli afficher systeme_rag [--version 2]
    python -m src.prompts.cli creer systeme_rag --fichier nouveau.txt --auteur maram -m "Réponses plus courtes" [--activer]
    python -m src.prompts.cli activer systeme_rag 1          # retour arrière
    python -m src.prompts.cli diff systeme_rag 1 2

Les triggers (évaluation automatique d'une nouvelle version...) s'exécutent aussi depuis la CLI.
"""
import argparse
import sys
from pathlib import Path

from src.rag.config import charger_config_rag, chemin_projet

from .registre import ErreurPrompt, RegistrePrompts


def _registre() -> RegistrePrompts:
    from src.triggers.service import creer_service           # import tardif : évite une boucle
    config = charger_config_rag()
    service = creer_service(config, asynchrone=False)
    return service.registre


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sous = ap.add_subparsers(dest="commande", required=True)
    sous.add_parser("lister")
    p = sous.add_parser("historique"); p.add_argument("nom")
    p = sous.add_parser("afficher"); p.add_argument("nom"); p.add_argument("--version", type=int)
    p = sous.add_parser("creer"); p.add_argument("nom"); p.add_argument("--fichier", type=Path, required=True)
    p.add_argument("--auteur", required=True); p.add_argument("-m", "--message", required=True)
    p.add_argument("--activer", action="store_true")
    p = sous.add_parser("activer"); p.add_argument("nom"); p.add_argument("version", type=int)
    p = sous.add_parser("diff"); p.add_argument("nom"); p.add_argument("a", type=int); p.add_argument("b", type=int)
    args = ap.parse_args(argv)

    reg = _registre()
    try:
        if args.commande == "lister":
            for i in reg.lister():
                print(f"{i.nom:<25} active : v{i.version_active}  ({i.nb_versions} versions)  {i.description}")
        elif args.commande == "historique":
            for v in reversed(reg.versions(args.nom)):
                marque = "*" if v.active else " "
                ev = v.evaluation or {}
                verdict = "" if not ev else f"  [éval : {'OK' if ev.get('valide') else 'ÉCHEC'}]"
                print(f"{marque} v{v.version:<3} {v.cree_le}  {v.auteur:<12} {v.empreinte}  {v.message}{verdict}")
        elif args.commande == "afficher":
            v = reg.obtenir(args.nom, args.version)
            print(f"# {v.nom} v{v.version}{' (active)' if v.active else ''} — {v.auteur}, {v.cree_le}\n")
            print(v.contenu)
        elif args.commande == "creer":
            v = reg.creer_version(args.nom, args.fichier.read_text(encoding="utf-8"),
                                  args.auteur, args.message, activer=args.activer)
            print(f"Version v{v.version} créée{' et activée' if args.activer else ''} ({v.empreinte}).")
            if (v := reg.obtenir(args.nom, v.version)).evaluation:
                print(f"Évaluation automatique : {v.evaluation}")
        elif args.commande == "activer":
            v = reg.activer(args.nom, args.version)
            print(f"{v.nom} : v{v.version} est maintenant la version active.")
        elif args.commande == "diff":
            print(reg.diff(args.nom, args.a, args.b) or "(aucune différence)")
    except ErreurPrompt as e:
        sys.exit(f"Erreur : {e}")


if __name__ == "__main__":
    main()
