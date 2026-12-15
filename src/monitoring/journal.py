"""Journal JSONL des prédictions et des erreurs de l'API, avec rotation par taille.

Une ligne par requête réussie (logs/predictions.jsonl) ou en erreur (logs/errors.jsonl).
Aucune image n'est écrite : seulement des nombres, des classes et des versions de modèles.
"""
import json
import threading
from datetime import UTC, datetime
from pathlib import Path

from src.utils import RACINE

DOSSIER_LOGS = RACINE / "logs"
PREDICTIONS = "predictions.jsonl"
ERREURS = "errors.jsonl"
_verrou = threading.Lock()


def _rotation(chemin: Path, max_octets: int, nb_fichiers: int) -> None:
    """Si chemin dépasse max_octets : chemin -> chemin.1, .1 -> .2 ... (nb_fichiers gardés)."""
    if not chemin.exists() or chemin.stat().st_size < max_octets:
        return
    ancien = chemin.with_name(f"{chemin.name}.{nb_fichiers}")
    if ancien.exists():
        ancien.unlink()
    for i in range(nb_fichiers - 1, 0, -1):
        src = chemin.with_name(f"{chemin.name}.{i}")
        if src.exists():
            src.replace(chemin.with_name(f"{chemin.name}.{i + 1}"))
    chemin.replace(chemin.with_name(f"{chemin.name}.1"))


def ecrire(nom: str, ligne: dict, dossier: Path = DOSSIER_LOGS, max_octets: int = 5 * 1024 * 1024,
           nb_fichiers: int = 3) -> None:
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / nom
    with _verrou:
        _rotation(chemin, max_octets, nb_fichiers)
        with chemin.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")


def maintenant() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def enregistrer_prediction(resultat: dict, taille_octets: int, qualite: dict,
                           dossier: Path = DOSSIER_LOGS) -> dict:
    """Ligne du journal à partir de la réponse de Predicteur.predire (sans image)."""
    cl = resultat["classification"]
    co = resultat["coherence"]
    det = resultat["detection"]
    ligne = {
        "horodatage": maintenant(),
        "classe": cl["classe"],
        "classe_predite": cl["classe_predite"],
        "confiance": round(float(cl["confiance"]), 6),
        "incertain": bool(cl["incertain"]),
        "accord": bool(co["accord"]),
        "yolo_class": det.get("yolo_class"),
        "yolo_confidence": float(det.get("yolo_confidence") or 0.0),   # 0 si aucune feuille (fallback), comme la référence
        "fallback": bool(det["fallback"]),
        "taille_octets": int(taille_octets),
        "luminosite": round(float(qualite["luminosite"]), 3),
        "contraste": round(float(qualite["contraste"]), 3),
        "nettete": round(float(qualite["nettete"]), 3),
        "detection_ms": resultat["timings"]["detection_ms"],
        "classification_ms": resultat["timings"]["classification_ms"],
        "total_ms": resultat["timings"]["total_ms"],
        "detecteur_version": resultat["versions"]["detecteur"].get("version"),
        "classifieur_version": resultat["versions"]["classifieur"].get("version"),
    }
    ecrire(PREDICTIONS, ligne, dossier)
    return ligne


def enregistrer_erreur(etape: str, message: str, dossier: Path = DOSSIER_LOGS) -> None:
    ecrire(ERREURS, {"horodatage": maintenant(), "etape": etape, "message": message[:500]}, dossier)


def lire_predictions(dossier: Path = DOSSIER_LOGS, dernieres: int | None = None) -> list[dict]:
    """Lit les prédictions (fichier courant uniquement). dernieres : garde les N plus récentes."""
    chemin = dossier / PREDICTIONS
    if not chemin.exists():
        return []
    lignes = []
    with chemin.open(encoding="utf-8") as f:
        for texte in f:
            texte = texte.strip()
            if texte:
                lignes.append(json.loads(texte))
    return lignes[-dernieres:] if dernieres else lignes
