"""Dérive des données : compare les prédictions récentes de l'API à une référence (test propre).

Variables suivies : confiance du classifieur, luminosité, contraste, netteté de la photo, confiance YOLO.
La confiance seule est saturée (médiane 1,0) et la luminosité seule ne voit ni le flou, ni le bruit,
ni la compression : ce sont les mesures d'image qui détectent ces dérives (voir docs/monitoring.md).
Pour chaque variable : test de Kolmogorov-Smirnov à deux échantillons ; la variable est « en dérive »
si p < alpha. part_derive = variables en dérive / variables comparées (c'est la valeur exposée sur
Prometheus, olive_drift_share, et comparée au seuil de params.yaml > monitoring > seuil_derive).
Un rapport HTML Evidently est aussi produit si la bibliothèque est installée.
"""
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import ks_2samp

from src.utils import RACINE, charger_params

DOSSIER_RAPPORTS = RACINE / "reports" / "monitoring"
REFERENCE = DOSSIER_RAPPORTS / "reference.csv"
VARIABLES = ["confiance", "luminosite", "contraste", "nettete", "yolo_confidence"]


COTE_ANALYSE = 512   # les mesures de qualité se font sur une version réduite (côté max), toujours la même


def _gris_reduit(img: Image.Image) -> np.ndarray:
    gris = img.convert("L")
    if max(gris.size) > COTE_ANALYSE:
        gris = gris.resize((round(gris.size[0] * COTE_ANALYSE / max(gris.size)),
                            round(gris.size[1] * COTE_ANALYSE / max(gris.size))), Image.BILINEAR)
    return np.asarray(gris).astype(float)


def luminosite(img: Image.Image) -> float:
    """Luminosité moyenne (canal L, 0-255)."""
    return float(np.asarray(img.convert("L")).mean())


def contraste(img: Image.Image) -> float:
    """Écart-type de la luminance : une photo floue, voilée ou compressée perd du contraste."""
    return float(_gris_reduit(img).std())


def nettete(img: Image.Image) -> float:
    """Variance du laplacien : chute fortement avec le flou, le bruit ou la compression JPEG."""
    g = _gris_reduit(img)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def qualite(img: Image.Image) -> dict:
    """Mesures d'image utilisées à la fois pour la référence et pour le journal de l'API."""
    return {"luminosite": luminosite(img), "contraste": contraste(img), "nettete": nettete(img)}


def ligne_reference(resultat: dict, img: Image.Image, classe_vraie: str | None = None) -> dict:
    yolo = resultat["detection"].get("yolo_confidence")
    return {
        "confiance": float(resultat["classification"]["confiance"]),
        **qualite(img),
        "yolo_confidence": float(yolo) if yolo is not None else 0.0,
        "classe": resultat["classification"]["classe"],
        "classe_vraie": classe_vraie,
    }


def analyser(reference: pd.DataFrame, courant: pd.DataFrame, alpha: float,
             variables: list[str] = VARIABLES) -> dict:
    """KS par variable. Renvoie le détail et la part des variables en dérive."""
    details = {}
    for v in variables:
        a = reference[v].dropna().to_numpy(dtype=float)
        b = courant[v].dropna().to_numpy(dtype=float)
        if len(a) < 2 or len(b) < 2:
            details[v] = {"ks": None, "p_value": None, "derive": False, "n_courant": int(len(b))}
            continue
        stat, p = ks_2samp(a, b)
        details[v] = {"ks": round(float(stat), 4), "p_value": float(p), "derive": bool(p < alpha),
                      "n_courant": int(len(b))}
    comparees = [d for d in details.values() if d["ks"] is not None]
    derives = [d for d in comparees if d["derive"]]
    part = len(derives) / len(comparees) if comparees else 0.0
    return {"variables": details, "part_derive": round(part, 4)}


def rapport_evidently(reference: pd.DataFrame, courant: pd.DataFrame, chemin: Path) -> bool:
    """Rapport HTML Evidently (drift des colonnes numériques). False si la bibliothèque est absente."""
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        return False
    colonnes = VARIABLES
    definition = DataDefinition(numerical_columns=colonnes)
    rapport = Report([DataDriftPreset()])
    resultat = rapport.run(Dataset.from_pandas(courant[colonnes], data_definition=definition),
                           Dataset.from_pandas(reference[colonnes], data_definition=definition))
    resultat.save_html(str(chemin))
    return True


def produire_rapport(reference: pd.DataFrame, courant: pd.DataFrame, nb_predictions_total: int,
                     taux_incertain: float | None, dossier: Path = DOSSIER_RAPPORTS) -> dict:
    params = charger_params()["monitoring"]
    dossier.mkdir(parents=True, exist_ok=True)
    resultat = analyser(reference, courant, alpha=params["alpha_ks"])
    seuil = params["seuil_derive"]
    html = dossier / "evidently.html"
    rapport = {
        "horodatage": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_reference": int(len(reference)),
        "n_courant": int(len(courant)),
        "n_predictions_journal": int(nb_predictions_total),
        "alpha_ks": params["alpha_ks"],
        "seuil_derive": seuil,
        "part_derive": resultat["part_derive"],
        "derive": bool(resultat["part_derive"] > seuil),
        "variables": resultat["variables"],
        "taux_incertain": taux_incertain,
        "rapport_evidently": str(html.relative_to(RACINE)) if rapport_evidently(reference, courant, html) else None,
    }
    (dossier / "latest.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    return rapport


def charger_reference(chemin: Path = REFERENCE) -> pd.DataFrame:
    return pd.read_csv(chemin)
