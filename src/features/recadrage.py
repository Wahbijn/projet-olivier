"""Recadrage de la feuille par le détecteur YOLO (étape DVC « recadrage »).

Une seule fonction de recadrage, utilisée à l'entraînement (ce module, en batch) ET en service
(src/models/predict.py, donc l'API) : le classifieur voit exactement le même type de crop.

    recadrer(img, detecteur, marge, conf) -> (crop PIL, infos)
        - boîte la plus confiante du détecteur, agrandie de `marge` (fraction de sa taille)
        - aucune boîte au-dessus de `conf` : image entière, fallback=True (signalé, pas silencieux)

Lancement (étape « recadrage » du pipeline DVC, après entrainement_yolo) :
    python -m src.features.recadrage

Entrées :  data/interim/detection_manifest.csv (toutes les images, tous les splits),
           models/yolo_best.pt, params.yaml > recadrage, > debug.max_images
Sorties :  data/processed/crops/<idx>.png          crop de chaque image (ordre du manifest)
           data/processed/crops/manifest.csv       idx, source, classe, groupe, split, crop, boîte, fallback
           reports/recadrage_summary.json          taux de fallback par classe, source, split (métrique DVC)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.utils import RACINE, charger_config, charger_params

SORTIE_DIR_NOM = "crops"


def recadrer(img: Image.Image, detecteur, marge: float = 0.10, conf: float = 0.25, imgsz: int = 320):
    """Renvoie (crop, infos) pour une image PIL.

    infos : boite (crop, avec marge), boite_yolo (boîte brute du détecteur), classe (indice YOLO ou None),
            confiance, fallback. Les boîtes sont en pixels de l'image d'origine.
    `detecteur` : modèle Ultralytics (appelable via .predict). Testable avec un faux détecteur."""
    img = img.convert("RGB")
    largeur, hauteur = img.size
    bgr = np.asarray(img)[:, :, ::-1].copy()                      # Ultralytics attend du BGR en tableau
    resultat = detecteur.predict(bgr, conf=conf, imgsz=imgsz, verbose=False)[0]
    boites = resultat.boxes

    if boites is None or len(boites) == 0:
        return img, {"boite": [0, 0, largeur, hauteur], "boite_yolo": None, "classe": None,
                     "confiance": 0.0, "fallback": True}

    indice = int(boites.conf.argmax())
    x0, y0, x1, y1 = [float(v) for v in boites.xyxy[indice].tolist()]
    brute = [max(0, int(round(x0))), max(0, int(round(y0))),
             min(largeur, int(round(x1))), min(hauteur, int(round(y1)))]
    dx, dy = (x1 - x0) * marge, (y1 - y0) * marge
    boite = [
        max(0, int(round(x0 - dx))), max(0, int(round(y0 - dy))),
        min(largeur, int(round(x1 + dx))), min(hauteur, int(round(y1 + dy))),
    ]
    classe, confiance = int(boites.cls[indice]), float(boites.conf[indice])
    if boite[2] <= boite[0] or boite[3] <= boite[1]:               # boîte dégénérée
        return img, {"boite": [0, 0, largeur, hauteur], "boite_yolo": None, "classe": None,
                     "confiance": 0.0, "fallback": True}
    return img.crop(tuple(boite)), {"boite": boite, "boite_yolo": brute, "classe": classe,
                                    "confiance": confiance, "fallback": False}


def charger_detecteur(chemin=None):
    from ultralytics import YOLO
    chemin = chemin or (RACINE / charger_config()["detecteur"]["pytorch"])
    return YOLO(str(chemin))


def limiter(manifest: pd.DataFrame, max_images) -> pd.DataFrame:
    """Smoke tests : N premières images PAR split (debug.max_images). None = tout."""
    if not max_images:
        return manifest
    return manifest.groupby("split", group_keys=False).head(int(max_images)).reset_index(drop=True)


def recadrer_manifeste(manifest: pd.DataFrame, detecteur, marge, conf, imgsz, sortie: Path):
    """Recadre chaque ligne du manifest, écrit les crops et renvoie le manifest des crops."""
    sortie.mkdir(parents=True, exist_ok=True)
    lignes = []
    for idx, ligne in enumerate(manifest.itertuples(index=False)):
        with Image.open(RACINE / ligne.chemin) as img:
            crop, infos = recadrer(img, detecteur, marge, conf, imgsz)
        nom = f"{idx:05d}.png"
        crop.save(sortie / nom)
        x0, y0, x1, y1 = infos["boite"]
        lignes.append({
            "idx": idx, "chemin_source": ligne.chemin, "source": ligne.source,
            "classe": ligne.classe, "groupe": ligne.groupe, "split": ligne.split,
            "crop": (sortie / nom).relative_to(RACINE).as_posix(),
            "boite_x0": x0, "boite_y0": y0, "boite_x1": x1, "boite_y1": y1,
            "confiance": round(infos["confiance"], 4), "fallback": infos["fallback"],
        })
    crops = pd.DataFrame(lignes)
    crops.to_csv(sortie / "manifest.csv", index=False)
    return crops


def resume_fallback(crops: pd.DataFrame) -> dict:
    """Taux de fallback (image entière) par classe, source et split : métrique DVC."""
    def taux(colonne):
        return {k: round(float(v), 4) for k, v in crops.groupby(colonne)["fallback"].mean().items()}
    return {
        "n_images": int(len(crops)),
        "taux_fallback": round(float(crops["fallback"].mean()), 4) if len(crops) else None,
        "par_classe": taux("classe"),
        "par_source": taux("source"),
        "par_split": taux("split"),
        "n_fallback": int(crops["fallback"].sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    config, params = charger_config(), charger_params()
    p = params["recadrage"]
    imgsz = params["detection"]["yolo"]["imgsz"]
    max_images = params.get("debug", {}).get("max_images")

    manifest = limiter(pd.read_csv(RACINE / config["donnees"]["manifeste"]), max_images)
    detecteur = charger_detecteur()
    sortie = RACINE / config["donnees"]["crops"]
    crops = recadrer_manifeste(manifest, detecteur, p["marge"], p["conf"], imgsz, sortie)

    resume = resume_fallback(crops)
    (RACINE / "reports" / "recadrage_summary.json").write_text(
        json.dumps(resume, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(crops)} crops -> {sortie.relative_to(RACINE)} | fallback {resume['n_fallback']} "
          f"({100 * (resume['taux_fallback'] or 0):.2f} %)")


if __name__ == "__main__":
    main()
