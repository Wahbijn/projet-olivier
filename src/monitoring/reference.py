"""Étape DVC reference_monitoring : prédit les photos propres du test avec la chaîne complète
(même code que l'API) et enregistre confiance, luminosité et confiance YOLO de référence."""
import logging

import pandas as pd
from PIL import Image

from src.models.predict import Predicteur
from src.monitoring.drift import REFERENCE, ligne_reference
from src.utils import RACINE

journal = logging.getLogger("olive.reference")


def main() -> None:
    manifest = pd.read_csv(RACINE / "data" / "interim" / "detection_manifest.csv")
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    predicteur = Predicteur()
    lignes = []
    for _, r in test.iterrows():
        img = Image.open(RACINE / r["chemin"]).convert("RGB")
        resultat = predicteur.predire(img, avec_heatmap=False)
        lignes.append(ligne_reference(resultat, img, classe_vraie=r["classe"]))
        if len(lignes) % 50 == 0:
            journal.info("%d / %d photos", len(lignes), len(test))
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lignes).to_csv(REFERENCE, index=False)
    print(f"Référence : {len(lignes)} photos propres du test -> {REFERENCE}")


if __name__ == "__main__":
    main()
