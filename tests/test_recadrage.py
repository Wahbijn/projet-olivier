"""Recadrage YOLO : logique de boîte, marge et fallback, avec un faux détecteur (pas de GPU)."""
import numpy as np
import pytest
import torch
from PIL import Image

from src.features.recadrage import recadrer, resume_fallback


class _Boites:
    def __init__(self, xyxy, conf, cls=None):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor(conf, dtype=torch.float32).reshape(-1)
        self.cls = torch.tensor(cls if cls is not None else [0] * len(conf), dtype=torch.float32).reshape(-1)

    def __len__(self):
        return len(self.conf)


class _Resultat:
    def __init__(self, boites):
        self.boxes = boites


class FauxDetecteur:
    """Imite l'API Ultralytics : predict(...) -> [resultat]."""
    def __init__(self, xyxy, conf, cls=None):
        self.boites = _Boites(xyxy, conf, cls) if len(conf) else _Boites(np.zeros((0, 4)), [])
        self.appels = []

    def predict(self, source, conf, imgsz, verbose):
        self.appels.append((conf, imgsz))
        return [_Resultat(self.boites if len(self.boites) else None)]


def image(largeur=400, hauteur=300):
    return Image.new("RGB", (largeur, hauteur), (120, 160, 90))


def test_garde_la_boite_la_plus_confiante_avec_marge():
    det = FauxDetecteur([[100, 50, 200, 150], [10, 10, 60, 60]], [0.6, 0.9])   # la 2e a le meilleur score
    det.boites = _Boites([[100, 50, 200, 150], [10, 10, 60, 60]], [0.6, 0.9])
    crop, infos = recadrer(image(), det, marge=0.10, conf=0.25, imgsz=320)
    assert infos["fallback"] is False
    assert infos["confiance"] == pytest.approx(0.9, abs=1e-4)
    # boîte (10,10,60,60) agrandie de 10 % de sa taille (50 px) -> marge 5 px
    assert infos["boite"] == [5, 5, 65, 65]
    assert crop.size == (60, 60)
    assert det.appels == [(0.25, 320)]


def test_pas_de_boite_donne_image_entiere_et_fallback():
    det = FauxDetecteur([], [])
    crop, infos = recadrer(image(400, 300), det, marge=0.1, conf=0.25, imgsz=320)
    assert infos["fallback"] is True
    assert infos["boite"] == [0, 0, 400, 300]
    assert crop.size == (400, 300)


def test_la_marge_est_bornee_a_l_image():
    det = FauxDetecteur([[0, 0, 100, 100]], [0.8])
    _, infos = recadrer(image(), det, marge=0.5, conf=0.25, imgsz=320)
    assert infos["boite"][0] == 0 and infos["boite"][1] == 0           # pas de coordonnées négatives
    assert infos["boite"][2] <= 400 and infos["boite"][3] <= 300


def test_resume_fallback_par_classe_et_source():
    import pandas as pd
    crops = pd.DataFrame({
        "classe": ["healthy", "healthy", "aculus", "aculus"],
        "source": ["dataset"] * 4,
        "split": ["train", "test", "train", "test"],
        "fallback": [True, False, False, False],
    })
    r = resume_fallback(crops)
    assert r["n_images"] == 4 and r["n_fallback"] == 1
    assert r["taux_fallback"] == 0.25
    assert r["par_classe"] == {"aculus": 0.0, "healthy": 0.5}


def test_renvoie_la_classe_yolo_et_la_boite_brute():
    img = Image.new("RGB", (200, 100))
    detecteur = FauxDetecteur([[40, 20, 160, 80]], [0.9], cls=[2])
    _, infos = recadrer(img, detecteur, marge=0.10, conf=0.25)
    assert infos["classe"] == 2
    assert infos["boite_yolo"] == [40, 20, 160, 80]
    assert infos["boite"] != infos["boite_yolo"]          # la boîte de crop ajoute la marge
