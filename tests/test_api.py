"""Tests de l'API : schéma de réponse, codes d'erreur, rechargement administrateur, latence.

- Les tests « schéma » et « erreurs » utilisent un faux predicteur : ils tournent sans modèle.
- Les tests « intégration » chargent les vrais modèles (registre MLflow ou models/) s'ils existent.
- Le test de latence est désactivé par défaut : RUN_PERF=1 pytest -m perf (budget : PERF_P95_MS, 1500 par défaut).
"""
import base64
import io
import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import api.main as principal
from api.main import app

CLASSES = ["healthy", "aculus", "peacock_spot"]


def photo_test(largeur=800, hauteur=600) -> bytes:
    """Photo de test : une ellipse verte sur fond gris clair, au format JPEG."""
    img = Image.new("RGB", (largeur, hauteur), (210, 210, 205))
    ImageDraw.Draw(img).ellipse((150, 250, 650, 350), fill=(70, 110, 60))
    tampon = io.BytesIO()
    img.save(tampon, format="JPEG")
    return tampon.getvalue()


def png_base64(taille=(32, 32)) -> str:
    tampon = io.BytesIO()
    Image.new("RGB", taille, (90, 120, 70)).save(tampon, format="PNG")
    return base64.b64encode(tampon.getvalue()).decode("ascii")


class FauxPredicteur:
    """Même interface que src.models.predict.Predicteur, réponses fixes."""
    architecture = "resnet50"
    classes = CLASSES
    seuil = 0.8
    erreurs: list = []
    versions = {
        "detecteur": {"nom": "olive-detector", "version": "1", "alias": "champion", "source": "registry"},
        "classifieur": {"nom": "olive-classifier", "version": "2", "alias": "champion", "source": "registry"},
    }

    def predire(self, img, avec_heatmap=True):
        return {
            "detection": {"box": [150, 250, 650, 350], "image_size": list(img.size), "yolo_class": "aculus",
                          "yolo_confidence": 0.91, "fallback": False},
            "crop": png_base64(),
            "classification": {"classe": "aculus", "classe_predite": "aculus", "confiance": 0.87,
                               "incertain": False,
                               "probabilites": {"healthy": 0.05, "aculus": 0.87, "peacock_spot": 0.08},
                               "seuil": 0.8},
            "heatmap": png_base64() if avec_heatmap else None,
            "coherence": {"accord": True, "yolo_class": "aculus", "classifieur_class": "aculus"},
            "versions": self.versions,
            "timings": {"detection_ms": 12.0, "classification_ms": 35.0, "total_ms": 49.0},
        }


@pytest.fixture
def faux(monkeypatch):
    """Client avec un faux predicteur, sans chargement de modèle ni de RAG."""
    monkeypatch.setitem(principal.etat, "predicteur", FauxPredicteur())
    monkeypatch.setitem(principal.etat, "erreur", None)
    monkeypatch.setenv("API_ADMIN_TOKEN", "jeton-de-test")
    return TestClient(app)


# ---------------------------------------------------------------- schéma
def test_health_decrit_les_deux_modeles(faux):
    d = faux.get("/health").json()
    assert d["statut"] == "ok" and d["modele_charge"] is True
    roles = {m["role"]: m for m in d["modeles"]}
    assert set(roles) == {"detecteur", "classifieur"}
    assert roles["classifieur"]["alias"] == "champion"
    assert roles["classifieur"]["source"] in ("registry", "local")
    assert d["classes"] == CLASSES and d["seuil_confiance"] == 0.8


def test_predict_renvoie_la_chaine_complete(faux):
    r = faux.post("/predict", files={"fichier": ("feuille.jpg", photo_test(), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert set(d) == {"detection", "crop", "classification", "heatmap", "coherence", "versions", "timings"}
    assert set(d["detection"]) == {"box", "image_size", "yolo_class", "yolo_confidence", "fallback"}
    assert set(d["classification"]) == {"classe", "classe_predite", "confiance", "incertain", "probabilites", "seuil"}
    assert set(d["coherence"]) == {"accord", "yolo_class", "classifieur_class"}
    assert set(d["timings"]) == {"detection_ms", "classification_ms", "total_ms"}
    assert d["detection"]["image_size"] == [800, 600]
    assert base64.b64decode(d["crop"])[:8] == b"\x89PNG\r\n\x1a\n"


def test_predict_sans_heatmap(faux):
    r = faux.post("/predict", params={"heatmap": False},
                  files={"fichier": ("feuille.jpg", photo_test(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["heatmap"] is None


# ---------------------------------------------------------------- erreurs et validation
def test_fichier_absent_donne_422(faux):
    assert faux.post("/predict").status_code == 422


def test_fichier_non_image_donne_400(faux):
    r = faux.post("/predict", files={"fichier": ("texte.txt", b"ceci n'est pas une image", "text/plain")})
    assert r.status_code == 400


def test_fichier_trop_lourd_donne_413(faux):
    r = faux.post("/predict", files={"fichier": ("gros.jpg", b"0" * (10 * 1024 * 1024 + 1), "image/jpeg")})
    assert r.status_code == 413


def test_sans_modele_donne_503(monkeypatch):
    monkeypatch.setitem(principal.etat, "predicteur", None)
    monkeypatch.setitem(principal.etat, "erreur", "Modèles indisponibles : test")
    client = TestClient(app)
    r = client.post("/predict", files={"fichier": ("f.jpg", photo_test(), "image/jpeg")})
    assert r.status_code == 503 and "Modèles indisponibles" in r.json()["detail"]
    assert client.get("/health").json()["statut"] == "degrade"


# ---------------------------------------------------------------- rechargement administrateur
def test_reload_sans_jeton_configure_donne_503(monkeypatch, faux):
    monkeypatch.delenv("API_ADMIN_TOKEN")
    assert faux.post("/admin/reload").status_code == 503


def test_reload_mauvais_jeton_donne_403(faux):
    assert faux.post("/admin/reload", headers={"X-Admin-Token": "faux"}).status_code == 403
    assert faux.post("/admin/reload").status_code == 403


def test_reload_avec_jeton_remplace_le_predicteur(monkeypatch, faux):
    nouveau = FauxPredicteur()
    monkeypatch.setattr(principal, "construire_predicteur", lambda: (nouveau, None))
    r = faux.post("/admin/reload", headers={"X-Admin-Token": "jeton-de-test"})
    assert r.status_code == 200
    assert principal.etat["predicteur"] is nouveau


def test_reload_echec_garde_l_ancien_modele(monkeypatch, faux):
    ancien = principal.etat["predicteur"]
    monkeypatch.setattr(principal, "construire_predicteur", lambda: (None, "registre injoignable"))
    r = faux.post("/admin/reload", headers={"X-Admin-Token": "jeton-de-test"})
    assert r.status_code == 503
    assert principal.etat["predicteur"] is ancien


# ---------------------------------------------------------------- intégration (vrais modèles)
def _modeles_disponibles() -> bool:
    from pathlib import Path
    return (Path(__file__).resolve().parents[1] / "models" / "yolo_best.pt").exists()


besoin_modeles = pytest.mark.skipif(not _modeles_disponibles(), reason="models/yolo_best.pt absent")


@pytest.fixture(scope="module")
def reel():
    with TestClient(app) as c:          # "with" : chargement réel des modèles au démarrage
        yield c


@besoin_modeles
def test_integration_health_et_predict(reel):
    d = reel.get("/health").json()
    if not d["modele_charge"]:
        pytest.skip(f"modèles non chargés : {d['erreur']}")
    assert {m["role"] for m in d["modeles"]} == {"detecteur", "classifieur"}
    r = reel.post("/predict", files={"fichier": ("feuille.jpg", photo_test(), "image/jpeg")})
    assert r.status_code == 200
    c = r.json()
    assert c["classification"]["classe"] in CLASSES + ["incertain"]
    assert abs(sum(c["classification"]["probabilites"].values()) - 1.0) < 1e-2
    assert Image.open(io.BytesIO(base64.b64decode(c["heatmap"]))).size == (224, 224)


@pytest.mark.perf
@besoin_modeles
def test_latence_p95_sous_le_budget(reel):
    if os.getenv("RUN_PERF") != "1":
        pytest.skip("test de performance : lancer avec RUN_PERF=1")
    budget = float(os.getenv("PERF_P95_MS", "1500"))
    photo = photo_test()
    reel.post("/predict", files={"fichier": ("f.jpg", photo, "image/jpeg")})      # préchauffage
    mesures = []
    for _ in range(20):
        debut = time.perf_counter()
        assert reel.post("/predict", files={"fichier": ("f.jpg", photo, "image/jpeg")}).status_code == 200
        mesures.append((time.perf_counter() - debut) * 1000)
    p95 = float(np.percentile(mesures, 95))
    assert p95 <= budget, f"p95 {p95:.0f} ms > budget {budget:.0f} ms"
