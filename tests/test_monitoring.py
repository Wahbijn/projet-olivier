"""Tests du suivi en production : journal JSONL (rotation), dérive (KS), métriques."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.monitoring import drift, journal, metriques


def resultat_fictif(classe="healthy", confiance=0.95, incertain=False, accord=True, fallback=False):
    return {
        "detection": {"box": [1, 2, 30, 40], "image_size": [100, 100], "yolo_class": classe,
                      "yolo_confidence": 0.9, "fallback": fallback},
        "crop": "",
        "classification": {"classe": "incertain" if incertain else classe, "classe_predite": classe,
                           "confiance": confiance, "incertain": incertain,
                           "probabilites": {classe: confiance}, "seuil": 0.8},
        "heatmap": None,
        "coherence": {"accord": accord, "yolo_class": classe, "classifieur_class": classe},
        "versions": {"detecteur": {"version": "1"}, "classifieur": {"version": "2"}},
        "timings": {"detection_ms": 10.0, "classification_ms": 20.0, "total_ms": 30.0},
    }


# ---------------------------------------------------------------- journal
def test_journal_ecrit_une_ligne_jsonl_sans_image(tmp_path: Path):
    ligne = journal.enregistrer_prediction(resultat_fictif(), 1234,
                                           {"luminosite": 120.5, "contraste": 40.0, "nettete": 300.0},
                                           dossier=tmp_path)
    lues = journal.lire_predictions(dossier=tmp_path)
    assert lues == [ligne]
    assert lues[0]["classe"] == "healthy" and lues[0]["taille_octets"] == 1234
    assert "crop" not in lues[0] and "heatmap" not in lues[0]


def test_rotation_garde_le_nombre_de_fichiers(tmp_path: Path):
    for _ in range(40):
        journal.ecrire("predictions.jsonl", {"x": "y" * 200}, dossier=tmp_path, max_octets=1000, nb_fichiers=2)
    assert (tmp_path / "predictions.jsonl").exists()
    assert (tmp_path / "predictions.jsonl.1").exists()
    assert (tmp_path / "predictions.jsonl.2").exists()
    assert not (tmp_path / "predictions.jsonl.3").exists()


def test_lire_predictions_sans_journal_renvoie_vide(tmp_path: Path):
    assert journal.lire_predictions(dossier=tmp_path) == []


# ---------------------------------------------------------------- dérive
def _donnees(rng, n, decalage=0.0):
    return pd.DataFrame({
        "confiance": np.clip(rng.beta(8, 2, n) - decalage, 0, 1),
        "luminosite": rng.normal(120 - 60 * decalage, 15, n),
        "contraste": rng.normal(60 - 30 * decalage, 5, n),
        "nettete": rng.normal(100 - 80 * decalage, 10, n),
        "yolo_confidence": np.clip(rng.beta(9, 1.5, n), 0, 1),
    })


def test_pas_de_derive_sur_la_meme_distribution():
    rng = np.random.default_rng(0)
    r = drift.analyser(_donnees(rng, 400), _donnees(rng, 400), alpha=0.01)
    assert r["part_derive"] == 0.0


def test_derive_detectee_quand_la_luminosite_baisse():
    rng = np.random.default_rng(0)
    r = drift.analyser(_donnees(rng, 400), _donnees(rng, 400, decalage=0.5), alpha=0.01)
    assert r["variables"]["luminosite"]["derive"] is True
    assert r["part_derive"] >= 1 / 3


def test_analyser_gere_un_echantillon_trop_petit():
    rng = np.random.default_rng(0)
    r = drift.analyser(_donnees(rng, 400), _donnees(rng, 1), alpha=0.01)
    assert r["part_derive"] == 0.0
    assert r["variables"]["confiance"]["ks"] is None


def _photo_texturee(rng):
    from PIL import Image
    return Image.fromarray(rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8))


def test_la_nettete_chute_avec_le_flou_et_le_bruit():
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(0)
    net = _photo_texturee(rng)
    flou = net.filter(ImageFilter.GaussianBlur(radius=2))
    assert drift.nettete(flou) < drift.nettete(net) / 10
    lisse = Image.fromarray(np.full((128, 128, 3), 128, dtype=np.uint8))
    assert drift.contraste(lisse) == pytest.approx(0.0, abs=1e-6)
    assert drift.contraste(net) > 40


def test_la_derive_est_detectee_sur_la_nettete_seule():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"confiance": rng.beta(8, 2, 300), "luminosite": rng.normal(180, 14, 300),
                        "contraste": rng.normal(60, 5, 300), "nettete": rng.normal(100, 10, 300),
                        "yolo_confidence": rng.beta(9, 1.5, 300)})
    cur = ref.sample(120, replace=True, random_state=2).reset_index(drop=True)
    cur["nettete"] = cur["nettete"] * 0.05                      # flou : nettete chute de 95 %
    r = drift.analyser(ref, cur, alpha=0.01)
    assert r["variables"]["nettete"]["derive"] is True
    assert r["variables"]["luminosite"]["derive"] is False


def test_luminosite_moyenne_d_une_image_grise():
    from PIL import Image
    assert drift.luminosite(Image.new("RGB", (8, 8), (100, 100, 100))) == pytest.approx(100.0, abs=0.5)


# ---------------------------------------------------------------- métriques
def _valeur(nom: str, **etiquettes) -> float:
    from prometheus_client import REGISTRY
    v = REGISTRY.get_sample_value(nom, etiquettes or None)
    return 0.0 if v is None else v


def test_observer_incremente_les_compteurs_metier():
    avant_pred = _valeur("olive_predictions_total", classe="incertain")
    avant_incert = _valeur("olive_uncertain_total")
    avant_desacc = _valeur("olive_disagreement_total")
    metriques.observer(resultat_fictif("aculus", 0.4, incertain=True, accord=False))
    assert _valeur("olive_predictions_total", classe="incertain") == avant_pred + 1
    assert _valeur("olive_uncertain_total") == avant_incert + 1
    assert _valeur("olive_disagreement_total") == avant_desacc + 1


def test_collecteur_derive_lit_latest_json(tmp_path: Path, monkeypatch):
    fichier = tmp_path / "latest.json"
    fichier.write_text(json.dumps({"part_derive": 0.5}), encoding="utf-8")
    monkeypatch.setattr(metriques, "FICHIER_DERIVE", fichier)
    valeurs = [m.samples[0].value for m in metriques.CollecteurDerive().collect()]
    assert valeurs == [0.5]
    fichier.unlink()
    assert [m.samples[0].value for m in metriques.CollecteurDerive().collect()] == [0.0]


# ---------------------------------------------------------------- trafic simulé
def test_severite_progressive_dans_le_trafic_simule(tmp_path: Path):
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import simulate_traffic as st

    from src.utils import charger_params

    corr = charger_params()["robustesse"]["corruptions"]
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (64, 64), (80, 120, 60)).save(photo)
    debut = st.image_envoyee(photo, 0, 100, True, corr, 42)
    fin = st.image_envoyee(photo, 99, 100, True, corr, 42)
    clean = st.image_envoyee(photo, 0, 100, False, corr, 42)
    assert isinstance(debut, bytes) and debut != fin
    assert clean != debut
