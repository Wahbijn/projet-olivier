"""Découpage unique : aucune fuite entre détecteur (YOLO) et classifieurs.

Les tests utilisent les fichiers produits par le pipeline (manifest, annotations YOLO, crops) ;
ils sont ignorés proprement si ces fichiers n'existent pas encore (ex. CI sans données)."""
from pathlib import Path

import pandas as pd
import pytest

from src.utils import RACINE, charger_config

MANIFESTE = RACINE / charger_config()["donnees"]["manifeste"]
ANNOTATIONS = RACINE / "data" / "processed" / "yolo" / "annotations.csv"
CROPS = RACINE / charger_config()["donnees"]["crops"] / "manifest.csv"

needs_manifest = pytest.mark.skipif(not MANIFESTE.exists(), reason="manifest absent (dvc repro detection_dataset)")


@pytest.fixture(scope="module")
def manifeste():
    return pd.read_csv(MANIFESTE)


@needs_manifest
def test_un_seul_split_par_groupe(manifeste):
    """Toutes les images d'une même feuille (groupe) sont dans UN seul split."""
    par_groupe = manifeste.groupby("groupe")["split"].nunique()
    assert (par_groupe == 1).all()


@needs_manifest
def test_seulement_uguz_et_trois_splits(manifeste):
    assert set(manifeste["source"]) == {"dataset"}
    assert set(manifeste["split"]) == {"train", "val", "test"}
    assert set(manifeste["classe"]) <= set(charger_config()["classes"])


@needs_manifest
def test_zeytin_retire_du_projet():
    assert "zeytin" not in str(charger_config()).lower()


@needs_manifest
@pytest.mark.skipif(not ANNOTATIONS.exists(), reason="annotations YOLO absentes (dvc repro annotation)")
def test_yolo_et_classifieur_partagent_le_meme_split(manifeste):
    """Le split de chaque image côté YOLO est exactement celui du manifest partagé."""
    ann = pd.read_csv(ANNOTATIONS)
    fusion = ann.merge(manifeste, left_on="chemin_original", right_on="chemin", suffixes=("_yolo", ""))
    assert len(fusion) == len(ann), "image YOLO absente du manifest"
    assert (fusion["split_yolo"] == fusion["split"]).all()


@needs_manifest
@pytest.mark.skipif(not ANNOTATIONS.exists(), reason="annotations YOLO absentes (dvc repro annotation)")
def test_aucune_feuille_du_train_yolo_dans_le_test_classifieur(manifeste):
    """Fuite : une feuille vue par le détecteur à l'entraînement ne doit pas être dans le test."""
    ann = pd.read_csv(ANNOTATIONS)
    groupes_yolo_train = set(manifeste.loc[manifeste["chemin"].isin(
        ann.loc[ann["split"] == "train", "chemin_original"]), "groupe"])
    groupes_test = set(manifeste.loc[manifeste["split"] == "test", "groupe"])
    assert not (groupes_yolo_train & groupes_test)


@needs_manifest
@pytest.mark.skipif(not CROPS.exists(), reason="crops absents (dvc repro recadrage)")
def test_crops_alignes_sur_le_manifest(manifeste):
    """Le manifest des crops garde l'ordre et le split du manifest : images_224.npy lui est aligné."""
    crops = pd.read_csv(CROPS)
    assert len(crops) <= len(manifeste)                       # égalité sauf smoke test (debug.max_images)
    fusion = crops.merge(manifeste, left_on="chemin_source", right_on="chemin", suffixes=("", "_m"))
    assert (fusion["split"] == fusion["split_m"]).all()
