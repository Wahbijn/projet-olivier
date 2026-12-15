"""Chemins d'échec des flows Prefect : un dvc en échec fait échouer le flow sans promotion ;
une image corrompue est rejetée et journalisée ; le mode dry-run est explicite."""
import json
import subprocess

import pytest
from mlflow.exceptions import MlflowException
from PIL import Image
from prefect import flow

from flows import entrainement_flow as ef
from flows import ingestion_flow as ing
from flows import monitoring_flow as mf
from src.models import promote


# ---------------------------------------------------------------- entraînement : dvc en échec
def test_dvc_en_echec_fait_echouer_le_flow_sans_promotion(monkeypatch):
    def faux_dvc(*args):
        if args[0] == "status":
            return subprocess.CompletedProcess(args, 0, json.dumps({"entrainement": {}}), "")
        return subprocess.CompletedProcess(args, 1, "", "erreur de reproduction")

    promotions = []
    monkeypatch.setattr(ef, "_dvc", faux_dvc)
    monkeypatch.setattr(promote, "promouvoir", lambda modele, *a, **k: promotions.append(modele))

    with pytest.raises(RuntimeError, match="a échoué"):
        ef.entrainement_flow(declencheur="test")
    assert promotions == []


def test_promouvoir_challengers_ignore_seulement_l_absence_de_challenger(monkeypatch):
    def promouvoir(modele, *a, **k):
        if modele == "olive-classifier":
            raise promote.AucunChallenger(f"{modele} : aucun alias challenger")
        return {"action": "conserve"}

    monkeypatch.setattr(promote, "promouvoir", promouvoir)
    resultat = ef.promouvoir_challengers.fn()
    assert resultat["olive-classifier"].startswith("ignoré")
    assert "conserve" in resultat["olive-detector"]


def test_promouvoir_challengers_laisse_remonter_une_autre_erreur(monkeypatch):
    def promouvoir(modele, *a, **k):
        raise RuntimeError("registre injoignable")

    monkeypatch.setattr(promote, "promouvoir", promouvoir)
    with pytest.raises(RuntimeError, match="registre injoignable"):
        ef.promouvoir_challengers.fn()


# ---------------------------------------------------------------- ingestion : image corrompue
def test_verifier_image_distingue_image_valide_et_corrompue(tmp_path):
    valide = tmp_path / "ok.png"
    Image.new("RGB", (8, 8)).save(valide)
    casse = tmp_path / "casse.jpg"
    casse.write_bytes(b"ceci n'est pas une image")

    assert ing.verifier_image(valide) is None
    motif = ing.verifier_image(casse)
    assert motif is not None and motif.startswith("format non reconnu")


def test_image_corrompue_est_rejetee_et_motivee(tmp_path, monkeypatch):
    brut = tmp_path / "data" / "raw" / "classe"
    brut.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(brut / "ok.png")
    (brut / "casse.jpg").write_bytes(b"pas une image")
    monkeypatch.setattr(ing, "RACINE_PROJET", tmp_path)
    monkeypatch.setattr(ing, "MANIFESTE", tmp_path / "absent.csv")
    monkeypatch.setattr(ing, "RAPPORT", tmp_path / "rapport" / "ingestion.json")
    monkeypatch.setattr(ing, "empreinte_donnees", lambda: "abc123")

    class RegistreAbsent:
        def __init__(self, *a, **k):
            pass

        def get_model_version_by_alias(self, *a, **k):
            raise MlflowException("registre absent")

    monkeypatch.setattr("mlflow.tracking.MlflowClient", RegistreAbsent)

    rapport = ing.ingestion_flow()

    assert rapport["images_brutes"] == 2
    assert list(rapport["images_rejetees"]) == [str((brut / "casse.jpg").relative_to(tmp_path))]
    assert rapport["coherente"] is None
    ecrit = json.loads((tmp_path / "rapport" / "ingestion.json").read_text(encoding="utf-8"))
    assert ecrit["images_rejetees"] == rapport["images_rejetees"]


def test_empreinte_erreur_inattendue_fait_echouer_la_tache(monkeypatch):
    monkeypatch.setattr(ing, "empreinte_donnees", lambda: "abc123")

    class Casse:
        def __init__(self, *a, **k):
            raise RuntimeError("bug inattendu")

    monkeypatch.setattr("mlflow.tracking.MlflowClient", Casse)
    with pytest.raises(RuntimeError, match="bug inattendu"):
        ing.empreinte.fn()


# ---------------------------------------------------------------- suivi : mode du réentraînement
@flow
def _declencher(rapport, reentrainement_reel):
    return mf.declencher_entrainement(rapport, reentrainement_reel)


class _RunFactice:
    id = "run-test"


def test_mode_dry_run_par_defaut(monkeypatch):
    appels = []

    def faux_deploiement(**kwargs):
        appels.append(kwargs)
        return _RunFactice()

    monkeypatch.setattr("prefect.deployments.run_deployment", faux_deploiement)
    resultat = _declencher({"derive": True}, False)
    assert appels[0]["parameters"]["dry_run"] is True
    assert "dry-run" in resultat


def test_mode_reel_desactive_le_dry_run(monkeypatch):
    appels = []
    monkeypatch.setattr("prefect.deployments.run_deployment",
                        lambda **kwargs: appels.append(kwargs) or _RunFactice())
    resultat = _declencher({"derive": True}, True)
    assert appels[0]["parameters"]["dry_run"] is False
    assert "réel" in resultat


def test_serveur_prefect_absent_est_signale_sans_echec(monkeypatch):
    def serveur_absent(**kwargs):
        raise ConnectionError("serveur Prefect absent")

    monkeypatch.setattr("prefect.deployments.run_deployment", serveur_absent)
    resultat = _declencher({"derive": True}, False)
    assert resultat.startswith("non_declenche") and "serveur Prefect absent" in resultat


def test_lecture_du_journal_en_echec_fait_echouer_le_flow(monkeypatch):
    def journal_illisible(**kwargs):
        raise OSError("journal illisible")

    monkeypatch.setattr(mf.journal, "lire_predictions", journal_illisible)
    monkeypatch.setattr(mf.charger, "retries", 0)
    with pytest.raises(OSError, match="journal illisible"):
        mf.monitoring_flow()
