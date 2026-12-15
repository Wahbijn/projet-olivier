"""Promotion et retour arrière du registre MLflow, avec un client MLflow simulé (aucun serveur requis)."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlflow
import pytest

from src.models import promote, rollback
from src.models.registre import ALIAS_CHALLENGER, ALIAS_CHAMPION, NOM_CLASSIFIEUR, TAG_PRECEDENT


def version(numero, score=None, tags=None):
    """Version factice : nom, numéro, run et tags comme dans ModelVersion."""
    return SimpleNamespace(name=NOM_CLASSIFIEUR, version=str(numero), run_id=f"run{numero}",
                           tags=tags or {}, _score=score)


def client_simule(challenger, champion=None, scores=None):
    """Client MLflow factice : alias résolus, métriques lues sur le run de chaque version."""
    client = MagicMock()
    alias = {ALIAS_CHALLENGER: challenger, ALIAS_CHAMPION: champion}

    def par_alias(nom, a):
        if alias.get(a) is None:
            raise mlflow.exceptions.MlflowException("alias absent")
        return alias[a]

    client.get_model_version_by_alias.side_effect = par_alias
    scores = scores or {}

    def run(run_id):
        cle = run_id.replace("run", "")
        valeur = scores.get(cle)
        return SimpleNamespace(data=SimpleNamespace(metrics={} if valeur is None else {"robustesse_f1": valeur}))

    client.get_run.side_effect = run
    return client


def test_decider_sans_champion_promeut():
    promue, raison = promote.decider(0.90, None, 0.005)
    assert promue and "aucun champion" in raison


def test_decider_marge_exacte_promeut():
    promue, _ = promote.decider(0.955, 0.950, 0.005)
    assert promue


def test_decider_en_dessous_de_la_marge_conserve():
    promue, raison = promote.decider(0.952, 0.950, 0.005)
    assert not promue and "marge" in raison


def test_decider_sans_metrique_ne_promeut_jamais():
    promue, _ = promote.decider(None, 0.9, 0.0)
    assert not promue


def test_promouvoir_remplace_le_champion_et_memorise_le_precedent(tmp_path):
    client = client_simule(version(2), version(1), scores={"2": 0.96, "1": 0.90})
    decision = promote.promouvoir(NOM_CLASSIFIEUR, marge=0.005, client=client, rapport=tmp_path / "d.json")

    assert decision["action"] == "promotion"
    client.set_model_version_tag.assert_called_with(NOM_CLASSIFIEUR, "2", TAG_PRECEDENT, "1")
    client.set_registered_model_alias.assert_called_with(NOM_CLASSIFIEUR, ALIAS_CHAMPION, "2")
    client.delete_registered_model_alias.assert_called_with(NOM_CLASSIFIEUR, ALIAS_CHALLENGER)
    historique = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
    assert historique[-1]["champion_actuel"] == "2"


def test_promouvoir_conserve_le_champion_si_le_challenger_est_moins_bon(tmp_path):
    client = client_simule(version(2), version(1), scores={"2": 0.91, "1": 0.95})
    decision = promote.promouvoir(NOM_CLASSIFIEUR, marge=0.005, client=client, rapport=tmp_path / "d.json")

    assert decision["action"] == "conserve"
    client.set_registered_model_alias.assert_not_called()


def test_promouvoir_sans_challenger_s_arrete(tmp_path):
    client = client_simule(None, version(1))
    with pytest.raises(SystemExit):
        promote.promouvoir(NOM_CLASSIFIEUR, marge=0.0, client=client, rapport=tmp_path / "d.json")


def test_revenir_remet_le_champion_precedent(tmp_path):
    client = client_simule(None, version(2, tags={TAG_PRECEDENT: "1"}))
    decision = rollback.revenir(NOM_CLASSIFIEUR, client=client, rapport=tmp_path / "d.json")

    client.set_registered_model_alias.assert_called_with(NOM_CLASSIFIEUR, ALIAS_CHAMPION, "1")
    assert decision["champion_actuel"] == "1" and decision["champion_retire"] == "2"


def test_revenir_sans_precedent_s_arrete(tmp_path):
    client = client_simule(None, version(1))
    with pytest.raises(SystemExit):
        rollback.revenir(NOM_CLASSIFIEUR, client=client, rapport=tmp_path / "d.json")
