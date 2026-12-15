"""Tests des triggers, du service et des routes d'administration (lancement : pytest tests/test_triggers.py).

Bus synchrone, embedder « hachage », faux LLM : aucun réseau ni clé API.
"""
import json
import os
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import admin_routes, rag_routes
from src.rag.chargeur import Document
from src.rag.decoupage import decouper_documents
from src.rag.embeddings import EmbedderHachage
from src.rag.index import Index
from src.rag.pipeline import AssistantRAG
from src.triggers.bus import BusEvenements
from src.triggers.service import ServiceTriggers
from src.triggers.surveiller import Surveillant
from test_rag import DOCS, FauxLLM

QUESTION = "Comment reconnaître les taches circulaires de l'œil de paon sur les feuilles ?"
TEXTE_CIGALE = ("La cochenille noire de l'olivier, Saissetia oleae, est un insecte piqueur qui affaiblit l'arbre. "
                "Elle produit du miellat sur lequel se développe la fumagine, un dépôt noir sur les feuilles. ") * 4


# =====================================================================
# Bus
# =====================================================================
def test_bus_conditions_erreurs_isolees_et_journal(tmp_path):
    bus = BusEvenements(asynchrone=False, journal=tmp_path / "j.jsonl")
    vus = []
    bus.abonner("reponse_generee", "toujours", lambda e: vus.append(("toujours", e.donnees["refuse"])))
    bus.abonner("reponse_generee", "si_refus", lambda e: vus.append(("refus", 1)), condition={"refuse": True})
    bus.abonner("reponse_generee", "plante", lambda e: 1 / 0)

    ex = bus.emettre("reponse_generee", refuse=False)
    assert [x.statut for x in ex] == ["ok", "ignore", "erreur"]
    assert "ZeroDivisionError" in ex[2].erreur
    bus.emettre("reponse_generee", refuse=True)
    assert vus == [("toujours", False), ("toujours", True), ("refus", 1)]

    lignes = [json.loads(l) for l in (tmp_path / "j.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(l["nature"] == "evenement" for l in lignes) == 2
    assert {l["declencheur"] for l in lignes if l["nature"] == "execution"} == {"toujours", "si_refus", "plante"}
    assert bus.historique(1)[0]["declencheur"] in ("toujours", "si_refus", "plante")


def test_bus_condition_liste_et_desactivation():
    bus = BusEvenements(asynchrone=False)
    bus.abonner("document_ajoute", "pdf_md", lambda e: "ok", condition={"extension": [".pdf", ".md"]})
    assert bus.emettre("document_ajoute", extension=".md")[0].statut == "ok"
    assert bus.emettre("document_ajoute", extension=".txt")[0].statut == "ignore"
    bus.activer("pdf_md", False)
    assert bus.emettre("document_ajoute", extension=".md") == []


def test_bus_asynchrone():
    bus = BusEvenements(asynchrone=True)
    bus.abonner("question_recue", "lent", lambda e: time.sleep(0.05) or "fini")
    futures = bus.emettre("question_recue", question="x")
    assert futures[0].result(timeout=2).resultat == "fini"
    assert bus.emettre("question_recue", attendre=True, question="y")[0].statut == "ok"
    bus.fermer()


def test_bus_refuse_un_evenement_inconnu():
    with pytest.raises(ValueError):
        BusEvenements(asynchrone=False).abonner("evenement_imaginaire", "x", lambda e: None)


# =====================================================================
# Service complet (registre + bus + actions)
# =====================================================================
def _config(tmp_path):
    return {
        "sources": str(tmp_path / "sources.yaml"), "docs_dir": str(tmp_path / "docs"),
        "index_dir": str(tmp_path / "index"), "decoupage": {"taille": 400, "chevauchement": 60},
        "embeddings": {"fournisseur": "hachage"},
        "recherche": {"top_k": 3, "max_par_document": 2, "score_min": {"hachage": 0.28}},
        "llm": {"fournisseur": "groq"}, "prompts": {"dossier": str(tmp_path / "prompts"), "systeme": "systeme_rag"},
    }


def _triggers(tmp_path, **eval_params):
    return {
        "asynchrone": False, "journal": str(tmp_path / "logs" / "evenements.jsonl"),
        "declencheurs": [
            {"nom": "indexer", "evenement": "document_ajoute", "action": "reindexer_document"},
            {"nom": "desindexer", "evenement": "document_supprime", "action": "retirer_document"},
            {"nom": "evaluer", "evenement": "prompt_version_creee", "action": "evaluer_prompt",
             "parametres": {"contient": ["UNIQUEMENT", "<sources>"], "jeu": str(tmp_path / "jeu.yaml"), **eval_params}},
            {"nom": "archiver", "evenement": "question_recue", "action": "enregistrer_question",
             "parametres": {"fichier": str(tmp_path / "logs" / "questions.jsonl"), "champs": ["question", "langue"]}},
            {"nom": "metriques", "evenement": "reponse_generee", "action": "metriques_prompt",
             "parametres": {"fichier": str(tmp_path / "logs" / "metriques.json")}},
            {"nom": "lacunes", "evenement": "reponse_generee", "action": "signaler_lacune", "si": {"refuse": True},
             "parametres": {"fichier": str(tmp_path / "logs" / "lacunes.jsonl")}},
        ],
    }


@pytest.fixture()
def service(tmp_path):
    s = ServiceTriggers(_config(tmp_path), _triggers(tmp_path), asynchrone=False)
    embedder = EmbedderHachage()
    index = Index.construire(decouper_documents(DOCS, 400, 60), embedder)
    s.assistant = AssistantRAG(index, embedder, s.config, FauxLLM(), s.registre)
    (tmp_path / "docs").mkdir()
    yield s
    s.fermer()


def test_le_service_initialise_le_prompt_systeme(service):
    v = service.registre.obtenir("systeme_rag")
    assert v.version == 1 and "{langue}" in v.contenu


def test_document_ajoute_indexation_incrementale_a_chaud(service, tmp_path):
    avant = len(service.assistant.index)
    chemin = tmp_path / "docs" / "cochenille.md"
    chemin.write_text(TEXTE_CIGALE, encoding="utf-8")
    ex = service.bus.emettre("document_ajoute", chemin=str(chemin), document_id="cochenille", extension=".md")
    assert ex[0].statut == "ok" and ex[0].resultat["indexe"] is True
    assert len(service.assistant.index) > avant
    assert "cochenille" in service.assistant.index.documents()
    assert (tmp_path / "index" / "passages.json").exists()                 # index sauvegardé sur disque
    rep = service.assistant.repondre("Comment reconnaître la fumagine et la cochenille noire Saissetia ?")
    assert any("cochenille" in s.titre for s in rep.sources)

    # réindexer le même document ne le duplique pas
    n = len(service.assistant.index)
    service.bus.emettre("document_ajoute", chemin=str(chemin), document_id="cochenille", extension=".md")
    assert len(service.assistant.index) == n

    ex = service.bus.emettre("document_supprime", document_id="cochenille")
    assert ex[0].resultat["retire"] is True and "cochenille" not in service.assistant.index.documents()


def test_document_trop_court_non_indexe(service, tmp_path):
    chemin = tmp_path / "docs" / "vide.txt"
    chemin.write_text("trop court", encoding="utf-8")
    ex = service.bus.emettre("document_ajoute", chemin=str(chemin), document_id="vide", extension=".txt")
    assert ex[0].resultat["indexe"] is False


def test_premier_document_sans_index_reconstruit_tout(tmp_path):
    s = ServiceTriggers(_config(tmp_path), _triggers(tmp_path), asynchrone=False)
    (tmp_path / "docs").mkdir()
    chemin = tmp_path / "docs" / "cochenille.md"
    chemin.write_text(TEXTE_CIGALE, encoding="utf-8")
    ex = s.bus.emettre("document_ajoute", chemin=str(chemin), document_id="cochenille", extension=".md")
    assert ex[0].resultat["mode"] == "complet" and s.assistant is not None
    assert s.assistant.registre is s.registre
    s.fermer()


def test_nouvelle_version_de_prompt_evaluee_automatiquement(service):
    ok = service.registre.obtenir("systeme_rag").contenu.replace("150 mots", "100 mots")
    service.registre.creer_version("systeme_rag", ok, "maram", "Plus court")
    ev = service.registre.obtenir("systeme_rag", 2).evaluation
    assert ev["valide"] is True and ev["statique"] == [] and ev["llm"] is False

    # un garde-fou supprimé est détecté
    sans_garde_fou = ok.replace("UNIQUEMENT", "de préférence")
    service.registre.creer_version("systeme_rag", sans_garde_fou, "maram", "Moins strict")
    ev = service.registre.obtenir("systeme_rag", 3).evaluation
    assert ev["valide"] is False and "UNIQUEMENT" in ev["statique"][0]
    assert service.registre.obtenir("systeme_rag").version == 1               # la production n'a pas bougé


def test_evaluation_llm_et_activation_automatique(tmp_path):
    (tmp_path / "jeu.yaml").write_text(
        "questions:\n"
        f"  - question: \"{QUESTION}\"\n    attendu: reponse\n"
        "  - question: \"recette de couscous au poulet\"\n    attendu: refus\n", encoding="utf-8")
    s = ServiceTriggers(_config(tmp_path), _triggers(tmp_path, appeler_llm=True, activer_si_valide=True),
                        asynchrone=False)
    embedder = EmbedderHachage()
    s.assistant = AssistantRAG(Index.construire(decouper_documents(DOCS, 400, 60), embedder), embedder,
                               s.config, FauxLLM(), s.registre)
    contenu = s.registre.obtenir("systeme_rag").contenu.replace("150 mots", "120 mots")
    s.registre.creer_version("systeme_rag", contenu, "maram", "Plus court")
    ev = s.registre.obtenir("systeme_rag", 2).evaluation
    assert ev["llm"] is True and ev["score"] == 1.0 and ev["valide"] is True
    assert s.registre.obtenir("systeme_rag").version == 2                    # activée automatiquement
    assert "120 mots" in s.assistant.llm.appels[0][0]                        # la version testée a bien servi
    s.fermer()


def test_evaluation_llm_detecte_une_reponse_non_conforme(tmp_path):
    (tmp_path / "jeu.yaml").write_text(f"questions:\n  - question: \"{QUESTION}\"\n", encoding="utf-8")
    s = ServiceTriggers(_config(tmp_path), _triggers(tmp_path, appeler_llm=True, activer_si_valide=True),
                        asynchrone=False)

    class LLMBavard(FauxLLM):
        def generer(self, systeme, utilisateur):
            return "Pulvérisez 3 kg/ha de cuivre."                            # pas de source + une dose

    embedder = EmbedderHachage()
    s.assistant = AssistantRAG(Index.construire(decouper_documents(DOCS, 400, 60), embedder), embedder,
                               s.config, LLMBavard(), s.registre)
    s.registre.creer_version("systeme_rag", s.registre.obtenir("systeme_rag").contenu + "\n8. Sois bref.",
                             "maram", "test")
    ev = s.registre.obtenir("systeme_rag", 2).evaluation
    assert ev["valide"] is False and ev["score"] == 0.0
    assert set(ev["questions"][0]["problemes"]) == {"aucune source citée", "contient une dose / concentration"}
    assert s.registre.obtenir("systeme_rag").version == 1
    s.fermer()


# =====================================================================
# Surveillance des dossiers
# =====================================================================
def test_surveillance_detecte_ajout_suppression_et_nouveau_prompt(service, tmp_path):
    surv = Surveillant(service, intervalle=60, stabilite=0)
    chemin = tmp_path / "docs" / "cochenille.md"
    chemin.write_text(TEXTE_CIGALE, encoding="utf-8")
    assert [e for e, _ in surv.verifier()] == ["document_ajoute"]
    assert "cochenille" in service.assistant.index.documents()
    assert surv.verifier() == []                                             # rien de neuf

    chemin.unlink()
    assert [e for e, _ in surv.verifier()] == ["document_supprime"]
    assert "cochenille" not in service.assistant.index.documents()

    # nouvelle version déposée à la main (ex. après un git pull)
    dossier = service.registre.dossier / "systeme_rag"
    v1 = (dossier / "v1.yaml").read_text(encoding="utf-8")
    (dossier / "v2.yaml").write_text(v1.replace("version: 1", "version: 2").replace("150 mots", "90 mots"),
                                     encoding="utf-8")
    assert surv.verifier() == [("prompt_version_creee",
                                {"nom": "systeme_rag", "version": 2, "source": "surveillance", "activee": False})]
    assert service.registre.obtenir("systeme_rag", 2).evaluation["valide"] is True


def test_surveillance_ignore_les_changements_faits_par_l_api(service):
    service.surveillant = Surveillant(service, intervalle=60, stabilite=0)
    contenu = service.registre.obtenir("systeme_rag").contenu.replace("150 mots", "100 mots")
    service.registre.creer_version("systeme_rag", contenu, "maram", "Plus court", activer=True)
    assert service.surveillant.verifier() == []
    service.surveillant = None


# =====================================================================
# API : /ask émet les événements, routes d'administration
# =====================================================================
@pytest.fixture()
def client(service, monkeypatch):
    app = FastAPI()
    app.include_router(rag_routes.router)
    app.include_router(admin_routes.router)
    ancien = dict(rag_routes.etat_rag)
    rag_routes.etat_rag.update(assistant=service.assistant, erreur=None, service=service)
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    yield TestClient(app)
    rag_routes.etat_rag.clear()
    rag_routes.etat_rag.update(ancien)


def test_ask_declenche_archivage_metriques_et_lacunes(client, tmp_path):
    d = client.post("/ask", json={"question": QUESTION}).json()
    assert d["refuse"] is False and d["prompt_version"] == 1
    client.post("/ask", json={"question": "recette de couscous au poulet"})

    questions = (tmp_path / "logs" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(questions) == 2 and json.loads(questions[0])["question"] == QUESTION
    lacunes = (tmp_path / "logs" / "lacunes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lacunes) == 1 and "couscous" in lacunes[0]

    m = client.get("/prompts/systeme_rag/metriques").json()
    assert m["v1"]["reponses"] == 2 and m["v1"]["refus"] == 1 and m["v1"]["taux_refus"] == 0.5


def test_ask_avec_historique(client, service):
    r = client.post("/ask", json={"question": QUESTION, "historique": [
        {"role": "user", "contenu": "Bonjour"}, {"role": "assistant", "contenu": "Bonjour, je vous écoute."}]})
    assert r.status_code == 200
    assert "<historique>" in service.assistant.llm.appels[-1][1]            # FauxLLM : historique replié
    assert client.post("/ask", json={"question": QUESTION, "historique": [{"role": "system", "contenu": "x"}]}
                       ).status_code == 422


def test_routes_prompts_creation_diff_activation_rollback(client):
    v1 = client.get("/prompts/systeme_rag/versions/1").json()
    nouveau = v1["contenu"].replace("150 mots", "100 mots")
    r = client.post("/prompts/systeme_rag/versions", json={"contenu": nouveau, "auteur": "maram", "message": "Plus court"})
    assert r.status_code == 201 and r.json()["version"] == 2 and r.json()["active"] is False
    assert r.json()["parent"] == 1
    assert client.get("/prompts/systeme_rag/versions/2").json()["evaluation"]["valide"] is True

    diff = client.get("/prompts/systeme_rag/diff", params={"a": 1, "b": 2}).json()["diff"]
    assert "-6. Réponds de façon claire et courte (150 mots" in diff and "+6." in diff

    assert client.post("/prompts/systeme_rag/activer/2").json()["active"] is True
    assert client.post("/ask", json={"question": QUESTION}).json()["prompt_version"] == 2
    client.post("/prompts/systeme_rag/activer/1")                                    # rollback
    assert client.get("/prompts/systeme_rag").json()["version_active"] == 1
    assert [v["version"] for v in client.get("/prompts/systeme_rag/versions").json()] == [2, 1]


def test_routes_prompts_erreurs(client):
    assert client.get("/prompts/inconnu").status_code == 404
    assert client.get("/prompts/systeme_rag/versions/42").status_code == 404
    r = client.post("/prompts/systeme_rag/versions",
                    json={"contenu": "Prompt sans la variable obligatoire.", "auteur": "x", "message": "test"})
    assert r.status_code == 422 and "langue" in r.json()["detail"]


def test_routes_admin_protegees_par_jeton(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    assert client.post("/prompts/systeme_rag/activer/1").status_code == 401
    assert client.post("/prompts/systeme_rag/activer/1", headers={"X-Admin-Token": "faux"}).status_code == 401
    assert client.post("/prompts/systeme_rag/activer/1", headers={"X-Admin-Token": "secret"}).status_code == 200
    assert client.get("/prompts").status_code == 200                                 # lecture libre


def test_routes_documents_upload_liste_suppression(client, service, tmp_path):
    r = client.post("/documents", files={"fichier": ("Fiche Cochenille.md", TEXTE_CIGALE.encode(), "text/markdown")},
                    data={"titre": "Fiche cochenille noire", "langue": "fr"})
    assert r.status_code == 202 and r.json()["document_id"] == "fiche_cochenille"
    assert "fiche_cochenille" in service.assistant.index.documents()               # bus synchrone en test
    titres = {p.titre for p in service.assistant.index.passages}
    assert "Fiche cochenille noire" in titres                                     # métadonnées prises en compte

    docs = {d["document_id"]: d for d in client.get("/documents").json()}
    assert docs["fiche_cochenille"]["indexe"] is True and docs["fiche_cochenille"]["passages"] > 0

    assert client.delete("/documents/fiche_cochenille").status_code == 200
    assert "fiche_cochenille" not in service.assistant.index.documents()
    assert client.delete("/documents/fiche_cochenille").status_code == 404
    assert not list((tmp_path / "docs").iterdir())                                 # fichier + .meta.yaml supprimés


def test_routes_documents_validation(client):
    assert client.post("/documents", files={"fichier": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 415
    assert client.post("/documents", files={"fichier": ("faux.pdf", b"pas un pdf", "application/pdf")}).status_code == 400
    assert client.delete("/documents/..%2F..%2Fetc").status_code in (404, 422)


def test_routes_triggers(client):
    noms = {t["nom"] for t in client.get("/triggers").json()}
    assert {"indexer", "evaluer", "archiver", "lacunes"} <= noms
    client.post("/ask", json={"question": QUESTION})
    ex = client.get("/triggers/executions").json()
    assert ex and {"declencheur", "statut", "duree_ms"} <= set(ex[0])
    assert client.post("/triggers/archiver/desactiver").json() == {"nom": "archiver", "actif": False}
    assert client.post("/triggers/inexistant/activer").status_code == 404
