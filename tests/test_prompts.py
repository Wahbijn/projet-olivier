"""Tests du registre de prompts versionnés (lancement : pytest tests/test_prompts.py)."""
import pytest

from src.prompts.registre import ErreurPrompt, RegistrePrompts, variables_du_modele
from src.rag.decoupage import decouper_documents
from src.rag.embeddings import EmbedderHachage
from src.rag.index import Index
from src.rag.pipeline import PROMPT_SYSTEME, AssistantRAG
from test_rag import CONFIG, DOCS, FauxLLM

V1 = "Tu es un assistant. Réponds UNIQUEMENT à partir des <sources>. Réponds en {langue}."
V2 = "Tu es un assistant concis. Réponds UNIQUEMENT à partir des <sources>. Réponds en {langue}."


@pytest.fixture()
def registre(tmp_path):
    notes = []
    r = RegistrePrompts(tmp_path / "prompts", notifier=lambda evt, d: notes.append((evt, d)))
    r.initialiser("systeme_rag", V1, "test", variables_requises=["langue"])
    r.notes = notes
    return r


def test_initialisation_cree_v1_active_et_est_idempotente(registre):
    info = registre.info("systeme_rag")
    assert info.version_active == 1 and info.versions == [1]
    registre.initialiser("systeme_rag", "autre contenu {langue}")      # ne change rien
    assert registre.obtenir("systeme_rag").contenu.strip() == V1
    assert registre.notes == []                                          # l'initialisation ne déclenche rien


def test_nouvelle_version_non_active_par_defaut_puis_activation(registre):
    v2 = registre.creer_version("systeme_rag", V2, "maram", "Plus concis")
    assert v2.version == 2 and v2.parent == 1 and not v2.active
    assert registre.obtenir("systeme_rag").version == 1                 # la production ne bouge pas
    registre.activer("systeme_rag", 2)
    assert registre.obtenir("systeme_rag").version == 2
    assert [e for e, _ in registre.notes] == ["prompt_version_creee", "prompt_active"]


def test_rollback(registre):
    registre.creer_version("systeme_rag", V2, "maram", "Plus concis", activer=True)
    registre.activer("systeme_rag", 1)
    assert registre.obtenir("systeme_rag").version == 1
    assert registre.notes[-1] == ("prompt_active", {"nom": "systeme_rag", "version": 1, "precedente": 2})


def test_contenu_identique_refuse(registre):
    with pytest.raises(ErreurPrompt, match="identique à la version v1"):
        registre.creer_version("systeme_rag", V1 + "\n\n", "maram", "Sans changement")


@pytest.mark.parametrize("contenu, motif", [
    ("Prompt sans variable de langue, UNIQUEMENT <sources>.", "requises absentes"),
    ("Réponds en {langue} à {utilisateur}.", "inconnues"),
    ("Accolade cassée {langue", "mal formées"),
    ("   ", "vide"),
])
def test_validation_des_variables(registre, contenu, motif):
    with pytest.raises(ErreurPrompt, match=motif):
        registre.creer_version("systeme_rag", contenu, "maram", "invalide")
    assert registre.info("systeme_rag").nb_versions == 1


def test_accolades_litterales_autorisees():
    assert variables_du_modele("Format {{json}} en {langue}") == {"langue"}


def test_diff_entre_versions(registre):
    registre.creer_version("systeme_rag", V2, "maram", "Plus concis")
    d = registre.diff("systeme_rag", 1, 2)
    assert "-Tu es un assistant. " in d and "+Tu es un assistant concis." in d


def test_versions_inconnues(registre):
    with pytest.raises(ErreurPrompt, match="absente"):
        registre.obtenir("systeme_rag", 9)
    with pytest.raises(ErreurPrompt, match="inconnu"):
        registre.obtenir("inexistant")
    with pytest.raises(ErreurPrompt, match="invalide"):
        registre.obtenir("../etc")


def test_modification_manuelle_du_fichier_prise_en_compte(registre):
    registre.creer_version("systeme_rag", V2, "maram", "Plus concis")
    meta = registre.dossier / "systeme_rag" / "meta.yaml"
    texte = meta.read_text(encoding="utf-8").replace("version_active: 1", "version_active: 2")
    meta.write_text(texte, encoding="utf-8")
    import os, time
    os.utime(meta, ns=(time.time_ns(), time.time_ns() + 1_000_000))      # garantit un nouveau mtime
    assert registre.obtenir("systeme_rag").version == 2


def test_evaluation_jointe_a_la_version(registre):
    registre.enregistrer_evaluation("systeme_rag", 1, {"valide": True, "score": 1.0})
    assert registre.obtenir("systeme_rag", 1).evaluation == {"valide": True, "score": 1.0}


# ---------- intégration avec l'assistant ----------
@pytest.fixture()
def assistant(registre):
    embedder = EmbedderHachage()
    index = Index.construire(decouper_documents(DOCS, 400, 60), embedder)
    return AssistantRAG(index, embedder, {**CONFIG, "prompts": {"systeme": "systeme_rag"}}, FauxLLM(), registre)


QUESTION = "Comment reconnaître les taches circulaires de l'œil de paon sur les feuilles ?"


def test_l_assistant_utilise_la_version_active_et_la_trace(assistant, registre):
    rep = assistant.repondre(QUESTION)
    assert rep.prompt_version == 1 and rep.prompt_nom == "systeme_rag"
    assert assistant.llm.appels[-1][0].strip() == V1.format(langue="français")

    registre.creer_version("systeme_rag", V2, "maram", "Plus concis", activer=True)   # à chaud
    rep = assistant.repondre(QUESTION, langue="ar")
    assert rep.prompt_version == 2 and "concis" in assistant.llm.appels[-1][0]
    assert "arabe" in assistant.llm.appels[-1][0]


def test_forcer_une_version(assistant, registre):
    registre.creer_version("systeme_rag", V2, "maram", "Plus concis")
    rep = assistant.repondre(QUESTION, version_prompt=2)
    assert rep.prompt_version == 2
    assert registre.obtenir("systeme_rag").version == 1


def test_sans_registre_prompt_fige():
    embedder = EmbedderHachage()
    a = AssistantRAG(Index.construire(decouper_documents(DOCS, 400, 60), embedder), embedder, CONFIG, FauxLLM())
    rep = a.repondre(QUESTION)
    assert rep.prompt_version is None
    assert a.llm.appels[0][0] == PROMPT_SYSTEME.format(langue="français")
