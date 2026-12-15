"""Routes de l'assistant agronomique RAG : POST /ask et GET /rag/health.

Le RAG est optionnel : si l'index n'est pas construit, /predict continue de fonctionner
et /ask répond 503 avec la marche à suivre.

Chaque question émet les événements `question_recue` puis `reponse_generee` (ou `erreur_llm`) :
les déclencheurs de configs/triggers.yaml s'exécutent en arrière-plan.
"""
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from src.rag.llm import ErreurLLM, Message

router = APIRouter(tags=["assistant RAG"])
# service : ServiceTriggers (registre de prompts + bus d'événements) ; assistant : AssistantRAG
etat_rag = {"assistant": None, "erreur": None, "service": None}
log = logging.getLogger("uvicorn.error")


def assistant_courant():
    """L'assistant peut aussi être créé plus tard par un trigger (premier document ajouté)."""
    if etat_rag["assistant"] is not None:
        return etat_rag["assistant"]
    service = etat_rag.get("service")
    return service.assistant if service is not None else None


def emettre(evenement: str, **donnees) -> None:
    """Émet un événement sans jamais faire échouer la requête."""
    service = etat_rag.get("service")
    if service is None:
        return
    try:
        service.bus.emettre(evenement, **donnees)
    except Exception:
        log.exception("Émission de l'événement %s impossible", evenement)


def charger_rag(demarrer_surveillance: bool = True) -> None:
    """Appelé au démarrage de l'API. Ne lève jamais d'exception : l'erreur est gardée dans etat_rag."""
    config = None
    try:
        from src.rag.config import charger_config_rag
        from src.triggers.service import creer_service
        config = charger_config_rag()
        etat_rag["service"] = creer_service(config)
    except Exception as e:                                  # config de triggers invalide...
        log.exception("Triggers / registre de prompts indisponibles")
        etat_rag["erreur"] = f"Triggers indisponibles : {e}"
    service = etat_rag["service"]
    try:
        from src.rag.pipeline import charger_assistant      # import ici : évite de charger numpy & co si inutile
        etat_rag["assistant"] = charger_assistant(config, registre=service.registre if service else None)
        if service is not None:
            service.assistant = etat_rag["assistant"]
        from src.rag.pipeline import charger_assistant  # import ici : évite de charger numpy & co si inutile
        etat_rag["assistant"] = charger_assistant()
        etat_rag["erreur"] = None
    except FileNotFoundError:
        etat_rag["erreur"] = ("Index RAG absent : lancer `python -m src.rag.construire_index` "
                              "ou ajouter un document via POST /documents.")
    except Exception as e:                                  # dépendance manquante, config invalide...
        etat_rag["erreur"] = f"RAG indisponible : {e}"
    if service is not None and demarrer_surveillance and \
            service.config_triggers.get("surveillance", {}).get("actif", False):
        try:
            service.demarrer_surveillance()
        except Exception:
            log.exception("Surveillance des dossiers impossible")


def arreter_rag() -> None:
    if etat_rag.get("service") is not None:
        etat_rag["service"].fermer()


# ---------- Schémas ----------
class Tour(BaseModel):
    role: Literal["user", "assistant"]
    contenu: str = Field(..., min_length=1, max_length=2000)


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    classe: Literal["healthy", "aculus", "peacock_spot", "incertain"] | None = None   # diagnostic de la photo
    confiance: float | None = Field(None, ge=0.0, le=1.0)
    langue: Literal["fr", "ar"] = "fr"
    historique: list[Tour] = Field(default_factory=list, max_length=20)   # conversation précédente (multi-tour)


class SourceCitee(BaseModel):
    numero: int
    titre: str
    url: str | None = None
    extrait: str
    score: float


class ReponseRAG(BaseModel):
    reponse: str
    sources: list[SourceCitee] = []
    refuse: bool = False        # True : rien de pertinent trouvé, le LLM n'a pas été appelé
    prompt_version: int | None = None
    modele: str | None = None
    duree_ms: int | None = None


class SanteRAG(BaseModel):
    pret: bool
    passages: int | None = None
    embeddings: str | None = None
    erreur: str | None = None


# ---------- Routes ----------
@router.get("/rag/health", response_model=SanteRAG)
def rag_health():
    a = assistant_courant()
    if a is None:
        return SanteRAG(pret=False, erreur=etat_rag["erreur"])
    return SanteRAG(pret=True, passages=len(a.index), embeddings=a.index.embedder_nom)


@router.post("/ask", response_model=ReponseRAG)
async def ask(q: Question):
    a = assistant_courant()
    if a is None:
        raise HTTPException(status_code=503, detail=etat_rag["erreur"] or "Assistant non chargé.")
    question = q.question.strip()
    historique = [Message(t.role, t.contenu) for t in q.historique]
    emettre("question_recue", question=question, classe=q.classe, confiance=q.confiance, langue=q.langue,
            tours_historique=len(historique))
    try:
        # Embeddings + appel LLM : bloquants, donc hors de la boucle principale
        rep = await run_in_threadpool(a.repondre, question, q.classe, q.confiance, q.langue, historique)
    except ErreurLLM as e:
        emettre("erreur_llm", question=question, erreur=str(e))
        raise HTTPException(status_code=502, detail=f"Le modèle de langage n'a pas répondu : {e}")
    except Exception as e:                                  # bug inattendu : on garde la trace et on l'explique
        log.exception("Erreur dans /ask")
        raise HTTPException(status_code=500, detail=f"Erreur interne ({type(e).__name__}) : {e}")
    emettre("reponse_generee", question=question, classe=q.classe, langue=q.langue, refuse=rep.refuse,
            pertinence=rep.pertinence, prompt_nom=rep.prompt_nom, prompt_version=rep.prompt_version,
            modele=rep.modele, fournisseur=rep.fournisseur, jetons_entree=rep.jetons_entree,
            jetons_sortie=rep.jetons_sortie, duree_ms=rep.duree_ms, nb_sources=len(rep.sources))
        raise HTTPException(status_code=502, detail=f"Le modèle de langage n'a pas répondu : {e}") from e
    except Exception as e:                                  # bug inattendu : on garde la trace et on l'explique
        logging.getLogger("uvicorn.error").exception("Erreur dans /ask")
        raise HTTPException(status_code=500, detail=f"Erreur interne ({type(e).__name__}) : {e}") from e
    return ReponseRAG(
        reponse=rep.texte,
        sources=[SourceCitee(**vars(s)) for s in rep.sources],
        refuse=rep.refuse,
        prompt_version=rep.prompt_version,
        modele=rep.modele,
        duree_ms=rep.duree_ms,
    )
