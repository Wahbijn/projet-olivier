"""Routes d'administration : prompts versionnés, documents de la base RAG, triggers.

Les routes qui MODIFIENT quelque chose exigent l'en-tête `X-Admin-Token` égal à la variable
d'environnement ADMIN_TOKEN. Si ADMIN_TOKEN n'est pas définie (poste de développement), elles sont ouvertes.
"""
import hmac
import json
import os
import re
from pathlib import Path
from typing import Literal

import yaml
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from api.rag_routes import assistant_courant, emettre, etat_rag
from src.prompts.registre import ErreurPrompt, PromptIntrouvable
from src.rag.chargeur import EXTENSIONS, chemin_meta_locale
from src.rag.config import chemin_projet

TAILLE_MAX_DOC = 30 * 1024 * 1024
router = APIRouter()


def exiger_admin(x_admin_token: str | None = Header(None)) -> None:
    attendu = os.environ.get("ADMIN_TOKEN")
    if attendu and not (x_admin_token and hmac.compare_digest(x_admin_token, attendu)):
        raise HTTPException(status_code=401, detail="En-tête X-Admin-Token absent ou invalide.")


def _service():
    s = etat_rag.get("service")
    if s is None:
        raise HTTPException(status_code=503, detail=etat_rag.get("erreur") or "Service de triggers non chargé.")
    return s


def _erreur_prompt(e: ErreurPrompt):
    code = 404 if isinstance(e, PromptIntrouvable) else 422
    return HTTPException(status_code=code, detail=str(e))


# =====================================================================
# Prompts
# =====================================================================
class VersionSortie(BaseModel):
    nom: str
    version: int
    contenu: str
    auteur: str
    message: str
    cree_le: str
    empreinte: str
    parent: int | None = None
    evaluation: dict | None = None
    active: bool = False


class InfoSortie(BaseModel):
    nom: str
    description: str
    variables_requises: list[str]
    version_active: int | None
    nb_versions: int
    versions: list[int]


class NouvelleVersion(BaseModel):
    contenu: str = Field(..., min_length=20, max_length=20_000)
    auteur: str = Field(..., min_length=1, max_length=80)
    message: str = Field(..., min_length=3, max_length=300)     # comme un message de commit
    activer: bool = False


@router.get("/prompts", response_model=list[InfoSortie], tags=["prompts"])
def lister_prompts():
    return [vars(i) for i in _service().registre.lister()]


@router.get("/prompts/{nom}", response_model=InfoSortie, tags=["prompts"])
def info_prompt(nom: str):
    try:
        return vars(_service().registre.info(nom))
    except ErreurPrompt as e:
        raise _erreur_prompt(e)


@router.get("/prompts/{nom}/versions", response_model=list[VersionSortie], tags=["prompts"])
def historique_prompt(nom: str):
    try:
        return [vars(v) for v in reversed(_service().registre.versions(nom))]
    except ErreurPrompt as e:
        raise _erreur_prompt(e)


@router.get("/prompts/{nom}/versions/{version}", response_model=VersionSortie, tags=["prompts"])
def lire_version(nom: str, version: int):
    try:
        return vars(_service().registre.obtenir(nom, version))
    except ErreurPrompt as e:
        raise _erreur_prompt(e)


@router.post("/prompts/{nom}/versions", response_model=VersionSortie, status_code=201, tags=["prompts"],
             dependencies=[Depends(exiger_admin)])
def creer_version(nom: str, corps: NouvelleVersion):
    """Crée une version (immuable). Déclenche `prompt_version_creee` -> évaluation automatique."""
    try:
        return vars(_service().registre.creer_version(nom, corps.contenu, corps.auteur, corps.message, corps.activer))
    except ErreurPrompt as e:
        raise _erreur_prompt(e)


@router.post("/prompts/{nom}/activer/{version}", response_model=VersionSortie, tags=["prompts"],
             dependencies=[Depends(exiger_admin)])
def activer_version(nom: str, version: int):
    """Met en production une version (ou revient à une ancienne : rollback). Effet immédiat."""
    try:
        return vars(_service().registre.activer(nom, version))
    except ErreurPrompt as e:
        raise _erreur_prompt(e)


@router.get("/prompts/{nom}/diff", tags=["prompts"])
def diff_versions(nom: str, a: int, b: int):
    try:
        return {"nom": nom, "a": a, "b": b, "diff": _service().registre.diff(nom, a, b)}
    except ErreurPrompt as e:
        raise _erreur_prompt(e)


@router.get("/prompts/{nom}/metriques", tags=["prompts"])
def metriques_prompt(nom: str):
    """Statistiques de production par version (alimentées par le trigger `metriques_prompt`)."""
    chemin = None
    for d in _service().config_triggers.get("declencheurs", []):
        if d.get("action") == "metriques_prompt":
            chemin = chemin_projet((d.get("parametres") or {}).get("fichier", "logs/metriques_prompts.json"))
    if chemin is None or not chemin.exists():
        return {}
    stats = json.loads(chemin.read_text(encoding="utf-8"))
    sortie = {}
    for cle, s in stats.items():
        if not cle.startswith(f"{nom}:"):
            continue
        appels = s.get("appels_llm") or 0
        sortie[cle.split(":", 1)[1]] = {**s, "taux_refus": round(s["refus"] / s["reponses"], 3) if s["reponses"] else None,
                                        "duree_ms_moyenne": round(s["duree_ms_total"] / appels) if appels else None,
                                        "jetons_sortie_moyens": round(s["jetons_sortie_total"] / appels) if appels else None}
    return sortie


# =====================================================================
# Documents
# =====================================================================
class DocumentSortie(BaseModel):
    document_id: str
    fichier: str
    taille: int
    indexe: bool
    passages: int


def _id_document(nom: str) -> str:
    base = re.sub(r"[^a-z0-9_\-]+", "_", Path(nom).stem.lower()).strip("_")[:80]
    if not base:
        raise HTTPException(status_code=422, detail="Nom de fichier invalide.")
    return base


@router.get("/documents", response_model=list[DocumentSortie], tags=["documents"])
def lister_documents():
    dossier = chemin_projet(_service().config["docs_dir"])
    a = assistant_courant()
    compte = {}
    if a is not None:
        for p in a.index.passages:
            compte[p.document_id] = compte.get(p.document_id, 0) + 1
    if not dossier.exists():
        return []
    return [DocumentSortie(document_id=p.stem, fichier=p.name, taille=p.stat().st_size,
                           indexe=p.stem in compte, passages=compte.get(p.stem, 0))
            for p in sorted(dossier.iterdir()) if p.is_file() and p.suffix.lower() in EXTENSIONS]


@router.post("/documents", status_code=202, tags=["documents"], dependencies=[Depends(exiger_admin)])
async def ajouter_document(fichier: UploadFile = File(...), titre: str | None = Form(None),
                           url: str | None = Form(None), langue: Literal["fr", "ar", "en", "it", "es"] | None = Form(None)):
    """Dépose un document (PDF, HTML, MD, TXT) : déclenche `document_ajoute` -> indexation automatique."""
    service = _service()
    ext = Path(fichier.filename or "").suffix.lower()
    if ext not in EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Format non pris en charge ({', '.join(sorted(EXTENSIONS))}).")
    contenu = await fichier.read()
    if len(contenu) > TAILLE_MAX_DOC:
        raise HTTPException(status_code=413, detail="Document trop lourd (30 Mo maximum).")
    if ext == ".pdf" and not contenu.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Le fichier n'est pas un PDF valide.")

    doc_id = _id_document(fichier.filename)
    dossier = chemin_projet(service.config["docs_dir"])
    dossier.mkdir(parents=True, exist_ok=True)
    remplace = [p for p in dossier.glob(f"{doc_id}.*") if p.suffix.lower() in EXTENSIONS]
    for p in remplace:
        if p.suffix.lower() != ext:
            p.unlink()                                       # même document, autre format : on remplace
    chemin = dossier / f"{doc_id}{ext}"
    meta = {k: v for k, v in {"titre": titre, "url": url, "langue": langue}.items() if v}
    if meta:
        with open(chemin_meta_locale(chemin), "w", encoding="utf-8") as f:
            yaml.safe_dump(meta, f, allow_unicode=True)
    chemin.write_bytes(contenu)
    if service.surveillant is not None:
        for p in remplace:
            service.surveillant.connaitre(p)
        service.surveillant.connaitre(chemin)
    emettre("document_ajoute", chemin=str(chemin), document_id=doc_id, extension=ext, source="api",
            modifie=bool(remplace), taille=len(contenu))
    return {"document_id": doc_id, "fichier": chemin.name, "statut": "indexation déclenchée",
            "remplace": bool(remplace)}


@router.delete("/documents/{document_id}", tags=["documents"], dependencies=[Depends(exiger_admin)])
def supprimer_document(document_id: str):
    service = _service()
    dossier = chemin_projet(service.config["docs_dir"])
    if document_id != _id_document(document_id):
        raise HTTPException(status_code=422, detail="Identifiant de document invalide.")
    fichiers = [p for p in dossier.glob(f"{document_id}.*") if p.suffix.lower() in EXTENSIONS]
    if not fichiers:
        raise HTTPException(status_code=404, detail="Document introuvable.")
    for p in fichiers:
        p.unlink()
        chemin_meta_locale(p).unlink(missing_ok=True)
        if service.surveillant is not None:
            service.surveillant.connaitre(p)
    emettre("document_supprime", document_id=document_id, source="api")
    return {"document_id": document_id, "statut": "suppression de l'index déclenchée"}


@router.post("/documents/reindexer", status_code=202, tags=["documents"], dependencies=[Depends(exiger_admin)])
async def reindexer_tout():
    """Reconstruction complète de l'index (après un changement de découpage, par exemple)."""
    service = _service()
    try:
        return await run_in_threadpool(service.reconstruire_index, "api")
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=str(e))


# =====================================================================
# Triggers
# =====================================================================
@router.get("/triggers", tags=["triggers"])
def lister_triggers():
    return [{"nom": d.nom, "evenement": d.evenement, "actif": d.actif, "description": d.description,
             "condition": d.condition if isinstance(d.condition, dict) else None}
            for d in _service().bus.declencheurs()]


@router.get("/triggers/executions", tags=["triggers"])
def executions(limite: int = 50):
    """Dernières exécutions de déclencheurs (statut, durée, résultat ou erreur)."""
    return _service().bus.historique(max(1, min(limite, 300)))


@router.post("/triggers/{nom}/{etat}", tags=["triggers"], dependencies=[Depends(exiger_admin)])
def basculer_trigger(nom: str, etat: Literal["activer", "desactiver"]):
    if not _service().bus.activer(nom, etat == "activer"):
        raise HTTPException(status_code=404, detail=f"Déclencheur inconnu : {nom}")
    return {"nom": nom, "actif": etat == "activer"}
