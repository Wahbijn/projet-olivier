"""API de détection des maladies de l'olivier : YOLO -> recadrage -> classifieur -> Grad-CAM.

Lancement (depuis la racine du projet) :
    uvicorn api.main:app --reload
Documentation interactive : http://127.0.0.1:8000/docs

Modèles : le champion du registre MLflow (olive-classifier@champion, olive-detector@champion), à défaut les
fichiers locaux. Rechargement sans redémarrer : POST /admin/reload avec l'en-tête X-Admin-Token (API_ADMIN_TOKEN).
"""
import hmac
import io
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from PIL import Image, UnidentifiedImageError
from prometheus_client import REGISTRY
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

from api.admin_routes import router as admin_router                # prompts versionnés, documents, triggers
from api.rag_routes import arreter_rag, charger_rag, router as rag_router      # RAG (1/3)
from api.rag_routes import charger_rag  # RAG (1/3)
from api.rag_routes import router as rag_router
from src.models.predict import Predicteur
from src.monitoring import drift, journal, metriques

TAILLE_MAX_OCTETS = 10 * 1024 * 1024        # 10 Mo
journal_api = logging.getLogger("olive.api")
etat: dict = {"predicteur": None, "erreur": None}


def construire_predicteur() -> tuple[Predicteur | None, str | None]:
    """Charge la chaîne complète. Renvoie (predicteur, erreur) sans rien modifier dans l'état."""
    try:
        nouveau = Predicteur()
        return nouveau, "; ".join(nouveau.erreurs) or None
    except Exception as e:
        journal_api.exception("chargement des modèles impossible")
        return None, f"Modèles indisponibles : {e}"


@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    etat["predicteur"], etat["erreur"] = construire_predicteur()    # échec : service dégradé, pas d'arrêt
    charger_rag()           # RAG (2/3) : assistant optionnel, n'empêche jamais l'API de démarrer
    yield
    arreter_rag()           # termine les triggers en cours et la surveillance des dossiers


app = FastAPI(
    title="API Olivier",
    description="Détection de maladies de l'olivier (healthy, aculus, peacock_spot) : détection YOLO, "
                "recadrage, classification et heatmap Grad-CAM.",
    version="2.0.0",
    lifespan=cycle_de_vie,
)

# Autorise l'interface web (React) à appeler l'API
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(rag_router)                                    # RAG (3/3)
app.include_router(admin_router)
# /metrics : requêtes HTTP (http_request_duration_seconds) + compteurs métier (src/monitoring/metriques.py)
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
metriques.enregistrer_collecteur_derive(REGISTRY)


# ---------- Schémas (contrat des réponses, identique à frontend/src/types.ts) ----------
class ModeleSante(BaseModel):
    role: str                           # "detecteur" ou "classifieur"
    nom: str
    version: str | None = None
    alias: str | None = None
    source: str                         # "registry" ou "local"
    architecture: str | None = None
    classes: list[str] = []
    seuil_confiance: float | None = None


class Sante(BaseModel):
    statut: str
    modele_charge: bool
    architecture: str | None = None
    classes: list[str] = []
    seuil_confiance: float | None = None
    erreur: str | None = None
    modeles: list[ModeleSante] = []


class VersionModele(BaseModel):
    nom: str
    version: str | None = None
    alias: str | None = None
    source: str


class Detection(BaseModel):
    box: list[int] | None = None        # boîte [x0, y0, x1, y1] du détecteur, pixels de la photo d'origine
    image_size: list[int]               # [largeur, hauteur] de la photo envoyée
    yolo_class: str | None = None
    yolo_confidence: float | None = None
    fallback: bool                      # True : aucune feuille détectée, image entière analysée


class Classification(BaseModel):
    classe: str                         # classe finale, ou "incertain" si confiance < seuil
    classe_predite: str                 # classe la plus probable, même si incertain
    confiance: float
    incertain: bool
    probabilites: dict[str, float]
    seuil: float


class Coherence(BaseModel):
    accord: bool
    yolo_class: str | None = None
    classifieur_class: str


class Timings(BaseModel):
    detection_ms: float
    classification_ms: float
    total_ms: float


class Analyse(BaseModel):
    detection: Detection
    crop: str                           # PNG base64 de la feuille recadrée
    classification: Classification
    heatmap: str | None = None          # PNG base64 Grad-CAM sur le recadrage
    coherence: Coherence
    versions: dict[str, VersionModele]  # clés : detecteur, classifieur
    timings: Timings


# ---------- Routes ----------
@app.get("/", include_in_schema=False)
def accueil():
    """L'adresse racine n'a pas de page : on renvoie vers la documentation interactive."""
    return RedirectResponse("/docs")
def _modeles_sante(p: Predicteur) -> list[ModeleSante]:
    return [
        ModeleSante(role="detecteur", **p.versions["detecteur"]),
        ModeleSante(role="classifieur", **p.versions["classifieur"], architecture=p.architecture,
                    classes=p.classes, seuil_confiance=p.seuil),
    ]


@app.get("/health", response_model=Sante)
def health():
    p = etat["predicteur"]
    if p is None:
        return Sante(statut="degrade", modele_charge=False, erreur=etat["erreur"])
    return Sante(statut="ok", modele_charge=True, architecture=p.architecture, classes=p.classes,
                 seuil_confiance=p.seuil, erreur=etat["erreur"], modeles=_modeles_sante(p))


@app.post("/predict", response_model=Analyse)
async def predict(fichier: UploadFile = File(...), heatmap: bool = True):  # noqa: B008 (idiome FastAPI)
    p = etat["predicteur"]
    if p is None:
        raise HTTPException(status_code=503, detail=etat["erreur"] or "Modèles non chargés.")

    contenu = await fichier.read()
    if len(contenu) > TAILLE_MAX_OCTETS:
        raise HTTPException(status_code=413, detail="Image trop lourde (10 Mo maximum).")
    try:
        img = Image.open(io.BytesIO(contenu))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Le fichier envoyé n'est pas une image valide.") from None

    # Calcul lourd : exécuté hors de la boucle principale pour ne pas bloquer l'API
    try:
        resultat = await run_in_threadpool(p.predire, img, heatmap)
    except Exception as e:
        journal_erreur("prediction", str(e))
        raise HTTPException(status_code=500, detail="Erreur pendant la prédiction.") from None
    # Journal et métriques : un échec ici ne doit jamais faire échouer la requête
    try:
        journal.enregistrer_prediction(resultat, len(contenu), drift.qualite(img))
        metriques.observer(resultat)
    except Exception:
        journal_api.exception("journal ou métriques indisponibles")
    return resultat


def journal_erreur(etape: str, message: str) -> None:
    metriques.ERREURS.labels(etape=etape).inc()
    try:
        journal.enregistrer_erreur(etape, message)
    except Exception:
        journal_api.exception("journal d'erreurs indisponible")


@app.post("/admin/reload", response_model=Sante)
async def reload_modeles(x_admin_token: str | None = Header(default=None)):
    """Recharge les champions du registre sans redémarrer l'API. Protégé par API_ADMIN_TOKEN."""
    attendu = os.getenv("API_ADMIN_TOKEN")
    if not attendu:
        raise HTTPException(status_code=503, detail="Rechargement désactivé : API_ADMIN_TOKEN n'est pas défini.")
    if not x_admin_token or not hmac.compare_digest(x_admin_token, attendu):
        raise HTTPException(status_code=403, detail="Jeton administrateur invalide.")

    nouveau, erreur = await run_in_threadpool(construire_predicteur)
    if nouveau is None:
        # on garde l'ancien modèle en service plutôt que de passer en erreur
        raise HTTPException(status_code=503, detail=erreur or "Rechargement impossible.")
    etat["predicteur"], etat["erreur"] = nouveau, erreur   # bascule : les requêtes en cours finissent
    journal_api.info("modèles rechargés : %s", nouveau.versions)
    return health()
