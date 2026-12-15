"""Chaîne d'analyse d'une photo : détection YOLO -> recadrage -> classifieur -> Grad-CAM.

Chaîne identique à l'entraînement (parité train / service) :
    photo -> recadrer() (YOLO, src/features/recadrage.py) -> preparer_image() (224x224)
          -> classifieur -> classe / confiance / seuil d'incertitude (+ heatmap Grad-CAM sur le recadrage)

Sources des modèles, par ordre de préférence (chaque modèle séparément) :
    1. le champion du registre MLflow (alias « champion » de olive-classifier et olive-detector) ;
    2. à défaut, les fichiers locaux (models/model_V1.pt et models/yolo_best.pt).
Les deux modèles sont chargés UNE fois ; un rechargement crée un nouvel objet Predicteur.
"""
import base64
import io
import threading
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.features.feature_extraction import ECART, MOYENNE, preparer_image
from src.features.recadrage import charger_detecteur, recadrer
from src.models.architectures import couche_gradcam, creer_modele, sortie_en_bchw
from src.utils import RACINE, charger_config, charger_params

NOM_CLASSIFIEUR = "olive-classifier"
NOM_DETECTEUR = "olive-detector"
ALIAS = "champion"
ARTEFACT_DETECTEUR = "modele_yolo/yolo_best.pt"      # chemin de l'artefact dans le run d'enregistrement
CACHE_REGISTRE = RACINE / "models" / "cache_registre"


def image_en_base64(tableau: np.ndarray) -> str:
    """Tableau d'image (H, W, 3) -> texte PNG encodé en base64."""
    tampon = io.BytesIO()
    Image.fromarray(tableau).save(tampon, format="PNG")
    return base64.b64encode(tampon.getvalue()).decode("ascii")


def _version(nom: str, version: str | None, source: str, alias: str | None = None) -> dict:
    return {"nom": nom, "version": None if version is None else str(version), "alias": alias, "source": source}


class Predicteur:
    """Charge détecteur et classifieur une seule fois, puis analyse les photos une à une."""

    def __init__(self, config: dict | None = None, params: dict | None = None, depuis_registre: bool = True):
        self.config = config or charger_config()
        self.params = params or charger_params()
        self.recadrage = self.params["recadrage"]
        self.imgsz = self.params["detection"]["yolo"]["imgsz"]
        self.classes_yolo = self.config["classes"]           # même ordre que les classes YOLO (configs/config.yaml)

        self.versions: dict[str, dict] = {}
        self.erreurs: list[str] = []
        self.classifieur = None
        if depuis_registre:
            try:
                self._charger_classifieur_registre()
            except Exception as e:                           # registre absent, hors ligne, alias vide : repli local
                self.erreurs.append(f"registre (classifieur) : {e}")
        if self.classifieur is None:
            self._charger_classifieur_local()

        self.detecteur = None
        if depuis_registre:
            try:
                self._charger_detecteur_registre()
            except Exception as e:
                self.erreurs.append(f"registre (détecteur) : {e}")
        if self.detecteur is None:
            self.detecteur = charger_detecteur(RACINE / self.config["detecteur"]["pytorch"])
            self.versions["detecteur"] = _version("yolo_best.pt", None, "local")

        self._verrou = threading.Lock()                      # une prédiction à la fois (les hooks gardent un état)

    # ------------------------------------------------------------------ chargement
    def _charger_classifieur_registre(self):
        import mlflow.pytorch
        from mlflow.tracking import MlflowClient

        version = MlflowClient().get_model_version_by_alias(NOM_CLASSIFIEUR, ALIAS)
        modele = mlflow.pytorch.load_model(f"models:/{NOM_CLASSIFIEUR}@{ALIAS}", map_location="cpu")
        self._installer_classifieur(
            modele, architecture=version.tags["architecture"],
            classes=version.tags["classes"].split(","), taille=int(version.tags["taille_entree"]),
            seuil=float(version.tags["seuil_confiance"]))
        self.versions["classifieur"] = _version(NOM_CLASSIFIEUR, version.version, "registry", ALIAS)

    def _charger_classifieur_local(self):
        infos = self.config["modele_deploye"]
        ckpt = torch.load(RACINE / infos["pytorch"], map_location="cpu", weights_only=False)
        modele = creer_modele(ckpt["architecture"], len(ckpt["classes"]), pretrained=False)
        modele.load_state_dict(ckpt["state_dict"])
        seuil = float(infos["seuil_confiance"]) if "seuil_confiance" in infos else float(ckpt["seuil_confiance"])
        self._installer_classifieur(modele, architecture=ckpt["architecture"], classes=ckpt["classes"],
                                    taille=ckpt["taille_entree"], seuil=seuil)
        self.versions["classifieur"] = _version("model_V1.pt", None, "local")

    def _installer_classifieur(self, modele, architecture, classes, taille, seuil):
        self.architecture, self.classes, self.taille, self.seuil = architecture, list(classes), int(taille), seuil
        self.moyenne = torch.tensor(MOYENNE).view(3, 1, 1)
        self.ecart = torch.tensor(ECART).view(3, 1, 1)
        modele.eval()
        for p in modele.parameters():                        # pas besoin de gradients sur les poids
            p.requires_grad_(False)
        self.classifieur = modele
        # Grad-CAM : activations et gradients de la dernière couche convolutive (ou des jetons, pour Swin)
        self._activations, self._gradients = None, None
        couche_gradcam(modele, architecture).register_forward_hook(self._garder)

    def _charger_detecteur_registre(self):
        import mlflow.artifacts
        from mlflow.tracking import MlflowClient

        version = MlflowClient().get_model_version_by_alias(NOM_DETECTEUR, ALIAS)
        CACHE_REGISTRE.mkdir(parents=True, exist_ok=True)
        chemin = mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path=ARTEFACT_DETECTEUR,
                                                     dst_path=str(CACHE_REGISTRE))
        self.detecteur = charger_detecteur(Path(chemin))
        self.versions["detecteur"] = _version(NOM_DETECTEUR, version.version, "registry", ALIAS)

    def _garder(self, module, entree, sortie):
        self._activations = sortie.detach()
        if sortie.requires_grad:
            sortie.register_hook(lambda g: setattr(self, "_gradients", g.detach()))

    def _en_tenseur(self, tableau: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(tableau.copy()).permute(2, 0, 1).float() / 255.0
        return ((x - self.moyenne) / self.ecart).unsqueeze(0)

    # ------------------------------------------------------------------ prédiction
    def predire(self, img: Image.Image, avec_heatmap: bool = True) -> dict:
        """Chaîne complète. Renvoie le contrat ReponseChaine (frontend/src/types.ts)."""
        debut = time.perf_counter()
        largeur, hauteur = img.size
        crop, rec = recadrer(img, self.detecteur, self.recadrage["marge"], self.recadrage["conf"], self.imgsz)
        t_detection = time.perf_counter() - debut

        debut_classe = time.perf_counter()
        tableau = preparer_image(crop, self.taille)
        x = self._en_tenseur(tableau)

        with self._verrou:
            if avec_heatmap:
                x.requires_grad_(True)                       # nécessaire pour calculer Grad-CAM
                sortie = self.classifieur(x)
            else:
                with torch.no_grad():
                    sortie = self.classifieur(x)

            probas = torch.softmax(sortie.detach(), dim=1)[0]
            idx = int(probas.argmax())
            confiance = float(probas[idx])
            incertain = confiance < self.seuil
            classe_predite = self.classes[idx]

            heatmap = None
            if avec_heatmap:
                sortie[0, idx].backward()
                activations = sortie_en_bchw(self._activations, self.architecture)
                gradients = sortie_en_bchw(self._gradients, self.architecture)
                poids = gradients.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((poids * activations).sum(dim=1)).squeeze()
                cam = cam / (cam.max() + 1e-8)
                cam = F.interpolate(cam[None, None], size=(self.taille, self.taille),
                                    mode="bilinear", align_corners=False).squeeze().numpy()
                couleurs = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
                superpose = (0.55 * tableau + 0.45 * couleurs).astype(np.uint8)
                heatmap = image_en_base64(superpose)
        t_classe = time.perf_counter() - debut_classe

        yolo_classe = self.classes_yolo[rec["classe"]] if rec["classe"] is not None else None
        return {
            "detection": {
                "box": rec["boite_yolo"],                    # boîte brute du détecteur, coordonnées d'origine
                "image_size": [largeur, hauteur],
                "yolo_class": yolo_classe,
                "yolo_confidence": round(rec["confiance"], 4) if rec["confiance"] else None,
                "fallback": rec["fallback"],
            },
            "crop": image_en_base64(np.asarray(crop.convert("RGB"))),
            "classification": {
                "classe": "incertain" if incertain else classe_predite,
                "classe_predite": classe_predite,
                "confiance": round(confiance, 4),
                "incertain": incertain,
                "probabilites": {c: round(float(p), 4) for c, p in zip(self.classes, probas, strict=True)},
                "seuil": self.seuil,
            },
            "heatmap": heatmap,
            "coherence": {
                "accord": yolo_classe is not None and yolo_classe == classe_predite,
                "yolo_class": yolo_classe,
                "classifieur_class": classe_predite,
            },
            "versions": {"detecteur": self.versions["detecteur"], "classifieur": self.versions["classifieur"]},
            "timings": {
                "detection_ms": round(t_detection * 1000, 1),
                "classification_ms": round(t_classe * 1000, 1),
                "total_ms": round((time.perf_counter() - debut) * 1000, 1),
            },
        }
