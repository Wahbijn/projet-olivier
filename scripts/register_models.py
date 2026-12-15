"""Enregistre dans le MLflow Model Registry le classifieur choisi et le détecteur YOLO, puis lance la promotion.

    python scripts/register_models.py                 # enregistrer (alias challenger) + promouvoir
    python scripts/register_models.py --sans-promotion

- Classifieur (« olive-classifier ») : le modèle sélectionné (reports/classification/selection.json) est
  reloggé dans son run d'origine avec mlflow.pytorch.log_model (signature + exemple d'entrée), puis enregistré.
- Détecteur (« olive-detector ») : models/yolo_best.pt est loggé comme artefact d'un run « olive-detection »
  (métriques de reports/metrics_yolo.json), puis enregistré comme version.
Chaque version porte les tags : donnees_md5, commit_git et les métriques clés.
"""
import argparse
import json
import sys
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.models.architectures import creer_modele  # noqa: E402
from src.models.promote import promouvoir  # noqa: E402
from src.models.registre import (  # noqa: E402
    ALIAS_CHALLENGER,
    NOM_CLASSIFIEUR,
    NOM_DETECTEUR,
    assurer_modele,
    configurer_suivi,
    definir_experience,
    tags_communs,
    version_alias,
)
from src.utils import charger_config, charger_params  # noqa: E402


def enregistrer_classifieur(client: MlflowClient) -> str:
    selection = json.loads((RACINE / "reports/classification/selection.json").read_text(encoding="utf-8"))
    nom_modele = selection["choisi"]
    ckpt = torch.load(RACINE / "models" / f"{nom_modele}.pt", map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    modele = creer_modele(ckpt["architecture"], len(classes), pretrained=False)
    modele.load_state_dict(ckpt["state_dict"])
    modele.eval()

    exemple = np.zeros((1, 3, ckpt["taille_entree"], ckpt["taille_entree"]), dtype=np.float32)
    with torch.no_grad():
        sortie = modele(torch.from_numpy(exemple)).numpy()
    signature = infer_signature(exemple, sortie)

    run_id = ckpt["mlflow_run_id"]
    with mlflow.start_run(run_id=run_id):
        info = mlflow.pytorch.log_model(modele, name="modele", signature=signature, input_example=exemple,
                                        serialization_format="pickle")  # nn.Module : Grad-CAM accède aux couches

    assurer_modele(client, NOM_CLASSIFIEUR)
    version = mlflow.register_model(info.model_uri, NOM_CLASSIFIEUR)
    metriques = client.get_run(run_id).data.metrics
    client.set_model_version_tag(NOM_CLASSIFIEUR, version.version, "source_modele", nom_modele)
    for cle, valeur in tags_communs({"architecture": ckpt["architecture"], "run_mlflow": run_id,
                                     "classes": ",".join(classes), "seuil_confiance": ckpt.get("seuil_confiance", 0.8),
                                     "taille_entree": ckpt["taille_entree"],
                                     "robustesse_f1": metriques.get("robustesse_f1"),
                                     "f1_macro_test_propre": metriques.get("f1_macro_test_propre")}).items():
        client.set_model_version_tag(NOM_CLASSIFIEUR, version.version, cle, valeur)
    client.set_registered_model_alias(NOM_CLASSIFIEUR, ALIAS_CHALLENGER, version.version)
    return version.version


def enregistrer_detecteur(client: MlflowClient) -> str:
    cfg = charger_config()
    poids = RACINE / cfg["detecteur"]["pytorch"]
    metriques = json.loads((RACINE / "reports/metrics_yolo.json").read_text(encoding="utf-8"))
    definir_experience(charger_params()["detection"]["yolo"]["experience"])
    with mlflow.start_run(run_name="detecteur-yolo11n-enregistrement") as run:
        mlflow.log_metrics({k: float(v) for k, v in metriques.items()})
        mlflow.log_artifact(str(poids), artifact_path="modele_yolo")
        run_id = run.info.run_id

    assurer_modele(client, NOM_DETECTEUR)
    # Les poids YOLO ne sont pas un modèle « flavour » MLflow : la version pointe sur l'artefact du run.
    version = client.create_model_version(NOM_DETECTEUR, source=f"runs:/{run_id}/modele_yolo/{poids.name}",
                                          run_id=run_id)
    for cle, valeur in tags_communs({"architecture": "yolo11n", "run_mlflow": run_id,
                                     "test_map50_95": metriques["test_map50_95"]}).items():
        client.set_model_version_tag(NOM_DETECTEUR, version.version, cle, valeur)
    client.set_registered_model_alias(NOM_DETECTEUR, ALIAS_CHALLENGER, version.version)
    return version.version


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sans-promotion", action="store_true", help="enregistrer seulement (alias challenger)")
    parser.add_argument("--seulement", choices=["classifieur", "detecteur"], help="ne traiter qu'un modèle")
    args = parser.parse_args()

    print("Suivi :", configurer_suivi())
    client = MlflowClient()
    a_traiter = {"classifieur": [NOM_CLASSIFIEUR], "detecteur": [NOM_DETECTEUR]}
    modeles = a_traiter[args.seulement] if args.seulement else [NOM_CLASSIFIEUR, NOM_DETECTEUR]
    if NOM_CLASSIFIEUR in modeles:
        print(f"{NOM_CLASSIFIEUR} : version {enregistrer_classifieur(client)} (challenger)")
    if NOM_DETECTEUR in modeles:
        print(f"{NOM_DETECTEUR} : version {enregistrer_detecteur(client)} (challenger)")
    if args.sans_promotion:
        return
    for modele in modeles:
        decision = promouvoir(modele, client=client)
        print(f"{modele} : {decision['action']} – {decision['raison']}")
        champion = version_alias(client, modele, "champion")
        print(f"  champion actuel : v{champion.version}" if champion else "  pas de champion")


if __name__ == "__main__":
    main()
