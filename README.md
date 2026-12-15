# 🫒 Détection de maladies de l'olivier par Deep Learning

Projet de 3e année Ingénierie IA & Data Science, pour les cours **Deep Learning Avancé** et **MLOps**.

À partir d'une **photo de feuille d'olivier**, le modèle prédit son état, donne un **score de confiance** et une
**heatmap Grad-CAM** qui montre les zones ayant guidé sa décision. Si la confiance est trop faible,
il répond **« incertain »** au lieu de risquer un mauvais diagnostic.

| Classe | Description |
| :--- | :--- |
| `healthy` | Feuille saine |
| `aculus` | Attaque de l'acarien *Aculus olearius* |
| `peacock_spot` | Œil de paon (*Spilocaea oleagina*) |

---

## 📊 Résultats

> **Note :** les chiffres des versions précédentes (test externe Zeytin) ont été retirés. Ils seront
> régénérés par le nouveau pipeline (recadrage YOLO, découpage unique par groupe, évaluation de robustesse) :
> le tableau ci-dessous sera rempli à partir de `reports/classification/comparaison_modeles.csv`,
> `robustesse.csv` et `selection.json` après `dvc repro`.

| Modèle | F1 macro (test propre) | F1 macro moyenne (corruptions) | Chute relative | Paramètres | Temps CPU / image |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *à regénérer* | | | | | |

Le modèle déployé est choisi par une règle explicite (`params.yaml > selection`, voir plus bas) et
le choix ainsi que sa raison sont écrits dans `reports/classification/selection.json`.

Le détail de l'analyse historique (notebook Kaggle) est dans [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

---

## 📁 Structure du projet

```
projet-olivier/
├── .github/workflows/ci.yml  # tests, build de l'interface et de l'image API à chaque push / PR
├── api/                      # API FastAPI (/health, /predict) + Dockerfile
├── params.yaml               # hyperparamètres (suivis par DVC)
├── configs/                  # config.yaml (chemins, classes, déploiement)
├── data/                     # DVC, hors Git : raw/uguz, interim/ (manifest du découpage), processed/ (crops, 224 px)
├── docs/
│   ├── audit.md              # audit du dépôt (constats et corrections)
│   └── detection_pipeline.md # pipeline de détection YOLO : étapes, sources, commandes
├── frontend/                 # interface web React (Vite) + Dockerfile
├── models/
│   └── pretrained/           # yolo11n.pt : poids de départ YOLO (non versionné)
│                             # *.pt / *.onnx produits par le pipeline (DVC, hors Git)
├── notebooks/
│   └── analysis.ipynb        # EDA, nettoyage, entraînement, évaluation, drift, Grad-CAM
├── reports/
│   ├── classification/       # matrices de confusion, Grad-CAM, drift, tableaux CSV, metriques.json
│   ├── data_validation/      # contrôles de chevauchement entre jeux (overlap.json)
│   ├── annotation_review/    # superpositions pour relecture des boîtes auto-annotées (non versionné)
│   └── yolo/                 # courbes d'entraînement YOLO, matrice de confusion
├── runs/                     # dossier de travail Ultralytics (non versionné)
├── scripts/
│   └── migrate_mlflow_to_dagshub.py   # outil ponctuel : copie des runs vers le serveur MLflow partagé
├── src/
│   ├── data/                 # chargement, dédoublonnage, contrôles, création du jeu de détection
│   ├── features/             # prétraitement (feature_extraction.py), auto-annotation (auto_annotate.py)
│   ├── models/               # architectures.py, train.py, evaluate.py, predict.py, train_yolo.py
│   └── utils.py              # chemins, configs, graine, chargement du .env
├── tests/                    # pytest : prétraitement, détection, modèle exporté, API
├── .env.example              # variables MLflow / équipe à copier dans .env (secrets à remplir localement)
├── dvc.yaml, dvc.lock        # pipeline reproductible (DVC)
├── docker-compose.yml        # API + interface
├── requirements.txt          # environnement complet (entraînement, API, tests)
├── requirements-api.txt      # dépendances minimales de l'image Docker de l'API
└── README.md
```

---

## 🗂️ Données

Un seul jeu public Kaggle (non inclus dans le dépôt, suivi par DVC via `data/raw/uguz.dvc`) :

| Jeu | Images | Classes | Lien |
| :--- | :---: | :--- | :--- |
| Olive Leaf Image Dataset (Uğuz & Uysal, 2021) | 3 400 | healthy, aculus, peacock_spot | [Kaggle](https://www.kaggle.com/datasets/habibulbasher01644/olive-leaf-image-dataset) |

Placer le jeu ainsi (ou `dvc pull`) : `data/raw/uguz/dataset/{train,test}/{Healthy,aculus_olearius,olive_peacock_spot}/...`

**Découpage unique.** L'étape `detection_dataset` regroupe les images d'une même feuille (quasi-doublons
et copies augmentées), dédoublonne, puis produit `data/interim/detection_manifest.csv` avec un split
`train / val / test` **par groupe** (ratios dans `params.yaml > detection.decoupage`, 70 / 20 / 10).
Ce manifest est le seul découpage du projet : le détecteur YOLO et tous les classifieurs l'utilisent.
Une feuille n'apparaît donc jamais dans deux splits (testé dans `tests/test_split.py`).

Il n'y a **pas de jeu externe** : la robustesse du modèle est mesurée par des corruptions déterministes
du test (voir « Robustesse et sélection »).

---

## ⚙️ Installation

Version recommandée : **Python 3.10** (3.11 fonctionne aussi).

```bash
git clone https://github.com/Wahbijn/projet-olivier.git
cd projet-olivier

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# avec un GPU NVIDIA : installer d'abord torch/torchvision depuis https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

---

## 🔐 Mise en place (équipe)

Le suivi MLflow et le stockage DVC sont sur DagsHub. Les identifiants ne sont jamais versionnés :
ils restent dans `.env` et `.dvc/config.local`, tous deux ignorés par Git.

```bash
git clone https://github.com/Wahbijn/projet-olivier.git
cd projet-olivier
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env                  # puis renseigner MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD, TEAM_MEMBER
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <identifiant-dagshub>
dvc remote modify origin --local password <jeton-dagshub>
dvc pull                                # remote par défaut : local (voir ci-dessous)
pytest
```

### Remotes DVC

Deux remotes DVC :

| Nom | Où il est défini | Rôle |
| :--- | :--- | :--- |
| `origin` | `.dvc/config` (versionné) | **par défaut côté dépôt** : DagsHub, partagé par l'équipe |
| `local` | `.dvc/config.local` (ignoré par Git) | stockage local rapide hors dépôt (`D:/dev/dvc-store`) |

Chaque membre choisit son remote par défaut dans `.dvc/config.local` :

```bash
mkdir D:/dev/dvc-store                             # une fois, avant le premier push local
dvc remote add --local local D:/dev/dvc-store      # une fois par machine
dvc remote default --local local                   # utiliser le stockage local par défaut
dvc remote default --local origin                  # ou revenir à DagsHub (cas de l'équipe)
dvc push -r origin                                 # sauvegarde du cache local vers DagsHub
dvc pull -r origin                                 # récupérer depuis DagsHub sans changer le défaut
```

Sur une autre machine, le chemin du remote `local` se change avec
`dvc remote modify --local local url <chemin>`.

---

## 🚀 Utilisation

### Pipeline complet (DVC)

```bash
dvc pull                          # données, crops et modèles depuis le remote par défaut (voir « Remotes DVC »)
dvc repro                         # reproduction complète (détection → recadrage → préparation → 2 classifieurs → évaluation)
dvc repro entrainement@efficientnet_b0_lr1e-4   # un seul modèle (les autres configurations supportées : docs/architecture.md)
dvc metrics show                  # métriques du modèle choisi (reports/classification/metriques.json)
dvc params diff                   # hyperparamètres modifiés depuis le dernier commit
dvc dag                           # graphe du pipeline
```

Chaîne du pipeline :

```
detection_dataset ─► annotation ─► entrainement_yolo ─► recadrage ─► preparation ─► entrainement@<modele> ─► evaluation
   (découpage UNIQUE)                                    (crop YOLO)   (224 px)        (6 classifieurs)       (robustesse, sélection, export)
```

DVC ne relance que les étapes dont une dépendance (code, données, `params.yaml`, `configs/config.yaml`) a changé.
Les étapes peuvent aussi être lancées une par une :

```bash
python -m src.features.recadrage                       # crops YOLO -> data/processed/crops/
python -m src.features.feature_extraction              # crops -> data/processed/images_224.npy
python -m src.models.train --modele resnet50_baseline  # un modèle de params.yaml
python -m src.models.evaluate                          # robustesse, sélection, seuils, export model_V1.pt / .onnx
```

**Petit essai (smoke test)** : dans `params.yaml`, `debug.max_images: 24` et `debug.epochs: 1` puis
`dvc repro` (ou les commandes ci-dessus) : tout le chemin est exécuté en quelques minutes. Remettre `null`
ensuite, et **ne jamais committer ces valeurs**.

### Robustesse et sélection

Il n'y a pas de jeu externe. La généralisation est évaluée par des **corruptions déterministes** du test
(`src/evaluation/corruptions.py`, paramètres dans `params.yaml > robustesse`) : luminosité basse et haute,
flou gaussien, bruit gaussien, compression JPEG, décalage de balance des couleurs, rotation légère avec
fond changé. Chaque type est testé à trois sévérités, avec une graine fixe.

Règle de choix du modèle déployé (`params.yaml > selection`) : parmi les modèles dont la F1 macro sur le
test propre est **≥ `f1_min`** et dont le temps CPU par image est **≤ `budget_cpu_ms`**, on prend celui qui
**maximise la F1 macro moyenne sur les corruptions** (`robustesse_f1`). Si aucun modèle n'est éligible, on
retient la meilleure F1 propre et la raison est écrite. Le résultat est dans
`reports/classification/selection.json` (et dans les tags MLflow).

### Recadrage YOLO (parité entraînement / service)

Chaque photo est d'abord recadrée sur la feuille par `yolo_best.pt` (boîte la plus confiante, marge
`recadrage.marge`). Sans détection, l'image entière est utilisée et le drapeau `fallback` est signalé.
Le même `recadrer()` sert à l'entraînement (étape `recadrage`) et à l'API (`/predict` renvoie
`recadrage_boite` et `recadrage_fallback`).

### API et interface

```bash
uvicorn api.main:app --reload       # API : http://127.0.0.1:8000/docs
cd frontend && npm install && npm run dev   # interface (voir frontend/README.md)
```

Ou tout en Docker (nécessite `models/model_V1.pt`) :

```bash
docker compose up --build           # API : http://localhost:8000  |  interface : http://localhost:8080
```

### Tests

```bash
pytest -v       # les tests qui ont besoin de models/model_V1.pt sont ignorés s'il est absent
```

**Consulter les expériences MLflow :** le serveur est celui défini par `MLFLOW_TRACKING_URI` dans `.env`
(DagsHub). Deux expériences :

- `olive-disease` : les 4 runs historiques du notebook Kaggle (métriques et courbes) ;
- `olive-disease-pipeline` : les runs lancés par `src/models/train.py`, avec la version du découpage
  (`version_splits`), le commit Git et les artefacts (matrices de confusion, drift, seuils).

Le notebook `notebooks/analysis.ipynb` reste la référence de l'analyse (EDA, Grad-CAM, interprétation) ;
il peut toujours être relancé sur Kaggle (GPU T4) avec les deux jeux de données en entrée.

---

## 🛣️ Feuille de route

- [x] EDA, nettoyage et détection des doublons
- [x] Baseline ResNet50 + modèle avancé EfficientNet-B0
- [x] Évaluation, test de drift (Kolmogorov-Smirnov), Grad-CAM
- [x] Suivi MLflow, export ONNX
- [x] Pipeline reproductible en scripts (`src/`) + DVC (`dvc.yaml`)
- [ ] Stockage distant DVC (remote partagé pour les données et les modèles)
- [x] API FastAPI (`/health`, `/predict`)
- [x] Interface web (React)
- [x] Docker et docker-compose
- [x] CI : GitHub Actions (pytest, build interface, build image API)
- [ ] Surveillance du drift en production (Evidently AI)
- [ ] Test sur de vraies photos de feuilles d'oliviers tunisiens

---

## 👥 Équipe

| Membre | Rôle |
| :--- | :--- |
| [Nom 1] | Modèles (Deep Learning) |
| [Nom 2] | Données et pipeline |
| [Nom 3] | Déploiement (API, interface, Docker) |
| [Nom 4] | Qualité, CI/CD, rapport |

---

## ⚠️ Avertissement

Cet outil est un **prototype pédagogique d'aide au diagnostic**. Il a été entraîné sur des photos prises en
conditions contrôlées et ne remplace pas l'avis d'un ingénieur agronome.
