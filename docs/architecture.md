# Architecture et choix techniques

Document de référence du projet. Le diagramme complet du système (données → DVC → YOLO → crops →
classifieurs → MLflow → API / interface → journaux → Evidently → Prometheus / Grafana → Prefect → CI/CD)
sera ajouté en Phase 8. Cette version couvre les choix déjà en place.

## Un seul découpage, par groupe de feuilles

- **Pourquoi par groupe.** Le jeu Uğuz contient plusieurs photos d'une même feuille (copies, versions
  augmentées). Un découpage aléatoire par image met des copies de la même feuille dans le train et dans
  le test : les scores sont alors gonflés. L'étape `detection_dataset` regroupe les images quasi
  identiques (similarité d'embeddings, seuil calibré automatiquement) et découpe **par groupe**.
- **Pourquoi un seul découpage.** Le détecteur et les classifieurs lisent le même manifest
  (`data/interim/detection_manifest.csv`). Une feuille vue par YOLO à l'entraînement n'est jamais dans le
  test des classifieurs. Ce point est vérifié par `tests/test_split.py`.
- **Ratios.** `params.yaml > detection.decoupage` (70 / 20 / 10), graine 42.

## Pourquoi un test de robustesse plutôt qu'un jeu externe

Un jeu externe (ancien Zeytin) était un seul jeu, avec une étiquetage binaire sain / malade qui ne
correspondait pas aux classes d'entraînement, et il n'était pas sous contrôle du projet. Il mesurait
un décalage de source, non reproductible à volonté.

La robustesse par corruptions déterministes :
- **reproductible** : chaque corruption est seedée, le même test donne les mêmes chiffres ;
- **ciblée** : on mesure des dégradations précises (sous-exposition, flou de mise au point, bruit
  capteur, compression, balance des blancs, cadrage) que rencontrent des photos de terrain ;
- **comparable** : chaque modèle reçoit exactement les mêmes images corrompues ;
- **utilisable en monitoring** : la même logique sert à générer le trafic de démonstration et à
  calibrer la détection de dérive (Phase 6).

Le score retenu est la moyenne des F1 macro sur les corruptions (`robustesse_f1`), avec la chute relative
par rapport au test propre.

## YOLO recadre avant le classifieur

- Le classifieur apprend sur la feuille, pas sur le fond. Le détecteur (YOLO11n, `models/yolo_best.pt`)
  fournit une boîte, agrandie d'une marge.
- **Parité.** `src/features/recadrage.py::recadrer()` est la seule fonction de recadrage. Elle sert au
  batch d'entraînement (étape `recadrage`) et à l'API (`/predict`). Un changement de marge se répercute
  partout via `params.yaml`.
- **Fallback signalé.** Sans détection, l'image entière est utilisée et `recadrage_fallback` est renvoyé.
  Le taux de fallback par classe et par source est une métrique DVC (`reports/recadrage_summary.json`).

## Choix des architectures

- ResNet50 (référence, 23,5 M paramètres), EfficientNet-B0 (4 M, rapide sur CPU), ConvNeXt-Tiny et
  Swin-T (transformers, poids ImageNet torchvision). Tous ont la même tête à trois classes.
- Grad-CAM : sur la dernière couche convolutive (ResNet, EfficientNet, ConvNeXt) ; pour Swin, les jetons
  (B, H, W, C) sont permutés en (B, C, H, W) avant le calcul (`architectures.sortie_en_bchw`).
- Le modèle déployé n'est plus désigné à la main : il est choisi par la règle explicite de
  `params.yaml > selection` (voir README).

## Contraintes matérielles observées (GTX 1650, 4 Go)

- **Batch 16 et non 32.** Avec l'AMP (`precision_mixte: true`), cuDNN produit des NaN sur ce GPU dès un
  batch de 24 images en mode entraînement (reproduit sur bruit aléatoire : batch 8 et 16 sains, 24 et 32
  non sains, et sains sans cuDNN ou sans AMP). La boucle d'entraînement lève maintenant une erreur explicite
  si la perte n'est pas finie au lieu d'entraîner silencieusement.
- **`num_workers: 0`.** Les workers DataLoader (2) ont planté pendant les smoke tests sous Windows.
  Le chargement reste rapide (données déjà prétraitées en mémoire).

## Environnements et versions

- Python 3.11 partout (CI, image API, poste de développement). Torch CUDA 12.6 en local.
- Une seule source de hyperparamètres : `params.yaml` ; les chemins et les classes : `configs/config.yaml`.

## Surveillance (prévu, Phase 6)

Décisions déjà actées, à implémenter en Phase 6 :

- **Scénario de démonstration.** `scripts/simulate_traffic.py` envoie d'abord les images propres du test
  Uğuz, puis les mêmes images avec des corruptions progressives (plus sombres, plus floues, plus bruitées),
  avec `--scenario clean|drift|mixed` et `--rate`. La dérive apparaît donc en direct.
- **Référence Evidently.** Statistiques des images propres (train et test) : luminosité, contraste, netteté,
  couleurs moyennes, confiance du modèle.
