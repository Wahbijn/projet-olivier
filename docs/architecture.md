# Architecture et choix techniques

Document de référence du projet. Il décrit le système de bout en bout, puis justifie chaque choix.
Les chiffres (scores, temps, taux) sont ceux des rapports versionnés ; ils sont régénérés à chaque
`dvc repro` et ne doivent pas être recopiés ailleurs sans vérification.

## Vue d'ensemble

```mermaid
flowchart LR
    subgraph Donnees["Données (DVC)"]
        RAW[(data/raw/uguz<br/>photos Uğuz)]
        DEC[detection_dataset<br/>découpage par groupe]
        ANN[annotation<br/>HSV → boîtes YOLO]
        RAW --> DEC --> ANN
    end

    subgraph Entrainement["Entraînement (dvc repro)"]
        YOLO[entrainement_yolo<br/>YOLO11n]
        REC[recadrage<br/>crops de feuilles]
        PREP[preparation<br/>images 224 px]
        CLS[entrainement@*<br/>ResNet50, EfficientNet-B0]
        EVAL[evaluation<br/>propre · robustesse · seuils · KS]
        ANN --> YOLO --> REC --> PREP --> CLS --> EVAL
        RAW --> REC
    end

    subgraph Registre["MLflow (suivi + registre)"]
        MLF[(expériences<br/>métriques · artefacts)]
        REG[[olive-classifier<br/>olive-detector<br/>alias champion / challenger]]
        EVAL --> MLF --> REG
    end

    subgraph Service["Service d'analyse"]
        API[API FastAPI<br/>YOLO → crop → classifieur<br/>Grad-CAM]
        UI[Interface React<br/>pipeline pas à pas]
        REG -- chargement au démarrage<br/>et /admin/reload --> API
        API <--> UI
    end

    subgraph Surveillance["Surveillance"]
        LOG[(journaux JSONL<br/>logs/predictions.jsonl)]
        EVI[Evidently<br/>dérive vs référence]
        PROM[Prometheus<br/>/metrics]
        GRAF[Grafana<br/>tableau de bord + alertes]
        API --> LOG --> EVI
        API --> PROM --> GRAF
        EVI --> PROM
    end

    subgraph Orchestration["Orchestration (Prefect) et CT"]
        PFT[flows : entraînement ·<br/>ingestion · surveillance]
        EVI -- dérive détectée --> PFT
        PFT -- dvc repro, promote --> REG
        PFT -- /admin/reload --> API
    end

    subgraph CI["GitHub Actions"]
        CI1[ci.yml : ruff · pytest · build]
        CD1[cd.yml : images GHCR →<br/>staging → prod, rollback]
        CT1[ct.yml : entraînement continu<br/>sur le runner local]
        CI1 --> CD1
        CT1 -. déclenche .-> PFT
    end
```

Le diagramme se lit de gauche à droite : chaque bloc ne dépend que de ceux qui le précèdent. Les flèches
pointillées sont des déclenchements (planifiés ou par événement), pas des flux de données.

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

Un jeu externe (ancien Zeytin) était un seul jeu, avec un étiquetage binaire sain / malade qui ne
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

## Règle de sélection et alias du registre

- Le modèle déployé est choisi par une règle écrite, pas à la main : **maximiser `robustesse_f1`** sous
  deux contraintes, **F1 macro propre ≥ 0,95** et **temps CPU ≤ 150 ms par image** (`params.yaml >
  selection`). La décision et ses contraintes sont écrites dans `reports/classification/selection.json`.
- Le registre MLflow n'utilise pas de numéros de version à la main : un **alias** `champion` désigne le
  modèle en service, `challenger` le candidat. `promote.py` remplace le champion uniquement si le
  challenger fait mieux d'une marge configurable (`marge_promotion`), et garde l'ancien champion pour
  `rollback.py`.
- Le détecteur (`olive-detector`) et le classifieur (`olive-classifier`) ont chacun leurs alias.

## Réentraînement continu et orchestration

- Les étapes de DVC restent la seule source de vérité du pipeline : Prefect ne fait qu'appeler
  `dvc pull`, `dvc status`, `dvc repro`, `dvc push`, puis la promotion. Un entraînement sans changement
  est sauté proprement.
- Trois déclencheurs : planifié (hebdomadaire), manuel, ou événement de dérive (`repository_dispatch`
  envoyé par le flux de surveillance). Le runner GitHub exécute le même flux que l'équipe lance en local.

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

### Modèles supportés, non entraînés

Le code sait construire quatre architectures ; **seuls ResNet50 et EfficientNet-B0 (lr 1e-4) sont
entraînés et évalués dans cette version**. Les autres configurations sont retirées de `params.yaml`
et de `dvc.yaml` pour ne pas laisser un pipeline qui échoue ou qui ne tourne pas :

- `efficientnet_b0_lr3e-4` : entraînement interrompu au 6ᵉ époque (arrêt manuel), donc pas de modèle final ;
- `efficientnet_b0_augfort`, `convnext_tiny`, `swin_t` : non lancés, faute de temps de calcul sur un GPU de
  4 Go (chaque entraînement dure plusieurs heures).

Ces configurations restent **supportées** : `src/models/architectures.py` les construit, et il suffit de
les réajouter dans `params.yaml > modeles` et `dvc.yaml > entrainement.foreach` pour les entraîner.

## Lecture du test KS (luminosité : D = 1,0)

Le test de Kolmogorov-Smirnov compare la distribution de la luminosité moyenne des images propres à celle
des images assombries (facteur 0,3). La statistique D vaut 1,0 : **aucune** image assombrie n'a une
luminosité égale à celle d'une image propre, les deux distributions ne se recouvrent pas. C'est le
résultat attendu avec un facteur aussi fort. Le test confirme donc que la corruption est bien détectable
sur la luminosité, et ne dit rien de la qualité du modèle.

Le test utile pour la surveillance est celui sur la **confiance** du modèle (D ≈ 0,17 sur la dernière
évaluation) : il montre un décalage plus modeste, qui apparaît progressivement. C'est pour cette raison que
`simulate_traffic.py` (Phase 6) enchaîne des sévérités croissantes : la dérive se voit en direct sur
Grafana, au lieu de passer d'un coup de « normal » à « anormal ».

## Contraintes matérielles observées (GTX 1650, 4 Go)

- **Batch 16 et non 32.** Avec l'AMP (`precision_mixte: true`), cuDNN produit des NaN sur ce GPU dès un
  batch de 24 images en mode entraînement (reproduit sur bruit aléatoire : batch 8 et 16 sains, 24 et 32
  non sains, et sains sans cuDNN ou sans AMP). La boucle d'entraînement lève maintenant une erreur explicite
  si la perte n'est pas finie au lieu d'entraîner silencieusement.
- **Inférence et validation en fp32.** L'AMP fp16 gelait le F1 de validation de ResNet50 à 0,154 à chaque
  époque (l'arrêt anticipé gardait donc la première époque). La validation et l'évaluation tournent en
  fp32 ; seul l'entraînement garde l'AMP. Les modèles entraînés avant ce correctif doivent être réentraînés.
- **`num_workers: 0`.** Les workers DataLoader (2) ont planté pendant les smoke tests sous Windows.
  Le chargement reste rapide (données déjà prétraitées en mémoire).

## Environnements et versions

- Python 3.11 partout (CI, image API, image d'entraînement, poste de développement). Torch CUDA 12.6 en local.
- Une seule source de hyperparamètres : `params.yaml` ; les chemins et les classes : `configs/config.yaml`.
- Trois environnements : `dev` (poste de l'équipe), `staging` (port 8001, projet compose `olivier-staging`),
  `prod` (port 8000, projet `olivier-prod`). Chacun a son fichier `env/<nom>.env.example`.

## Surveillance (prévu, Phase 6)

Décisions déjà actées, à implémenter en Phase 6 :

- **Scénario de démonstration.** `scripts/simulate_traffic.py` envoie d'abord les images propres du test
  Uğuz, puis les mêmes images avec des corruptions progressives (plus sombres, plus floues, plus bruitées),
  avec `--scenario clean|drift|mixed` et `--rate`. La dérive apparaît donc en direct.
- **Référence Evidently.** Statistiques des images propres (train et test) : luminosité, contraste, netteté,
  couleurs moyennes, confiance du modèle.
- **Métriques Prometheus.** `olive_predictions_total{classe}`, `olive_uncertain_total`,
  `olive_disagreement_total`, `olive_fallback_total`, `olive_confidence` (histogramme),
  `olive_inference_seconds{etape}`, `olive_drift_share`, `olive_model_info{version,alias}`, plus la latence
  HTTP standard. Les règles d'alerte (`monitoring/prometheus/alerts.yml`) et le tableau de bord Grafana
  (`monitoring/grafana/dashboards/olive.json`) en dépendent.
