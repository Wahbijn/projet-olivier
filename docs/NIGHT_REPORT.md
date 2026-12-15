# Rapport de nuit

Branche `feature/mlops-complete`, rien n'est poussé. Tous les commits sont locaux.

## 1. Résultats d'entraînement (classifieur, jeu de test de 326 images, évaluation fp32)

| Modèle | Exactitude | F1 macro | Robustesse F1 | Chute relative | Paramètres | Taille | CPU ms/img |
|---|---|---|---|---|---|---|---|
| resnet50_baseline (**retenu**) | 0,9785 | 0,9783 | **0,9500** | 2,89 % | 23,51 M | 94,4 Mo | 59,3 |
| efficientnet_b0_lr1e-4 | 0,9601 | 0,9588 | 0,8654 | 9,74 % | 4,01 M | 16,4 Mo | 18,4 |

Sélection (`reports/classification/selection.json`) : ResNet50, car il maximise la robustesse F1 parmi les
modèles au F1 propre ≥ 0,95 et CPU ≤ 150 ms. Seuil de confiance 0,8 : sur le test propre, 4,29 % des images
sont rejetées avec une exactitude gardée de 0,994 ; sur le test corrompu, 6,95 % rejetées, exactitude gardée 0,981.

Courbes saines : ResNet50 F1 validation 0,946 → 0,982 (meilleur, époque 9). EfficientNet 0,902 → 0,9625.
Le bug précédent (F1 figé à 0,154) venait de l'inférence fp16 ; la validation est désormais en fp32.

Test KS : luminosité D = 1,0 (aucun recouvrement : les photos corrompues en luminosité sont hors distribution,
c'est attendu) ; confiance D = 0,143 (signal utile de dérive).

## 2. Ce qui a été fait

- **Pipeline DVC** : entraînements et évaluation relancés et enregistrés ; `dvc push -r local` fait ; `dvc status`
  ne montre plus que `validation_croisee` (jamais lancée, voir section 5). Nouvelle étape `reference_monitoring`
  (59 s, exécutée). `dvc.lock` enregistre aussi les changements de code de recadrage et d'extraction (sorties
  inchangées).
- **Registre MLflow** (`sqlite:///D:/dev/projet-olivier/mlflow.db`) : `olive-classifier@champion` = version 2
  (ResNet50, format pickle, tags donnees_md5 / commit / seuil / classes) ; `olive-detector@champion` = version 1
  (mAP50-95 test 0,9529). Promotion, rollback et décisions journalisées dans `reports/registre/decisions.json`.
- **Validation croisée** : code et tests (StratifiedGroupKFold, pas de fuite de groupes), **non lancée**.
- **API 2.0** (`api/main.py`) : chaîne complète YOLO → recadrage → classifieur → Grad-CAM, `/health` par modèle,
  `/predict` avec erreurs 400/413/503, `/admin/reload` protégé par `X-Admin-Token`, `/metrics`.
- **Frontend** : vue pipeline pas à pas, page Système, i18n FR/AR, pied de page corrigé. `npm run build` passe.
- **Suivi en production** : journal JSONL avec rotation, métriques Prometheus, dérive KS + Evidently,
  flows Prefect (entraînement, ingestion, suivi), `scripts/simulate_traffic.py`, `scripts/demo_stack.ps1`.
  Détail et chiffres : `docs/monitoring.md`.
- **Lint et tests** : `ruff check .` passe. `pytest` : 109 passés, 1 ignoré (test de performance, lancer avec
  `RUN_PERF=1 pytest -m perf`).

## 3. Mesures réelles

- Latence `/predict` (local, uvicorn, 60 requêtes à 2/s, Grad-CAM inclus) : médiane 210 ms, p95 276 ms.
- Test de performance `RUN_PERF=1` : passé (p95 sous 1500 ms, budget par défaut).
- Référence de dérive : 326 photos propres, exactitude de la chaîne 95,1 %.
- Trafic dérivé : 0 erreur, mais **alerte de dérive non déclenchée** (part 0,00 < 0,30). Explication dans
  `docs/monitoring.md`, section « Rapport de dérive ». Le seuil n'a pas été modifié.
- Flows exécutés une fois : ingestion (empreinte des données = champion, cohérente), entraînement en
  dry-run et réel (rien d'obsolète, aucun réentraînement), suivi (rapport produit).

## 4. Checklist finale (spec du cours)

| Exigence | État | Détail |
|---|---|---|
| Données versionnées avec DVC, `dvc pull` / `dvc repro` | ✅ | `dvc status` propre sauf `validation_croisee` |
| Entraînement de deux modèles, sélection justifiée | ✅ | ResNet50 retenu, `selection.json` |
| Évaluation robustesse (corruptions) | ✅ | `robustesse.csv`, `robustesse.png` |
| Seuil de confiance et rejet | ✅ | `seuils_confiance.csv` |
| Suivi d'expériences MLflow | ✅ | sqlite local ; DagsHub non touché |
| Registre de modèles, alias champion/challenger | ✅ | code et registre peuplés ; rollback testé unitairement, pas exécuté sur le registre réel |
| Validation croisée | 🟡 | code et tests prêts ; **non lancée** (longue) |
| API avec schéma, erreurs, rechargement admin | ✅ | `tests/test_api.py` : 12 passés |
| Latence mesurée | ✅ | p95 276 ms (local) |
| Docker de l'API et de l'entraînement | 🟡 | fichiers écrits, **Docker absent sur cette machine** : non construit |
| Frontend | ✅ | build passé ; vérification visuelle avec l'API non faite |
| Orchestration Prefect | 🟡 | 3 flows exécutés localement ; déploiements écrits (`flows/deployments.py`) mais **non déployés** (pas de serveur Prefect) |
| Métriques Prometheus | 🟡 | `/metrics` vérifié ; Prometheus non lancé (Docker) |
| Tableau de bord Grafana | 🟡 | JSON généré ; non vérifié visuellement |
| Dérive des données | 🟡 | KS + Evidently implémentés ; alerte non déclenchée par le scénario de démo |
| CI/CD (ci.yml, cd.yml, ct.yml) | 🟡 | écrits, **jamais exécutés** sur GitHub ; runner non enregistré |
| Documentation | ✅ | `docs/monitoring.md`, `docs/architecture.md`, `docs/api.md`, ce rapport |
| Lint, tests, build | ✅ | ruff, pytest, npm run build |

## 5. Commits (locaux, non poussés)

- `d3c09b7`, `6bcc509`, `c00c935`, `1c526e5` : correction fp32 et résultats (nuit précédente)
- `16ad6b7` : vue pipeline et page Système
- `c661430`, `32027d1`, `b07a38d` : CI/CD, compose, documentation
- `630251f` : registre MLflow, promotion, rollback, validation croisée
- `4ab8be1` : contrat frontend
- `85db510` : API et prédicteur
- `fedb08f` : lint
- `6b5e207` : dvc.lock
- `22373e2` : suivi en production et flows

## 6. Commandes à lancer le matin

```powershell
# validation croisée (durée non mesurée : 5 plis x 3 époques, lancer et noter le temps)
venv\Scripts\python.exe -m src.models.cross_validation
# ou : venv\Scripts\dvc.exe repro validation_croisee
venv\Scripts\dvc.exe push -r local
# démonstration locale complète
powershell -ExecutionPolicy Bypass -File scripts\demo_stack.ps1 -Mode local
```

## 7. Étapes manuelles restantes

1. **Libérer de l'espace sur C:** (il restait environ 0,14 Go). Docker et les fichiers temporaires MLflow doivent
   rester sur D:. Les tests ont été exécutés avec `TMP`/`TEMP` sur `D:/dev/tmp`.
2. Installer Docker Desktop, puis `docker compose --profile app --profile monitoring --profile orchestration up -d --build`.
   Vérifier : API sur 8000, Prometheus scrape `olive-api`, alertes chargées, tableau de bord Grafana affiché.
3. Enregistrer le runner GitHub Windows (labels `olive-deploy`, `olive-train`) : voir `docs/runner.md`.
4. Secrets GitHub : `GHCR_TOKEN`, `API_ADMIN_TOKEN`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME/PASSWORD` ;
   variable `VITE_API_URL`. Environnements `staging` et `production` (reviewers requis pour la production).
5. Lancer `validation_croisee` (commande ci-dessus), puis `dvc push -r local`.
6. Pousser la branche et ouvrir la PR (non fait ici, à votre demande : rien n'est poussé).
7. Captures d'écran à prendre : interface (vue pipeline, page Système), MLflow (runs, registre avec alias),
   Prefect (flows exécutés), Grafana (tableau `olive`), GitHub Actions (CI verte), `reports/monitoring/evidently.html`.
8. Décider du scénario de démo de dérive : le scénario actuel ne déclenche pas l'alerte (voir `docs/monitoring.md`).
   Un scénario de luminosité forte, ou un volume de trafic plus grand, permettrait de la montrer.
