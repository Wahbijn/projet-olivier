# Suivi en production

Ce document décrit ce que l'API enregistre, comment la dérive est mesurée, et les résultats réels obtenus
en local (sans Docker) le 15 décembre 2026.

## Ce qui est enregistré

| Source | Contenu | Où |
|---|---|---|
| Journal des prédictions | une ligne JSON par requête réussie : classe, confiance, incertitude, accord détecteur/classifieur, luminosité, temps, versions. **Aucune image.** | `logs/predictions.jsonl` (rotation à 5 Mo, 3 fichiers gardés) |
| Journal des erreurs | étape et message d'erreur | `logs/errors.jsonl` |
| Métriques Prometheus | compteurs métier + latence HTTP | `GET /metrics` |

Métriques métier (noms repris par `monitoring/prometheus/alerts.yml` et `monitoring/grafana/dashboards/olive.json`) :
`olive_predictions_total{classe}`, `olive_uncertain_total`, `olive_disagreement_total`, `olive_fallback_total`,
`olive_errors_total{etape}`, `olive_confidence` (histogramme), `olive_inference_seconds{etape}` (histogramme),
`olive_drift_share` (jauge). La latence HTTP vient de `prometheus-fastapi-instrumentator`
(`http_request_duration_seconds`, label `handler="/predict"`).

## Dérive des données

- **Référence** : `reports/monitoring/reference.csv`, produit par l'étape DVC `reference_monitoring`
  (`dvc repro reference_monitoring`). Ce sont les 326 photos propres du jeu de test, passées dans la chaîne
  complète (même code que l'API). Durée mesurée : 59 s.
- **Variables suivies** : confiance du classifieur, luminosité moyenne de la photo, confiance YOLO.
- **Test** : Kolmogorov-Smirnov à deux échantillons par variable ; une variable est « en dérive » si p < 0,01.
- **Part de dérive** = variables en dérive / variables comparées. Elle est exposée sur `olive_drift_share`
  et déclenche l'alerte `DriftDetecte` au-delà de 0,30 (`params.yaml > monitoring`).
- **Rapport** : `reports/monitoring/latest.json` et, si Evidently est installé, `reports/monitoring/evidently.html`.
- Le flow `flows/monitoring_flow.py` calcule le rapport sur les 500 dernières prédictions. En dessous de 30
  prédictions, il ne calcule rien et l'indique.

Pourquoi KS et pas seulement Evidently : Evidently sert au rapport visuel, mais la valeur d'alerte est
calculée de façon explicite et testée (`tests/test_monitoring.py`).

## Résultats réels

### Référence

| Mesure (326 photos propres du test) | Valeur |
|---|---|
| Confiance médiane | 1,000 (moyenne 0,978) |
| Luminosité moyenne | 179,8 (écart-type 13,9) |
| Confiance YOLO moyenne | 0,924 |
| Exactitude de la chaîne sur ces photos | 95,1 % (14 « incertain » comptés comme erreurs) |

### Trafic simulé (`scripts/simulate_traffic.py`, 2 requêtes/s, API locale uvicorn)

| Scénario | Requêtes | Erreurs HTTP | Latence médiane | Latence p95 |
|---|---|---|---|---|
| clean | 60 | 0 | 210 ms | 276 ms |
| drift (sévérité progressive) | 60 | 0 | 222 ms | 264 ms |

Latence mesurée côté client sur la chaîne complète YOLO + recadrage + classifieur + Grad-CAM (le simulateur
n'envoie pas `heatmap=false`). Le test `RUN_PERF=1 pytest -m perf` mesure le même parcours sur 20 requêtes.

### Rapport de dérive sur les 120 prédictions (60 propres + 60 dérivées)

| Variable | KS | p-value | En dérive |
|---|---|---|---|
| confiance | 0,081 | 0,58 | non |
| luminosité | 0,104 | 0,27 | non |
| confiance YOLO | 0,088 | 0,48 | non |

**Part de dérive : 0,00 → alerte non déclenchée.** Lecture honnête : le scénario `drift` fait tourner sept types
de corruption (`src/evaluation/corruptions.py`). Seules la luminosité basse et, en partie, le flou modifient
la luminosité moyenne ; les autres (rotation de fond, balance des couleurs, bruit…) la laissent presque
inchangée. Sur 60 requêtes dérivées, le signal est donc dilué et le test KS n'a pas assez de puissance pour
le détecter avec p < 0,01. C'est une limite réelle du détecteur à faible échantillon, pas un bug : pour
démontrer l'alerte, il faut un scénario dont la dérive touche fortement la luminosité (ou un volume plus grand).
Le seuil n'a pas été modifié pour faire apparaître l'alerte.

## Commandes

```powershell
dvc repro reference_monitoring                                   # référence (une fois, ou après changement du modèle)
venv\Scripts\python.exe -m uvicorn api.main:app --port 8000      # API locale
venv\Scripts\python.exe scripts\simulate_traffic.py --scenario clean --rate 2 --n 200
venv\Scripts\python.exe scripts\simulate_traffic.py --scenario drift --rate 2 --n 200
venv\Scripts\python.exe flows\monitoring_flow.py                 # rapport de dérive
curl http://127.0.0.1:8000/metrics                               # métriques Prometheus
powershell -ExecutionPolicy Bypass -File scripts\demo_stack.ps1 -Mode local
```

## Non vérifié ici (Docker absent)

- Prometheus qui scrape `host.docker.internal:8000` et évalue `alerts.yml` : configuration écrite, non exécutée.
- Grafana qui charge `olive.json` : non vérifié visuellement.
- `docker compose --profile monitoring up` : non exécuté.
