# Démonstration en 10 minutes

> Squelette : les commandes sont celles du dépôt ; les captures et les chiffres seront ajoutés une
> fois les phases 4 à 6 terminées.

Ordre de présentation et ce qu'on montre à l'écran à chaque étape.

| # | Minutes | Montrer | Commande ou action |
|---|---|---|---|
| 1 | 0–1 | DVC : graphe du pipeline et paramètres | `venv\Scripts\dvc.exe dag` ; ouvrir `dvc.yaml` et `params.yaml` |
| 2 | 1–3 | Suivi et registre MLflow : expériences, champion, pourquoi | `venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| 3 | 3–4 | Flux Prefect en direct | Prefect UI (`http://localhost:4200`), lancer le flux d'entraînement sans changement |
| 4 | 4–5 | Conteneurs | `docker compose --profile app up -d` ; `docker compose ps` |
| 5 | 5–6 | CI/CD/CT sur GitHub | onglet Actions : `CI`, `CD` (staging puis prod), `CT` |
| 6 | 6–7 | Code | `src/models/train.py`, `src/features/recadrage.py`, `api/main.py` |
| 7 | 7–8 | Interface : une photo | `http://localhost:8080` : boîte YOLO → recadrage → classe → Grad-CAM |
| 8 | 8–10 | Grafana et dérive | `python scripts\simulate_traffic.py --scenario drift` ; tableau de bord et alerte |

## Points à dire

- Pourquoi un test de robustesse plutôt qu'un jeu externe : [architecture.md](architecture.md).
- Pourquoi le champion est celui-là : `reports/classification/selection.json`.
- Lecture du KS = 1,0 : [architecture.md](architecture.md#lecture-du-test-ks-luminosité--d--10).
