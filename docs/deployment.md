# Déploiement : du clone à la pile en marche

> Squelette. Les étapes marquées **(Phase 4)** ou **(Phase 5)** seront vérifiées quand ces phases seront
> terminées ; les commandes ci-dessous sont celles prévues.

## 1. Cloner et installer

```powershell
git clone https://github.com/Wahbijn/projet-olivier.git
cd projet-olivier
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

## 2. Configurer l'environnement

- Copier `.env.example` en `.env` (développement) ou `env/prod.env.example` en `env/prod.env`.
- Renseigner `MLFLOW_TRACKING_URI` et les identifiants (fournis par l'équipe, jamais dans Git).
- Placer `.dvc/config.local` (identifiants du remote DVC) à la racine du dépôt.

## 3. Récupérer données et modèles, puis reproduire le pipeline

```powershell
venv\Scripts\dvc.exe pull        # données, modèles et rapports depuis le remote
venv\Scripts\dvc.exe repro       # ou : recalcul complet, une seule commande
```

Sans `dvc pull` préalable, `dvc repro` recalcule tout (plusieurs heures sur GPU).

## 4. Enregistrer les modèles et promouvoir (Phase 3)

```powershell
venv\Scripts\python.exe scripts\register_models.py
venv\Scripts\python.exe -m src.models.promote
```

## 5. Lancer la pile

```powershell
docker compose --profile app up -d --build                          # API + interface
docker compose --profile app --profile monitoring up -d             # + Prometheus, Grafana
```

Vérifier : `http://localhost:8000/health` (API) et `http://localhost:8080` (interface).

## 6. Déploiement staging et production (Phase 7)

Les images sont publiées par `cd.yml` (voir [runner.md](runner.md)). Localement, une version précise
se déploie avec :

```powershell
.\scripts\deploy.ps1 -Environnement staging -Tag sha-xxxxxxx
.\scripts\deploy.ps1 -Environnement prod -Tag sha-xxxxxxx
```

En cas de problème : `.\scripts\rollback.ps1 -Environnement prod -Tag <version précédente>`.

## 7. Entraînement et surveillance (Phases 5 et 6)

- Entraînement manuel : `venv\Scripts\python.exe flows\entrainement_flow.py` (**Phase 5**).
- Surveillance : `venv\Scripts\python.exe flows\monitoring_flow.py` (**Phase 5**).
