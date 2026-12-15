# Runner GitHub auto-hébergé (Windows, ce PC)

Les workflows `cd.yml` (déploiement) et `ct.yml` (entraînement continu) tournent sur un **runner
auto-hébergé**, c'est-à-dire ce PC : il a accès au GPU, à Docker Desktop et au remote DVC. Les
workflows `ci.yml` (lint, tests, builds) restent sur les runners GitHub standards.

Ce document n'est **pas exécuté automatiquement** : l'enregistrement du runner, les secrets et les
environnements se font à la main dans l'interface GitHub (étapes ci-dessous).

## 1. Prérequis sur le PC

- Docker Desktop (moteur Linux, WSL 2) et `docker compose` v2.
- Git, PowerShell 7 (`pwsh`), Python 3.11 dans `venv\` du dépôt (`pip install -r requirements.txt`).
- Pilote NVIDIA et runtime GPU pour Docker si l'entraînement se fait dans l'image `Dockerfile.train`.
- Le dépôt cloné dans un dossier **fixe** (ici `D:\dev\projet-olivier`), avec `.dvc/config.local`
  (identifiants du remote DVC) et `.env` (MLflow) : ces fichiers ne sont jamais versionnés.
- Les fichiers d'environnement réels : `env/staging.env` et `env/prod.env`, créés à partir des
  `env/*.env.example`.

## 2. Enregistrer le runner

Dans GitHub : **Settings → Actions → Runners → New self-hosted runner → Windows x64**. GitHub affiche
une commande `config.cmd` avec un jeton court : la coller dans un dossier dédié (par exemple
`D:\actions-runner`), en gardant ces réponses :

- labels : `olive-deploy` pour le déploiement, `olive-train` pour l'entraînement (les deux peuvent
  être donnés au même runner) ;
- nom du runner : `olive-ce-pc` ;
- dossier de travail par défaut.

Puis installer le runner comme service Windows, pour qu'il tourne sans session ouverte :

```powershell
cd D:\actions-runner
.\svc.cmd install
.\svc.cmd start
```

Le runner doit apparaître « Idle » dans Settings → Actions → Runners.

## 3. Secrets et variables (GitHub)

| Nom | Type | Utilisé par | Valeur |
|---|---|---|---|
| `GHCR_TOKEN` | secret | `cd.yml` (connexion à GHCR sur le runner) | jeton personnel avec la permission `read:packages` |
| `API_ADMIN_TOKEN` | secret | `cd.yml` (smoke test, `/admin/reload`) | même valeur que dans `env/<env>.env` |
| `MLFLOW_TRACKING_URI` | secret | `ct.yml` | URI du suivi MLflow (serveur partagé) |
| `MLFLOW_TRACKING_USERNAME` / `_PASSWORD` | secrets | `ct.yml` | identifiants MLflow |
| `VITE_API_URL` | variable | `cd.yml` (build de l'interface) | URL publique de l'API vue par le navigateur |

Le jeton `GITHUB_TOKEN` suffit pour pousser sur GHCR depuis GitHub-hosted ; le runner local, lui,
a besoin de `GHCR_TOKEN` pour tirer les images privées.

## 4. Environnements

Dans **Settings → Environments** :

- `staging` : aucune règle (déploiement automatique après le build sur `main`) ;
- `production` : **Required reviewers** = vous-même. C'est l'approbation manuelle avant la prod.

## 5. Vérifier

1. Un push sur `main` lance `CD` : le job `build-push` doit publier `olive-api` et `olive-frontend`
   sur GHCR, taggés `sha-xxxxxxx` et `latest`.
2. `deploy-staging` tourne sur le runner et répond `OK : sha-xxxxxxx déployé en staging`.
3. `deploy-prod` attend l'approbation ; après approbation, il répond `OK` sur le port 8000.
4. En cas d'échec du smoke test, `scripts/deploy.ps1` remet la version précédente (`deploy/state/<env>.tag`).

## 6. Limites connues

- Le runner est un PC : la prod s'arrête quand le PC est éteint. Acceptable pour un projet de cours,
  pas pour un service réel.
- Le lien « Système / MLOps » de l'interface pointe vers des URL locales (`localhost`) : elles ne
  fonctionnent que depuis ce PC.
