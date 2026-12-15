# Surveillance : rapport

> Squelette. Les résultats seront remplis avec les **chiffres réellement observés** (Phase 6). Aucun
> chiffre n'est inventé ici.

## Ce qui est mesuré

- **Journaux JSONL** (`logs/predictions.jsonl`) : une ligne par prédiction (horodatage, identifiant de
  requête, versions des modèles, classe et confiance du détecteur et du classifieur, fallback, incertitude,
  cohérence, latence, statistiques de l'image). Les erreurs sont dans `logs/errors.jsonl`.
- **Métriques Prometheus** (`/metrics`) : voir la liste dans [architecture.md](architecture.md#surveillance-prévu-phase-6).
- **Dérive** (Evidently) : part des variables en dérive par rapport à la référence (statistiques des images
  propres), rapport HTML et `reports/monitoring/latest.json`.

## Seuils d'alerte

| Alerte | Seuil | Durée | Fichier |
|---|---|---|---|
| API injoignable | `up == 0` | 2 min | `monitoring/prometheus/alerts.yml` |
| Taux d'incertains | > 30 % | 10 min | idem |
| Désaccord détecteur / classifieur | > 15 % | 10 min | idem |
| Latence p95 de `/predict` | > 1 s | 5 min | idem |
| Dérive | > 30 % des variables | 5 min | idem |

## Résultats observés

| Scénario | Heure | Taux d'incertains | Désaccord | Latence p95 | Dérive | Alerte déclenchée |
|---|---|---|---|---|---|---|
| clean (référence) | à compléter | à compléter | à compléter | à compléter | à compléter | à compléter |
| drift (progressif) | à compléter | à compléter | à compléter | à compléter | à compléter | à compléter |
