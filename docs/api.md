# API d'analyse

Documentation interactive (générée par FastAPI, toujours à jour) : **`/docs`** (Swagger) et
`/redoc`. Cette page résume les routes et les formats ; le schéma exact fait foi dans Swagger.

## Routes

| Méthode | Route | Rôle | Statut |
|---|---|---|---|
| GET | `/health` | état du service, versions des modèles (détecteur et classifieur) | existant ; détail des modèles en **Phase 4** |
| POST | `/predict` | chaîne complète sur une photo (`fichier`, `heatmap`) | existant ; chaîne complète en **Phase 4** |
| POST | `/admin/reload` | recharge les champions du registre sans redémarrer (jeton `X-Admin-Token`) | **Phase 4** |
| GET | `/rag/health` | l'assistant est-il prêt | existant |
| POST | `/ask` | question sur une maladie, réponse sourcée | existant |
| GET | `/metrics` | métriques Prometheus | **Phase 6** |

## Codes d'erreur

- `400` : le fichier n'est pas une image lisible.
- `413` : fichier trop lourd (10 Mo maximum).
- `503` : le modèle n'est pas chargé (service dégradé, voir `/health`).
- `401` / `403` : jeton administrateur absent ou invalide (`/admin/reload`).

## Réponse de `/predict` (contrat cible, Phase 4)

```json
{
  "detection":      {"box": [x0, y0, x1, y1], "image_size": [w, h],
                     "yolo_class": "aculus", "yolo_confidence": 0.91, "fallback": false},
  "crop":           "<PNG base64 de la feuille recadrée>",
  "classification": {"classe": "aculus", "classe_predite": "aculus", "confiance": 0.87,
                     "incertain": false, "probabilites": {"healthy": 0.05, "aculus": 0.87, "peacock_spot": 0.08},
                     "seuil": 0.8},
  "heatmap":        "<PNG base64 Grad-CAM sur le recadrage>",
  "coherence":      {"accord": true, "yolo_class": "aculus", "classifieur_class": "aculus"},
  "versions":       {"detecteur":  {"nom": "olive-detector",  "version": "<n>", "alias": "champion", "source": "registry"},
                     "classifieur": {"nom": "olive-classifier", "version": "<n>", "alias": "champion", "source": "registry"}},
  "timings":        {"detection_ms": 12, "classification_ms": 35, "total_ms": 49}
}
```

Les valeurs ci-dessus sont des exemples de format, pas des résultats.

## Exemple d'appel

```powershell
curl.exe -F "fichier=@feuille.jpg" "http://localhost:8000/predict?heatmap=true"
```
