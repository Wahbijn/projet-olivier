"""Métriques Prometheus de l'API. Les noms correspondent à monitoring/prometheus/alerts.yml
et à monitoring/grafana/dashboards/olive.json. La requête HTTP (http_request_duration_seconds)
est fournie par prometheus-fastapi-instrumentator (voir api/main.py)."""
import json

from prometheus_client import Counter, Histogram
from prometheus_client.core import GaugeMetricFamily

from src.utils import RACINE

PREDICTIONS = Counter("olive_predictions_total", "Prédictions réussies", ["classe"])
INCERTAINS = Counter("olive_uncertain_total", "Prédictions sous le seuil de confiance")
DESACCORDS = Counter("olive_disagreement_total", "Désaccords détecteur / classifieur")
FALLBACKS = Counter("olive_fallback_total", "Aucune feuille détectée : image entière analysée")
ERREURS = Counter("olive_errors_total", "Erreurs de prédiction", ["etape"])
CONFIANCE = Histogram("olive_confidence", "Confiance du classifieur",
                      buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0))
TEMPS = Histogram("olive_inference_seconds", "Temps d'inférence par étape", ["etape"],
                  buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0))

FICHIER_DERIVE = RACINE / "reports" / "monitoring" / "latest.json"


def observer(resultat: dict) -> None:
    """Met à jour les compteurs à partir d'une réponse de Predicteur.predire."""
    cl = resultat["classification"]
    PREDICTIONS.labels(classe=cl["classe"]).inc()
    CONFIANCE.observe(float(cl["confiance"]))
    if cl["incertain"]:
        INCERTAINS.inc()
    if not resultat["coherence"]["accord"]:
        DESACCORDS.inc()
    if resultat["detection"]["fallback"]:
        FALLBACKS.inc()
    for etape, cle in [("detection", "detection_ms"), ("classification", "classification_ms"),
                       ("total", "total_ms")]:
        TEMPS.labels(etape=etape).observe(resultat["timings"][cle] / 1000.0)


class CollecteurDerive:
    """olive_drift_share : part des variables en dérive, lue dans reports/monitoring/latest.json
    au moment de chaque scrape Prometheus (le rapport est produit par flows/monitoring_flow.py)."""

    def collect(self):
        part = 0.0
        try:
            part = float(json.loads(FICHIER_DERIVE.read_text(encoding="utf-8"))["part_derive"])
        except (OSError, ValueError, KeyError):
            pass
        yield GaugeMetricFamily("olive_drift_share", "Part des variables en dérive (Evidently / KS)",
                                value=part)


def enregistrer_collecteur_derive(registre) -> None:
    registre.register(CollecteurDerive())
