"""Simule du trafic vers l'API /predict pour alimenter les journaux, les métriques et le suivi de dérive.

Scénarios (photos du test, data/interim/detection_manifest.csv) :
  clean  : photos d'origine
  drift  : corruptions de src/evaluation/corruptions.py, sévérité progressive (1 -> 3) au fil des requêtes
  mixed  : une requête sur deux est corrompue

Exemples :
    python scripts/simulate_traffic.py --scenario clean --rate 2 --n 200
    python scripts/simulate_traffic.py --scenario drift --rate 2 --n 200 --url http://127.0.0.1:8000
"""
import argparse
import io
import statistics
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import httpx  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.evaluation.corruptions import appliquer, generateur_pour  # noqa: E402
from src.utils import charger_params  # noqa: E402

SCENARIOS = ("clean", "drift", "mixed")


def photos_test() -> list[Path]:
    manifeste = pd.read_csv(RACINE / "data" / "interim" / "detection_manifest.csv")
    test = manifeste[manifeste["split"] == "test"]
    return [RACINE / c for c in test["chemin"]]


def image_envoyee(chemin: Path, i: int, n: int, drift: bool, corruptions: dict, graine: int) -> bytes:
    """Photo JPEG envoyée à l'API. En dérive : type de corruption tournant, sévérité croissante avec i/n."""
    img = Image.open(chemin).convert("RGB")
    if drift:
        types = list(corruptions)
        type_ = types[i % len(types)]
        sev_idx = 1 + min(2, (3 * i) // max(1, n))        # 1 au début, 3 à la fin
        valeur = corruptions[type_][sev_idx - 1]
        img = appliquer(img, type_, valeur, generateur_pour(graine, types.index(type_), sev_idx, i))
    tampon = io.BytesIO()
    img.save(tampon, format="JPEG", quality=95)
    return tampon.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Trafic simulé vers /predict")
    parser.add_argument("--scenario", choices=SCENARIOS, default="clean")
    parser.add_argument("--rate", type=float, default=1.0, help="requêtes par seconde")
    parser.add_argument("--n", type=int, default=100, help="nombre total de requêtes")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--suivi-toutes", type=int, default=0,
                        help="lancer le flow de suivi de dérive toutes les N requêtes (0 : jamais)")
    args = parser.parse_args()

    params = charger_params()
    corruptions = params["robustesse"]["corruptions"]
    graine = params["robustesse"]["seed"]
    photos = photos_test()
    intervalle = 1.0 / args.rate if args.rate > 0 else 0.0

    latences, erreurs = [], 0
    with httpx.Client(base_url=args.url, timeout=30.0) as client:
        for i in range(args.n):
            debut = time.perf_counter()
            drift = args.scenario == "drift" or (args.scenario == "mixed" and i % 2 == 1)
            octets = image_envoyee(photos[i % len(photos)], i, args.n, drift, corruptions, graine)
            try:
                r = client.post("/predict", files={"fichier": ("photo.jpg", octets, "image/jpeg")})
                if r.status_code != 200:
                    erreurs += 1
                    print(f"requête {i} : HTTP {r.status_code}")
            except httpx.HTTPError as e:
                erreurs += 1
                print(f"requête {i} : {e}")
            latences.append((time.perf_counter() - debut) * 1000)
            if args.suivi_toutes and (i + 1) % args.suivi_toutes == 0:
                from flows.monitoring_flow import (
                    monitoring_flow,  # import tardif : Prefect n'est pas requis sans --suivi-toutes
                )
                monitoring_flow()
            reste = intervalle - (time.perf_counter() - debut)
            if reste > 0:
                time.sleep(reste)

    ordre = sorted(latences)
    p95 = ordre[max(0, int(round(0.95 * len(ordre))) - 1)] if ordre else float("nan")
    print(f"scénario={args.scenario} requêtes={args.n} erreurs={erreurs} "
          f"latence_mediane_ms={statistics.median(latences):.0f} latence_p95_ms={p95:.0f}")


if __name__ == "__main__":
    main()
