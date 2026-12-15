"""Surveillance des dossiers : un fichier déposé / modifié / supprimé à la main déclenche un événement.

- data/rag/docs/   : nouveau ou modifié -> document_ajoute ; supprimé -> document_supprime
- prompts/<nom>/   : nouveau fichier vN.yaml -> prompt_version_creee ; meta.yaml modifié -> prompt_active

Scrutation périodique (pas de dépendance type watchdog), lancée dans un thread par l'API si
`surveillance.actif: true` dans configs/triggers.yaml, ou seule :

    python -m src.triggers.surveiller            # Ctrl+C pour arrêter
"""
import logging
import threading
import time
from pathlib import Path

from src.rag.chargeur import EXTENSIONS
from src.prompts.registre import FICHIER_META, MOTIF_VERSION

from .bus import Evenement

log = logging.getLogger("triggers")


def _etat_docs(dossier: Path) -> dict[Path, tuple[int, int]]:
    if not dossier.exists():
        return {}
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in dossier.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS}


def _etat_prompts(dossier: Path) -> dict[Path, int]:
    if not dossier.exists():
        return {}
    return {p: p.stat().st_mtime_ns for p in dossier.glob("*/*.yaml")
            if p.name == FICHIER_META or MOTIF_VERSION.match(p.name)}


class Surveillant:
    def __init__(self, service, intervalle: float = 5.0, stabilite: float = 1.0):
        """`stabilite` : un fichier doit garder la même taille pendant ce délai (copie terminée)."""
        self.service = service
        self.intervalle, self.stabilite = intervalle, stabilite
        from src.rag.config import chemin_projet
        self.docs = chemin_projet(service.config["docs_dir"])
        self.prompts = service.registre.dossier
        self._docs, self._prompts = _etat_docs(self.docs), _etat_prompts(self.prompts)
        self._arret = threading.Event()
        self._thread: threading.Thread | None = None
        self._verrou = threading.Lock()

    def connaitre(self, chemin: Path | None = None) -> None:
        """À appeler quand l'API vient elle-même d'émettre l'événement (évite un doublon).
        Sans argument : resynchronise seulement l'état des prompts."""
        with self._verrou:
            if chemin is None:
                pass
            elif chemin.exists():
                self._docs[chemin] = (chemin.stat().st_mtime_ns, chemin.stat().st_size)
            else:
                self._docs.pop(chemin, None)
            self._prompts = _etat_prompts(self.prompts)

    def verifier(self) -> list[tuple[str, dict]]:
        """Un passage de scrutation. Renvoie les événements émis (utile aux tests)."""
        emis = []
        with self._verrou:
            docs = _etat_docs(self.docs)
            for chemin, (mtime, taille) in docs.items():
                if self._docs.get(chemin) == (mtime, taille):
                    continue
                if self.stabilite and time.time() - mtime / 1e9 < self.stabilite:
                    docs[chemin] = self._docs.get(chemin)   # copie peut-être en cours : on repassera
                    continue
                emis.append((Evenement.DOCUMENT_AJOUTE.value, {"chemin": str(chemin), "document_id": chemin.stem,
                             "extension": chemin.suffix.lower(), "source": "surveillance",
                             "modifie": chemin in self._docs}))
            for chemin in set(self._docs) - set(docs):
                emis.append((Evenement.DOCUMENT_SUPPRIME.value, {"document_id": chemin.stem, "source": "surveillance"}))
            self._docs = {k: v for k, v in docs.items() if v is not None}

            prompts = _etat_prompts(self.prompts)
            for chemin, mtime in prompts.items():
                if self._prompts.get(chemin) == mtime:
                    continue
                nom = chemin.parent.name
                if chemin.name == FICHIER_META:
                    if chemin in self._prompts:
                        try:
                            v = self.service.registre.info(nom).version_active
                        except Exception:
                            v = None
                        emis.append((Evenement.PROMPT_ACTIVE.value, {"nom": nom, "version": v, "source": "surveillance"}))
                elif chemin not in self._prompts and (m := MOTIF_VERSION.match(chemin.name)):
                    emis.append((Evenement.PROMPT_VERSION_CREEE.value,
                                 {"nom": nom, "version": int(m.group(1)), "source": "surveillance", "activee": False}))
            self._prompts = prompts

        for evt, donnees in emis:
            log.info("Surveillance : %s %s", evt, donnees)
            self.service.bus.emettre(evt, **donnees)
        return emis

    def _boucle(self):
        while not self._arret.wait(self.intervalle):
            try:
                self.verifier()
            except Exception:
                log.exception("Erreur pendant la surveillance des dossiers")

    def demarrer(self) -> "Surveillant":
        self._thread = threading.Thread(target=self._boucle, name="surveillance", daemon=True)
        self._thread.start()
        return self

    def arreter(self) -> None:
        self._arret.set()
        if self._thread:
            self._thread.join(timeout=self.intervalle + 1)


def main():
    from src.rag.config import charger_config_rag
    from src.rag.pipeline import charger_assistant
    from .service import creer_service

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = charger_config_rag()
    service = creer_service(config)
    try:
        service.assistant = charger_assistant(config, registre=service.registre)
    except FileNotFoundError:
        print("Index absent : il sera construit au premier document ajouté.")
    intervalle = float(service.config_triggers.get("surveillance", {}).get("intervalle_secondes", 5))
    s = Surveillant(service, intervalle).demarrer()
    print(f"Surveillance de {s.docs} et {s.prompts} toutes les {intervalle:.0f} s (Ctrl+C pour arrêter).")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        s.arreter()
        service.fermer()


if __name__ == "__main__":
    main()
