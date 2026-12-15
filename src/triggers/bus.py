"""Bus d'événements : un événement émis déclenche les actions (« déclencheurs ») qui y sont abonnées.

    bus.abonner("document_ajoute", "indexer", action, condition={"extension": [".pdf", ".md"]})
    bus.emettre("document_ajoute", chemin="data/rag/docs/fiche.pdf", extension=".pdf")

- Une action qui plante n'empêche ni les autres actions, ni l'appel d'origine (erreur journalisée).
- En mode asynchrone, les actions tournent dans un pool de threads : /ask ne ralentit pas.
- Chaque événement et chaque exécution sont écrits dans un journal JSONL (traçabilité / audit).
"""
import json
import logging
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("triggers")


class Evenement(str, Enum):
    DOCUMENT_AJOUTE = "document_ajoute"
    DOCUMENT_SUPPRIME = "document_supprime"
    INDEX_RECONSTRUIT = "index_reconstruit"
    PROMPT_VERSION_CREEE = "prompt_version_creee"
    PROMPT_ACTIVE = "prompt_active"
    QUESTION_RECUE = "question_recue"
    REPONSE_GENEREE = "reponse_generee"
    ERREUR_LLM = "erreur_llm"


EVENEMENTS = {e.value for e in Evenement}


@dataclass
class EvenementEmis:
    type: str
    donnees: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    horodatage: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))


@dataclass
class Execution:
    evenement_id: str
    evenement: str
    declencheur: str
    statut: str                 # "ok" | "erreur" | "ignore" (condition non remplie)
    duree_ms: int = 0
    resultat: Any = None
    erreur: str | None = None
    horodatage: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))


Action = Callable[[EvenementEmis], Any]


@dataclass
class Declencheur:
    nom: str
    evenement: str
    action: Action
    condition: dict | Callable[[dict], bool] | None = None
    actif: bool = True
    description: str = ""

    def accepte(self, donnees: dict) -> bool:
        """Condition : dict « champ: valeur attendue » (une liste = une des valeurs), ou une fonction."""
        if self.condition is None:
            return True
        if callable(self.condition):
            return bool(self.condition(donnees))
        for cle, attendu in self.condition.items():
            valeur = donnees.get(cle)
            if isinstance(attendu, list):
                if valeur not in attendu:
                    return False
            elif valeur != attendu:
                return False
        return True


def _serialisable(x):
    try:
        json.dumps(x)
        return x
    except (TypeError, ValueError):
        return repr(x)


class BusEvenements:
    def __init__(self, asynchrone: bool = True, journal: Path | None = None, max_workers: int = 2,
                 taille_historique: int = 300):
        self.asynchrone = asynchrone
        self.journal = Path(journal) if journal else None
        self._declencheurs: list[Declencheur] = []
        self._historique: deque[dict] = deque(maxlen=taille_historique)
        self._verrou = threading.Lock()
        self._verrou_journal = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="trigger") if asynchrone else None

    # ---------- abonnements ----------
    def abonner(self, evenement: str | Evenement, nom: str, action: Action, condition=None,
                actif: bool = True, description: str = "") -> Declencheur:
        evenement = Evenement(evenement).value                  # ValueError si événement inconnu
        d = Declencheur(nom, evenement, action, condition, actif, description)
        with self._verrou:
            self._declencheurs.append(d)
        return d

    def declencheurs(self, evenement: str | None = None) -> list[Declencheur]:
        with self._verrou:
            return [d for d in self._declencheurs if evenement is None or d.evenement == evenement]

    def activer(self, nom: str, actif: bool) -> bool:
        trouve = False
        for d in self.declencheurs():
            if d.nom == nom:
                d.actif, trouve = actif, True
        return trouve

    # ---------- émission ----------
    def emettre(self, evenement: str | Evenement, attendre: bool = False, **donnees) -> list[Execution | Future]:
        """Émet un événement. En mode asynchrone renvoie des Future, sauf si `attendre=True`."""
        evt = EvenementEmis(Evenement(evenement).value, {k: _serialisable(v) for k, v in donnees.items()})
        self._ecrire_journal({"nature": "evenement", **asdict(evt)})
        cibles = [d for d in self.declencheurs(evt.type) if d.actif]
        if self._pool is None:
            return [self._executer(d, evt) for d in cibles]
        futures = [self._pool.submit(self._executer, d, evt) for d in cibles]
        return [f.result() for f in futures] if attendre else futures

    def _executer(self, d: Declencheur, evt: EvenementEmis) -> Execution:
        debut = time.perf_counter()
        try:
            if not d.accepte(evt.donnees):
                ex = Execution(evt.id, evt.type, d.nom, "ignore")
            else:
                resultat = d.action(evt)
                ex = Execution(evt.id, evt.type, d.nom, "ok", resultat=_serialisable(resultat))
        except Exception as e:                                  # une action ne doit jamais tout faire tomber
            log.exception("Déclencheur %s en échec sur %s", d.nom, evt.type)
            ex = Execution(evt.id, evt.type, d.nom, "erreur", erreur=f"{type(e).__name__}: {e}")
        ex.duree_ms = int((time.perf_counter() - debut) * 1000)
        if ex.statut != "ignore":
            self._historique.append(asdict(ex))
            self._ecrire_journal({"nature": "execution", **asdict(ex)})
        return ex

    # ---------- journal ----------
    def _ecrire_journal(self, ligne: dict) -> None:
        if self.journal is None:
            return
        try:
            with self._verrou_journal:
                self.journal.parent.mkdir(parents=True, exist_ok=True)
                with open(self.journal, "a", encoding="utf-8") as f:
                    f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
        except OSError:
            log.exception("Impossible d'écrire le journal des événements")

    def historique(self, limite: int = 50) -> list[dict]:
        return list(self._historique)[-limite:][::-1]

    def fermer(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
