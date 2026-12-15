"""Assemble le registre de prompts, le bus d'événements et les déclencheurs décrits dans configs/triggers.yaml."""
import logging
import threading
from pathlib import Path

import yaml

from src.prompts.registre import RegistrePrompts
from src.rag.config import RACINE, chemin_projet

from .actions import FABRIQUES
from .bus import BusEvenements, Evenement

CHEMIN_TRIGGERS = RACINE / "configs" / "triggers.yaml"
log = logging.getLogger("triggers")


def charger_config_triggers(chemin: Path = CHEMIN_TRIGGERS) -> dict:
    if not Path(chemin).exists():
        return {}
    with open(chemin, encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("triggers", {})


class ServiceTriggers:
    def __init__(self, config_rag: dict, config_triggers: dict, asynchrone: bool | None = None):
        self.config = config_rag
        self.config_triggers = config_triggers
        self.verrou_index = threading.RLock()
        self.assistant = None                         # AssistantRAG, renseigné une fois l'index chargé
        self.surveillant = None                       # Surveillant (thread), si la surveillance est active
        asynchrone = config_triggers.get("asynchrone", True) if asynchrone is None else asynchrone
        journal = config_triggers.get("journal")
        self.bus = BusEvenements(asynchrone=asynchrone, journal=chemin_projet(journal) if journal else None,
                                 max_workers=int(config_triggers.get("max_workers", 2)))
        p = config_rag.get("prompts", {})
        self.registre = RegistrePrompts(chemin_projet(p.get("dossier", "prompts")),
                                        notifier=self._notifier_registre)
        self._initialiser_prompt_systeme(p.get("systeme", "systeme_rag"))
        self._abonner(config_triggers.get("declencheurs", []))

    def _notifier_registre(self, evenement: str, donnees: dict) -> None:
        if self.surveillant is not None:              # le changement vient de nous : pas de doublon
            self.surveillant.connaitre()
        self.bus.emettre(evenement, **donnees)

    def demarrer_surveillance(self):
        from .surveiller import Surveillant
        s = self.config_triggers.get("surveillance", {})
        self.surveillant = Surveillant(self, float(s.get("intervalle_secondes", 5))).demarrer()
        return self.surveillant

    def _initialiser_prompt_systeme(self, nom: str) -> None:
        from src.rag.pipeline import PROMPT_SYSTEME
        self.registre.initialiser(nom, PROMPT_SYSTEME, variables_requises=["langue"],
                                  description="Prompt système de l'assistant agronomique RAG (Zitouna).")

    def _abonner(self, declencheurs: list[dict]) -> None:
        for d in declencheurs:
            nom, action = d["nom"], d["action"]
            if action not in FABRIQUES:
                raise ValueError(f"Déclencheur {nom!r} : action inconnue {action!r} ({', '.join(sorted(FABRIQUES))}).")
            if not d.get("actif", True) and action == "webhook" and "url" not in d.get("parametres", {}):
                continue                                  # webhook d'exemple désactivé, sans URL
            fonction = FABRIQUES[action](self, d.get("parametres", {}) or {})
            self.bus.abonner(d["evenement"], nom, fonction, d.get("si"), d.get("actif", True),
                             d.get("description", ""))

    # ---------- utilitaires partagés par les actions ----------
    def reconstruire_index(self, cause: str = "") -> dict:
        """Reconstruction complète + (re)chargement de l'assistant."""
        from src.rag.construire_index import construire
        from src.rag.pipeline import charger_assistant
        with self.verrou_index:
            embedder = self.assistant.embedder if self.assistant else None
            index = construire(self.config, embedder)
            if self.assistant is not None:
                self.assistant.index = index
            else:
                self.assistant = charger_assistant(self.config, registre=self.registre)
        self.bus.emettre(Evenement.INDEX_RECONSTRUIT, mode="complet", cause=cause, total=len(index))
        return {"mode": "complet", "total": len(index)}

    def fermer(self) -> None:
        if self.surveillant is not None:
            self.surveillant.arreter()
        self.bus.fermer()


def creer_service(config_rag: dict, config_triggers: dict | None = None,
                  asynchrone: bool | None = None) -> ServiceTriggers:
    return ServiceTriggers(config_rag, charger_config_triggers() if config_triggers is None else config_triggers,
                           asynchrone)
