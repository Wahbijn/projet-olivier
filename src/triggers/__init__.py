"""Triggers : événements (document ajouté, prompt modifié, question reçue...) -> actions automatiques."""
from .bus import BusEvenements, Evenement, EvenementEmis

__all__ = ["BusEvenements", "Evenement", "EvenementEmis"]
