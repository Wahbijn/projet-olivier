"""Hook commun aux flows Prefect : journalise clairement l'échec d'une tâche ou d'un flow, avec sa cause.

Utilisation : @task(..., on_failure=[journaliser_echec]) et @flow(..., on_failure=[journaliser_echec]).
Prefect appelle le hook avec (objet, run, état) ; le message part dans les logs du run.
"""
from prefect.flows import Flow
from prefect.logging import get_run_logger


def journaliser_echec(objet, run, state) -> None:
    genre = "flow" if isinstance(objet, Flow) else "tâche"
    cause = getattr(state, "message", None) or "cause inconnue (voir la trace du run)"
    get_run_logger().error("ÉCHEC %s « %s » (run %s) : %s", genre, objet.name, run.id, cause)
