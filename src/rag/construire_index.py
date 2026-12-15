"""Construit l'index RAG à partir des documents de data/rag/docs.

    python -m src.rag.construire_index
"""
from collections import Counter

from .chargeur import charger_documents
from .config import charger_config_rag, chemin_projet
from .decoupage import decouper_documents
from .embeddings import creer_embedder
from .index import Index


def construire(config: dict | None = None, embedder=None) -> Index:
    """Reconstruit tout l'index depuis docs_dir et l'enregistre. Renvoie l'index construit."""
    config = config or charger_config_rag()
    dossier = chemin_projet(config["docs_dir"])
    print(f"Lecture des documents dans {dossier} ...")
    documents = charger_documents(dossier, chemin_projet(config["sources"]))
    if not documents:
        raise FileNotFoundError("Aucun document exploitable. Lancer d'abord : python -m src.rag.telecharger "
                         "(ou déposer des PDF / HTML dans ce dossier).")

    d = config["decoupage"]
    passages = decouper_documents(documents, d["taille"], d["chevauchement"])
    compte = Counter(p.document_id for p in passages)
    for doc in documents:
        print(f"  {doc.id:<35} {len(doc.texte):>8} caractères -> {compte[doc.id]:>3} passages")

    print(f"Calcul des embeddings de {len(passages)} passages ({config['embeddings'].get('modele', config['embeddings']['fournisseur'])}) ...")
    embedder = embedder or creer_embedder(config["embeddings"])
    index = Index.construire(passages, embedder)
    index.sauvegarder(chemin_projet(config["index_dir"]))
    print(f"Index enregistré dans {chemin_projet(config['index_dir'])} ({len(index)} passages).")
    return index


def main():
    try:
        construire()
    except FileNotFoundError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
