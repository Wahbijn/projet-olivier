"""Actions déclenchables par les événements (référencées par leur nom dans configs/triggers.yaml).

Chaque fabrique reçoit le `service` (accès à l'assistant, au registre, à la config) et les `parametres`
du déclencheur, et renvoie la fonction `action(evenement) -> résultat` appelée par le bus.
"""
import json
import re
import threading
from pathlib import Path

import yaml

from src.rag.chargeur import charger_document, lire_metadonnees
from src.rag.config import chemin_projet
from src.rag.decoupage import decouper_documents

from .bus import EvenementEmis, Evenement

FABRIQUES = {}


def action(nom):
    def enregistrer(f):
        FABRIQUES[nom] = f
        return f
    return enregistrer


def _ajouter_jsonl(chemin: Path, ligne: dict, verrou: threading.Lock) -> None:
    with verrou:
        chemin.parent.mkdir(parents=True, exist_ok=True)
        with open(chemin, "a", encoding="utf-8") as f:
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")


# =====================================================================
# Documents -> index
# =====================================================================
@action("reindexer_document")
def fabrique_reindexer_document(service, parametres):
    """document_ajoute : découpe + embeddings du SEUL document ajouté, puis remplacement à chaud de l'index.
    Si l'index n'existe pas encore, reconstruit tout."""

    def executer(evt: EvenementEmis):
        chemin = Path(evt.donnees["chemin"])
        config = service.config
        with service.verrou_index:
            assistant = service.assistant
            if assistant is None:
                return service.reconstruire_index(cause=f"document_ajoute:{chemin.name}")
            doc = charger_document(chemin, lire_metadonnees(chemin_projet(config["sources"])))
            if doc is None:
                return {"indexe": False, "raison": "document illisible, vide ou trop court"}
            d = config["decoupage"]
            passages = decouper_documents([doc], d["taille"], d["chevauchement"])
            nouvel_index = assistant.index.avec_passages(passages, assistant.embedder)
            nouvel_index.sauvegarder(chemin_projet(config["index_dir"]))
            assistant.index = nouvel_index                  # échange atomique de la référence
        service.bus.emettre(Evenement.INDEX_RECONSTRUIT, mode="incremental", document_id=doc.id,
                            passages_ajoutes=len(passages), total=len(nouvel_index))
        return {"indexe": True, "document_id": doc.id, "passages": len(passages), "total": len(nouvel_index)}

    return executer


@action("retirer_document")
def fabrique_retirer_document(service, parametres):
    def executer(evt: EvenementEmis):
        doc_id = evt.donnees["document_id"]
        with service.verrou_index:
            assistant = service.assistant
            if assistant is None:
                return {"retire": False, "raison": "index non chargé"}
            avant = len(assistant.index)
            nouvel_index = assistant.index.sans_document(doc_id)
            nouvel_index.sauvegarder(chemin_projet(service.config["index_dir"]))
            assistant.index = nouvel_index
        service.bus.emettre(Evenement.INDEX_RECONSTRUIT, mode="retrait", document_id=doc_id,
                            total=len(nouvel_index))
        return {"retire": True, "passages_retires": avant - len(nouvel_index)}

    return executer


@action("reconstruire_index")
def fabrique_reconstruire_index(service, parametres):
    def executer(evt: EvenementEmis):
        with service.verrou_index:
            return service.reconstruire_index(cause=evt.type)
    return executer


# =====================================================================
# Prompts
# =====================================================================
MOTIF_CITATION = re.compile(r"\[(\d+)\]")
MOTIF_DOSE = re.compile(r"\b\d+(?:[.,]\d+)?\s?(?:g|kg|mg|ml|l|cl|%|ppm|g/l|ml/l|kg/ha|l/ha)\b", re.I)


def verifier_reponse(texte: str, nb_sources: int, max_mots: int) -> list[str]:
    """Règles du prompt système vérifiables automatiquement sur une réponse."""
    problemes = []
    citations = [int(n) for n in MOTIF_CITATION.findall(texte)]
    if not citations:
        problemes.append("aucune source citée")
    elif any(n < 1 or n > nb_sources for n in citations):
        problemes.append("cite une source inexistante")
    if len(texte.split()) > max_mots:
        problemes.append(f"trop longue ({len(texte.split())} mots > {max_mots})")
    if MOTIF_DOSE.search(texte):
        problemes.append("contient une dose / concentration")
    return problemes


@action("evaluer_prompt")
def fabrique_evaluer_prompt(service, parametres):
    """prompt_version_creee : contrôles statiques (+ jeu de questions passé au LLM si `appeler_llm`).

    Paramètres : contient (mots qui doivent rester dans le prompt), appeler_llm, jeu (YAML de questions),
    max_mots, seuil (part de questions réussies), activer_si_valide.
    """
    contient = parametres.get("contient", [])
    appeler_llm = parametres.get("appeler_llm", False)
    jeu = chemin_projet(parametres.get("jeu", "data/prompts/jeu_evaluation.yaml"))
    max_mots = int(parametres.get("max_mots", 200))
    seuil = float(parametres.get("seuil", 0.8))
    activer_si_valide = parametres.get("activer_si_valide", False)

    def executer(evt: EvenementEmis):
        nom, version = evt.donnees["nom"], int(evt.donnees["version"])
        reg = service.registre
        v = reg.obtenir(nom, version)
        rapport = {"statique": [], "questions": [], "score": None}

        rapport["statique"] += reg.valider(nom, v.contenu)
        rapport["statique"] += [f"Garde-fou supprimé : « {m} » absent du prompt." for m in contient
                                if m not in v.contenu]

        assistant = service.assistant
        if appeler_llm and assistant is not None and nom == assistant.nom_prompt and jeu.exists():
            with open(jeu, encoding="utf-8") as f:
                cas = (yaml.safe_load(f) or {}).get("questions", [])
            reussis = 0
            for c in cas:
                try:
                    rep = assistant.repondre(c["question"], c.get("classe"), c.get("confiance"),
                                             c.get("langue", "fr"), version_prompt=version)
                except Exception as e:                       # LLM indisponible : on note l'échec du cas
                    rapport["questions"].append({"question": c["question"], "ok": False, "erreur": str(e)})
                    continue
                attendu = c.get("attendu", "reponse")
                if attendu == "refus":
                    problemes = [] if rep.refuse else ["aurait dû être refusée"]
                elif rep.refuse:
                    problemes = ["refusée à tort (aucun passage pertinent)"]
                else:
                    problemes = verifier_reponse(rep.texte, len(rep.sources), max_mots)
                reussis += not problemes
                rapport["questions"].append({"question": c["question"], "ok": not problemes,
                                             "problemes": problemes, "reponse": rep.texte[:400]})
            rapport["score"] = round(reussis / len(cas), 3) if cas else None

        valide = not rapport["statique"] and (rapport["score"] is None or rapport["score"] >= seuil)
        evaluation = {"valide": valide, "llm": rapport["score"] is not None, "evenement": evt.id, **rapport}
        reg.enregistrer_evaluation(nom, version, evaluation)

        active = False
        if valide and activer_si_valide and not evt.donnees.get("activee"):
            reg.activer(nom, version)
            active = True
        return {"valide": valide, "score": rapport["score"], "problemes": rapport["statique"], "activee": active}

    return executer


@action("metriques_prompt")
def fabrique_metriques_prompt(service, parametres):
    """reponse_generee : agrège par version de prompt (volume, refus, latence, jetons) -> comparaison des versions."""
    chemin = chemin_projet(parametres.get("fichier", "logs/metriques_prompts.json"))
    verrou = threading.Lock()

    def executer(evt: EvenementEmis):
        d = evt.donnees
        cle = f"{d.get('prompt_nom') or 'fige'}:v{d.get('prompt_version')}"
        with verrou:
            stats = json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}
            s = stats.setdefault(cle, {"reponses": 0, "refus": 0, "duree_ms_total": 0, "jetons_sortie_total": 0,
                                       "appels_llm": 0})
            s["reponses"] += 1
            s["refus"] += bool(d.get("refuse"))
            if not d.get("refuse"):
                s["appels_llm"] += 1
                s["duree_ms_total"] += d.get("duree_ms") or 0
                s["jetons_sortie_total"] += d.get("jetons_sortie") or 0
            chemin.parent.mkdir(parents=True, exist_ok=True)
            chemin.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"cle": cle, "reponses": s["reponses"]}

    return executer


# =====================================================================
# Questions
# =====================================================================
@action("enregistrer_question")
def fabrique_enregistrer_question(service, parametres):
    """Archive les questions (JSONL) : futur jeu d'évaluation, suivi des sujets demandés."""
    chemin = chemin_projet(parametres.get("fichier", "logs/questions.jsonl"))
    champs = parametres.get("champs", ["question", "classe", "langue", "refuse", "pertinence", "prompt_version"])
    verrou = threading.Lock()

    def executer(evt: EvenementEmis):
        _ajouter_jsonl(chemin, {"horodatage": evt.horodatage, "evenement": evt.type,
                                **{k: evt.donnees.get(k) for k in champs if k in evt.donnees}}, verrou)
        return {"fichier": str(chemin)}

    return executer


@action("signaler_lacune")
def fabrique_signaler_lacune(service, parametres):
    """reponse_generee + refuse : la question n'a trouvé aucun document -> lacune du corpus à combler.
    Au-delà de `seuil_alerte` questions refusées, un avertissement est écrit dans les logs de l'API."""
    import logging
    chemin = chemin_projet(parametres.get("fichier", "logs/questions_sans_reponse.jsonl"))
    seuil_alerte = int(parametres.get("seuil_alerte", 20))
    verrou, compteur = threading.Lock(), {"n": 0}

    def executer(evt: EvenementEmis):
        _ajouter_jsonl(chemin, {"horodatage": evt.horodatage, "question": evt.donnees.get("question"),
                                "classe": evt.donnees.get("classe"), "pertinence": evt.donnees.get("pertinence")},
                       verrou)
        compteur["n"] += 1
        if compteur["n"] % seuil_alerte == 0:
            logging.getLogger("uvicorn.error").warning(
                "%d questions sans réponse depuis le démarrage : enrichir le corpus (%s)", compteur["n"], chemin)
        return {"sans_reponse": compteur["n"]}

    return executer


# =====================================================================
# Générique
# =====================================================================
@action("webhook")
def fabrique_webhook(service, parametres):
    """POST JSON de l'événement vers une URL (Slack, n8n, Zapier, CI...). Paramètre : url, delai."""
    url, delai = parametres["url"], float(parametres.get("delai", 5))

    def executer(evt: EvenementEmis):
        import httpx
        rep = httpx.post(url, json={"evenement": evt.type, "id": evt.id, "horodatage": evt.horodatage,
                                    "donnees": evt.donnees}, timeout=delai)
        rep.raise_for_status()
        return {"code": rep.status_code}

    return executer
