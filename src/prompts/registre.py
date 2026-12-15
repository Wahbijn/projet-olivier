"""Registre de prompts versionnés.

Chaque prompt a son dossier, lisible et suivi par Git (les diffs se relisent en revue de code) :

    prompts/
      systeme_rag/
        meta.yaml      # description, variables requises, version active
        v1.yaml        # contenu + auteur, message, date, empreinte, version parente, évaluation
        v2.yaml

Règles :
- une version publiée n'est jamais modifiée (seule son « évaluation » peut être complétée) ;
- une nouvelle version identique à une version existante est refusée ;
- toute version doit contenir les variables requises (ex. {langue}) et aucune variable inconnue ;
- « activer » une ancienne version = retour arrière (rollback) instantané, sans redémarrer l'API.

Le registre relit les fichiers modifiés sur disque (cache basé sur la date de modification) : un
`git pull` ou une modification à la main est pris en compte sans redémarrage.
"""
import difflib
import hashlib
import re
import string
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import yaml

NOM_VALIDE = re.compile(r"^[a-z0-9][a-z0-9_\-]{1,63}$")
FICHIER_META = "meta.yaml"
MOTIF_VERSION = re.compile(r"^v(\d+)\.yaml$")


class ErreurPrompt(ValueError):
    """Opération invalide sur le registre (contenu invalide, doublon...)."""


class PromptIntrouvable(ErreurPrompt):
    """Prompt ou version inexistant."""


@dataclass
class VersionPrompt:
    nom: str
    version: int
    contenu: str
    auteur: str
    message: str
    cree_le: str
    empreinte: str
    parent: int | None = None
    evaluation: dict | None = None
    active: bool = False

    def rendre(self, **variables) -> str:
        return self.contenu.format(**variables)


@dataclass
class InfoPrompt:
    nom: str
    description: str
    variables_requises: list[str]
    version_active: int | None
    nb_versions: int
    versions: list[int] = field(default_factory=list)


def empreinte(contenu: str) -> str:
    return hashlib.sha256(contenu.strip().encode("utf-8")).hexdigest()[:12]


def variables_du_modele(contenu: str) -> set[str]:
    """Noms des variables `{x}` d'un modèle str.format ; lève ErreurPrompt si la syntaxe est cassée."""
    try:
        return {champ.split(".")[0].split("[")[0]
                for _, champ, _, _ in string.Formatter().parse(contenu) if champ}
    except ValueError as e:
        raise ErreurPrompt(f"Accolades mal formées dans le prompt ({e}). "
                           "Pour une accolade littérale, écrire {{ ou }}.") from e


class _DumperLisible(yaml.SafeDumper):
    """Texte multi-ligne en bloc littéral « | » : fichiers lisibles et diffs Git propres."""


def _str_lisible(dumper, valeur: str):
    style = "|" if "\n" in valeur else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", valeur, style=style)


_DumperLisible.add_representer(str, _str_lisible)


def _maintenant() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RegistrePrompts:
    def __init__(self, dossier: Path, notifier: Callable[[str, dict], None] | None = None):
        """`notifier(evenement, donnees)` est appelé après chaque création / activation (triggers)."""
        self.dossier = Path(dossier)
        self.notifier = notifier
        self._verrou = threading.RLock()
        self._cache: dict[Path, tuple[int, dict]] = {}

    # ---------- lecture bas niveau (avec cache) ----------
    def _lire(self, chemin: Path) -> dict:
        try:
            mtime = chemin.stat().st_mtime_ns
        except FileNotFoundError:
            self._cache.pop(chemin, None)
            raise
        en_cache = self._cache.get(chemin)
        if en_cache and en_cache[0] == mtime:
            return en_cache[1]
        with open(chemin, encoding="utf-8") as f:
            donnees = yaml.safe_load(f) or {}
        self._cache[chemin] = (mtime, donnees)
        return donnees

    def _ecrire(self, chemin: Path, donnees: dict) -> None:
        chemin.parent.mkdir(parents=True, exist_ok=True)
        tmp = chemin.with_suffix(chemin.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            yaml.dump(donnees, f, Dumper=_DumperLisible, allow_unicode=True, sort_keys=False, width=110)
        tmp.replace(chemin)                       # écriture atomique : jamais de fichier à moitié écrit
        self._cache.pop(chemin, None)

    def _dossier(self, nom: str) -> Path:
        if not NOM_VALIDE.match(nom or ""):
            raise ErreurPrompt(f"Nom de prompt invalide : {nom!r} (minuscules, chiffres, _ et -).")
        return self.dossier / nom

    def _meta(self, nom: str) -> dict:
        chemin = self._dossier(nom) / FICHIER_META
        if not chemin.exists():
            raise PromptIntrouvable(f"Prompt inconnu : {nom!r}.")
        return self._lire(chemin)

    def _numeros(self, nom: str) -> list[int]:
        d = self._dossier(nom)
        if not d.exists():
            return []
        return sorted(int(m.group(1)) for p in d.iterdir() if (m := MOTIF_VERSION.match(p.name)))

    def _notifier(self, evenement: str, donnees: dict) -> None:
        if self.notifier:
            self.notifier(evenement, donnees)

    # ---------- consultation ----------
    def existe(self, nom: str) -> bool:
        return (self._dossier(nom) / FICHIER_META).exists()

    def lister(self) -> list[InfoPrompt]:
        if not self.dossier.exists():
            return []
        return [self.info(p.name) for p in sorted(self.dossier.iterdir())
                if p.is_dir() and (p / FICHIER_META).exists()]

    def info(self, nom: str) -> InfoPrompt:
        meta, numeros = self._meta(nom), self._numeros(nom)
        return InfoPrompt(nom, meta.get("description", ""), list(meta.get("variables_requises", [])),
                          meta.get("version_active"), len(numeros), numeros)

    def obtenir(self, nom: str, version: int | None = None) -> VersionPrompt:
        """Version demandée, ou la version active si `version` est None."""
        meta = self._meta(nom)
        active = meta.get("version_active")
        version = active if version is None else int(version)
        if version is None:
            raise ErreurPrompt(f"Le prompt {nom!r} n'a aucune version active.")
        chemin = self._dossier(nom) / f"v{version}.yaml"
        if not chemin.exists():
            raise PromptIntrouvable(f"Version v{version} absente pour le prompt {nom!r}.")
        d = self._lire(chemin)
        return VersionPrompt(nom=nom, version=version, contenu=d["contenu"], auteur=d.get("auteur", "?"),
                             message=d.get("message", ""), cree_le=str(d.get("cree_le", "")),
                             empreinte=d.get("empreinte") or empreinte(d["contenu"]), parent=d.get("parent"),
                             evaluation=d.get("evaluation"), active=(version == active))

    def versions(self, nom: str) -> list[VersionPrompt]:
        return [self.obtenir(nom, n) for n in self._numeros(nom)]

    def diff(self, nom: str, a: int, b: int) -> str:
        va, vb = self.obtenir(nom, a), self.obtenir(nom, b)
        return "".join(difflib.unified_diff(
            va.contenu.splitlines(keepends=True), vb.contenu.splitlines(keepends=True),
            fromfile=f"{nom}/v{a}", tofile=f"{nom}/v{b}"))

    # ---------- validation ----------
    def valider(self, nom: str, contenu: str) -> list[str]:
        """Liste des problèmes bloquants (vide = valide)."""
        if not contenu or not contenu.strip():
            return ["Le prompt est vide."]
        problemes = []
        try:
            trouvees = variables_du_modele(contenu)
        except ErreurPrompt as e:
            return [str(e)]
        requises = set(self._meta(nom).get("variables_requises", [])) if self.existe(nom) else set()
        if manquantes := requises - trouvees:
            problemes.append(f"Variables requises absentes : {', '.join('{' + v + '}' for v in sorted(manquantes))}.")
        if inconnues := trouvees - requises:
            problemes.append(f"Variables inconnues (non fournies à l'exécution) : "
                             f"{', '.join('{' + v + '}' for v in sorted(inconnues))}.")
        return problemes

    # ---------- écriture ----------
    def initialiser(self, nom: str, contenu: str, description: str = "",
                    variables_requises: list[str] | None = None, auteur: str = "systeme") -> VersionPrompt:
        """Crée le prompt avec sa v1 active s'il n'existe pas encore (sinon ne fait rien)."""
        with self._verrou:
            if self.existe(nom):
                return self.obtenir(nom)
            self._ecrire(self._dossier(nom) / FICHIER_META, {
                "nom": nom, "description": description,
                "variables_requises": sorted(variables_requises or []), "version_active": None})
            return self.creer_version(nom, contenu, auteur, "Version initiale", activer=True, notifier=False)

    def creer_version(self, nom: str, contenu: str, auteur: str, message: str,
                      activer: bool = False, notifier: bool = True) -> VersionPrompt:
        with self._verrou:
            if not self.existe(nom):
                raise PromptIntrouvable(f"Prompt inconnu : {nom!r} (le créer d'abord).")
            if problemes := self.valider(nom, contenu):
                raise ErreurPrompt(" ".join(problemes))
            contenu = contenu.strip() + "\n"
            e = empreinte(contenu)
            for v in self.versions(nom):
                if v.empreinte == e:
                    raise ErreurPrompt(f"Contenu identique à la version v{v.version} : rien à créer.")
            numeros = self._numeros(nom)
            numero = (numeros[-1] + 1) if numeros else 1
            parent = self._meta(nom).get("version_active")
            self._ecrire(self._dossier(nom) / f"v{numero}.yaml", {
                "version": numero, "auteur": auteur or "inconnu", "message": message or "",
                "cree_le": _maintenant(), "empreinte": e, "parent": parent, "contenu": contenu})
            if activer:
                self.activer(nom, numero, notifier=notifier)
            if notifier:
                self._notifier("prompt_version_creee", {"nom": nom, "version": numero, "auteur": auteur,
                                                         "message": message, "activee": activer})
            return self.obtenir(nom, numero)

    def activer(self, nom: str, version: int, notifier: bool = True) -> VersionPrompt:
        """Rend `version` active (sert aussi au retour arrière)."""
        with self._verrou:
            cible = self.obtenir(nom, version)               # vérifie que la version existe
            meta = dict(self._meta(nom))
            precedente = meta.get("version_active")
            meta["version_active"] = cible.version
            meta.setdefault("historique_activations", [])
            meta["historique_activations"] = (meta["historique_activations"] +
                                              [{"version": cible.version, "le": _maintenant()}])[-50:]
            self._ecrire(self._dossier(nom) / FICHIER_META, meta)
            if notifier and precedente != cible.version:
                self._notifier("prompt_active", {"nom": nom, "version": cible.version, "precedente": precedente})
            return self.obtenir(nom, version)

    def enregistrer_evaluation(self, nom: str, version: int, evaluation: dict) -> None:
        """Seule modification autorisée d'une version publiée : y joindre son évaluation."""
        with self._verrou:
            chemin = self._dossier(nom) / f"v{int(version)}.yaml"
            if not chemin.exists():
                raise PromptIntrouvable(f"Version v{version} absente pour le prompt {nom!r}.")
            donnees = dict(self._lire(chemin))
            donnees["evaluation"] = evaluation
            self._ecrire(chemin, donnees)


def version_en_dict(v: VersionPrompt) -> dict:
    return asdict(v)
