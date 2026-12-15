"""Clients LLM interchangeables.

Un client implémente au minimum `generer(systeme, utilisateur) -> str`. La méthode
`generer_detaille(...)` renvoie en plus des métadonnées (modèle réellement utilisé, jetons, durée) et
accepte un historique de conversation ; par défaut elle s'appuie sur `generer`, donc un client simple
(ou un faux client de test) fonctionne sans rien changer.
"""
import os
import random
import time
from dataclasses import dataclass, field


class ErreurLLM(RuntimeError):
    """Erreur côté LLM (clé absente, service injoignable, réponse vide...)."""


@dataclass
class Message:
    role: str          # "user" | "assistant"
    contenu: str


@dataclass
class Generation:
    texte: str
    modele: str | None = None
    fournisseur: str | None = None
    jetons_entree: int | None = None
    jetons_sortie: int | None = None
    duree_ms: int | None = None
    tentatives: int = 1
    extra: dict = field(default_factory=dict)


class LLM:
    nom_fournisseur = "base"
    modele: str | None = None

    def generer(self, systeme: str, utilisateur: str) -> str:
        raise NotImplementedError

    def generer_detaille(self, systeme: str, utilisateur: str,
                         historique: list[Message] | None = None) -> Generation:
        """Par défaut : l'historique est replié dans le message utilisateur."""
        if historique:
            echanges = "\n".join(f"{'Agriculteur' if m.role == 'user' else 'Assistant'} : {m.contenu}"
                                 for m in historique)
            utilisateur = f"<historique>\n{echanges}\n</historique>\n\n{utilisateur}"
        debut = time.perf_counter()
        texte = self.generer(systeme, utilisateur)
        return Generation(texte, self.modele, self.nom_fournisseur,
                          duree_ms=int((time.perf_counter() - debut) * 1000))


class LLMAnthropic(LLM):
    nom_fournisseur = "anthropic"

    def __init__(self, modele: str, max_tokens: int = 700, temperature: float = 0.2, delai: float = 60):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ErreurLLM("Variable d'environnement ANTHROPIC_API_KEY absente.")
        try:
            import anthropic
        except ImportError as e:
            raise ErreurLLM("Le paquet « anthropic » n'est pas installé : pip install anthropic") from e
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(timeout=delai)
        self.modele, self.max_tokens, self.temperature = modele, max_tokens, temperature

    def _appeler(self, systeme, messages):
        try:
            rep = self._client.messages.create(model=self.modele, max_tokens=self.max_tokens,
                                               system=systeme, messages=messages)
        except self._anthropic.APIError as e:
            raise ErreurLLM(f"Erreur de l'API Anthropic : {e}") from e
        texte = "".join(b.text for b in rep.content if getattr(b, "type", "") == "text").strip()
        if not texte:
            raise ErreurLLM("Réponse vide du modèle.")
        return texte, rep

    def generer(self, systeme, utilisateur):
        return self._appeler(systeme, [{"role": "user", "content": utilisateur}])[0]

    def generer_detaille(self, systeme, utilisateur, historique=None):
        messages = [{"role": m.role, "content": m.contenu} for m in (historique or [])]
        messages.append({"role": "user", "content": utilisateur})
        debut = time.perf_counter()
        texte, rep = self._appeler(systeme, messages)
        usage = getattr(rep, "usage", None)
        return Generation(texte, self.modele, self.nom_fournisseur,
                          getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
                          int((time.perf_counter() - debut) * 1000))


class LLMGroq(LLM):
    """Groq : API compatible OpenAI (https://console.groq.com). Clé dans la variable GROQ_API_KEY.

    - Nouvelles tentatives automatiques (avec attente exponentielle) sur 429 / 5xx / coupure réseau,
      en respectant l'en-tête `retry-after` envoyé par Groq quand le quota est atteint.
    - Modèles de secours : si le modèle principal reste indisponible, on bascule sur le suivant.
    - Historique de conversation envoyé sous forme de messages (vrai multi-tour).
    """
    nom_fournisseur = "groq"
    CODES_A_REESSAYER = {408, 409, 429, 500, 502, 503, 504}

    def __init__(self, modele: str, max_tokens: int = 700, temperature: float = 0.2, delai: float = 60,
                 url: str = "https://api.groq.com/openai/v1", modeles_secours: list[str] | None = None,
                 tentatives_max: int = 3, attente_base: float = 1.0, reasoning_effort: str | None = None):
        cle = os.environ.get("GROQ_API_KEY")
        if not cle:
            raise ErreurLLM("Variable d'environnement GROQ_API_KEY absente.")
        self._cle, self.url = cle, url.rstrip("/")
        self.modele, self.max_tokens, self.temperature, self.delai = modele, max_tokens, temperature, delai
        self.modeles_secours = list(modeles_secours or [])
        self.tentatives_max, self.attente_base = max(1, tentatives_max), attente_base
        self.reasoning_effort = reasoning_effort

    # ---------- construction de la requête ----------
    def _corps(self, modele: str, messages: list[dict]) -> dict:
        corps = {"model": modele, "max_tokens": self.max_tokens, "temperature": self.temperature,
                 "messages": messages}
        # Les modèles « gpt-oss » raisonnent avant de répondre : sans limite, le raisonnement peut
        # consommer tout le budget de jetons et laisser une réponse vide.
        if self.reasoning_effort and "gpt-oss" in modele:
            corps["reasoning_effort"] = self.reasoning_effort
        return corps

    def _attente(self, tentative: int, rep=None) -> float:
        if rep is not None:
            try:
                return min(float(rep.headers.get("retry-after", "")), 30.0)
            except ValueError:
                pass
        return self.attente_base * (2 ** (tentative - 1)) * (0.75 + random.random() / 2)

    # ---------- appel avec nouvelles tentatives et secours ----------
    def _appeler(self, messages: list[dict]) -> Generation:
        import httpx
        derniere_erreur, essais = None, 0
        for modele in [self.modele, *self.modeles_secours]:
            for tentative in range(1, self.tentatives_max + 1):
                essais += 1
                debut = time.perf_counter()
                try:
                    rep = httpx.post(f"{self.url}/chat/completions", json=self._corps(modele, messages),
                                     timeout=self.delai, headers={"Authorization": f"Bearer {self._cle}"})
                    rep.raise_for_status()
                    donnees = rep.json()
                    texte = (donnees["choices"][0]["message"].get("content") or "").strip()
                except httpx.HTTPStatusError as e:
                    code = e.response.status_code
                    derniere_erreur = ErreurLLM(f"Groq a refusé la requête (code {code}) : {e.response.text[:200]}")
                    if code in (401, 403):                       # clé invalide : inutile d'insister
                        raise derniere_erreur from e
                    if code in self.CODES_A_REESSAYER and tentative < self.tentatives_max:
                        time.sleep(self._attente(tentative, e.response))
                        continue
                    break                                         # 400, 404 (modèle retiré)... -> modèle suivant
                except (httpx.TransportError, httpx.TimeoutException) as e:
                    derniere_erreur = ErreurLLM(f"Groq injoignable : {e}")
                    if tentative < self.tentatives_max:
                        time.sleep(self._attente(tentative))
                        continue
                    break
                except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError) as e:
                    raise ErreurLLM(f"Réponse invalide de Groq : {e}") from e
                if not texte:
                    derniere_erreur = ErreurLLM("Réponse vide du modèle.")
                    break
                usage = donnees.get("usage") or {}
                return Generation(texte, donnees.get("model", modele), self.nom_fournisseur,
                                  usage.get("prompt_tokens"), usage.get("completion_tokens"),
                                  int((time.perf_counter() - debut) * 1000), essais,
                                  {"secours": modele != self.modele})
        raise derniere_erreur or ErreurLLM("Groq : aucun modèle n'a répondu.")

    def generer(self, systeme, utilisateur):
        return self.generer_detaille(systeme, utilisateur).texte

    def generer_detaille(self, systeme, utilisateur, historique=None):
        messages = [{"role": "system", "content": systeme}]
        messages += [{"role": m.role, "content": m.contenu} for m in (historique or [])]
        messages.append({"role": "user", "content": utilisateur})
        return self._appeler(messages)


def creer_llm(config_llm: dict) -> LLM:
    f = config_llm["fournisseur"]
    t, d = config_llm.get("temperature", 0.2), config_llm.get("delai_secondes", 60)
    if f == "anthropic":
        c = config_llm["anthropic"]
        return LLMAnthropic(c["modele"], c.get("max_tokens", 700), t, d)
    if f == "groq":
        c = config_llm["groq"]
        return LLMGroq(c["modele"], c.get("max_tokens", 700), t, d,
                       url=c.get("url", "https://api.groq.com/openai/v1"),
                       modeles_secours=c.get("modeles_secours"),
                       tentatives_max=c.get("tentatives_max", 3),
                       reasoning_effort=c.get("reasoning_effort"))
    raise ValueError(f"Fournisseur LLM inconnu : {f!r} (groq | anthropic)")
