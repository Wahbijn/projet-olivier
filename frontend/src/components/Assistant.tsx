/** Assistant agronomique (RAG) : questions libres ou suggérées, réponses avec sources citées. */
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ApiError, poserQuestion, ragPret } from '../api'
import { QUESTIONS } from '../data/questions'
import { useI18n, type Cle } from '../i18n'
import type { Analyse, RagSource, RagTour } from '../types'
import css from './Assistant.module.css'

interface Message {
  id: number
  role: 'user' | 'bot'
  texte: string
  sources?: RagSource[]
  refuse?: boolean
  promptVersion?: number | null
  modele?: string | null
  dureeMs?: number | null
}

const LONGUEUR_MAX = 500 // identique à la validation de l'API
const TOURS_MAX = 6 // derniers messages renvoyés (l'API en garde au plus `conversation.tours_max`)
const CONTENU_MAX = 2000 // longueur maximale d'un message d'historique acceptée par l'API

/**
 * Historique envoyé à l'API pour les questions de suivi (« et en hiver ? »).
 * Les refus (message type, LLM non appelé) sont retirés avec la question qui les a provoqués :
 * ils n'apportent aucun contexte et ne feraient qu'embrouiller le modèle.
 */
function construireHistorique(messages: Message[]): RagTour[] {
  const tours: RagTour[] = []
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]
    const suivant = messages[i + 1]
    if (m.role === 'bot' && m.refuse) continue
    if (m.role === 'user' && (!suivant || (suivant.role === 'bot' && suivant.refuse))) continue
    tours.push({ role: m.role === 'user' ? 'user' : 'assistant', contenu: m.texte.slice(0, CONTENU_MAX) })
  }
  return tours.slice(-TOURS_MAX)
}

/** Les liens ne sont ouverts que s'ils sont en http(s) (jamais javascript:, data:...). */
const lienSur = (url: string | null) => (url && /^https?:\/\//i.test(url) ? url : null)

export default function Assistant({ analyse }: { analyse: Analyse }) {
  const { t, lang } = useI18n()
  const [pret, setPret] = useState<boolean | null>(null) // null = vérification en cours
  const [messages, setMessages] = useState<Message[]>([])
  const [saisie, setSaisie] = useState('')
  const [enCours, setEnCours] = useState(false)
  const [erreurCle, setErreurCle] = useState<Cle | null>(null)
  const compteur = useRef(0)
  const liste = useRef<HTMLDivElement>(null)

  const { classe, confiance } = analyse.resultat
  const suggestions = QUESTIONS[classe][lang]

  useEffect(() => {
    let actif = true
    ragPret().then((ok) => actif && setPret(ok))
    return () => { actif = false }
  }, [])

  // Fait défiler la conversation vers le dernier message
  useEffect(() => {
    liste.current?.scrollTo({ top: liste.current.scrollHeight, behavior: 'smooth' })
  }, [messages, enCours])

  const envoyer = async (texte: string) => {
    const question = texte.trim()
    if (!question || enCours) return
    setSaisie('')
    setErreurCle(null)
    const historique = construireHistorique(messages) // avant d'ajouter la nouvelle question
    setMessages((m) => [...m, { id: ++compteur.current, role: 'user', texte: question }])
    setEnCours(true)
    try {
      const rep = await poserQuestion(question, classe, confiance, lang, historique)
      setMessages((m) => [
        ...m,
        {
          id: ++compteur.current,
          role: 'bot',
          texte: rep.reponse,
          sources: rep.sources,
          refuse: rep.refuse,
          promptVersion: rep.prompt_version,
          modele: rep.modele,
          dureeMs: rep.duree_ms,
        },
      ])
    } catch (e) {
      const type = e instanceof ApiError ? e.type : 'inconnue'
      setErreurCle(type === 'injoignable' ? 'ragErrDown' : type === 'llm' ? 'ragErrLlm' : 'ragErrGeneric')
      // La question sans réponse est retirée : elle ne doit pas partir dans l'historique suivant
      setMessages((m) => (m[m.length - 1]?.role === 'user' ? m.slice(0, -1) : m))
      setSaisie(question)
    } finally {
      setEnCours(false)
    }
  }

  const recommencer = () => {
    setMessages([])
    setErreurCle(null)
  }

  /** « llama-3.3-70b-versatile · prompt v2 · 1,4 s » (seulement ce que l'API a renvoyé). */
  const details = (m: Message) => {
    const morceaux: string[] = []
    if (m.modele) morceaux.push(m.modele)
    if (m.promptVersion != null) morceaux.push(t('ragMetaPrompt', { v: m.promptVersion }))
    if (m.dureeMs != null) {
      const s = (m.dureeMs / 1000).toLocaleString(lang === 'ar' ? 'ar' : 'fr', { maximumFractionDigits: 1 })
      morceaux.push(t('ragMetaDuree', { s }))
    }
    return morceaux.join(' · ')
  }

  const soumettre = (e: FormEvent) => {
    e.preventDefault()
    void envoyer(saisie)
  }

  if (pret === false) {
    return (
      <section className={css.assistant} aria-labelledby="titre-rag">
        <h2 id="titre-rag" className={css.titre}>{t('ragTitle')}</h2>
        <p className={css.indispo}>{t('ragUnavailable')}</p>
      </section>
    )
  }

  return (
    <section className={css.assistant} aria-labelledby="titre-rag">
      <h2 id="titre-rag" className={css.titre}>{t('ragTitle')}</h2>
      <p className={css.intro}>{t('ragIntro')}</p>

      {messages.length === 0 && (
        <div className={css.suggestions} role="group" aria-label={t('ragSuggestions')}>
          {suggestions.map((q) => (
            <button key={q} type="button" className={css.puce} onClick={() => void envoyer(q)} disabled={enCours || pret === null}>
              {q}
            </button>
          ))}
        </div>
      )}

      {(messages.length > 0 || enCours) && (
        <div ref={liste} className={css.conversation} role="log" aria-live="polite">
          {messages.map((m) => (
            <div key={m.id} className={`${css.message} ${m.role === 'user' ? css.utilisateur : css.bot}`}>
              <span className={css.auteur}>{m.role === 'user' ? t('ragYou') : t('ragBot')}</span>
              <p dir="auto" className={css.texte}>{m.texte}</p>
              {m.role === 'bot' && !m.refuse && details(m) && (
                <small className={css.meta} title={t('ragMetaLabel')} dir="ltr">{details(m)}</small>
              )}
              {m.sources && m.sources.length > 0 && !m.refuse && (
                <details className={css.sources}>
                  <summary>{t('ragSources', { n: m.sources.length })}</summary>
                  <ol>
                    {m.sources.map((s) => {
                      const href = lienSur(s.url)
                      return (
                        <li key={s.numero} value={s.numero}>
                          <strong dir="auto">{s.titre}</strong>
                          <q dir="auto" className={css.extrait}>{s.extrait}</q>
                          {href && (
                            <a href={href} target="_blank" rel="noopener noreferrer">{t('ragOpenSource')}</a>
                          )}
                        </li>
                      )
                    })}
                  </ol>
                </details>
              )}
            </div>
          ))}
          {enCours && <p className={css.attente}>{t('ragThinking')}</p>}
        </div>
      )}

      {erreurCle && <p className={css.erreur} role="alert">{t(erreurCle)}</p>}

      {messages.length > 0 && !enCours && (
        <button type="button" className={css.recommencer} onClick={recommencer}>
          {t('ragNewChat')}
        </button>
      )}

      <form className={css.formulaire} onSubmit={soumettre}>
        <label htmlFor="question-rag" className={css.etiquette}>{t('ragLabel')}</label>
        <input
          id="question-rag"
          type="text"
          value={saisie}
          maxLength={LONGUEUR_MAX}
          onChange={(e) => setSaisie(e.target.value)}
          placeholder={t('ragPlaceholder')}
          disabled={enCours || pret === null}
          autoComplete="off"
        />
        <button type="submit" className="btn" disabled={enCours || pret === null || saisie.trim().length < 3}>
          {t('ragSend')}
        </button>
      </form>

      <p className={css.mention}>{t('ragDisclaimer')}</p>
    </section>
  )
}
