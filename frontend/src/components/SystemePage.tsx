/** Page « Système / MLOps » : état de l'API, versions des modèles en production, accès aux outils de suivi. */
import { useEffect, useState } from 'react'
import { API_URL, lireSante } from '../api'
import { useI18n, type Cle } from '../i18n'
import type { ModeleSante } from '../types'
import ApiStatus from './ApiStatus'
import css from './SystemePage.module.css'

interface Props {
  onRetour: () => void
}

/** Outils liés à la plateforme. Une URL vide (variable VITE_* absente) affiche « non configuré ». */
const LIENS: { cle: Cle; url: string | undefined }[] = [
  { cle: 'sysDocs', url: `${API_URL}/docs` },
  { cle: 'sysMlflow', url: import.meta.env.VITE_MLFLOW_URL },
  { cle: 'sysPrefect', url: import.meta.env.VITE_PREFECT_URL },
  { cle: 'sysGrafana', url: import.meta.env.VITE_GRAFANA_URL },
]

export default function SystemePage({ onRetour }: Props) {
  const { t } = useI18n()
  const [modeles, setModeles] = useState<ModeleSante[] | null>(null)

  useEffect(() => {
    let actif = true
    lireSante()
      .then((s) => actif && setModeles(s.modeles ?? []))
      .catch(() => actif && setModeles([]))
    return () => {
      actif = false
    }
  }, [])

  return (
    <div className={css.page}>
      <div className={css.haut}>
        <h2 className={css.titre}>{t('sysTitle')}</h2>
        <button type="button" className="btn" onClick={onRetour}>{t('sysBack')}</button>
      </div>
      <p className={css.intro}>{t('sysIntro')}</p>

      <section className={css.carte} aria-labelledby="sys-api">
        <h3 id="sys-api" className={css.sousTitre}>{t('sysApi')}</h3>
        <ApiStatus />
        <p className={css.url} dir="ltr">{API_URL}</p>
      </section>

      <section className={css.carte} aria-labelledby="sys-modeles">
        <h3 id="sys-modeles" className={css.sousTitre}>{t('sysModels')}</h3>
        {modeles && modeles.length > 0 ? (
          <table className={css.tableau}>
            <tbody>
              {modeles.map((m) => (
                <tr key={m.role}>
                  <th scope="row">{t(m.role === 'detecteur' ? 'detectorModel' : 'classifierModel')}</th>
                  <td dir="ltr">{m.nom}</td>
                  <td dir="ltr">{m.version ?? '—'}</td>
                  <td dir="ltr">{m.alias ?? '—'}</td>
                  <td>{m.source === 'registry' ? t('sourceRegistry') : t('sourceLocal')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className={css.vide}>{t('sysModelsMissing')}</p>
        )}
      </section>

      <section className={css.carte} aria-labelledby="sys-liens">
        <h3 id="sys-liens" className={css.sousTitre}>{t('sysLinks')}</h3>
        <ul className={css.liens}>
          {LIENS.map(({ cle, url }) => (
            <li key={cle}>
              {url ? (
                <a href={url} target="_blank" rel="noopener noreferrer">{t(cle)}</a>
              ) : (
                <span className={css.vide}>{t(cle)} : {t('sysNotConfigured')}</span>
              )}
            </li>
          ))}
        </ul>
      </section>
    </div>
  )
}
