/** Parcours pas à pas d'une photo : détection YOLO, recadrage, classification, Grad-CAM, cohérence, technique. */
import type { ReactNode } from 'react'
import { useI18n } from '../i18n'
import { CLASSES, type Detection, type ReponseChaine, type VersionModele } from '../types'
import ConfidenceGauge from './ConfidenceGauge'
import HeatmapCompare from './HeatmapCompare'
import css from './Pipeline.module.css'

interface Props {
  chaine: ReponseChaine
  /** Photo envoyée, en URL de données */
  photoOriginale: string
}

export default function Pipeline({ chaine, photoOriginale }: Props) {
  const { t } = useI18n()
  const { detection, classification, coherence, versions, timings } = chaine
  const cropUrl = `data:image/png;base64,${chaine.crop}`

  return (
    <section className={css.pipeline} aria-labelledby="titre-pipeline">
      <h2 id="titre-pipeline" className={css.titre}>{t('pipelineTitle')}</h2>
      <p className={css.intro}>{t('pipelineIntro')}</p>

      <div className={css.etapes}>
        {/* 1 · Photo originale avec la boîte YOLO */}
        <Etape titre={t('step1Title')} aide={t('step1Hint')}>
          <PhotoAvecBoite photo={photoOriginale} detection={detection} />
          {detection.fallback ? (
            <p className={css.badge} role="status">{t('fallbackBadge')}</p>
          ) : (
            <p className={css.ligne}>
              {t('yoloClass')} : <strong>{detection.yolo_class ? t(`short.${detection.yolo_class}`) : t('yoloNone')}</strong>
              {detection.yolo_confidence !== null && (
                <span dir="ltr"> · {Math.round(detection.yolo_confidence * 100)} %</span>
              )}
            </p>
          )}
        </Etape>

        {/* 2 · Feuille recadrée envoyée au classifieur */}
        <Etape titre={t('step2Title')} aide={t('step2Hint')}>
          <img className={css.crop} src={cropUrl} alt={t('step2Title')} />
        </Etape>

        {/* 3 · Classification */}
        <Etape titre={t('step3Title')}>
          <p className={css.ligne}>
            <strong style={{ color: `var(--c-${classification.classe})` }}>
              {classification.incertain ? t('uncertainTitle') : t(`class.${classification.classe}`)}
            </strong>
          </p>
          <ConfidenceGauge
            confiance={classification.confiance}
            seuil={classification.seuil}
            couleur={`var(--c-${classification.classe})`}
          />
          <ul className={css.barres}>
            {CLASSES.map((c) => {
              const p = classification.probabilites[c] ?? 0
              return (
                <li key={c} className={css.barre}>
                  <span className={css.nomBarre}>{t(`short.${c}`)}</span>
                  <span className={css.piste} aria-hidden="true">
                    <span className={css.remplissage} style={{ width: `${p * 100}%`, background: `var(--c-${c})` }} />
                    <span className={css.repere} style={{ insetInlineStart: `${classification.seuil * 100}%` }} />
                  </span>
                  <span className={css.valeur} dir="ltr">{(p * 100).toFixed(1)} %</span>
                </li>
              )
            })}
          </ul>
        </Etape>

        {/* 4 · Grad-CAM sur la feuille recadrée */}
        <Etape titre={t('step4Title')} aide={t('step4Hint')}>
          <HeatmapCompare key={cropUrl} avant={cropUrl} heatmapBase64={chaine.heatmap} />
        </Etape>

        {/* 5 · Cohérence YOLO / classifieur */}
        <Etape titre={t('step5Title')}>
          <p className={coherence.accord ? css.ok : css.alerte} role="status">
            {coherence.accord
              ? t('coherenceAgree')
              : coherence.yolo_class
                ? t('coherenceDisagree', {
                    a: t(`short.${coherence.yolo_class}`),
                    b: t(`short.${coherence.classifieur_class}`),
                  })
                : t('coherenceOff')}
          </p>
        </Etape>

        {/* 6 · Versions des modèles et temps de calcul */}
        <Etape titre={t('step6Title')}>
          <ul className={css.versions}>
            <LigneModele role={t('detectorModel')} modele={versions.detecteur} />
            <LigneModele role={t('classifierModel')} modele={versions.classifieur} />
          </ul>
          <dl className={css.temps}>
            <dt>{t('timingDetection')}</dt>
            <dd dir="ltr">{Math.round(timings.detection_ms)} ms</dd>
            <dt>{t('timingClassification')}</dt>
            <dd dir="ltr">{Math.round(timings.classification_ms)} ms</dd>
            <dt>{t('timingTotal')}</dt>
            <dd dir="ltr">{Math.round(timings.total_ms)} ms</dd>
          </dl>
        </Etape>
      </div>
    </section>
  )
}

function Etape({ titre, aide, children }: { titre: string; aide?: string; children: ReactNode }) {
  return (
    <article className={css.etape}>
      <h3 className={css.titreEtape}>{titre}</h3>
      {aide && <p className={css.aide}>{aide}</p>}
      {children}
    </article>
  )
}

/** Photo avec la boîte du détecteur tracée par-dessus (coordonnées de la photo d'origine). */
function PhotoAvecBoite({ photo, detection }: { photo: string; detection: Detection }) {
  const { t } = useI18n()
  const [largeur, hauteur] = detection.image_size
  const boite = detection.box
  return (
    <div className={css.photo}>
      <img src={photo} alt={t('previewAlt')} />
      {boite && (
        <svg className={css.calque} viewBox={`0 0 ${largeur} ${hauteur}`} preserveAspectRatio="none" aria-hidden="true">
          <rect
            x={boite[0]}
            y={boite[1]}
            width={boite[2] - boite[0]}
            height={boite[3] - boite[1]}
            className={css.boite}
          />
        </svg>
      )}
    </div>
  )
}

function LigneModele({ role, modele }: { role: string; modele: VersionModele }) {
  const { t } = useI18n()
  return (
    <li className={css.modele}>
      <strong>{role}</strong> · <span dir="ltr">{modele.nom}</span> · {t('versionLabel')}{' '}
      <span dir="ltr">{modele.version ?? '—'}</span> · {t('aliasLabel')}{' '}
      <span dir="ltr">{modele.alias ?? '—'}</span> · {t('modelSource')}{' '}
      {modele.source === 'registry' ? t('sourceRegistry') : t('sourceLocal')}
    </li>
  )
}
