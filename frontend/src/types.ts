/** Types partagés avec le contrat de l'API FastAPI. */

export type ClasseMaladie = 'healthy' | 'aculus' | 'peacock_spot'
export type Classe = ClasseMaladie | 'incertain'

/** Origine d'un modèle : registre MLflow (alias champion) ou fichier local de secours. */
export type SourceModele = 'registry' | 'local'

/** Un modèle (détecteur YOLO ou classifieur) tel qu'exposé par GET /health. */
export interface ModeleSante {
  role: 'detecteur' | 'classifieur'
  nom: string
  version: string | null
  alias: string | null
  source: SourceModele
  architecture: string | null
  classes: string[]
  seuil_confiance: number | null
}

export interface Sante {
  statut: 'ok' | 'degrade'
  modele_charge: boolean
  architecture: string | null
  classes: string[]
  seuil_confiance: number | null
  erreur: string | null
  /** Détecteur et classifieur (contrat à venir : absent tant que l'API ne le renvoie pas) */
  modeles?: ModeleSante[]
}

export interface Prediction {
  classe: Classe
  classe_predite: ClasseMaladie
  confiance: number // 0 à 1
  incertain: boolean
  probabilites: Record<ClasseMaladie, number>
  seuil_confiance: number
  heatmap_base64: string | null
  /** Image réellement analysée (PNG 224×224), si l'API la renvoie */
  image_base64?: string | null
  /** Boîte [x0, y0, x1, y1] du recadrage YOLO, en pixels de la photo envoyée */
  recadrage_boite?: [number, number, number, number] | null
  /** true : aucune feuille détectée, l'image entière a été analysée */
  recadrage_fallback?: boolean
}

/**
 * Contrat cible de POST /predict : chaîne complète YOLO → recadrage → classifieur → Grad-CAM.
 * Le backend le renverra après la mise à jour de l'API (Phase 4) ; l'interface l'accepte déjà.
 */
export interface Detection {
  /** Boîte [x0, y0, x1, y1] en pixels de la photo envoyée (coordonnées d'origine) */
  box: [number, number, number, number] | null
  /** Taille [largeur, hauteur] de la photo envoyée, pour placer la boîte */
  image_size: [number, number]
  /** Classe donnée par le détecteur YOLO (null si aucune feuille) */
  yolo_class: ClasseMaladie | null
  yolo_confidence: number | null // 0 à 1
  /** true : aucune feuille détectée, l'image entière a été analysée */
  fallback: boolean
}

export interface Classification {
  classe: Classe
  classe_predite: ClasseMaladie
  confiance: number // 0 à 1
  incertain: boolean
  probabilites: Record<ClasseMaladie, number>
  seuil: number // 0 à 1
}

export interface Coherence {
  /** true : le détecteur et le classifieur donnent la même classe */
  accord: boolean
  yolo_class: ClasseMaladie | null
  classifieur_class: ClasseMaladie
}

export interface VersionModele {
  nom: string
  version: string | null
  alias: string | null
  source: SourceModele
}

export interface Versions {
  detecteur: VersionModele
  classifieur: VersionModele
}

export interface Timings {
  detection_ms: number
  classification_ms: number
  total_ms: number
}

export interface ReponseChaine {
  detection: Detection
  /** PNG en base64 de la feuille recadrée envoyée au classifieur */
  crop: string
  classification: Classification
  /** Grad-CAM en base64, calculé sur le recadrage */
  heatmap: string | null
  coherence: Coherence
  versions: Versions
  timings: Timings
}

/** Une analyse conservée dans l'historique de la session (en mémoire uniquement). */
export interface Analyse {
  id: number
  date: Date
  /** Photo « préparée » (carrée, 224 px, comme celle vue par le modèle) */
  photoPreparee: string
  resultat: Prediction
  /** Photo envoyée, en URL de données (étape 1 du pipeline) */
  photoOriginale?: string
  /** Chaîne complète, quand l'API la renvoie */
  chaine?: ReponseChaine
}

export const CLASSES: ClasseMaladie[] = ['healthy', 'aculus', 'peacock_spot']

/** Contrat de POST /ask (assistant RAG). */
export interface RagSource {
  numero: number
  titre: string
  url: string | null
  extrait: string
  score: number
}

export interface RagReponse {
  reponse: string
  sources: RagSource[]
  refuse: boolean
}