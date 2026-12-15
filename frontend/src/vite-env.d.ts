/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_URL?: string
  /** Interfaces d'outils de la page « Système / MLOps » (vides = lien non affiché) */
  readonly VITE_MLFLOW_URL?: string
  readonly VITE_PREFECT_URL?: string
  readonly VITE_GRAFANA_URL?: string
}
