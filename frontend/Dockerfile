# ---- Étape 1 : build Vite ----
FROM node:22-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
# URL de l'API, figée au moment du build (variable Vite)
ARG VITE_API_URL=http://127.0.0.1:8000
ENV VITE_API_URL=$VITE_API_URL
# Liens de la page « Système / MLOps » (vides : lien non affiché)
ARG VITE_MLFLOW_URL=
ARG VITE_PREFECT_URL=
ARG VITE_GRAFANA_URL=
ENV VITE_MLFLOW_URL=$VITE_MLFLOW_URL \
    VITE_PREFECT_URL=$VITE_PREFECT_URL \
    VITE_GRAFANA_URL=$VITE_GRAFANA_URL
RUN npm run build

# ---- Étape 2 : service des fichiers statiques via nginx ----
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
