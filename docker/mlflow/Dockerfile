# Serveur MLflow (profil « mlflow » de docker-compose.yml). Version alignée sur requirements.txt.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install "mlflow==3.18.0"

RUN mkdir -p /mlruns && useradd --create-home mlflow && chown -R mlflow /mlruns
USER mlflow
WORKDIR /mlruns

EXPOSE 5000
