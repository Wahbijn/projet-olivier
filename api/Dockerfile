# Image de l'API (à construire depuis la racine du projet : voir docker-compose.yml)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# PyTorch CPU (image bien plus légère que la version CUDA)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-api.txt .
# ultralytics installe aussi opencv-python (version avec interface graphique), qui écrase la version
# headless et demande libxcb, absente de l'image slim : on ne garde que opencv-python-headless.
RUN pip install -r requirements-api.txt \
    && pip uninstall -y opencv-python opencv-python-headless \
    && pip install "opencv-python-headless>=4.9" \
    && python -c "import cv2; print('OpenCV', cv2.__version__)"

COPY configs/ configs/
COPY params.yaml params.yaml
COPY src/ src/
COPY api/ api/

# Les modèles ne sont pas copiés dans l'image : ils sont montés dans /app/models (volume),
# ce qui permet de changer de version sans reconstruire l'image. Les modèles du registre
# MLflow sont lus via MLFLOW_TRACKING_URI (voir env/*.env.example).
RUN mkdir -p models logs && useradd --create-home appuser && chown -R appuser /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/*
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
