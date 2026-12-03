# syntax=docker/dockerfile:1
FROM python:3.14-slim

WORKDIR /app

# Dépendances système :
# - libgomp1 : requis par LightGBM / XGBoost (OpenMP)
# - curl     : utilisé par le HEALTHCHECK
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Dépendances Python figées pour rester compatibles avec les artefacts joblib.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Code et modèles déjà entraînés. Les données brutes (~1,1 Go) sont exclues
# par .dockerignore : l'image est autonome et ne réentraîne aucun modèle.
COPY . .

ENV FRAUDGUARD_DB=/app/data/fraudguard.db \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN mkdir -p /app/data

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
