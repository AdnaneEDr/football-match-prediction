FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY scripts/ scripts/
COPY data/raw/ data/raw/
COPY data/processed/matches_clean.csv data/processed/upcoming_matches.csv data/processed/
COPY models/ models/

EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
