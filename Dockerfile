FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY data/processed/pdfs/pdf_metadata.json ./data/processed/pdfs/pdf_metadata.json

# Ensure non-root containers (e.g. Hugging Face Spaces UID 1000) can write ChromaDB
RUN chmod -R 777 /app

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
