# Backend Dockerfile for Amadeus System (FastAPI + SQLite WAL/sqlite-vec + Edge-TTS)
FROM python:3.12-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system dependencies for audio processing & compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy backend source code
COPY . .

# Run as non-root user and ensure writable app/volume mount points
RUN useradd --create-home --shell /bin/false amadeus && \
    mkdir -p /app/data /app/weights && \
    chown -R amadeus:amadeus /app

# Create volume mount point for persistent SQLite (WAL + FTS5 + sqlite-vec) and weights data
VOLUME ["/app/data", "/app/weights"]

EXPOSE 8000

# Health check probing /api/health
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

USER amadeus

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
