FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    OMP_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    TOKENIZERS_PARALLELISM=false \
    AUTO_OPEN_BROWSER=false

# Install system dependencies for ffmpeg, OpenCV, MediaPipe, and build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip "setuptools<82" wheel && \
    pip install --no-build-isolation -r requirements.txt

# Pre-download the MediaPipe model into the image so the first request never
# needs network access to fetch model weights.
RUN python -c "import mediapipe as mp; h = mp.solutions.holistic.Holistic(); h.close()"

COPY . .

EXPOSE 7860

CMD ["gunicorn", "app.main:app", "-k", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:7860", "--timeout", "300", "--workers", "1"]