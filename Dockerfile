# =============================================================================
# Dockerfile — BreedLens HF Space (Docker SDK)
# =============================================================================
# Deploys the FastAPI backend with both models on Hugging Face Spaces.
# HF Spaces requires port 7860.
# =============================================================================

FROM python:3.10-slim

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first (for Docker layer caching)
COPY requirements.txt .

# Install PyTorch CPU (smaller image for HF Space free tier)
RUN pip install --no-cache-dir \
    torch==2.5.1+cpu \
    torchvision==0.20.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app.py .
COPY inference.py .

# Copy models (tracked via Git LFS)
COPY models/ ./models/

# Copy metadata
COPY metadata/ ./metadata/

# HF Spaces requires port 7860
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')" || exit 1

# Run FastAPI with uvicorn
CMD ["python", "app.py"]
