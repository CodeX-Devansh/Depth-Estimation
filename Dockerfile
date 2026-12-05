
# Base Image
FROM python:3.10-slim

# Working Directory
WORKDIR /app

# Environment Variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

ENV HOME=/home/appuser
ENV TORCH_HOME=/tmp/torch_cache
ENV HF_HOME=/tmp/hf_cache
ENV MPLCONFIGDIR=/tmp/matplotlib_cache

# Install system dependencies
# Git is required by torch.hub to download MiDaS.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app.py .
COPY index.html .

# Create non-root user and writable directories
RUN groupadd -r appgroup && \
    useradd --create-home --home-dir /home/appuser \
    --no-log-init -r -g appgroup appuser && \
    mkdir -p /tmp/torch_cache /tmp/hf_cache \
    /tmp/matplotlib_cache && \
    chown -R appuser:appgroup \
    /app /home/appuser /tmp/torch_cache \
    /tmp/hf_cache /tmp/matplotlib_cache

# Hugging Face Spaces port
EXPOSE 7860

# Run application as non-root user
USER appuser

# Start FastAPI using Gunicorn
CMD ["gunicorn", "-w", "1", "-k", "uvicorn.workers.UvicornWorker", "app:app", "--bind", "0.0.0.0:7860", "--timeout", "120"]
