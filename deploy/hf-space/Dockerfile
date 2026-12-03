FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KERAS_BACKEND=torch \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt /app/requirements.txt

# CPU-only PyTorch keeps the image far smaller than the default CUDA wheel.
# The `torch>=2.2` line in requirements.txt is already satisfied afterwards.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
RUN pip install -r /app/requirements.txt

COPY api /app/api
COPY final_model.h5 /app/final_model.h5
COPY visualization /app/visualization

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
  CMD curl -fsS http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
