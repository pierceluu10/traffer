# Stage 1: install dependencies (CPU-only PyTorch keeps the image small)
FROM python:3.11-slim AS builder

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install --no-cache-dir --prefix=/install -r requirements.txt

# Stage 2: runtime image
FROM python:3.11-slim

WORKDIR /app
COPY --from=builder /install /usr/local
COPY sim/ sim/
COPY rl/ rl/
COPY api/ api/
COPY web/ web/
COPY weights/ weights/
COPY results/ results/

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
