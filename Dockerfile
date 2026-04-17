FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -U pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir gunicorn

COPY generate_data.py .
COPY train.py .
COPY app.py .

RUN python generate_data.py && \
    python train.py && \
    rm -f generate_data.py train.py && \
    rm -rf data/*.csv && \
    find /usr/local/lib/python3.10/site-packages -type d -name "tests" -exec rm -rf {} + 2>/dev/null || true && \
    find /usr/local/lib/python3.10/site-packages -type d -name "docs" -exec rm -rf {} + 2>/dev/null || true && \
    rm -rf /root/.cache/pip

EXPOSE 5000

ENV PORT=5000
ENV MODEL_DIR=/app/models
ENV FLASK_ENV=production

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--threads", "4", "app:app"]
