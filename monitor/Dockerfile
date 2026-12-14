FROM docker.io/library/python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    DATA_DIR=/data

WORKDIR /app

RUN pip install --no-cache-dir pywebpush

COPY app.py /app/app.py
COPY static /app/static

RUN mkdir -p /data && chmod 755 /app/app.py

EXPOSE 8080

CMD ["python3", "/app/app.py"]
