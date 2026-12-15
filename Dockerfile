FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY sql/ ./sql/
COPY scripts/ ./scripts/
COPY docs/ ./docs/

RUN mkdir -p /app/data /app/artifacts /app/predictions

EXPOSE 8000

CMD ["python", "-m", "src.api.app"]
