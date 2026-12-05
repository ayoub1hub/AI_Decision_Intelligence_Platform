FROM python:3.14-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir ".[gcs]"

ENV PYTHONUNBUFFERED=1
EXPOSE 8080
CMD ["python", "-m", "vertex_poc.server"]
