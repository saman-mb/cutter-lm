FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir pyyaml

COPY core /app/core

ENV PYTHONPATH=/app
EXPOSE 8095

CMD ["python", "-m", "core.registry.server", "--host", "0.0.0.0", "--port", "8095", "--project", "example"]
