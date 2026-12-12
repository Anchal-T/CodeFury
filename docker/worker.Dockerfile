# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --user-group worker \
    && chown 10001:10001 /workspace

RUN python -m pip install --no-cache-dir pytest

COPY --chown=10001:10001 orchestrator/scripts/fake_worker.py /opt/codefury/fake_worker.py
COPY --chown=10001:10001 docker/worker_runtime.py /opt/codefury/worker_runtime.py
COPY --chown=10001:10001 docker/cache_server.py docker/cache_store.py docker/cache_capacity.py /opt/codefury/

USER 10001:10001
CMD ["python", "-c", "import time; time.sleep(10**8)"]
