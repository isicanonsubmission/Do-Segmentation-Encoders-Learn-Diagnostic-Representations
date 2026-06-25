ARG RAY_IMAGE=rayproject/ray:2.55.1-py311-gpu
FROM ${RAY_IMAGE}

USER root

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/generalized_foundational_embeddings_paper

COPY requirements-docker.txt .
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -r requirements-docker.txt

COPY --chown=ray:users src ./src
COPY --chown=ray:users experiments ./experiments
COPY --chown=ray:users resources/sam2_hiera_t.yaml ./resources/sam2_hiera_t.yaml
COPY --chown=ray:users resources/hiera_only.pth ./resources/hiera_only.pth


ENV PYTHONPATH=/workspace/generalized_foundational_embeddings_paper

USER ray

CMD ["bash"]
