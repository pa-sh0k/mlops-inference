# syntax=docker/dockerfile:1

# python:3.12-slim (Debian trixie), multi-arch index pinned by digest.
ARG PYTHON_IMAGE=python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

# ---- dependencies: hash-locked wheels into a pip-free virtualenv --------------------------
FROM ${PYTHON_IMAGE} AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONDONTWRITEBYTECODE=1
RUN python -m venv --without-pip /opt/venv
COPY requirements.txt /tmp/requirements.txt
RUN pip --python /opt/venv/bin/python install \
        --require-hashes --only-binary :all: --no-deps -r /tmp/requirements.txt
# The application is plain source on PYTHONPATH (not an installed distribution), so the
# image's package inventory is exactly the locked runtime closure.
COPY src/oip_server /opt/app/oip_server
RUN python -m compileall -q -j 0 --invalidation-mode unchecked-hash /opt/venv/lib /opt/app \
    && chmod -R a+rX /opt/venv /opt/app

# ---- model weights: fetched on the build platform (no emulation needed) -------------------
FROM --platform=$BUILDPLATFORM ${PYTHON_IMAGE} AS model
ARG MODEL_URL=https://huggingface.co/dacorvo/mnist-mlp/resolve/7ed1e96d182395fd7380ea8495b9eb2364ce9dc1/model.safetensors
ARG MODEL_SHA256=59dfd2968fc0c60192c8e41ecff29f9271ec625684c9c3368ceae4166d089aec
COPY src/oip_server/fetch.py /tmp/fetch.py
RUN python /tmp/fetch.py --url "$MODEL_URL" --sha256 "$MODEL_SHA256" \
        --dest /opt/model/model.safetensors \
    && chmod -R a+rX /opt/model

# ---- runtime --------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE}
ARG VERSION=0.0.0-dev
ARG REVISION=unknown
ARG SOURCE=https://github.com/pa-sh0k/mlops-inference

LABEL org.opencontainers.image.title="mlops-inference" \
      org.opencontainers.image.description="Open Inference Protocol (KServe v2) server for the dacorvo/mnist-mlp digit classifier" \
      org.opencontainers.image.source="${SOURCE}" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="Apache-2.0"

# Drop pip (and the wheels ensurepip bundles) from the base interpreter: the service
# never installs anything at runtime.
RUN python -m pip uninstall --yes --quiet pip \
    && rm -rf /usr/local/lib/python3.12/ensurepip/_bundled /root/.cache \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid 10001 --no-create-home \
        --home-dir /nonexistent --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/app /opt/app
COPY --from=model /opt/model /opt/model

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/opt/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    SERVICE_VERSION=${VERSION} \
    MODEL_NAME=mnist-mlp \
    MODEL_PATH=/opt/model/model.safetensors

USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request as r; p = os.environ.get('HTTP_PORT') or os.environ.get('PORT') or '8080'; r.urlopen('http://127.0.0.1:' + p + '/v2/health/ready', timeout=2)"]
ENTRYPOINT ["python", "-m", "oip_server"]
