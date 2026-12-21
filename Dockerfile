# Offline release-verification container (currently used only for `make docker-verify`).
FROM cgr.dev/chainguard/wolfi-base:latest@sha256:08fde33c72c0d405d41a7176291e445d12572ce9adc8fe494aa0be6e92f826a5

COPY --from=ghcr.io/astral-sh/uv:0.10.2@sha256:94a23af2d50e97b87b522d3cea24aaf8a1faedec1344c952767434f69585cbf9 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR="/opt/python" \
    PATH="/app/.venv/bin:$PATH"

# hadolint ignore=DL3018
RUN apk add --no-cache libstdc++ && \
    uv python install 3.12 && \
    rm -rf /opt/python/*/lib/python*/ensurepip /opt/python/*/lib/python*/site-packages/pip* /opt/python/*/bin/pip*

WORKDIR /app

COPY pyproject.toml uv.lock .python-version /app/
RUN uv sync --frozen --no-cache --no-install-project

COPY README.md LICENSE SHA256SUMS.txt sbom.cdx.json /app/
COPY docs /app/docs
COPY src /app/src
COPY scripts /app/scripts
COPY weights.v43 /app/weights.v43
COPY artifacts/*.json /app/artifacts/

RUN uv sync --frozen --no-cache && \
    mkdir -p /cache /out && \
    chown -R 65532:65532 /cache /out

USER 65532:65532

CMD ["python", "scripts/verify_release.py"]
