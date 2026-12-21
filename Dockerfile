FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

COPY --from=ghcr.io/astral-sh/uv:0.10.2@sha256:94a23af2d50e97b87b522d3cea24aaf8a1faedec1344c952767434f69585cbf9 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock /app/
RUN uv sync --frozen --no-cache --no-install-project

COPY README.md LICENSE SHA256SUMS.txt sbom.cdx.json /app/
COPY docs /app/docs
COPY src /app/src
COPY scripts /app/scripts
COPY weights.v43 /app/weights.v43
COPY artifacts/*.json /app/artifacts/

RUN uv sync --frozen --no-cache && \
    useradd --create-home --uid 10001 runner && \
    mkdir -p /cache /out && \
    chown -R runner:runner /cache /out

USER 10001:10001

CMD ["python", "scripts/verify_release.py"]
