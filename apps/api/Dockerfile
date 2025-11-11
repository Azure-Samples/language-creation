# syntax=docker/dockerfile:1

ARG PYTHON_IMAGE=python:3.13-slim

FROM ${PYTHON_IMAGE} AS build
ENV PYTHONDONTWRITEBYTECODE=1 \
	PYTHONUNBUFFERED=1 \
	PIP_DISABLE_PIP_VERSION_CHECK=1 \
	PIP_NO_CACHE_DIR=1 \
	VIRTUAL_ENV=/opt/venv \
	PATH="/opt/venv/bin:$PATH"
WORKDIR /app

# Build stage compiles native deps once and reuses the venv downstream.
RUN apt-get update \
	&& apt-get install --no-install-recommends -y \
		build-essential \
		libasound2-dev \
		libpulse-dev \
		libasound2 \
		libpulse0 \
		libssl3 \
		ca-certificates \
	&& rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip setuptools wheel \
	&& pip wheel --wheel-dir /tmp/runtime_wheels . \
	&& pip wheel --wheel-dir /tmp/dev_wheels --find-links=/tmp/runtime_wheels .[dev,lint] \
	&& rm -rf /root/.cache/pip

FROM build AS dev
ENV VIRTUAL_ENV=/opt/venv \
	PATH="/opt/venv/bin:$PATH"
RUN python -m venv "$VIRTUAL_ENV" \
	&& pip install --upgrade pip \
	&& pip install --no-cache-dir --no-index \
		--find-links=/tmp/runtime_wheels \
		--find-links=/tmp/dev_wheels \
		text-generation[dev,lint] \
	&& rm -rf /tmp/runtime_wheels /tmp/dev_wheels \
	&& find "$VIRTUAL_ENV" -type f -name '*.py[co]' -delete \
	&& find "$VIRTUAL_ENV" -type d -name '__pycache__' -prune -exec rm -rf {} +
COPY src ./src
EXPOSE 8000
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

FROM ${PYTHON_IMAGE} AS prod
ENV PYTHONDONTWRITEBYTECODE=1 \
	PYTHONUNBUFFERED=1 \
	PIP_DISABLE_PIP_VERSION_CHECK=1 \
	PIP_NO_CACHE_DIR=1 \
	VIRTUAL_ENV=/opt/venv \
	PATH="/opt/venv/bin:$PATH"
WORKDIR /app

# Install runtime audio libraries for Azure Speech SDK
RUN apt-get update \
	&& apt-get install --no-install-recommends -y \
		libasound2 \
		libpulse0 \
		libssl3 \
		ca-certificates \
	&& rm -rf /var/lib/apt/lists/*

RUN python -m venv "$VIRTUAL_ENV"
COPY --from=build /tmp/runtime_wheels /tmp/runtime_wheels
RUN pip install --upgrade pip \
	&& pip install --no-cache-dir --no-index --find-links=/tmp/runtime_wheels text-generation \
	&& rm -rf /tmp/runtime_wheels \
	&& find "$VIRTUAL_ENV" -type f -name '*.py[co]' -delete \
	&& find "$VIRTUAL_ENV" -type d -name '__pycache__' -prune -exec rm -rf {} + \
	&& pip cache purge || true
COPY src ./src
EXPOSE 8080
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080"]
