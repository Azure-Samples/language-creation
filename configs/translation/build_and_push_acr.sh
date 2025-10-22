#!/usr/bin/env bash
set -euo pipefail

# Builds the prod image and pushes it to Azure Container Registry.
# Usage: ./build_and_push_acr.sh [registry-name] [image-name] [image-tag]
# Defaults: registry-name=vjavariacr, image-name=apps/translation, image-tag=latest

REGISTRY_NAME=${1:-vjavariacr}
IMAGE_NAME=${2:-apps/translation}
IMAGE_TAG=${3:-latest}
BUILD_STAGE=${BUILD_STAGE:-prod}
AZ_SUBSCRIPTION=${AZ_SUBSCRIPTION:-}
SKIP_ACR_LOGIN=${SKIP_ACR_LOGIN:-0}

command -v az >/dev/null 2>&1 || {
  echo "Azure CLI (az) not found; please install it first." >&2
  exit 1
}

command -v docker >/dev/null 2>&1 || {
  echo "Docker CLI not found; please install Docker before continuing." >&2
  exit 1
}

if [[ -n "$AZ_SUBSCRIPTION" ]]; then
  echo "Setting Azure subscription to $AZ_SUBSCRIPTION"
  az account set --subscription "$AZ_SUBSCRIPTION"
fi

if [[ "$SKIP_ACR_LOGIN" != "1" ]]; then
  echo "Logging in to ACR: $REGISTRY_NAME"
  az acr login --name "$REGISTRY_NAME"
else
  echo "Skipping ACR login step (SKIP_ACR_LOGIN=1)"
fi

FULL_IMAGE="${REGISTRY_NAME}.azurecr.io/${IMAGE_NAME}:${IMAGE_TAG}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_CONTEXT="${REPO_ROOT}/apps/translation"
DOCKERFILE_PATH="${BUILD_CONTEXT}/Dockerfile"
[[ -f "$DOCKERFILE_PATH" ]] || DOCKERFILE_PATH="${BUILD_CONTEXT}/DOCKERFILE"

if [[ ! -f "$DOCKERFILE_PATH" ]]; then
  echo "Expected Dockerfile not found in ${BUILD_CONTEXT}" >&2
  exit 1
fi

echo "Building Docker image $FULL_IMAGE with target stage $BUILD_STAGE"
docker build \
  --target "$BUILD_STAGE" \
  -t "$FULL_IMAGE" \
  -f "$DOCKERFILE_PATH" \
  "$BUILD_CONTEXT"

echo "Pushing image $FULL_IMAGE to Azure Container Registry"
docker push "$FULL_IMAGE"

echo "Listing repositories in $REGISTRY_NAME"
az acr repository list --name "$REGISTRY_NAME" --output table | grep -E "Repository|$(echo "$IMAGE_NAME" | cut -d/ -f1)" || true

echo "Done. Image available at: $FULL_IMAGE"
