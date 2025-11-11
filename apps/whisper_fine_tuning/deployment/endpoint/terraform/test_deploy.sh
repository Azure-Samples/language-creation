#!/usr/bin/env bash
set -euo pipefail

# test_deploy.sh
# Test an Azure ML managed online endpoint or a direct scoring URI by sending audio.
#
# Usage:
#   ./test_deploy.sh --file path/to/example.wav [--endpoint-name NAME --resource-group RG --workspace-name WS]
#   or set the env vars ENDPOINT_NAME, RESOURCE_GROUP, WORKSPACE_NAME
#   or set SCORING_URI and the script will call it directly using AAD token fetched from az
#
# The script builds a JSON payload {"audio_base64": "<base64 wav>"} and then calls
# - az ml online-endpoint invoke (preferred if az ml extension present)
# - otherwise falls back to curl against SCORING_URI with an AAD access token

# ./test_deploy.sh --endpoint-name whisper-edp-v1 --file "/Users/karinaassiniandreatta/Documents/06 microsoft_codes/azuresamples/whisper-fine-tuning/src/core/create_data/test_data/audio31.opus"
#./test_deploy.sh --endpoint-name whisper-edp-v1 --resource-group KA-SAND-RG  --workspace-name ml-sandbox-core --file "/Users/karinaassiniandreatta/Documents/06 microsoft_codes/azuresamples/whisper-fine-tuning/src/core/create_data/test_data/audio31.opus"

usage() {
  cat <<EOF
Usage: $0 --file <audio.wav> [--endpoint-name NAME --resource-group RG --workspace-name WS]

Options (any can be set via env):
  --file PATH            WAV file to send (required)
  --endpoint-name NAME   Azure ML endpoint name (optional)
  --resource-group RG    Resource group (optional)
  --workspace-name WS    Workspace name (optional)
  --scoring-uri URI      Direct scoring URI (optional, env SCORING_URI)
  --request-file FILE    Save generated request JSON to FILE (optional)
  --help                 Show this help

Examples:
  ENDPOINT_NAME=my-endp RESOURCE_GROUP=my-rg WORKSPACE_NAME=my-ws ./test_deploy.sh --file sample.wav
  SCORING_URI=https://.../score ./test_deploy.sh --file sample.wav
EOF
}

AUDIO_FILE=""
ENDPOINT_NAME="${ENDPOINT_NAME:-}"
RESOURCE_GROUP="${RESOURCE_GROUP:-}"
WORKSPACE_NAME="${WORKSPACE_NAME:-}"
SCORING_URI="${SCORING_URI:-}"
REQUEST_FILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --file) AUDIO_FILE="$2"; shift 2;;
    --endpoint-name) ENDPOINT_NAME="$2"; shift 2;;
    --resource-group) RESOURCE_GROUP="$2"; shift 2;;
    --workspace-name) WORKSPACE_NAME="$2"; shift 2;;
    --scoring-uri) SCORING_URI="$2"; shift 2;;
    --request-file) REQUEST_FILE="$2"; shift 2;;
    --help) usage; exit 0;;
    *) echo "Unknown arg: $1"; usage; exit 1;;
  esac
done

if [[ -z "$AUDIO_FILE" ]]; then
  echo "Error: --file is required"
  usage
  exit 2
fi

if [[ ! -f "$AUDIO_FILE" ]]; then
  echo "Error: file not found: $AUDIO_FILE"
  exit 3
fi

#TMPREQ=$(mktemp --suffix .json)
TMPREQ=$(mktemp /tmp/tmpreq.XXXXXX.json)
trap 'rm -f "$TMPREQ"' EXIT

# base64 encode the audio (no line breaks)
if command -v base64 &>/dev/null; then
  # macOS base64 does not support -w, so use input redirection and remove newlines
  AUDIO_B64=$(base64 < "$AUDIO_FILE" | tr -d '\n')
else
  # fallback to openssl if base64 is not available
  AUDIO_B64=$(openssl base64 -A < "$AUDIO_FILE")
fi

#jq -n '{input_data: {columns: ["input"], index: [0], data: [["/Users/karinaassiniandreatta/Documents/06 microsoft_codes/azuresamples/whisper-fine-tuning/src/core/create_data/test_data/audio31.opus"]]}, params: {}}' > "$TMPREQ"

jq -n '{input_data: {columns: ["input"], index: [0], data: [["https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3"]]}, params: {}}' > "$TMPREQ"

if [[ -n "$REQUEST_FILE" ]]; then
  cp "$TMPREQ" "$REQUEST_FILE"
  echo "Saved request JSON to $REQUEST_FILE"
fi


echo "Request JSON (full):"
cat "$TMPREQ"
echo

echo
# Prefer az ml online-endpoint invoke if available
if command -v az &>/dev/null && az extension show -n ml &>/dev/null 2>&1; then
  if [[ -n "$ENDPOINT_NAME" && -n "$RESOURCE_GROUP" && -n "$WORKSPACE_NAME" ]]; then
    echo "Invoking endpoint via az ml online-endpoint invoke: $ENDPOINT_NAME"
    az ml online-endpoint invoke --name "$ENDPOINT_NAME" --resource-group "$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME" --request-file "$TMPREQ" || {
      echo "az ml invoke failed"
      exit 4
    }
    exit 0
  else
    echo "az ml extension present but endpoint/workspace args missing; skipping az ml invoke"
  fi
fi

# Fallback: require SCORING_URI
if [[ -z "$SCORING_URI" ]]; then
  echo "SCORING_URI not provided and az ml invoke unavailable. Provide SCORING_URI env or set ENDPOINT_NAME/RESOURCE_GROUP/WORKSPACE_NAME for az invocation."
  exit 5
fi

# Acquire access token for management resource
if ! command -v az &>/dev/null; then
  echo "az CLI not found; cannot acquire AAD token for direct curl. Install az or use az ml invoke." >&2
  exit 6
fi

TOKEN=$(az account get-access-token --resource https://management.azure.com/ --query accessToken -o tsv)
if [[ -z "$TOKEN" ]]; then
  echo "Failed to acquire access token via az" >&2
  exit 7
fi

echo "Calling SCORING_URI: $SCORING_URI"
HTTP_RESP=$(curl -sS -X POST "$SCORING_URI" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  --data-binary "@$TMPREQ") || true

if [[ -z "$HTTP_RESP" ]]; then
  echo "No response (empty)."
  exit 8
fi

echo "Response:"
echo "$HTTP_RESP" | jq || echo "$HTTP_RESP"

exit 0
