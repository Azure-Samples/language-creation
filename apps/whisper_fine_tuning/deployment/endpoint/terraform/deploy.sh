#!/usr/bin/env bash
set -euo pipefail

# Check if terraform is installed; if not, install it
if ! command -v terraform &>/dev/null; then
  echo "Terraform not found. Installing Terraform..."
  TERRAFORM_VERSION="1.5.0"  # Modify version as needed
  TERRAFORM_ZIP="terraform_${TERRAFORM_VERSION}_linux_amd64.zip"
  TEMP_DIR=$(mktemp -d)
  wget "https://releases.hashicorp.com/terraform/${TERRAFORM_VERSION}/${TERRAFORM_ZIP}" -O "${TEMP_DIR}/${TERRAFORM_ZIP}"
  unzip "${TEMP_DIR}/${TERRAFORM_ZIP}" -d "${TEMP_DIR}"
  sudo mv "${TEMP_DIR}/terraform" /usr/local/bin/
  rm -rf "${TEMP_DIR}"
  echo "Terraform installed successfully."
fi

# Deploy wrapper: loads .env and exports TF_VAR_<lowercase> variables for Terraform
# Usage: place a .env in this folder (or edit .env.sample), then run ./deploy.sh

ENV_FILE=".env"
if [[ -f "$ENV_FILE" ]]; then
  echo "Loading $ENV_FILE and exporting TF_VAR_* variables for Terraform"
  while IFS='=' read -r raw_key raw_value || [[ -n "$raw_key" ]]; do
    key="$raw_key"
    value="$raw_value"
    # skip comments and empty lines
    [[ -z "${key// /}" ]] && continue
    [[ "$key" =~ ^\s*# ]] && continue
    # trim spaces
    key=$(echo "$key" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    value=$(echo "$value" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    # remove surrounding quotes if any
    value=$(echo "$value" | sed 's/^"\(.*\)"$/\1/; s/^'\''\(.*\)'\''$/\1/')
    # lowercase the key for TF_VAR convention
    lc_key=$(echo "$key" | tr '[:upper:]' '[:lower:]')
    export_var_name="TF_VAR_${lc_key}"
    export ${export_var_name}="$value"
    echo "Exported ${export_var_name}='${value}'"
  done < "$ENV_FILE"
else
  echo "No $ENV_FILE found. Create one or pass -var flags to terraform."
fi

echo "Running terraform init && apply"
terraform init
terraform apply -auto-approve "$@"
