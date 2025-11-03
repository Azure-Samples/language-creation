variable "resource_group" {
  description = "Azure resource group where the ML workspace resides"
  type        = string
}

variable "workspace_name" {
  description = "Azure ML workspace name"
  type        = string
}

variable "location" {
  description = "Azure region for the endpoint"
  type        = string
  default     = "eastus"
}

variable "endpoint_name" {
  description = "Name for the Azure ML online endpoint"
  type        = string
}

variable "model_name" {
  description = "Name of the model registered in MLflow (Azure ML)"
  type        = string
}

variable "model_version" {
  description = "Version of the model to deploy"
  type        = string
  default     = "1"
}

variable "environment_name" {
  description = "Azure ML environment name used to build the container"
  type        = string
}

variable "deployment_name" {
  description = "Name for the deployment (traffic target)"
  type        = string
  default     = "blue"
}

variable "cpu_cores" {
  type    = number
  default = 1
}

variable "memory_gb" {
  type    = number
  default = 4
}

resource "null_resource" "create_endpoint" {
  # Re-run the provisioner when any of these inputs change
  triggers = {
    endpoint    = var.endpoint_name
    deployment  = var.deployment_name
    model       = "${var.model_name}:${var.model_version}"
    environment = var.environment_name
    resources   = "${var.cpu_cores}-${var.memory_gb}"
  }

  provisioner "local-exec" {
    # Use set -ex so failures are shown and commands are printed for debugging
    command = <<EOT
set -ex
az account show > /dev/null

if az extension show -n azure-cli-ml >/dev/null 2>&1; then
  echo "WARNING: extension 'azure-cli-ml' is installed alongside 'ml'. This can cause conflicts. Consider running: az extension remove -n azure-cli-ml"
fi

# Create endpoint YAML and apply (create or update)
cat > /tmp/endpoint_${var.endpoint_name}.yml <<YAML
name: ${var.endpoint_name}
auth_mode: aml_token
YAML

echo "Creating or updating endpoint ${var.endpoint_name} using /tmp/endpoint_${var.endpoint_name}.yml"
az ml online-endpoint create --file /tmp/endpoint_${var.endpoint_name}.yml --resource-group ${var.resource_group} --workspace-name ${var.workspace_name} || \
az ml online-endpoint update --file /tmp/endpoint_${var.endpoint_name}.yml --name ${var.endpoint_name} --resource-group ${var.resource_group} --workspace-name ${var.workspace_name}

# Create deployment YAML dynamically
cat > /tmp/deployment_${var.deployment_name}.yml <<YAML
name: ${var.deployment_name}
endpoint_name: ${var.endpoint_name}
code_configuration:
  code: ./
  scoring_script: score.py
model: azureml:${var.model_name}:${var.model_version}
environment: azureml:${var.environment_name}
instance_type: Standard_E64s_v3
instance_count: 3
request_settings:
    max_concurrent_requests_per_instance: 1
    request_timeout_ms: 10000
liveness_probe:
  initial_delay: 10
  period: 10
  timeout: 2
  success_threshold: 1
  failure_threshold: 30
readiness_probe:
  initial_delay: 120
  period: 10
  timeout: 2
  success_threshold: 1
  failure_threshold: 30
YAML

echo "Creating or updating deployment ${var.deployment_name} for endpoint ${var.endpoint_name}"
 # Validate model exists in the workspace before attempting deployment
# Check model exists
if ! az ml model show -n "${var.model_name}" -v "${var.model_version}" --resource-group ${var.resource_group} --workspace-name ${var.workspace_name} >/dev/null 2>&1; then
  echo "ERROR: Model '${var.model_name}' version '${var.model_version}' not found in workspace ${var.workspace_name} (RG ${var.resource_group})."
  echo "Register the model or correct MODEL_NAME/MODEL_VERSION in your .env or TF variables."
  exit 1
fi

# Validate environment exists (warn only)
# environment variable is emitted as azureml:<envname>:<ver>; strip azureml: if present
env_ref="${var.environment_name}"
# Use portable parsing to split name:version
env_check_name=$(printf "%s" "$${env_ref}" | cut -d':' -f1)
env_check_version=$(printf "%s" "$${env_ref}" | cut -d':' -f2-)
if ! az ml environment show --name "$${env_check_name}" --version "$${env_check_version}" --resource-group ${var.resource_group} --workspace-name ${var.workspace_name} >/dev/null 2>&1; then
  echo "WARNING: Environment '${var.environment_name}' not found as a registered environment in workspace ${var.workspace_name}."
  echo "Ensure the environment is registered (azureml:<name>:<version>) or use a valid environment reference."
fi

az ml online-deployment create --file /tmp/deployment_${var.deployment_name}.yml --resource-group ${var.resource_group} --workspace-name ${var.workspace_name} || \
az ml online-deployment update --file /tmp/deployment_${var.deployment_name}.yml --name ${var.deployment_name} --endpoint-name ${var.endpoint_name} --resource-group ${var.resource_group} --workspace-name ${var.workspace_name}

echo "Deployment applied. You may need to adjust traffic or default deployment using the Azure CLI version you have installed."
EOT
  }
}
