# Environment Setup

Before proceeding, ensure you are logged in with the Azure CLI using `az login`.

1. Set your Azure subscription:
    ```bash
    az account set --subscription "<subscription ID>"
    ```

2. Configure default workspace and resource group:
    ```bash
    az configure --defaults workspace="<Azure Machine Learning workspace name>" group="<resource group>"
    ```

3. Create the Azure ML environment:
    ```bash
    az ml environment create -f deployment/env_endpoint/environment.yml
    ```

4. Define your environment variables:
    Create or update the `.env` file located in the `deployment/endpoint` directory with the required configuration values.


## Model Registration (`training/register_model.py`)

After training, use this script to register the latest model from an experiment into MLflow Model Registry:

```bash
# Register with auto-generated model name
python deployment/training/register_model.py \
    --experiment_name "whisper-gujarati-whisper-large-v2-lora-20251015"

# Register with custom model name and set to Production
python deployment/training/register_model.py \
    --experiment_name "whisper-gujarati-whisper-large-v2-lora-20251015" \
    --model_name "whisper-gujarati-production" \
    --stage "Production"

# Register both main model and PEFT adapter
python deployment/register/register_model.py --experiment_name "whisper-matis-v1"  --model_name "whisper-matis-v1" --artifact_path model --also_register_adapter True
```

**What the registration script does:**
1. **Finds the latest run** from the specified MLflow experiment
2. **Registers the model** in MLflow Model Registry with versioning
3. **Sets model stage** (None, Staging, Production, Archived)
4. **Optionally registers PEFT adapters** as separate models
5. **Auto-generates model names** based on experiment name if not provided

**Arguments:**
- `--experiment_name` (required): Name of the MLflow experiment
- `--model_name` (optional): Custom model name for registration
- `--artifact_path` (default: "model"): Path to model artifact in the run
- `--stage` (default: "Staging"): Model stage to set
- `--also_register_adapter`: Flag to also register the PEFT adapter

**After registration, use the model:**
```python
import mlflow

# Load registered model for inference
model_uri = "models:/whisper-gujarati-v1/1"  # or /latest
pipe = mlflow.transformers.load_model(model_uri)
result = pipe("path/to/audio.wav")
print(result["text"])
```


# Terraform wrapper for Azure ML online endpoint

This folder contains a lightweight Terraform wrapper and helper script to create or update an Azure Machine Learning Online Endpoint and a deployment that points to a model registered in the workspace (MLflow). It uses the Azure CLI `az ml` commands via a `null_resource` local-exec.

Prerequisites
- Install Terraform (>= 1.1.0)
- Install Azure CLI and login: `az login`
- Install the Azure ML extension: `az extension add -n ml`
- Ensure the target Azure ML workspace, resource group, and model (registered via MLflow / Azure ML) exist

Files in this folder
- `main.tf`, `variables.tf`, `outputs.tf`, `versions.tf` - Terraform files
- `deploy.sh` - helper script that reads `.env`, exports `TF_VAR_*` variables (lowercased keys) and runs `terraform init && terraform apply`
- `.env.sample` - example variables for local testing

Quick local test (recommended)

1. Copy the sample .env and edit:

```bash
cp .env.sample .env
# edit .env and set RESOURCE_GROUP, WORKSPACE_NAME, ENDPOINT_NAME, MODEL_NAME, ENVIRONMENT_NAME, etc.
```

2. Make the wrapper executable and run it:

```bash
chmod +x deploy.sh
./deploy.sh
```

The script will load `.env`, export `TF_VAR_*` variables, then run `terraform init` and `terraform apply -auto-approve`.

Direct Terraform usage

You can also run Terraform directly and pass variables from `.env` by converting to `terraform.tfvars` or exporting `TF_VAR_` variables.

- Convert `.env` to `terraform.tfvars` (simple):

```bash
sed -E 's/^([A-Za-z0-9_]+)=(.*)$/\L\1\E = "\2"/' .env > terraform.tfvars
terraform init
terraform apply -auto-approve
```

- Or export TF_VAR_ variables (example):

```bash
export TF_VAR_resource_group="my-rg"
export TF_VAR_workspace_name="my-ws"
export TF_VAR_endpoint_name="my-endpoint"
export TF_VAR_model_name="my-model"
export TF_VAR_environment_name="my-env"
terraform init
terraform apply -auto-approve
```

Notes and recommendations
- Do not commit `.env` to source control. Add `.env` to your `.gitignore`.
- The generated deployment YAML in `main.tf` is minimal. Update `main.tf` or replace the YAML generation if you need probes, autoscale, or advanced settings.
- This approach uses `az ml` CLI; for production, consider CI/CD pipelines that inject secrets securely or use ARM/Bicep templates.

If you want, I can:
- Add `.env` to the repository `.gitignore` for you
- Expand the generated deployment YAML to include autoscale, probes, or scaling rules
- Convert this flow to an ARM/Bicep template or a GitHub Actions workflow


### Endpoint test with test_deploy.sh

az extension update -n ml

example 

az ml online-deployment get-logs -g KA-SAND-RG -w ml-sandbox-core -e whisper-edp-v1 -n whisper-fine-tuned-3 -l 100

