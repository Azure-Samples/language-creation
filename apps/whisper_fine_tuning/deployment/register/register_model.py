import os
import sys
import argparse
import logging
from datetime import datetime

import mlflow
from mlflow.tracking import MlflowClient

# Fix the path to point to the repository root where 'src' directory is located
repo_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, repo_root)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_latest_run_from_experiment(experiment_name: str) -> str:
    """
    Get the latest run ID from the specified experiment.
    
    Args:
        experiment_name: Name of the MLflow experiment
        
    Returns:
        run_id: The ID of the latest run
    """
    client = MlflowClient()
    
    try:
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            raise ValueError(f"Experiment '{experiment_name}' not found")
        
        experiment_id = experiment.experiment_id
        
        # Get runs from experiment, sorted by start time (latest first)
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            order_by=["start_time DESC"],
            max_results=1
        )
        
        if not runs:
            raise ValueError(f"No runs found in experiment '{experiment_name}'")
        
        latest_run = runs[0]
        logger.info(f"Found latest run: {latest_run.info.run_id}")
        logger.info(f"Run status: {latest_run.info.status}")
        logger.info(f"Run start time: {datetime.fromtimestamp(latest_run.info.start_time / 1000)}")
        
        return latest_run.info.run_id
        
    except Exception as e:
        logger.error(f"Error getting latest run: {e}")
        raise


def register_model(run_id: str, model_name: str, artifact_path: str = "model") -> str:
    """
    Register a model from the specified run.
    
    Args:
        run_id: MLflow run ID containing the model
        model_name: Name to register the model under
        artifact_path: Path to the model artifact in the run
        
    Returns:
        model_version: The version number of the registered model
    """
    client = MlflowClient()
    
    try:
        # Construct the model URI
        model_uri = f"runs:/{run_id}/{artifact_path}"
        
        # Register the model
        model_version = mlflow.register_model(
            model_uri=model_uri,
            name=model_name
        )
        
        logger.info(f"Model registered successfully!")
        logger.info(f"Model name: {model_name}")
        logger.info(f"Model version: {model_version.version}")
        logger.info(f"Model URI: {model_uri}")
        
        return model_version.version
        
    except Exception as e:
        logger.error(f"Error registering model: {e}")
        raise


def set_model_stage(model_name: str, version: str, stage: str = "Staging"):
    """
    Set the stage for a model version.
    
    Args:
        model_name: Name of the registered model
        version: Version number of the model
        stage: Stage to set (None, Staging, Production, Archived)
    """
    client = MlflowClient()
    
    try:
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage
        )
        
        logger.info(f"Model {model_name} version {version} moved to {stage} stage")
        
    except Exception as e:
        logger.error(f"Error setting model stage: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Register the latest model from an MLflow experiment"
    )
    
    parser.add_argument(
        "--experiment_name",
        type=str,
        required=True,
        help="Name of the MLflow experiment to get the latest run from"
    )
    
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Name to register the model under. If not provided, will be auto-generated from experiment name"
    )
    
    parser.add_argument(
        "--artifact_path",
        type=str,
        default="model",
        help="Path to the model artifact in the run (default: 'model')"
    )
    
    parser.add_argument(
        "--stage",
        type=str,
        default="Staging",
        choices=["None", "Staging", "Production", "Archived"],
        help="Stage to set for the registered model (default: 'Staging')"
    )
    
    parser.add_argument(
        "--also_register_adapter",
        action="store_true",
        help="Also register the PEFT adapter if available"
    )
    
    args = parser.parse_args()
    
    # Generate model name if not provided
    if args.model_name is None:
        # Extract a clean model name from experiment name
        # e.g., "whisper-gujarati-whisper-large-v2-lora-20251015" -> "whisper-gujarati-large-v2"
        experiment_parts = args.experiment_name.split("-")
        if len(experiment_parts) >= 4:
            args.model_name = f"whisper-{experiment_parts[1]}-{experiment_parts[3]}-{experiment_parts[4]}"
        else:
            args.model_name = args.experiment_name.replace("-", "_")
        
        logger.info(f"Auto-generated model name: {args.model_name}")
    
    try:
        # Get the latest run from the experiment
        logger.info(f"Getting latest run from experiment: {args.experiment_name}")
        run_id = get_latest_run_from_experiment(args.experiment_name)
        
        # Register the main model
        logger.info(f"Registering model: {args.model_name}")
        version = register_model(run_id, args.model_name, args.artifact_path)
        
        # Set the stage
        if args.stage != "None":
            logger.info(f"Setting model stage to: {args.stage}")
            set_model_stage(args.model_name, version, args.stage)
        
        # Also register adapter if requested
        if args.also_register_adapter:
            try:
                adapter_model_name = f"{args.model_name}-adapter"
                logger.info(f"Registering adapter model: {adapter_model_name}")
                adapter_version = register_model(run_id, adapter_model_name, "adapter_peft")
                
                if args.stage != "None":
                    set_model_stage(adapter_model_name, adapter_version, args.stage)
                    
            except Exception as e:
                logger.warning(f"Could not register adapter model: {e}")
        
        logger.info("Model registration completed successfully!")
        logger.info(f"You can now use the model with: mlflow.transformers.load_model('models:/{args.model_name}/{version}')")
        
    except Exception as e:
        logger.error(f"Model registration failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()