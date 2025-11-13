import base64
import json
import os
from pathlib import Path

import mlflow
import torch


def init():
    global asr_pipeline, device, forced_decoder_ids

    model_dir = Path(os.getenv("AZUREML_MODEL_DIR", "."))
    model_uri = model_dir / "model"
    if not model_uri.exists():
        raise FileNotFoundError(f"MLflow model directory not found at {model_uri}")

    asr_pipeline = mlflow.transformers.load_model(str(model_uri))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        asr_pipeline.to(device)
    except AttributeError:
        if hasattr(asr_pipeline, "model"):
            asr_pipeline.model.to(device)
            asr_pipeline.model.eval()

    forced_decoder_ids = asr_pipeline.tokenizer.get_decoder_prompt_ids(
        language="portuguese",
        task="transcribe",
    )

    print("Whisper pipeline loaded via MLflow and ready.")


def run(raw_data):
    try:
        # Azure ML sends input_data as a DataFrame in split orientation
        data = json.loads(raw_data)
        # Support both DataFrame and record input
        if "input_data" in data:
            if isinstance(data["input_data"], dict) and "data" in data["input_data"]:
                # DataFrame split orientation
                audio_b64_list = [row[0] for row in data["input_data"]["data"]]
            elif isinstance(data["input_data"], list):
                # List of dicts
                audio_b64_list = [row.get("audio_base64") for row in data["input_data"]]
            else:
                raise ValueError("Unsupported input_data format")
        else:
            raise ValueError("Missing input_data in request")

        results = []
        for audio_b64 in audio_b64_list:
            if not audio_b64:
                results.append({"error": "Empty audio_base64"})
                continue
            audio_bytes = base64.b64decode(audio_b64)
            # Convert bytes to float32 PCM while preserving the original sampling rate
            import io
            import soundfile as sf

            audio_array, sampling_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            if audio_array.ndim > 1:
                # Collapse stereo/mono inconsistencies so Whisper sees a single waveform
                audio_array = audio_array.mean(axis=1)

            generate_kwargs = {
                "repetition_penalty": 1.2,
                "no_repeat_ngram_size": 3,
                "max_new_tokens": 128,
                "do_sample": False,
                "forced_decoder_ids": forced_decoder_ids,
            }
            pipeline_inputs = {"array": audio_array, "sampling_rate": sampling_rate}

            transcription = asr_pipeline(
                pipeline_inputs,
                generate_kwargs=generate_kwargs,
                batch_size=1,
            )["text"]
            results.append({"transcription": transcription})
        return json.dumps(results)
    except Exception as e:
        return json.dumps({"error": str(e)})
