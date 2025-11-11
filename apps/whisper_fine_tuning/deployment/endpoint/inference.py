import urllib.request
import json
from dotenv import load_dotenv
import os
import base64, json, os, pathlib, requests


# Request data goes here
# The example below assumes JSON formatting which may be updated
# depending on the format your endpoint expects.
# More information can be found here:
# https://docs.microsoft.com/azure/machine-learning/how-to-deploy-advanced-entry-script
load_dotenv()  # Load environment variables from a .env file

audio_path = pathlib.Path(
    "/Users/karinaassiniandreatta/Documents/06 microsoft_codes/azuresamples/whisper-fine-tuning/src/core/create_data/matis/train_data/audio2.ogg"
)
audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("utf-8")

payload = {
    "input_data": {
        "columns": ["audio_base64"],
        "index": [0],
        "data": [[audio_b64]],
    },
    "params": {},
}
body = str.encode(json.dumps(payload))

url = os.getenv(
    "SCORE_ENDPOINT",
    "https://ml-sandbox-core-hdydq.eastus2.inference.ml.azure.com/score",
)
# Replace this with the primary/secondary key, AMLToken, or Microsoft Entra ID token for the endpoint
api_key = os.getenv("API_KEY")
if not api_key:
    raise Exception("A key should be provided to invoke the endpoint")


headers = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "Authorization": ("Bearer " + api_key),
}

req = urllib.request.Request(url, body, headers)

try:
    response = urllib.request.urlopen(req)
    raw_text = response.read().decode("utf-8")
    payload = json.loads(raw_text)

    if isinstance(payload, str):
        payload = json.loads(payload)

    if isinstance(payload, list) and payload:
        for item in payload:
            if isinstance(item, dict) and "transcription" in item:
                print(item["transcription"])
            else:
                print(item)
    else:
        print(payload)

except urllib.error.HTTPError as error:
    print("The request failed with status code: " + str(error.code))

    # Print the headers - they include the requert ID and the timestamp, which are useful for debugging the failure
    print(error.info())
    print(error.read().decode("utf8", "ignore"))
