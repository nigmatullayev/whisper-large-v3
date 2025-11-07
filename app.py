from runpod import serverless
import torch
import whisper
import tempfile
import base64

model = whisper.load_model("large-v3")

def handler(event):
    input_data = event.get("input", {})
    audio_b64 = input_data.get("audio_base64")

    if not audio_b64:
        return {"error": "audio_base64 not provided"}

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(base64.b64decode(audio_b64))
        tmp_path = tmp.name

    result = model.transcribe(tmp_path)
    text = result["text"]
    return {"transcript": text}

serverless.start({"handler": handler})
