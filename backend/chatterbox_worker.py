# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = [
#   "torch==2.8.0", "torchaudio==2.8.0", "numpy==1.26.0",
#   "resampy==0.4.3", "librosa==0.10.0", "s3tokenizer", "transformers==4.46.3",
#   "diffusers==0.29.0", "omegaconf==2.3.0", "resemble-perth==1.0.1",
#   "silero-vad==5.1.2", "conformer==0.3.2", "safetensors", "soundfile",
#   "huggingface-hub==0.25.2", "setuptools<81",
# ]
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "cpu" }
# torchaudio = { index = "cpu" }
# ///
import gc
import json
import os
import sys
from io import BytesIO
from textwrap import wrap
from pathlib import Path

import soundfile as sf
import torch


def load_model():
    precision = os.getenv("CHATTERBOX_T3_PRECISION", "fp32")
    if precision not in ("fp32", "int8"):
        raise ValueError("CHATTERBOX_T3_PRECISION must be fp32 or int8")
    directory = Path(__file__).resolve().parent / "models" / "chatterbox-pt-br"
    if not directory.is_dir():
        raise FileNotFoundError("Run backend/prepare_chatterbox.py to install the Chatterbox model.")
    sys.path.insert(0, str(directory / "src"))
    from chatterbox.tts import ChatterboxTTS

    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "4")))
    model = ChatterboxTTS.from_local(directory, device="cpu")
    if precision == "int8":
        from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic

        # Only the attention and MLP projections in the Llama decoder blocks.
        # In-place conversion avoids making a second full transformer.
        quantize_dynamic(
            model.t3.tfmr.layers,
            {torch.nn.Linear: per_channel_dynamic_qconfig},
            inplace=True,
        )
        # Reclaim references to replaced FP32 layers before announcing readiness.
        gc.collect()
    return model


def synthesize(model, text):
    output = BytesIO()
    with torch.inference_mode(), sf.SoundFile(
        output, mode="w", samplerate=model.sr, channels=1, format="WAV", subtype="PCM_16",
    ) as wav:
        for line in text.splitlines():
            for chunk in wrap(line, width=240):
                audio = model.generate(chunk, language_id="pt").squeeze(0).cpu()
                if not audio.numel() or not audio.isfinite().all():
                    raise RuntimeError("Invalid Chatterbox audio")
                wav.write(audio.numpy())
    return output.getvalue()


if __name__ == "__main__":
    # Reserve the original stdout for length-prefixed WAVs. Model logs go to stderr.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        model = load_model()
        if model.conds is None:
            raise RuntimeError("Chatterbox default voice is missing from the model bundle")
        replies.write(b"READY\n")
        replies.flush()
        for request in sys.stdin:
            payload = json.loads(request)
            default_conditionals = model.conds
            try:
                if payload["reference"]:
                    model.prepare_conditionals(payload["reference"])
                audio = synthesize(model, payload["text"])
            finally:
                model.conds = default_conditionals
            replies.write(len(audio).to_bytes(8, "big"))
            replies.write(audio)
            replies.flush()
