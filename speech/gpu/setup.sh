#!/usr/bin/env bash
# On the rented machine, once: Python packages, the models, and the guard that turns the machine off.
set -euo pipefail
cd ~/pet
nohup bash speech/gpu/guard.sh >> ~/guard.log 2>&1 &
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d ~/venv ] || uv venv -q --python 3.12 ~/venv
uv pip install -q --python ~/venv/bin/python torch torchvision transformers accelerate sentencepiece protobuf "diffusers>=0.36" \
  numpy scipy opencv-python-headless scikit-image matplotlib huggingface_hub
~/venv/bin/python - <<'PY'
import torch, diffusers
from huggingface_hub import snapshot_download
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| diffusers", diffusers.__version__)
assert hasattr(diffusers, "Flux2KleinPipeline"), "this diffusers has no Flux2KleinPipeline"
snapshot_download("black-forest-labs/FLUX.2-klein-4B", ignore_patterns=["flux-2-klein-4b.safetensors", "*.jpg", "*.png"])
snapshot_download("google/flan-t5-base", allow_patterns=["*.json", "*.model", "model.safetensors"])
snapshot_download("openai/clip-vit-large-patch14", allow_patterns=["*.json", "*.txt", "model.safetensors"])
PY
mkdir -p ~/pet/out; echo ready
