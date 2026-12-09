#!/usr/bin/env bash
# Set up segmentation training and IMX500 export on Linux or WSL Ubuntu with an NVIDIA GPU.
#   scripts/vision/setup-wsl-training.sh          # once; safe to run again
# Makes the Python 3.11 environment $HOOP_SEG_VENV (default ~/.venvs/hoop-seg) with the package versions
# testudo_training/IMX500.md exports with, plus CUDA PyTorch, and installs Java 17 for Sony's converter.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${HOOP_SEG_VENV:-$HOME/.venvs/hoop-seg}"

need=()
command -v java >/dev/null && java -version 2>&1 | grep -q '"17' || need+=(openjdk-17-jre-headless)
for pkg in libgl1 libglib2.0-0 git-lfs curl; do
  dpkg -s "$pkg" >/dev/null 2>&1 || need+=("$pkg")
done
if ((${#need[@]})); then
  echo "Installing with apt: ${need[*]}"
  sudo apt-get update -qq
  sudo apt-get install -y -qq "${need[@]}"
fi

if ! command -v uv >/dev/null && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"

[[ -x "$VENV/bin/python" ]] || "$UV" venv --python 3.11 "$VENV"
"$UV" pip install --python "$VENV/bin/python" \
  "ultralytics==8.4.177" "torch>=2.9,<2.12" torchvision \
  "model-compression-toolkit>=2.4.1" "edge-mdt-cl<1.1.0" "edge-mdt-tpc>=1.2.0" "pydantic<2.12" \
  "imx500-converter[pt]>=3.17.3" onnx onnxruntime opencv-python-headless pytest

"$VENV/bin/python" - <<'EOF'
import torch, ultralytics, cv2
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
print(f"ultralytics {ultralytics.__version__}, opencv {cv2.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("PROBLEM: PyTorch cannot see the GPU; check nvidia-smi inside WSL")
EOF
java -version 2>&1 | head -1
echo "Ready. Activate with: source $VENV/bin/activate   (repo: $ROOT)"
