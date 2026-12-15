#!/usr/bin/env bash
# Download the 3 model/asset files the service needs into MODELS_DIR (default /opt/autobg-reflections/models)
# and pre-download the Hugging Face models (SD-Turbo base for the student, BiRefNet) into the HF cache.
#   bash deploy/fetch_models.sh [MODELS_DIR]
# The Google Drive files must be shared "Anyone with the link" (or copy them in by hand / from your own storage).
set -e
M="${1:-/opt/autobg-reflections/models}"
mkdir -p "$M"
get() {  # name drive_id
  if [ -s "$M/$1" ]; then echo "have $1"; else echo "downloading $1"; gdown -q "$2" -O "$M/$1"; fi
}
get model_9001.pkl        1osUmDi-bQ8-Y-Dv65z15gFqqHIm9zGCs   # distilled student (pix2pix-turbo), 146 MB
get tyres.pt              15o4Ros0w85XdUFZ8vEYrA3NS8ggayCnj   # trained YOLO tyre segmenter, 20.6 MB
get floor_satin_light.png 1SLkUwihynj_tSPZ2gs7VqR6eK03hIWsN   # default showroom backdrop, 2528x1696
echo "sizes (expected: model_9001.pkl 146287661, tyres.pt 20576292, floor_satin_light.png 5224247):"
stat -c "  %n %s" "$M"/model_9001.pkl "$M"/tyres.pt "$M"/floor_satin_light.png
sha256sum "$M"/model_9001.pkl "$M"/tyres.pt "$M"/floor_satin_light.png | tee "$M/SHA256SUMS"
echo "pre-downloading Hugging Face models (sd-turbo, BiRefNet) ..."
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("stabilityai/sd-turbo", ignore_patterns=["*.ckpt", "sd_turbo*.safetensors", "*.fp16.*"])
snapshot_download("ZhengPeng7/BiRefNet")
print("HF cache ready")
PY
