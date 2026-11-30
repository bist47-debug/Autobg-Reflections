#!/usr/bin/env bash
# Start the AutoBG reflections team page with a locked version.
#   bash ~/Autobg-Reflections/start_version.sh B        (B = 3/4 tyre columns, A = student's own tyre reflections)
#   optional 2nd argument: port (default 7870)
set -e
VER="${1:-B}"; PORT="${2:-7870}"
REPO="$HOME/Autobg-Reflections"
case "$VER" in
  A|a) BR=saved-2026-11-30 ;;
  B|b) BR=saved-2026-11-30-columns ;;
  *) echo "use A or B"; exit 1 ;;
esac
pkill -f reflect_autobg || true
sleep 2
cd "$REPO"
git fetch -q origin
git checkout -q "$BR"
git reset -q --hard "origin/$BR"
echo "version $VER ($BR, $(git log --oneline -1))"
source "$HOME/refl/bin/activate"
cd app
python reflect_autobg.py --team --port "$PORT" \
  --lora /mnt/d/reflections/models/autobg_reflection_v2.safetensors \
  --backdrop /mnt/d/reflections/floor_satin_light.png \
  --student /mnt/d/reflections/distill/model_9001.pkl \
  --i2i "$HOME/img2img-turbo/src"
