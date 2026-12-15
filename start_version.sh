#!/usr/bin/env bash
# Start the AutoBG reflections team page (upload page) on Manu's PC with option A or B.
#   bash ~/Autobg-Reflections/start_version.sh B        (A = student's own 3/4 tyre reflections, B = tyre columns + front/back band)
#   optional 2nd argument: port (default 7870)
# 12-15: both options live in the same code (main) - the option is a switch, no branch change needed.
set -e
VER="${1:-B}"; PORT="${2:-7870}"
REPO="$HOME/Autobg-Reflections"
case "$VER" in A|a|B|b) ;; *) echo "use A or B"; exit 1 ;; esac
pkill -f reflect_autobg || true
sleep 2
cd "$REPO"
git checkout -q main
git pull -q
echo "option ${VER^^} ($(git log --oneline -1))"
source "$HOME/refl/bin/activate"
cd app
python reflect_autobg.py --team --port "$PORT" --option "${VER^^}" \
  --lora /mnt/d/reflections/models/autobg_reflection_v2.safetensors \
  --backdrop /mnt/d/reflections/floor_satin_light.png \
  --student /mnt/d/reflections/distill/model_9001.pkl \
  --i2i "$HOME/img2img-turbo/src"
