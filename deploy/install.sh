#!/usr/bin/env bash
# Bare-metal install on an Ubuntu 22.04/24.04 GPU server (NVIDIA driver >= 570 for RTX 50xx already installed).
#   sudo bash deploy/install.sh            (run from the repo checkout)
# Result: /opt/autobg-reflections/{app,distill,deploy}, venv in /opt/autobg-reflections/venv,
#         img2img-turbo in /opt/autobg-reflections/img2img-turbo, models in /opt/autobg-reflections/models
set -e
ROOT=/opt/autobg-reflections
I2I_COMMIT=86f54146590ffb4543c8cf85b5a36657da670924     # GaParmar/img2img-turbo, pinned
REPO="$(cd "$(dirname "$0")/.." && pwd)"
apt-get update -qq && apt-get install -y -qq python3-venv python3-dev git rsync libgl1 libglib2.0-0 curl >/dev/null
id autobg >/dev/null 2>&1 || useradd -r -m -d /home/autobg -s /usr/sbin/nologin autobg
mkdir -p $ROOT/models $ROOT/backdrops $ROOT/hf-cache
rsync -a --delete --exclude .git --exclude legacy --exclude training "$REPO"/ $ROOT/src/
[ -d $ROOT/img2img-turbo ] || git clone -q https://github.com/GaParmar/img2img-turbo $ROOT/img2img-turbo
git -C $ROOT/img2img-turbo checkout -q $I2I_COMMIT
[ -d $ROOT/venv ] || python3 -m venv $ROOT/venv
. $ROOT/venv/bin/activate
pip install -q -U pip wheel
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
if [ -f $ROOT/src/deploy/requirements.lock.txt ]; then
  pip install -q -r $ROOT/src/deploy/requirements.lock.txt
else
  pip install -q -r $ROOT/src/deploy/requirements-serve.txt
fi
export HF_HOME=$ROOT/hf-cache
bash $ROOT/src/deploy/fetch_models.sh $ROOT/models
cp -n $ROOT/models/floor_satin_light.png $ROOT/backdrops/floor_satin_light.png || true
chown -R autobg:autobg $ROOT
cp $ROOT/src/deploy/autobg-reflections@.service /etc/systemd/system/
systemctl daemon-reload
python - <<'PY'
import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
PY
echo
echo "installed. Start one service per GPU (instance = GPU index, port = 8100 + index):"
echo "  sudo systemctl enable --now autobg-reflections@0"
echo "  curl -s localhost:8100/health"
