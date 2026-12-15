#!/usr/bin/env bash
# Record the exact package versions of a WORKING environment, so every server installs the same thing.
# Run inside the activated venv on the machine that produced good results (Manu's 5060 Ti PC or the first server):
#   source ~/refl/bin/activate && bash deploy/freeze_env.sh
set -e
cd "$(dirname "$0")"
pip freeze | grep -v "^-e " > requirements.lock.txt
python - <<'PY' >> requirements.lock.txt
import torch, sys
print(f"# python {sys.version.split()[0]} | torch {torch.__version__} | cuda {torch.version.cuda} | gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")
PY
echo "wrote deploy/requirements.lock.txt - commit it"
