# deploy/ - AutoBG reflections in the pipeline

Full guide: **[../docs/DEPLOYMENT.md](../docs/DEPLOYMENT.md)**

| File | Use |
|---|---|
| `install.sh` | Bare-metal install on an Ubuntu GPU server (venv, img2img-turbo, models, systemd unit) |
| `fetch_models.sh` | Download model_9001.pkl, tyres.pt, backdrop + pre-fill the Hugging Face cache |
| `autobg-reflections@.service` | systemd: one API per GPU (`@0` -> port 8100, `@1` -> 8101 ...) |
| `Dockerfile`, `docker-compose.yml` | Container alternative (one container per GPU) |
| `nginx-autobg-reflections.conf` | One address in front of all GPUs |
| `requirements-serve.txt` | Python packages; `freeze_env.sh` writes the pinned `requirements.lock.txt` |
| `smoke_test.sh` | Health + one car in option A and B, with timings |
| `client_example.py` | How the pipeline calls `POST /v1/reflect` |

Quick start on a server:
```bash
sudo bash deploy/install.sh
sudo systemctl enable --now autobg-reflections@0
bash deploy/smoke_test.sh http://localhost:8100 car.png car_shadow.png
```
