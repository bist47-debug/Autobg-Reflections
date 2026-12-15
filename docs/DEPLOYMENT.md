# AutoBG Reflections: deployment guide (fast model, options A and B)

**Version:** 2026-12-15, branch `deploy-2026-12-15` (frozen copy of `main` at release).
**Repo:** `bist47-debug/Autobg-Reflections`, branch `main`.

This guide covers putting the realistic floor reflection step into the AutoBG pipeline on our RTX 5060 Ti 16 GB servers. Each car takes about 2.6–2.8 s.

---

## 1. What the service does

| | |
|---|---|
| **Input** | The AutoBG car cut-out (transparent PNG). Optionally, its AutoBG shadow layer (PNG) and a backdrop. |
| **Output** | One finished image (JPG or PNG) at the backdrop's size (default 2528×1696). It shows the car on the showroom floor with its AutoBG shadow (×1.25) and a floor reflection. |
| **Speed** | About 2.6–2.8 s per car on an RTX 5060 Ti. The first car after a start takes about 4 s. Loading the models at start takes 30–90 s. |
| **GPU memory** | About 9 GB per process, so run **one process per GPU**. |

### Steps inside, for every car

1. **BiRefNet clean-up** (about 0.25 s). Tidies the lower edge of the cut-out.
2. **Placement.** The car is put on the backdrop: up to 55% of its width or height, with the car's bottom at 88% of the height.
3. **Tyre detection** (about 0.5 s). Uses our own YOLO model, `tyres.pt`. It also decides the view: side, front/back or 3/4.
4. **Reflection model** (about 0.55 s). The distilled one-step student, `model_9001.pkl` (pix2pix-turbo on SD-Turbo), draws the body reflection. Side shots don't use it.
5. **Finishing** (about 1 s). Tyre reflections, the AutoBG shadow and the car on top. These are the locked settings approved on 11-17 and 11-30.

### The two looks: options A and B

Both options run from the same code and the same models. Choose one per request (`option=A` or `option=B`) or set a default per server.

| View | Option A | Option B |
|---|---|---|
| **3/4 shots** | The fast model's own tyre reflections | Its tyre reflections are removed. A plain column the tyre's width is drawn under each tyre (strength 0.236, long fade). |
| **Front/back shots** | Tyre columns (strength 0.236) on the fast model's body reflection | The same, plus a **consistent dark band** under the car from tyre to tyre (strength 0.45). Every car ends up equally dark under the bumper. |
| **Side shots** | Tyre-only oval reflection plus the real tyre mirrored at 5.9% | Same as A |

For reference, the original locked versions are on these branches:

- `saved-2026-11-30`: option A.
- `saved-2026-11-30-columns`: option B.

`main` with `--option A` or `--option B` gives identical results to them.

---

## 2. Servers

- **GPU:** NVIDIA with at least 12 GB. We use the RTX 5060 Ti 16 GB. RTX 50xx (Blackwell) needs driver 570 or newer and the PyTorch **CUDA 12.8** builds (`cu128`). Older cu121/cu124 builds don't run on these cards.
- **System RAM:** 16 GB minimum, 32 GB recommended. Model loading peaks at about 10 GB.
- **CPU:** 8 threads per GPU process. Set this with `AUTOBG_THREADS`, default 8. Don't let numpy, OpenCV or torch use all cores: on shared machines that made a 0.2 s step take 5–15 s.
- **OS:** Ubuntu 22.04 or 24.04, native, not WSL. WSL works for testing but is slower and has less memory.
- **Disk:** about 15 GB (venv, models, Hugging Face cache).

---

## 3. Files the service needs

None of these are in git; they are too big.

| File | Size (bytes) | What | Where |
|---|---|---|---|
| `model_9001.pkl` | 146,287,661 | Distilled reflection model (the student) | Google Drive `autobg_distill`, ID `1osUmDi-bQ8-Y-Dv65z15gFqqHIm9zGCs` |
| `tyres.pt` | 20,576,292 | Trained YOLO tyre segmenter | Google Drive, ID `15o4Ros0w85XdUFZ8vEYrA3NS8ggayCnj` |
| `floor_satin_light.png` | 5,224,247 | Default showroom backdrop (2528×1696) | Google Drive, ID `1SLkUwihynj_tSPZ2gs7VqR6eK03hIWsN` |
| `stabilityai/sd-turbo` | about 5 GB | Base weights for the student | Hugging Face, downloaded by `fetch_models.sh` |
| `ZhengPeng7/BiRefNet` | about 0.9 GB | Cut-out clean-up | Hugging Face, downloaded by `fetch_models.sh` |
| `GaParmar/img2img-turbo` | code | Student model code, pinned to commit `86f5414` | GitHub, cloned by the install |

`deploy/fetch_models.sh` downloads all of these and writes `SHA256SUMS`. The Drive files must be shared as **"Anyone with the link"** for the download to work. Better, copy them to company storage (S3 or similar) and change the script.

---

## 4. Install

Choose **A (bare metal + systemd)** or **B (Docker)**.

### A. Bare metal (recommended for our 5060 Ti servers)

```bash
git clone https://github.com/bist47-debug/Autobg-Reflections.git
cd Autobg-Reflections && git checkout deploy-2026-12-15
sudo bash deploy/install.sh
```

This puts everything in `/opt/autobg-reflections`:

- code in `src/`;
- the venv in `venv/`;
- the student code in `img2img-turbo/`;
- models in `models/`;
- backdrops in `backdrops/`;
- the Hugging Face cache in `hf-cache/`.

It also installs the systemd unit.

Start one service per GPU. The instance number is the GPU index, and the port is 8100 + the index:

```bash
sudo systemctl enable --now autobg-reflections@0     # GPU 0 -> :8100
sudo systemctl enable --now autobg-reflections@1     # GPU 1 -> :8101 (if present)
journalctl -u autobg-reflections@0 -f                # wait for "AutoBG reflections API on ..."
curl -s localhost:8100/health
```

Per-server settings go in `/etc/default/autobg-reflections`:

```
AUTOBG_OPTION=B            # default look when a request doesn't say
AUTOBG_API_KEY=change-me   # require header X-API-Key (leave out = no key)
```

### B. Docker

The host needs the NVIDIA driver and the NVIDIA Container Toolkit.

```bash
sudo mkdir -p /opt/autobg-reflections/{models,backdrops,hf-cache}
HF_HOME=/opt/autobg-reflections/hf-cache bash deploy/fetch_models.sh /opt/autobg-reflections/models   # needs python + gdown + huggingface_hub on the host
cp /opt/autobg-reflections/models/floor_satin_light.png /opt/autobg-reflections/backdrops/
docker compose -f deploy/docker-compose.yml up -d --build    # one container per GPU (edit the file for your GPU count)
curl -s localhost:8100/health
```

### Pin the exact package versions (do this once)

`requirements-serve.txt` lists packages without versions. Record the versions from the environment that produced the approved results, Manu's PC:

```bash
source ~/refl/bin/activate && cd ~/Autobg-Reflections && bash deploy/freeze_env.sh
git add deploy/requirements.lock.txt && git commit -m "pin deploy versions" && git push
```

Once `deploy/requirements.lock.txt` exists, both `install.sh` and the Dockerfile use it.

---

## 5. API

### `GET /health`

Returns, for example:

```json
{"status":"ok","default_option":"B","options":["A","B"],"student":"model_9001.pkl",
 "gpu":"NVIDIA GeForce RTX 5060 Ti","busy":false,"done":120,"failed":0,"uptime_s":3600}
```

### `POST /v1/reflect` (multipart/form-data)

| Field | Required | Meaning |
|---|---|---|
| `car` | yes | AutoBG cut-out, transparent PNG (RGBA) |
| `shadow` | no | AutoBG shadow layer for the same photo (PNG, same canvas as the cut-out). Without it the image has no AutoBG shadow. |
| `option` | no | `A` or `B`. Default: the server's `AUTOBG_OPTION`. |
| `backdrop` | no | Backdrop image file. Default: `floor_satin_light.png`. |
| `backdrop_id` | no | Name of a backdrop in `/opt/autobg-reflections/backdrops`, without the extension, e.g. `floor_satin_light`. |
| `format` | no | `jpg` (default) or `png` |
| `quality` | no | JPG quality, default 95 |
| header `X-API-Key` | if set | Required when `AUTOBG_API_KEY` is set |

**Response:** `200` with the image bytes, plus these headers:

- `X-AutoBG-Option`: `A` or `B`.
- `X-AutoBG-View`: `side`, `front_back` or `three_quarter`.
- `X-AutoBG-Tyres`: number of tyres found.
- `X-AutoBG-Shadow`: `true` or `false`.
- `X-Process-Ms`: processing time on the server.

**Errors:**

| Code | Meaning |
|---|---|
| `401` | Wrong or missing API key |
| `413` | Upload over 40 MB (`AUTOBG_MAX_UPLOAD_MB`) |
| `422` | Bad input: not RGBA, unknown option or `backdrop_id` |
| `503` | GPU busy for longer than `AUTOBG_QUEUE_TIMEOUT` (default 120 s); retry |
| `500` | Processing failed; details are in the log |

Each process handles **one car at a time**; others wait in line. To get more throughput, add GPUs or processes behind the load balancer, not threads.

**Examples:**

```bash
curl -F car=@car.png -F shadow=@car_shadow.png -F option=B -o out.jpg -D - http://localhost:8100/v1/reflect
python deploy/client_example.py http://localhost:8100 car.png car_shadow.png A out.jpg
```

### Several GPUs or servers

`deploy/nginx-autobg-reflections.conf` puts all GPU services behind one address (`:8080`). It uses `least_conn`, so each car goes to a free GPU, and retries on another GPU after a `503`.

---

## 6. Settings (environment variables)

| Variable | Default | |
|---|---|---|
| `AUTOBG_OPTION` | `B` | Default look (A/B) |
| `AUTOBG_API_KEY` | none | Require `X-API-Key` |
| `AUTOBG_THREADS` | `8` | CPU threads per process (numpy, OpenCV, torch) |
| `AUTOBG_TYRES` | `app/models/tyres.pt` | Path to the tyre model |
| `AUTOBG_QUEUE_TIMEOUT` | `120` | Seconds a request may wait for the GPU before a `503` |
| `AUTOBG_MAX_UPLOAD_MB` | `40` | Upload limit per file |
| `HF_HOME` | | Hugging Face cache, filled by `fetch_models.sh` |
| `HF_HUB_OFFLINE` / `YOLO_OFFLINE` | `1` in systemd | No internet calls at start once the cache is filled |
| `CUDA_VISIBLE_DEVICES` | the instance number | Which GPU a process uses |

Command-line equivalents are documented in `python app/reflect_autobg.py --help`. The ones that matter here are `--serve`, `--option`, `--student`, `--i2i`, `--backdrop`, `--backdrops_dir` and `--port`.

---

## 7. Acceptance test, before switching the pipeline over

1. Run `bash deploy/smoke_test.sh http://localhost:8100 car.png car_shadow.png`. It checks `/health`, then processes the car in option A, B, A, B and prints the times. Expect about 2.5–3 s each on a 5060 Ti.
2. Run the reference cars (Audi 3/4, Mazda 3/4, 3341NKF front, Ford Fiesta front, Polestar MMP04B back, Yaris OYB23A front, plus a few side shots) through **both options**. Compare the results with the team-page results on Manu's PC (`start_version.sh A` / `B`). They should match apart from JPG noise.
3. Load test: send 50 cars in a row per GPU. Check the time per car stays flat and that `nvidia-smi` memory stays around 9–10 GB per process.
4. Restart test: `systemctl restart autobg-reflections@0`. `/health` should answer again within about 90 s.

---

## 8. Known issues and rules

- **Don't use `--trt` or `--no_recut` in production.** One of them caused dark smudges in front of the cars on 11-30, and we haven't yet tested which. Both are off by default.
- **Don't turn on `cudnn.benchmark`.** Every car has different tyre sizes, so it re-tunes on every car (+30–46 s). It is deliberately off.
- **First car after a start** takes about 4 s instead of 2.7 s. The GPU does some one-time setup. Keep the services running; don't start a process per batch.
- **Side shots** never use the reflection model, only the tyre reflection. The model wasn't trained on side shots.
- **Option A, 3/4 shots:** the fast model sometimes draws the front tyre's reflection faint or missing. Option B exists for exactly that reason. A retrain with extra weight on the tyres would fix it in A; it's not done.
- **AutoBG shadows are ×1.25 and are never dimmed.** That's a product rule.
- **Car placement is fixed:** the car is centred, at most 55% of the backdrop's width or height, with its bottom at 88% of the height. If the pipeline needs other placements, ask before changing `BATCH` in `reflect_autobg.py`; they were tuned together with the reflection settings.

---

## 9. Licences (check before going live)

| Part | Licence | What it means for us |
|---|---|---|
| SD-Turbo (the student's base) | Stability AI Community License | Commercial use is free for companies under USD 1M annual revenue, after **registering** with Stability AI. Above that, an Enterprise licence is needed. |
| Ultralytics (YOLO, used for `tyres.pt`) | AGPL-3.0 | Using it inside a closed commercial service needs an **Ultralytics Enterprise licence**, or AGPL compliance. Decide this before launch. |
| BiRefNet, img2img-turbo | MIT | Fine |
| Qwen-Image-Edit (teacher) | Apache-2.0 | Not used in production |

---

## 10. Versions and rollback

- The deployed code is branch `deploy-2026-12-15` (a frozen copy, never pushed to). Each later release gets its own `deploy-YYYY-MM-DD` branch; to roll back, check out the previous one, re-run `install.sh` (or rebuild the image) and restart the services.
- For the model, keep `model_9001.pkl` and its `SHA256SUMS`. A retrained student gets a new file name; update `--student` in the unit or compose file.
- For how the student was made, see `docs/DISTILLATION.md`. For the full-size pipeline and the approved settings, see `docs/REPLICATION.md`.
