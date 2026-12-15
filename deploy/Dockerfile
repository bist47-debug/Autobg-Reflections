# AutoBG reflections API (student model, options A/B) - one container per GPU.
#   docker build -f deploy/Dockerfile -t autobg-reflections:2026-12-15 .
# Models are NOT baked in: mount them at /models (see docker-compose.yml / docs/DEPLOYMENT.md).
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 \
    HF_HOME=/hf-cache AUTOBG_THREADS=8 AUTOBG_TYRES=/models/tyres.pt AUTOBG_OPTION=B
RUN apt-get update -qq && apt-get install -y -qq python3 python3-venv python3-dev git libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv
ENV PATH=/venv/bin:$PATH
RUN pip install -q -U pip wheel && pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
COPY deploy/requirements-serve.txt deploy/requirements*.lock.txt* /tmp/
RUN if [ -f /tmp/requirements.lock.txt ]; then pip install -q -r /tmp/requirements.lock.txt; \
    else pip install -q -r /tmp/requirements-serve.txt; fi
ARG I2I_COMMIT=86f54146590ffb4543c8cf85b5a36657da670924
RUN git clone -q https://github.com/GaParmar/img2img-turbo /img2img-turbo && git -C /img2img-turbo checkout -q $I2I_COMMIT
COPY app /srv/app
COPY distill /srv/distill
WORKDIR /srv/app
EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s --start-period=240s --retries=3 CMD curl -fs localhost:8100/health || exit 1
CMD ["bash", "-c", "exec python reflect_autobg.py --serve --port 8100 --option ${AUTOBG_OPTION} --student /models/model_9001.pkl --i2i /img2img-turbo/src --backdrop /models/floor_satin_light.png --backdrops_dir /backdrops"]
