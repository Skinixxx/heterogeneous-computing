# syntax=docker/dockerfile:1
FROM node:24-bookworm-slim AS frontend
WORKDIR /build
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/dashboard.ts web/tsconfig.json web/styles.d.ts ./
RUN npm run build

FROM python:3.13-slim-trixie AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends iverilog \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system hetero \
    && useradd --system --gid hetero hetero
COPY requirements.txt requirements-gpu.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY access.py app.py compute.py fpga.py gpu.py machines.py scheduler.py storage.py utils.py ./
COPY rtl/ ./rtl/
COPY web/index.html ./web/
COPY web/assets/Vue-LICENSE.txt web/assets/vue.esm-browser.prod.js ./web/assets/
COPY --from=frontend /build/assets/ ./web/assets/
EXPOSE 8000
RUN install -d -o hetero -g hetero /app/data
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS gpu
RUN apt-get update \
    && apt-get install -y --no-install-recommends mesa-opencl-icd \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir -r requirements-gpu.txt
RUN install -d -o hetero -g hetero /home/hetero/.cache
ENV HOME=/home/hetero RUSTICL_ENABLE=radeonsi
USER hetero

FROM runtime AS app
USER hetero
