# syntax=docker/dockerfile:1.10
# InkHaul Runpod serverless worker. Build from the repo root:
#   docker build -f runpod/Dockerfile -t inkhaul-runpod .

ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=24.04

FROM docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS build

# RTX 3090 / A5000 / A40 (86), RTX 4090 / L4 / L40S (89), RTX 5090 (120a)
ARG CUDA_ARCHS="86-real;89-real;120a-real"
# flash attention K-V type pairs, or "all" (f16-f16 is always built)
ARG FA_QUANTS="q4_0-q4_0,q4_1-q4_1,q5_0-q5_0,q5_1-q5_1,q8_0-q8_0,bf16-bf16,f8_e4m3-f8_e4m3,q8_0-q4_0,q8_0-q4_1,q8_0-q5_0,q8_0-q5_1,f16-q8_0,f16-q4_0"

RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake ninja-build git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
# keep worker and git changes out of this layer, so they do not rebuild the server
COPY --exclude=runpod --exclude=.git --exclude=*.md . .

RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=OFF \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
        -DGGML_CUDA_FA_QUANTS="${FA_QUANTS}" \
        -DGGML_CUDA_CCCL_VERSION=v3.4.3 \
        -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build --target llama-server -j"$(nproc)"

FROM docker.io/nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:${PATH}
COPY runpod/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --from=build /src/build/bin/llama-server /app/llama-server
COPY runpod/handler.py runpod/resolve.py runpod/server.py runpod/diag.py /app/

ARG IMAGE_REVISION=unknown
ENV INKHAUL_IMAGE_REVISION=${IMAGE_REVISION} \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH}

WORKDIR /app
CMD ["python3", "-u", "/app/handler.py"]
