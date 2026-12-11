# syntax=docker/dockerfile:1.29.0@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183

# Rust is mounted into the build step and is not retained in the final image.
FROM docker.io/library/rust:1.100.1-bookworm@sha256:544d4010f765adba2f996d292a7c7e17ba6e980e9e55752568d861fa292bd601 AS rust-toolchain

FROM docker.io/library/ubuntu:22.04@sha256:b682e31336cc8e0a73ed91ab32b7a95e32591c5ff09994490a20accf9b3600f9 AS checkpoint-probe-builder

COPY --from=rust-toolchain /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt

ENV DEBIAN_FRONTEND=noninteractive \
    SAFEMLX_CUDA_ARCHITECTURES="80;89;90" \
    PATH=/usr/local/cuda-13.2/bin:${PATH} \
    CMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc \
    CUDAToolkit_ROOT=/usr/local/cuda-13.2

RUN --mount=type=bind,source=validation/container,target=/inputs \
    sh /inputs/install-ubuntu-packages.sh ca-certificates curl build-essential git libblas-dev liblapack-dev liblapacke-dev ninja-build pkg-config python3-pip \
    && sh /inputs/install-nvidia-packages.sh cuda-jammy-amd64.sha256 \
    && python3 -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r /inputs/cmake.txt

# Build from a read-only context mount so repository sources and Cargo output
# never become image layers. The linkage check permits only libcuda.so.1,
# which the NVIDIA container runtime injects from the GPU host driver.
RUN --mount=type=bind,from=rust-toolchain,source=/usr/local/cargo/bin,target=/opt/rust/bin,readonly \
    --mount=type=bind,from=rust-toolchain,source=/usr/local/rustup,target=/opt/rustup,readonly \
    --mount=type=bind,source=.,target=/src,readonly \
    --mount=type=cache,id=oi-kit-inference-cargo-registry-amd64,target=/tmp/oi-kit-inference-cargo/registry \
    --mount=type=cache,id=oi-kit-inference-cargo-git-amd64,target=/tmp/oi-kit-inference-cargo/git \
    --mount=type=cache,id=oi-kit-inference-cargo-target-amd64,target=/tmp/oi-kit-inference-target \
    set -eux; \
    export PATH="/opt/rust/bin:${PATH}"; \
    export RUSTUP_HOME=/opt/rustup; \
    export RUSTUP_TOOLCHAIN=1.100.1-x86_64-unknown-linux-gnu; \
    export CARGO_HOME=/tmp/oi-kit-inference-cargo; \
    export CARGO_TARGET_DIR=/tmp/oi-kit-inference-target; \
    cd /src; \
    rustc --version | grep -F 'rustc 1.100.1'; \
    cargo build --locked --release \
        -p oi-kit-inference \
        --no-default-features \
        --features mlx,cuda \
        --example checkpoint_probe; \
    cargo build --locked --release \
        -p oi-kit-inference-evaluation \
        --bin oi-kit-inference-parity; \
    cargo build --locked --release \
        -p safemlx \
        --no-default-features \
        --features cuda \
        --example cuda_mxfp4_smoke; \
    install -m 0755 \
        /tmp/oi-kit-inference-target/release/examples/checkpoint_probe \
        /usr/local/bin/checkpoint_probe; \
    install -m 0755 \
        /tmp/oi-kit-inference-target/release/oi-kit-inference-parity \
        /usr/local/bin/oi-kit-inference-parity; \
    install -m 0755 \
        /tmp/oi-kit-inference-target/release/examples/cuda_mxfp4_smoke \
        /usr/local/bin/cuda_mxfp4_smoke; \
    mlx_cute_header="$(find /tmp/oi-kit-inference-target/release/build \
        -path '*/include/cute/numeric/numeric_types.hpp' \
        -print -quit)"; \
    test -n "${mlx_cute_header}"; \
    mlx_include_root="$(dirname "$(dirname "$(dirname "${mlx_cute_header}")")")"; \
    mlx_cccl_include_root="$(find /tmp/oi-kit-inference-target/release/build \
        -type d -path '*/_deps/cccl-src/include' \
        -print -quit)"; \
    test -n "${mlx_cccl_include_root}"; \
    install -d /usr/local/include; \
    cp -a "${mlx_include_root}/." /usr/local/include/; \
    install -d /usr/local/include/cccl; \
    cp -a "${mlx_cccl_include_root}/." /usr/local/include/cccl/; \
    ldd /usr/local/bin/checkpoint_probe > /tmp/checkpoint-probe.ldd; \
    unexpected_missing="$(awk '/not found/ && $1 != "libcuda.so.1" { print $1 }' /tmp/checkpoint-probe.ldd)"; \
    if [ -n "${unexpected_missing}" ]; then \
        printf 'unexpected missing libraries:\n%s\n' "${unexpected_missing}" >&2; \
        exit 1; \
    fi

# The Ubuntu 24.04 runtime supplies CPython 3.12. The locked PyTorch wheels
# supply the CUDA 13.2 math libraries, cuDNN and NVRTC.
FROM docker.io/library/ubuntu:24.04@sha256:b7521181b30c566b297c6b60a0a59124213353c05552c67c76285ffef2866486

ARG BUILD_DATE=unknown
ARG VCS_REF=unknown
ARG IMAGE_VERSION=cuda13.2.2-rust1.100.1-torch2.15.0-v1

LABEL org.opencontainers.image.title="oi-kit-inference CUDA checkpoint validation" \
      org.opencontainers.image.description="Pinned CUDA environment for oi-kit-inference checkpoint correctness and performance probes" \
      org.opencontainers.image.source="https://github.com/aaif-goose/oi-kit-inference" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.version="${IMAGE_VERSION}" \
      org.opencontainers.image.licenses="MIT OR Apache-2.0"

COPY --from=rust-toolchain /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/data/huggingface \
    PYTHONPATH=/opt/oi-kit-inference \
    OI_KIT_INFERENCE_RESULTS=/data/results \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1

ENV PATH="/opt/validation/bin:${PATH}"
RUN --mount=type=bind,source=validation/container,target=/inputs \
    sh /inputs/install-ubuntu-packages.sh ca-certificates libblas3 libgomp1 liblapack3 liblapacke python3-venv \
    && python3 -m venv /opt/validation \
    && python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r /inputs/requirements.txt \
    && python -m pip check

ENV SAFEMLX_CUDA_ARCHITECTURES="80;89;90" \
    CUDA_HOME=/usr/local/cuda \
    CUDA_PATH=/usr/local/cuda \
    CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    CUDAToolkit_ROOT=/usr/local/cuda \
    MLX_CUDA_JIT_INCLUDE_DIRS=/usr/local/include:/usr/local/include/cccl

# MLX's CUDA backend compiles some execution plans with NVRTC on first use.
# Keep the pinned toolkit headers available to those runtime compilations.
COPY --from=checkpoint-probe-builder /usr/local/cuda-13.2/targets/x86_64-linux/include /usr/local/cuda/include
COPY --from=checkpoint-probe-builder /usr/local/include /usr/local/include
COPY --from=checkpoint-probe-builder /usr/local/bin/checkpoint_probe /usr/local/bin/checkpoint_probe
COPY --from=checkpoint-probe-builder /usr/local/bin/oi-kit-inference-parity /usr/local/bin/oi-kit-inference-parity
COPY --from=checkpoint-probe-builder /usr/local/bin/cuda_mxfp4_smoke /usr/local/bin/cuda_mxfp4_smoke

COPY validation /opt/oi-kit-inference/validation
RUN set -eux; \
    python -m pip freeze | LC_ALL=C sort > /opt/oi-kit-inference/python-packages.lock.txt; \
    test -f "${CUDA_HOME}/include/cuda_runtime.h"; \
    test -f /usr/local/include/cute/numeric/numeric_types.hpp; \
    test -f /usr/local/include/cutlass/numeric_conversion.h; \
    test -d /usr/local/include/cccl/cuda; \
    find /opt/validation/lib/python3.12/site-packages/nvidia \
        -type d -name lib -print \
        | LC_ALL=C sort > /etc/ld.so.conf.d/pytorch-nvidia.conf; \
    test -s /etc/ld.so.conf.d/pytorch-nvidia.conf; \
    ldconfig; \
    python /opt/oi-kit-inference/validation/nvrtc_header_smoke.py; \
    ldd /usr/local/bin/checkpoint_probe > /tmp/checkpoint-probe.ldd; \
    unexpected_missing="$(awk '/not found/ && $1 != "libcuda.so.1" { print $1 }' /tmp/checkpoint-probe.ldd)"; \
    if [ -n "${unexpected_missing}" ]; then \
        printf 'unexpected missing libraries:\n%s\n' "${unexpected_missing}" >&2; \
        exit 1; \
    fi; \
    rm /tmp/checkpoint-probe.ldd; \
    python -m unittest validation.test_checkpoint_validation -q; \
    python -m unittest discover -s /opt/oi-kit-inference/validation -p 'test_projection_baseline.py' -q; \
    python -c 'import torch, torchvision, transformers; assert torch.__version__ == "2.15.0+cu132"; assert torchvision.__version__ == "0.29.2+cu132"; assert torch.version.cuda == "13.2"; assert transformers.__version__ == "5.27.0"'

WORKDIR /workspace
CMD ["/bin/bash"]
