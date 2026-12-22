
# ============================================================
# GPU Environment: CUDA + PyTorch + MuJoCo Playground + JAX
# Windows Docker Desktop + v2rayN proxy
# ============================================================

FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# ============================================================
# Proxy configuration (Windows v2rayN)
# ============================================================

ARG HTTP_PROXY=http://host.docker.internal:10808
ARG HTTPS_PROXY=http://host.docker.internal:10808

# ============================================================
# Core packages
# ============================================================

RUN export http_proxy="${HTTP_PROXY}" && \
    export https_proxy="${HTTPS_PROXY}" && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        xvfb \
        x11vnc \
        x11-xserver-utils \
        fluxbox \
        novnc \
        python3-websockify \
        python3 \
        python3-pip \
        libgl1-mesa-glx \
        libgl1-mesa-dev \
        libglu1-mesa \
        libglu1-mesa-dev \
        libosmesa6-dev \
        libglew-dev \
        libglfw3 \
        libglfw3-dev \
        libegl1-mesa-dev \
        wget \
        curl \
        net-tools \
        supervisor \
        git \
    && rm -rf /var/lib/apt/lists/*

# ============================================================
# PyTorch (CUDA 12.4 wheels)
# ============================================================

RUN export http_proxy="${HTTP_PROXY}" && \
    export https_proxy="${HTTPS_PROXY}" && \
    pip3 install --no-cache-dir \
        torch==2.6.0 \
        --index-url https://download.pytorch.org/whl/cu124

# ============================================================
# MuJoCo Playground + RSL-RL
# ============================================================

RUN export http_proxy="${HTTP_PROXY}" && \
    export https_proxy="${HTTPS_PROXY}" && \
    pip3 install --no-cache-dir \
        "playground[learning]==0.1.0"

# ============================================================
# JAX with CUDA 12 support
# ============================================================

RUN export http_proxy="${HTTP_PROXY}" && \
    export https_proxy="${HTTPS_PROXY}" && \
    pip3 install --no-cache-dir --upgrade \
        "jax[cuda12]==0.6.2"

# ============================================================
# Additional dependencies
# ============================================================

RUN export http_proxy="${HTTP_PROXY}" && \
    export https_proxy="${HTTPS_PROXY}" && \
    pip3 install --no-cache-dir \
        mujoco==3.5.0 \
        mujoco-mjx==3.5.0 \
        gymnasium[mujoco]==1.3.0 \
        numpy==2.2.6 \
        imageio[ffmpeg]==2.37.3 \
        pytest==9.1.1 \
        tensorboard==2.21.0

# ============================================================
# Environment variables
# ============================================================

ENV DISPLAY=:99
ENV MUJOCO_GL=glx

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all

# ============================================================
# Supervisor configuration
# ============================================================

COPY environment/supervisord.conf /etc/supervisor/conf.d/supervisord.conf

WORKDIR /workspace

EXPOSE 5900 6080

# ============================================================
# Entrypoint
# ============================================================

ENTRYPOINT []

CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/supervisord.conf"]
