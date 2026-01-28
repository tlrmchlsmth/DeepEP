# Dockerfile for building DeepEP
# Usage: podman build -t deep-ep-build .

FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

# Avoid interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# Set CUDA environment
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# For 10.0 (Blackwell), must disable aggressive PTX instrs
ENV TORCH_CUDA_ARCH_LIST="10.0"
ENV DISABLE_AGGRESSIVE_PTX_INSTRS=1

# Install Python and build dependencies
# rdma-core and libmlx5 needed for NVSHMEM InfiniBand headers
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    ninja-build \
    libibverbs-dev \
    librdmacm-dev \
    rdma-core \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch with CUDA 12.8 support and NVSHMEM
RUN pip3 install --break-system-packages \
    torch --index-url https://download.pytorch.org/whl/cu128 && \
    pip3 install --break-system-packages \
    setuptools \
    wheel \
    ninja \
    nvidia-nvshmem-cu12

# Create missing PyTorch header (workaround for pip wheel)
RUN mkdir -p /usr/local/lib/python3.12/dist-packages/torch/include/c10/cuda/impl && \
    echo '#pragma once' > /usr/local/lib/python3.12/dist-packages/torch/include/c10/cuda/impl/cuda_cmake_macros.h && \
    echo '#define C10_CUDA_BUILD_SHARED_LIBS' >> /usr/local/lib/python3.12/dist-packages/torch/include/c10/cuda/impl/cuda_cmake_macros.h

# Copy source code
WORKDIR /workspace/DeepEP
COPY . .

# Debug env and Build DeepEP
RUN echo "CUDA_HOME=$CUDA_HOME" && \
    which nvcc && \
    nvcc --version && \
    ls -la /usr/local/cuda/bin/nvcc && \
    python3 -c "import os; print('CUDA_HOME:', os.environ.get('CUDA_HOME')); print('PATH:', os.environ.get('PATH'))" && \
    python3 setup.py develop

# Verify build artifacts exist (import requires NVIDIA driver which is not available in build container)
RUN ls -la deep_ep_cpp*.so && echo "DeepEP built successfully (import requires NVIDIA GPU runtime)"
