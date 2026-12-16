# vilib - CUDA visual library (Nagy, Foehn, Scaramuzza, "Faster than FAST: GPU-Accelerated
# Frontend for High-Speed VIO", IROS 2020).
#
# Builds libvilib.so and the upstream test suite (visual_lib/test_vilib) with the upstream
# Makefile, plus a small CPU-only check (docker/cpu_check.cpp). No GPU is needed to build.
#
# Build:
#   docker build -t osrr/uzh-rpg__vilib:demo .
#   (optional) --build-arg CUDA_ARCHS="-gencode arch=compute_86,code=sm_86"
#              --build-arg MARCH=native     # upstream default; x86-64-v2 keeps the image portable
#
# Run (default: auto = GPU test suite if a CUDA device is visible, CPU check otherwise):
#   docker run --rm --gpus all osrr/uzh-rpg__vilib:demo                  # GPU test suite
#   docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/uzh-rpg__vilib:demo cpu
#
# With EuRoC Machine Hall 01 frames (ASL format, as used by the paper and the test suite):
#   docker run --rm --gpus all -v <data>/MH_01_easy:/data:ro osrr/uzh-rpg__vilib:demo
#   (NUM_IMAGES=100 by default, -e NUM_IMAGES=3682 for the whole sequence in cpu mode; the gpu
#   test suite always uses the first 100 frames, hardcoded in visual_lib/test/src/tests.cpp)

FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        g++ make pkg-config libopencv-dev libeigen3-dev \
    && rm -rf /var/lib/apt/lists/*

# Pascal .. Ampere SASS plus Ampere PTX for newer GPUs. The upstream Makefile would detect the
# architecture with utility/determine_cc, which needs a GPU at build time.
ARG CUDA_ARCHS="-gencode arch=compute_61,code=sm_61 -gencode arch=compute_70,code=sm_70 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86"
ARG MARCH=x86-64-v2

COPY . /opt/vilib
WORKDIR /opt/vilib/visual_lib

# Upstream CXX_FLAGS with -march configurable; OpenCV 4 ships opencv4.pc instead of opencv.pc.
RUN set -eu; \
    CXXF="-std=c++11 -Wall -Wextra -Werror -Wfatal-errors -ffast-math -fsee -fno-signed-zeros -fno-math-errno -funroll-loops -fno-finite-math-only -march=${MARCH} -O3 -DNDEBUG -fomit-frame-pointer"; \
    LIBS="-lcudart $(pkg-config --libs-only-l opencv4)"; \
    make solib -j3 NVCC_ARCHS="${CUDA_ARCHS}" CXX_FLAGS="${CXXF}" CXX_LD_LIBRARIES="${LIBS}" \
        CXX_NVCC_INCLUDES="-Iinclude/ -isystem /usr/local/cuda/include -isystem /usr/include/eigen3 -isystem /usr/include/opencv4"; \
    make test -j3 NVCC_ARCHS="${CUDA_ARCHS}" CXX_FLAGS="${CXXF}" CXX_LD_LIBRARIES="${LIBS}" \
        CXX_NVCC_INCLUDES="-Iinclude/ -Itest/include -isystem /usr/local/cuda/include -isystem /usr/include/eigen3 -isystem /usr/include/opencv4"; \
    make install; \
    echo /usr/local/vilib/lib > /etc/ld.so.conf.d/vilib.conf; ldconfig; \
    g++ -std=c++11 -O2 -Wall -Wextra -Werror -march=${MARCH} /opt/vilib/docker/cpu_check.cpp \
        -I/usr/local/vilib/include -isystem /usr/local/cuda/include -isystem /usr/include/eigen3 \
        -isystem /usr/include/opencv4 -L/usr/local/vilib/lib -L/usr/local/cuda/lib64 \
        -lvilib -lcudart -lopencv_imgcodecs -lopencv_core -o /usr/local/bin/vilib_cpu_check; \
    install -m 0755 /opt/vilib/docker/run_demo.sh /usr/local/bin/run_demo.sh

RUN useradd -m -u 1000 vilib && chown -R vilib:vilib /opt/vilib/visual_lib/test/images
USER vilib

ENTRYPOINT ["/usr/local/bin/run_demo.sh"]
CMD ["auto"]
