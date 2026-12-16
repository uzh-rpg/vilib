#!/usr/bin/env bash
# vilib demo (IROS 2020, "Faster than FAST: GPU-Accelerated Frontend for High-Speed VIO").
#
# Image source (first match wins):
#   1. EuRoC ASL folder mounted at ${EUROC_DIR:-/data}: uses ${EUROC_DIR}/mav0/cam0/data/*.png
#      (or ${EUROC_DIR}/cam0/data/*.png), the first ${NUM_IMAGES:-100} frames, 752x480 -
#      the same Machine Hall 01 frames the upstream test suite uses.
#   2. Otherwise the bundled 752x480 test image visual_lib/test/images/angry_birds_752_480.jpg.
#
# Modes (first argument, default "auto"):
#   gpu  - upstream test suite visual_lib/test_vilib (pyramid, conv filter, subframe/pyramid
#          pools, FAST and Harris CPU vs GPU with subset verification, feature tracker).
#          The suite itself stops after the first 100 listed frames (tests.cpp), whatever NUM_IMAGES is.
#          Needs a CUDA device (docker run --gpus all).
#   cpu  - docker/cpu_check.cpp linked against libvilib.so: CPU pyramid + Rosten FAST
#          baseline on the same images. No GPU needed.
#   auto - gpu if a CUDA device is visible, otherwise cpu.
# Prints "[demo] RESULT: PASS|FAIL".
set -euo pipefail

MODE="${1:-auto}"
VILIB_DIR="${VILIB_DIR:-/opt/vilib/visual_lib}"
EUROC_DIR="${EUROC_DIR:-/data}"
NUM_IMAGES="${NUM_IMAGES:-100}"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

cd "${VILIB_DIR}"

IMG_DIR=""
for d in "${EUROC_DIR}/mav0/cam0/data" "${EUROC_DIR}/cam0/data"; do
  if [ -d "${d}" ]; then IMG_DIR="${d}"; break; fi
done

LIST="${WORK_DIR}/images.txt"
if [ -n "${IMG_DIR}" ]; then
  find "${IMG_DIR}" -maxdepth 1 -name '*.png' | sort | awk -v n="${NUM_IMAGES}" 'NR <= n' > "${LIST}"
  echo "[demo] using $(wc -l < "${LIST}") EuRoC frames from ${IMG_DIR}"
else
  echo "${VILIB_DIR}/test/images/angry_birds_752_480.jpg" > "${LIST}"
  echo "[demo] no EuRoC folder at ${EUROC_DIR}; using the bundled 752x480 test image"
fi

if [ "${MODE}" = "auto" ]; then
  if nvidia-smi -L > /dev/null 2>&1; then MODE=gpu; else MODE=cpu; fi
  echo "[demo] auto mode selected: ${MODE}"
fi

case "${MODE}" in
  cpu)
    echo "[demo] CPU-only check (GPU kernels are NOT exercised in this mode)"
    if vilib_cpu_check "${LIST}"; then
      echo "[demo] RESULT: PASS"
    else
      echo "[demo] RESULT: FAIL"
      exit 1
    fi
    ;;
  gpu)
    nvidia-smi -L
    # test_vilib reads test/images/euroc/image_list_752_480.txt (relative to visual_lib):
    # first two lines width and height, then one image path per line.
    mkdir -p test/images/euroc
    { echo 752; echo 480; cat "${LIST}"; } > test/images/euroc/image_list_752_480.txt
    LOG="${WORK_DIR}/test_vilib.log"
    ./test_vilib 2>&1 | tee "${LOG}"
    if grep -q "^Success: OK" "${LOG}" && ! grep -q "FAIL" "${LOG}"; then
      echo "[demo] RESULT: PASS"
    else
      echo "[demo] RESULT: FAIL"
      exit 1
    fi
    ;;
  *)
    echo "usage: run_demo.sh [auto|cpu|gpu]" >&2
    exit 2
    ;;
esac
