---
venue: IROS
year: 2020
repo: uzh-rpg__vilib
url: https://github.com/uzh-rpg/vilib
commit: 7a12fe1
paper: "Faster than FAST: GPU-Accelerated Frontend for High-Speed VIO"
languages: C++, CUDA
ros: none (optional ROS 1 node in ros/, not built)
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/cpu_check.cpp
base_image: nvidia/cuda:11.8.0-devel-ubuntu22.04
gpu_required: "yes (CUDA; tested on RTX 3090, driver 595.112.07; build needs no GPU)"
data: "bundled test images; EuRoC MH_01_easy cam0 frames (ASL folder; 100 frames by default)"
demo: "builds libvilib.so and the upstream CUDA test suite test_vilib without a GPU; runs test_vilib on the GPU (pyramid, conv filters, pools, FAST and Harris CPU vs GPU with subset verification, feature tracker) on the first 100 EuRoC MH_01 frames, or a CPU-only check (CPU pyramid + Rosten FAST baseline)"
run_command: "docker build -t osrr/uzh-rpg__vilib:demo . && docker run --rm --cpus=3 --gpus all -v <data>/MH_01_easy:/data:ro osrr/uzh-rpg__vilib:demo gpu"
result: success
result_detail: "upstream test_vilib on RTX 3090, 100 EuRoC MH_01 752x480 frames, all checks OK (GPU FAST/Harris are subsets of CPU output): GPU FAST+32x32 grid NMS (SAD-A, incl. upload/download) 0.076-0.103 ms/img vs paper 0.30 ms (960M) / 1.14 ms (TX2), 33-45x faster than single-thread CPU Rosten FAST (3.4-4.3 ms); GPU tracker 0.12-0.20 ms/frame (50 features, translation only) vs paper 0.33 ms (960M, 100 features); paper hardware not available, NMS-vs-Foerstner table and ICE-BA VIO table not run (not in repo)"
fixes: "NVCC_ARCHS given explicitly (Makefile probes the GPU at build time with determine_cc); OpenCV 4 pkg-config name opencv4 and include path /usr/include/opencv4; -march=native made configurable (default x86-64-v2); EuRoC list built from the ASL folder instead of the interactive rosbag extraction script"
image_size: 8.7 GB
build_minutes: 2
work_minutes: 70
date: "2026-12-15"
---

## Summary

vilib is the CUDA front-end library of the paper (GPU pyramid, FAST/Harris detection with GPU grid NMS,
GPU feature tracker). The library and its upstream benchmark/test suite `test_vilib` build cleanly in Docker
with CUDA 11.8 on Ubuntu 22.04, without a GPU at build time. On the first day (2026-12-15) no GPU was
available to the containers, so only the CPU part was run: a small check linked against `libvilib.so` that runs
the library's CPU pyramid and the Rosten FAST CPU baseline (the CPU reference in the paper's FAST
comparison, with the test suite's parameters) on EuRoC MH_01 frames.

**Update 2026-12-16:** the upstream GPU test suite ran on an RTX 3090 with every check OK, and its timings
were compared with the paper's Tables V and VI (see "GPU rerun" below). Result: `success`.

## Repository

- `visual_lib/` library (C++ host code + 7 `.cu` files), `visual_lib/Makefile` (primary build),
  `visual_lib/test/` (test_vilib: pyramid, conv filter, subframe/pyramid pools, FAST, Harris, feature
  tracker; CPU vs GPU timing and GPU-subset-of-CPU verification), top-level `CMakeLists.txt` (library only),
  `ros/` (catkin `vilib_tracker` node for EuRoC bags), `scripts/` (Jetson clocks).
- No upstream Dockerfile. No neural networks.
- The test suite expects `test/images/euroc/image_list_752_480.txt`, produced by
  `create_feature_detector_evaluation_data.sh` (interactive; downloads the 2.5 GB MH_01 bag and extracts it
  with ROS 1 `rosbag`/`cv_bridge`).

## Steps

1. Read README, Makefile, CMakeLists, test sources. `tests.cpp` calls `cuda_initialize()` first, so
   `test_vilib` cannot run anything without a GPU.
2. On 2026-12-15 no GPU was available to the containers, so only the build and the CPU check were run;
   the GPU run (RTX 3090) followed on 2026-12-16.
3. `Dockerfile` on `nvidia/cuda:11.8.0-devel-ubuntu22.04`, `libopencv-dev`, `libeigen3-dev`.
   Upstream Makefile used, with command-line overrides instead of edits:
   - `NVCC_ARCHS` set to `sm_61, 70, 75, 80, 86` + `compute_86` PTX. The Makefile's `init_cc` would compile
     and run `utility/determine_cc` to query the GPU at build time; a command-line variable overrides its
     `$(eval ...)` (verified in the log: nvcc got the explicit `-gencode` list).
   - `CXX_LD_LIBRARIES="-lcudart $(pkg-config --libs-only-l opencv4)"` (Ubuntu 22.04 has no `opencv.pc`).
   - `CXX_NVCC_INCLUDES` adds `-isystem /usr/include/opencv4`.
   - `CXX_FLAGS` = upstream flags with `-march=${MARCH}` (default `x86-64-v2` instead of `native`, for a
     portable image), still `-Wall -Wextra -Werror`.
   Build with `make -j3`, `docker build` limited with `--cpu-quota=300000`; first build about 1.5 min
   (base image cached). No warnings or errors; `libvilib.so`, `test_vilib`, `vilib_cpu_check` built.
4. `docker/cpu_check.cpp`: links `libvilib.so` (which links `libcudart` but makes no CUDA call here), runs
   `vilib::pyramid_create_cpu` and `vilib::rosten::FASTCPU<false>` / `<true>` (threshold 10, arc 10,
   SUM_OF_ABS_DIFF_ON_ARC, 32x32 cells, same as `test_fast.cpp`) per image, reports counts and timings and
   checks that every image loads, every image has features, and grid NMS never returns more points than the
   ungridded detector.
5. `docker/run_demo.sh`: builds the image list from `/data/mav0/cam0/data` (EuRoC ASL folder,
   mounted read-only) or the bundled 752x480 image; `gpu` mode writes `test/images/euroc/image_list_752_480.txt`
   and runs `test_vilib`; `auto` picks gpu/cpu by `nvidia-smi -L`.
6. First EuRoC run printed nothing: `find | sort | head -n 100` under `set -o pipefail` died from SIGPIPE.
   Replaced `head` with `awk 'NR <= n'`. Rebuilt, reran.
7. All containers run with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void` for CPU runs; the image runs as
   non-root user `vilib` (tested).

## Result

CPU check, 100 EuRoC MH_01 frames (default):

```
[demo] using 100 EuRoC frames from /data/mav0/cam0/data
[demo] auto mode selected: cpu
[demo] CPU-only check (GPU kernels are NOT exercised in this mode)
[cpu_check] images listed: 100, loaded: 100
[cpu_check] Rosten FAST CPU (thr 10, arc 10, SAD-on-arc, no grid): mean 4671.76 features/image (min 3258, max 7875), mean 3801.13 usec/image
[cpu_check] Rosten FAST CPU with 32x32 grid NMS: mean 316.68 features/image, mean 3706.07 usec/image
[cpu_check] RESULT: PASS
[demo] RESULT: PASS
```

All 3682 MH_01 frames (`-e NUM_IMAGES=3682`): 4812.49 features/image (min 1134, max 9253),
3538 usec/image; grid NMS 312.26 features/image; PASS. Bundled image only: 2126 features (285 with grid), PASS.

Without a GPU, `./test_vilib` stops with `Error: no CUDA-capable device detected` (exit 255).

The paper's claims (GPU FAST + NMS and feature tracking faster than CPU baselines, on Jetson TX2 / Xavier
and a desktop GPU) were therefore not checked on 2026-12-15 (superseded by the GPU rerun below). The CPU Rosten FAST time measured here (~3.5-3.8 ms per
752x480 frame with 3 CPUs, no grid) is only the CPU baseline side of that comparison and cannot be compared
with the paper's per-platform tables without the GPU numbers.

## GPU rerun (2026-12-16)

GPU: **NVIDIA GeForce RTX 3090** (Ampere, sm_86, 10496 CUDA cores), driver 595.112.07, container CUDA 11.8.
Before each run, `nvidia-smi --query-compute-apps` showed no other process on the GPU; temperature 38 C idle, at most
46 C during and after the runs (each run takes about 3 s).

Command (MH_01_easy ASL folder, mounted read-only):

```
docker run --rm --cpus=3 --gpus all -v <data>/MH_01_easy:/data:ro osrr/uzh-rpg__vilib:demo gpu
```

No fix to the build was needed: the image built without a GPU (explicit `NVCC_ARCHS`) runs as is, and the
`gpu` mode's PASS check (`Success: OK`, no `FAIL`) works. The only change was to comments: `tests.cpp`
hardcodes 100 images for the FAST, Harris and tracker tests, so `NUM_IMAGES` larger than 100 has no
effect in `gpu` mode; the Dockerfile and `run_demo.sh` headers now say so. Image rebuilt (`make -j3`,
`--cpu-quota=300000`, no warnings under `-Werror`) and re-run.

Output of the final run (all sub-tests `Success: OK`, `### Overall` `Success: OK`, no `FAIL`,
`[demo] RESULT: PASS`), with the range over the three runs (first run cold, then two warm runs):

| test_vilib (100 MH_01 frames, 752x480) | final run avg | range over 3 runs |
|---|---|---|
| FAST CPU (Rosten, thr 10, arc 10, SAD-A, no grid, 1 thread) | 3430 us, 4671.76 features | 3430-4336 us |
| FAST GPU (upload + detection + 32x32 cell NMS + download) | **75.9 us**, 316.68 features | 75.9-103.3 us |
| Harris CPU / GPU | 4415-4661 us / 128.6-132.5 us | (36.15 / 35.99 features) |
| Feature tracker GPU (50 features, re-detect at 15, Harris, translation only, 5-level pyramid) | **119.5 us/frame** | 119.5-198.4 us |
| Image pyramid CPU / GPU device | 36.7 us / 15.2 us | |

The GPU FAST detector returns 316.68 features per image, exactly the CPU Rosten FAST + 32x32 grid NMS count
measured by `cpu_check` on the same 100 frames (316.68), and the suite's subset check (every GPU feature is
a CPU FAST feature) passed on all frames.

### Against the paper

The paper (Sec. III) used a Jetson TX2 (256 CUDA cores) and a laptop with an i7-6700HQ and a GTX 960M (640
cores), on the 3682 EuRoC MH_01 frames. That hardware is not available; the RTX 3090 is much larger, so the
absolute times should be lower and the comparison is about consistency, not equality.

| | paper TX2 | paper 960M | here RTX 3090 |
|---|---|---|---|
| Table V, FAST + NMS + NMS-C, SAD-A, 752x480 single scale, incl. upload/download | 1.14 ms | 0.30 ms | 0.076-0.103 ms |
| Table V, best CPU baseline (OpenCV CPU MT / KFAST MT, 960M laptop) | 4.78 ms | 2.23 / 0.63 ms | Rosten single-thread 3.4-4.3 ms |
| Speed-up GPU vs CPU | 4.2x (vs OpenCV CPU) | 7.4x (vs OpenCV CPU) | 33-45x (vs single-thread Rosten) |
| Table VI, tracker, translation only | 0.96 ms (100 features) | 0.33 ms (100 features) | 0.12-0.20 ms (50 features, includes pyramid and Harris re-detection) |
| Throughput claim "over 1000 fps" | detection + tracking | | FAST ~10000 fps, tracker ~5000-8000 fps |

- GPU FAST is 3-4x faster than on the 960M and 11-15x faster than on the TX2, in line with the far larger
  GPU (the kernels are small, so launch and copy latency limit the gain). Within the paper's own GPU-vs-CPU
  framing, the speed-up here is larger because the CPU baseline is the single-threaded Rosten detector
  (the suite's CPU reference), not the multi-threaded OpenCV detector.
- Tracker time is below the paper's 960M value, but the suite's setting differs (50 instead of 100 features,
  Harris instead of FAST for re-detection), so this is only a rough check.
- Not compared: Table III (our NMS vs Foerstner's spiral NMS; no test for it in the suite), Table IV (L1
  cache-hit rates; needs a profiler), the OpenCV CUDA / ArrayFire / KFAST baselines (not in the repo), and
  Table VII (frontend inside ICE-BA VIO; the ICE-BA integration is not in this repo). Fig. 7 (tracker time
  vs feature count) was not swept.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/uzh-rpg__vilib.git
cd uzh-rpg__vilib
docker build -t osrr/uzh-rpg__vilib:demo .
# CPU-only check, bundled image
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/uzh-rpg__vilib:demo cpu
# EuRoC MH_01_easy in ASL format (MH_01_easy.zip from the EuRoC MAV dataset, unzipped to <data>/MH_01_easy/mav0)
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>/MH_01_easy:/data:ro osrr/uzh-rpg__vilib:demo cpu
# Full GPU test suite (on a host where docker --gpus works)
docker run --rm --gpus all -v <data>/MH_01_easy:/data:ro osrr/uzh-rpg__vilib:demo gpu
```

## Limitations / notes

- The `gpu` mode was run on an RTX 3090 and passes. Its PASS criterion is the suite's own `Success: OK` line with
  no `FAIL` anywhere in the output.
- The GPU suite always uses the first 100 MH_01 frames (hardcoded in `tests.cpp`), not all 3682 as in the
  paper.
- `test_vilib` always prints `Success: ...` and returns 0, so the exit code alone does not show failures.
- The ROS 1 `vilib_tracker` node was not built (it needs ROS Noetic + CUDA in one image and a GPU to run).
- The MH_01 ASL folder was used directly instead of the upstream extraction script, which needs ROS 1
  `rosbag` and `cv_bridge`.
- Image size 8.7 GB, mostly the CUDA devel base image.

## Reviewer note (2026-12-15)

Partial confirmed. Only the build and the CPU baseline (Rosten FAST through libvilib) were checked. The paper's contribution, the GPU frontend and its speed-ups, was not run, because GPU containers were not available that day. The gpu mode of run_demo.sh is untested. Re-run on the GPU before proposing it upstream.

## Reviewer note (2026-12-16)

Upgraded partial → success after the GPU rerun, superseding the 2026-12-15 note. The paper's contribution, the GPU frontend, now runs through the upstream test suite on real EuRoC MH_01 frames. All checks are OK, and the GPU features are a verified subset of the CPU output. Its timings are consistent with the paper's claims: FAST+NMS at 0.08–0.10 ms/img and the tracker at 0.12–0.20 ms/frame, so well under 1 ms and over 1000 fps. The paper's hardware (TX2, GTX 960M) is not available, so this is a consistency check rather than a like-for-like comparison. Not compared: Tables III–IV, the OpenCV CUDA, ArrayFire and KFAST baselines, the Fig. 7 sweep, and Table VII (ICE-BA, not in the repo). The suite caps at 100 frames.
