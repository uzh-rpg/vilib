/*
 * CPU-only check of the vilib library (no CUDA device needed).
 *
 * Loads libvilib.so (which links libcudart but makes no CUDA call here) and
 * runs the library's CPU code paths on a list of images:
 *   - vilib::pyramid_create_cpu   (image pyramid, CPU reference)
 *   - vilib::rosten::FASTCPU      (Rosten FAST, the CPU baseline used in the
 *                                  paper's FAST comparison, same parameters as
 *                                  visual_lib/test/src/feature_detection/test_fast.cpp)
 *   - vilib::rosten::FASTCPU<true> (same detector with 32x32 grid NMS)
 *
 * Usage: vilib_cpu_check <image list file>
 *   The list file has one image path per line (any size, read as grayscale).
 * Prints per-run statistics and "[cpu_check] RESULT: PASS|FAIL".
 */
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "vilib/feature_detection/fast/rosten/fast_cpu.h"
#include "vilib/preprocess/pyramid.h"

using vilib::rosten::FASTCPU;

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <image list file>" << std::endl;
    return 2;
  }
  std::ifstream list(argv[1]);
  std::vector<std::string> paths;
  std::string line;
  while (std::getline(list, line)) {
    if (!line.empty()) {
      paths.push_back(line);
    }
  }
  if (paths.empty()) {
    std::cerr << "[cpu_check] empty image list" << std::endl;
    std::cout << "[cpu_check] RESULT: FAIL" << std::endl;
    return 1;
  }

  const unsigned int levels = 1;
  std::size_t loaded = 0, with_features = 0, total = 0, total_grid = 0;
  std::size_t min_cnt = static_cast<std::size_t>(-1), max_cnt = 0;
  double usec_sum = 0.0, usec_grid_sum = 0.0;
  bool grid_subset_ok = true;

  for (const auto &p : paths) {
    cv::Mat img = cv::imread(p, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
      std::cerr << "[cpu_check] could not read " << p << std::endl;
      continue;
    }
    ++loaded;
    std::vector<cv::Mat> pyramid;
    vilib::pyramid_create_cpu(img, pyramid, levels, false);

    FASTCPU<false> det(img.cols, img.rows, 32, 32, 0, levels, 0, 0, 10.0f, 10,
                       vilib::SUM_OF_ABS_DIFF_ON_ARC);
    FASTCPU<true> det_grid(img.cols, img.rows, 32, 32, 0, levels, 0, 0, 10.0f,
                           10, vilib::SUM_OF_ABS_DIFF_ON_ARC);

    auto t0 = std::chrono::steady_clock::now();
    det.detect(pyramid);
    auto t1 = std::chrono::steady_clock::now();
    det_grid.detect(pyramid);
    auto t2 = std::chrono::steady_clock::now();

    const std::size_t n = det.count();
    const std::size_t ng = det_grid.count();
    usec_sum += std::chrono::duration<double, std::micro>(t1 - t0).count();
    usec_grid_sum += std::chrono::duration<double, std::micro>(t2 - t1).count();
    total += n;
    total_grid += ng;
    if (n > 0) {
      ++with_features;
    }
    // Grid NMS keeps at most one feature per cell, so it can never exceed the
    // ungridded detection count.
    if (ng > n) {
      grid_subset_ok = false;
    }
    min_cnt = std::min(min_cnt, n);
    max_cnt = std::max(max_cnt, n);
  }

  std::cout << "[cpu_check] images listed: " << paths.size()
            << ", loaded: " << loaded << std::endl;
  if (loaded > 0) {
    std::cout << "[cpu_check] Rosten FAST CPU (thr 10, arc 10, SAD-on-arc, no grid): "
              << "mean " << static_cast<double>(total) / loaded
              << " features/image (min " << min_cnt << ", max " << max_cnt
              << "), mean " << usec_sum / loaded << " usec/image" << std::endl;
    std::cout << "[cpu_check] Rosten FAST CPU with 32x32 grid NMS: mean "
              << static_cast<double>(total_grid) / loaded
              << " features/image, mean " << usec_grid_sum / loaded
              << " usec/image" << std::endl;
  }
  const bool ok = loaded == paths.size() && with_features == loaded && grid_subset_ok;
  std::cout << "[cpu_check] RESULT: " << (ok ? "PASS" : "FAIL") << std::endl;
  return ok ? 0 : 1;
}
