#include "common.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

// Constants
const int THETA_BINS = 180;
const double PI = 3.14159265358979323846;

// Global result accumulator
std::vector<std::vector<int>> global_accumulator;
std::mutex accum_mutex;

void process_chunk(const Image &edges, int start_y, int end_y, int width,
                   int height, int max_rho,
                   std::vector<std::vector<int>> &local_accum) {
  double rad_step = PI / 180.0;

  for (int y = start_y; y < end_y; ++y) {
    for (int x = 0; x < width; ++x) {
      if (edges.get(x, y) > 0) { // Edge point
        for (int t = 0; t < THETA_BINS; ++t) {
          double theta = t * rad_step;
          double rho = x * std::cos(theta) + y * std::sin(theta);
          int rho_idx = (int)std::round(rho) + max_rho;

          if (rho_idx >= 0 && rho_idx < local_accum.size()) {
            local_accum[rho_idx][t]++;
          }
        }
      }
    }
  }
}

int main(int argc, char *argv[]) {
  std::string inputFile = "input.pgm";
  std::string outputFile = "output_threads.pgm";
  int numThreads = 4;

  if (argc > 1)
    inputFile = argv[1];
  if (argc > 2)
    outputFile = argv[2];
  if (argc > 3)
    numThreads = std::stoi(argv[3]);

  Image img;
  if (!loadPGM(inputFile, img)) {
    std::cout << "Could not load " << inputFile << ", generating test image."
              << std::endl;
    generateTestImage(img, 640, 480);
    savePGM("input.pgm", img);
  }

  auto start_time = std::chrono::high_resolution_clock::now();

  // 1. Edge Detection (Sequential for simplicity or parallelize if needed,
  // keeping it simple here)
  Image edges = applySobel(img);

  // 2. Hough Transform
  int width = img.width;
  int height = img.height;
  int max_rho = (int)std::ceil(std::sqrt(width * width + height * height));
  int accum_height = 2 * max_rho + 1;

  // Initialize global accumulator
  global_accumulator.resize(accum_height, std::vector<int>(THETA_BINS, 0));

  // Thread management
  std::vector<std::thread> threads;
  std::vector<std::vector<std::vector<int>>> local_accums(numThreads);

  int rows_per_thread = height / numThreads;

  for (int i = 0; i < numThreads; ++i) {
    int start_y = i * rows_per_thread;
    int end_y = (i == numThreads - 1) ? height : (start_y + rows_per_thread);

    // Initialize local accumulator
    local_accums[i].resize(accum_height, std::vector<int>(THETA_BINS, 0));

    threads.emplace_back(process_chunk, std::cref(edges), start_y, end_y, width,
                         height, max_rho, std::ref(local_accums[i]));
  }

  // Join threads and merge
  for (int i = 0; i < numThreads; ++i) {
    threads[i].join();

    // Merge local into global
    for (int r = 0; r < accum_height; ++r) {
      for (int t = 0; t < THETA_BINS; ++t) {
        global_accumulator[r][t] += local_accums[i][r][t];
      }
    }
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed = end_time - start_time;
  std::cout << "Threads Execution Time: " << elapsed.count() << "s with "
            << numThreads << " threads." << std::endl;

  // 3. Save Accumulator as Image (Normalization needed)
  int max_vote = 0;
  for (const auto &row : global_accumulator) {
    for (int val : row) {
      if (val > max_vote)
        max_vote = val;
    }
  }

  Image outImg(THETA_BINS, accum_height);
  for (int r = 0; r < accum_height; ++r) {
    for (int t = 0; t < THETA_BINS; ++t) {
      int val = (int)((double)global_accumulator[r][t] / max_vote * 255.0);
      outImg.set(t, r, (unsigned char)val);
    }
  }

  savePGM(outputFile, outImg);
  std::cout << "Accumulator saved to " << outputFile << std::endl;

  return 0;
}
