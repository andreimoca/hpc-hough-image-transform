#include "common.hpp"
#include <cmath>
#include <iostream>
#include <mpi.h>
#include <vector>

const int THETA_BINS = 180;
const double PI = 3.14159265358979323846;

int main(int argc, char *argv[]) {
  MPI_Init(&argc, &argv);

  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  Image edges;
  int width, height;

  double start_time, end_time;

  if (rank == 0) {
    std::string inputFile = "input.pgm";
    if (argc > 1)
      inputFile = argv[1];

    Image img;
    if (!loadPGM(inputFile, img)) {
      std::cout << "Rank 0: Could not load " << inputFile
                << ", generating test image." << std::endl;
      generateTestImage(img, 640, 480);
      savePGM("input.pgm", img);
    }

    // Apply Sobel at Rank 0 (preprocessing)
    edges = applySobel(img);
    width = edges.width;
    height = edges.height;

    start_time = MPI_Wtime();
  }

  // Broadcast dimensions
  MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);

  // Calculate maximum rho and accumulator height
  int max_rho = (int)std::ceil(std::sqrt(width * width + height * height));
  int accum_height = 2 * max_rho + 1;
  int accum_size = accum_height * THETA_BINS;

  // Determine Work Chunk (Split by rows)
  int rows_per_proc = height / size;
  int remainder = height % size;

  // Scatter/Broadcast Edge Data

  if (rank != 0) {
    edges = Image(width, height);
  }
  MPI_Bcast(edges.data.data(), width * height, MPI_UNSIGNED_CHAR, 0,
            MPI_COMM_WORLD);

  // Local Voting
  std::vector<int> local_accum(accum_size, 0);
  double rad_step = PI / 180.0;

  int start_y = rank * rows_per_proc + std::min(rank, remainder);
  int end_y = start_y + rows_per_proc + (rank < remainder ? 1 : 0);

  for (int y = start_y; y < end_y; ++y) {
    for (int x = 0; x < width; ++x) {
      if (edges.get(x, y) > 0) {
        for (int t = 0; t < THETA_BINS; ++t) {
          double theta = t * rad_step;
          double rho = x * std::cos(theta) + y * std::sin(theta);
          int rho_idx = (int)std::round(rho) + max_rho;

          if (rho_idx >= 0 && rho_idx < accum_height) {
            local_accum[rho_idx * THETA_BINS + t]++;
          }
        }
      }
    }
  }

  // Reduce to Rank 0
  std::vector<int> global_accum;
  if (rank == 0) {
    global_accum.resize(accum_size);
  }

  MPI_Reduce(local_accum.data(), global_accum.data(), accum_size, MPI_INT,
             MPI_SUM, 0, MPI_COMM_WORLD);

  if (rank == 0) {
    end_time = MPI_Wtime();
    std::cout << "MPI Execution Time: " << (end_time - start_time) << "s with "
              << size << " processes." << std::endl;

    // Save
    int max_vote = 0;
    for (int val : global_accum) {
      if (val > max_vote)
        max_vote = val;
    }

    Image outImg(THETA_BINS, accum_height);
    for (int i = 0; i < accum_size; ++i) {
      int val = (int)((double)global_accum[i] / max_vote * 255.0);
      outImg.data[i] = (unsigned char)val;
    }

    std::string outputFile = "output_mpi.pgm";
    if (argc > 2)
      outputFile = argv[2];
    savePGM(outputFile, outImg);
    std::cout << "Accumulator saved to " << outputFile << std::endl;
  }

  MPI_Finalize();
  return 0;
}
