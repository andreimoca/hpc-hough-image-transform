#ifndef COMMON_HPP
#define COMMON_HPP

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Image {
  int width;
  int height;
  std::vector<unsigned char> data; // Row-major

  Image(int w, int h) : width(w), height(h), data(w * h, 0) {}
  Image() : width(0), height(0) {}

  unsigned char get(int x, int y) const {
    if (x < 0 || x >= width || y < 0 || y >= height)
      return 0;
    return data[y * width + x];
  }

  void set(int x, int y, unsigned char val) {
    if (x >= 0 && x < width && y >= 0 && y < height) {
      data[y * width + x] = val;
    }
  }
};

inline bool savePGM(const std::string &filename, const Image &img) {
  std::ofstream file(filename, std::ios::binary);
  if (!file.is_open())
    return false;
  file << "P5\n" << img.width << " " << img.height << "\n255\n";
  file.write(reinterpret_cast<const char *>(img.data.data()), img.data.size());
  return true;
}

inline bool loadPGM(const std::string &filename, Image &img) {
  std::ifstream file(filename, std::ios::binary);
  if (!file.is_open())
    return false;

  std::string format;
  file >> format;
  if (format != "P5")
    return false;

  int maxVal;
  file >> img.width >> img.height >> maxVal;
  file.ignore(1); // Skip single whitespace character after maxVal

  img.data.resize(img.width * img.height);
  file.read(reinterpret_cast<char *>(img.data.data()), img.data.size());
  return true;
}

// Simple Sobel edge detection
// Returns a binary image where 255 = edge, 0 = no edge
// Using a fixed threshold for simplicity
inline Image applySobel(const Image &input, int threshold = 100) {
  Image output(input.width, input.height);
  int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
  int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

  for (int y = 1; y < input.height - 1; ++y) {
    for (int x = 1; x < input.width - 1; ++x) {
      int sumX = 0;
      int sumY = 0;

      for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
          int val = input.get(x + j, y + i);
          sumX += val * Gx[i + 1][j + 1];
          sumY += val * Gy[i + 1][j + 1];
        }
      }

      int magnitude = std::sqrt(sumX * sumX + sumY * sumY);
      output.set(x, y, (magnitude > threshold) ? 255 : 0);
    }
  }
  return output;
}

// Generate a test image with a line
inline void generateTestImage(Image &img, int w, int h) {
  img = Image(w, h);
  // Draw white background
  std::fill(img.data.begin(), img.data.end(), 0);

  // Draw a diagonal line
  for (int i = 0; i < std::min(w, h); ++i) {
    img.set(i, i, 255);
  }

  // Draw another line
  for (int i = 0; i < std::min(w, h); ++i) {
    img.set(i, h / 2, 255);
  }
}

#endif
