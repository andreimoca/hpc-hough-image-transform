#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include "common.hpp"

// OpenCL helper to check errors
void checkError(cl_int err, const char *name) {
  if (err != CL_SUCCESS) {
    std::cerr << "ERROR: " << name << " (" << err << ")" << std::endl;
    exit(1);
  }
}

std::string loadKernelSource(const std::string &filename) {
  std::ifstream file(filename);
  if (!file.is_open())
    return "";
  return std::string((std::istreambuf_iterator<char>(file)),
                     std::istreambuf_iterator<char>());
}

int main(int argc, char *argv[]) {
  std::string inputFile = "input.pgm";
  std::string outputFile = "output_opencl.pgm";

  if (argc > 1)
    inputFile = argv[1];
  if (argc > 2)
    outputFile = argv[2];

  Image img;
  if (!loadPGM(inputFile, img)) {
    std::cout << "Could not load " << inputFile << ", generating test image."
              << std::endl;
    generateTestImage(img, 640, 480);
    savePGM("input.pgm", img);
  }

  // 1. Edge Detection (Host)
  Image edges = applySobel(img);
  int width = edges.width;
  int height = edges.height;
  int max_rho = (int)std::ceil(std::sqrt(width * width + height * height));
  int accum_height = 2 * max_rho + 1;
  int theta_bins = 180;
  int accum_size = accum_height * theta_bins;

  // 2. OpenCL Setup
  cl_int err;
  cl_platform_id platform;
  cl_device_id device;
  cl_uint num_platforms, num_devices;

  err = clGetPlatformIDs(1, &platform, &num_platforms);
  checkError(err, "clGetPlatformIDs");

  err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, &num_devices);
  if (err == CL_DEVICE_NOT_FOUND) {
    err =
        clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device, &num_devices);
  }
  checkError(err, "clGetDeviceIDs");

  cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
  checkError(err, "clCreateContext");

  cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
  checkError(err, "clCreateCommandQueue");

  std::string sourceStr = loadKernelSource("hough.cl");
  const char *source = sourceStr.c_str();
  cl_program program =
      clCreateProgramWithSource(context, 1, &source, NULL, &err);
  checkError(err, "clCreateProgramWithSource");

  err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
  if (err != CL_SUCCESS) {
    size_t len;
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &len);
    std::vector<char> log(len);
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, len,
                          log.data(), NULL);
    std::cerr << "Build Log:\n" << log.data() << std::endl;
    exit(1);
  }

  cl_kernel kernel = clCreateKernel(program, "hough_transform", &err);
  checkError(err, "clCreateKernel");

  // 3. Buffers
  cl_mem edgesBuf =
      clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                     width * height, edges.data.data(), &err);
  checkError(err, "Create edgesBuf");

  cl_mem accumBuf = clCreateBuffer(context, CL_MEM_READ_WRITE,
                                   accum_size * sizeof(int), NULL, &err);
  checkError(err, "Create accumBuf");

  // Initialize accumulator to 0 on device
  std::vector<int> zeros(accum_size, 0);
  err = clEnqueueWriteBuffer(queue, accumBuf, CL_TRUE, 0,
                             accum_size * sizeof(int), zeros.data(), 0, NULL,
                             NULL);
  checkError(err, "WriteBuffer Zero");

  // 4. Set Arguments
  err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &edgesBuf);
  err |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &accumBuf);
  err |= clSetKernelArg(kernel, 2, sizeof(int), &width);
  err |= clSetKernelArg(kernel, 3, sizeof(int), &height);
  err |= clSetKernelArg(kernel, 4, sizeof(int), &max_rho);
  err |= clSetKernelArg(kernel, 5, sizeof(int), &theta_bins);
  checkError(err, "Set Args");

  // 5. Run
  auto start_time = std::chrono::high_resolution_clock::now();

  size_t global_work_size[2] = {(size_t)width, (size_t)height};
  err = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global_work_size, NULL,
                               0, NULL, NULL);
  checkError(err, "EnqueueNDRangeKernel");

  err = clFinish(queue);
  checkError(err, "Finish");

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed = end_time - start_time;
  std::cout << "OpenCL Execution Time: " << elapsed.count() << "s" << std::endl;

  // 6. Read Back
  std::vector<int> accumulator(accum_size);
  err =
      clEnqueueReadBuffer(queue, accumBuf, CL_TRUE, 0, accum_size * sizeof(int),
                          accumulator.data(), 0, NULL, NULL);
  checkError(err, "ReadBuffer");

  // 7. Save
  int max_vote = 0;
  for (int val : accumulator) {
    if (val > max_vote)
      max_vote = val;
  }
  std::cout << "Debug: Max Vote (OpenCL) = " << max_vote << std::endl;

  Image outImg(theta_bins, accum_height);
  for (int i = 0; i < accum_size; ++i) {
    int val = (int)((double)accumulator[i] / max_vote * 255.0);
    outImg.data[i] = (unsigned char)val;
  }

  savePGM(outputFile, outImg);
  std::cout << "Accumulator saved to " << outputFile << std::endl;

  // Cleanup
  clReleaseMemObject(edgesBuf);
  clReleaseMemObject(accumBuf);
  clReleaseKernel(kernel);
  clReleaseProgram(program);
  clReleaseCommandQueue(queue);
  clReleaseContext(context);

  return 0;
}
