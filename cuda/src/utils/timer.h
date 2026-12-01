#pragma once
#include <chrono>
#include <helper_cuda.h>
#include <stdio.h>
#include <string>

static auto _start = std::chrono::high_resolution_clock::now();

class Timer {
public:
  static void tic() {
    cudaDeviceSynchronize();
    _start = std::chrono::high_resolution_clock::now();
  }

  static void toc(const std::string s) {
    auto end = std::chrono::high_resolution_clock::now();
    auto duration =
      std::chrono::duration_cast<std::chrono::microseconds>(end - _start);
    _start = end;
    printf("%s: %gms\n", s.c_str(), ((float)duration.count()) / 1000.f);
  }

  static void tocSync(const std::string s) {
    cudaDeviceSynchronize();
    Timer::toc(s);
  }
};