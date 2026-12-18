#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
inline void checkCuda(cudaError_t err, const char* call, const char* file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[FATAL CUDA] %s:%d %s: %s\n", file, line, call, cudaGetErrorString(err));
        fflush(stderr); std::exit(20);
    }
}
#define CUDA_CHECK(call) checkCuda((call), #call, __FILE__, __LINE__)
