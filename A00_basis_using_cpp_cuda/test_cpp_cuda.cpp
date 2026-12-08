#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr int kElementCount = 1 << 20;

__global__ void add_vectors(const float* left, const float* right, float* result,
                            int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        result[index] = left[index] + right[index];
    }
}

bool check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return true;
    }

    std::cerr << "CUDA-Fehler bei " << operation << ": "
              << cudaGetErrorString(status) << '\n';
    return false;
}

}  // namespace

int main() {
    std::cout << "=== C++- und CUDA-Test ===\n";

    const int cpp_result = 20 + 22;
    if (cpp_result != 42) {
        std::cerr << "C++-Test fehlgeschlagen.\n";
        return EXIT_FAILURE;
    }
    std::cout << "[OK] C++-Code wird ausgeführt (20 + 22 = " << cpp_result
              << ").\n";

    int device_count = 0;
    if (!check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount")) {
        std::cerr << "Prüfe, ob der NVIDIA-Treiber und die CUDA-Laufzeit "
                     "installiert sind.\n";
        return EXIT_FAILURE;
    }
    if (device_count == 0) {
        std::cerr << "Keine CUDA-fähige NVIDIA-GPU gefunden.\n";
        return EXIT_FAILURE;
    }

    cudaDeviceProp device_properties{};
    if (!check_cuda(cudaGetDeviceProperties(&device_properties, 0),
                    "cudaGetDeviceProperties")) {
        return EXIT_FAILURE;
    }
    std::cout << "[OK] CUDA-Gerät gefunden: " << device_properties.name << '\n';

    std::vector<float> left(kElementCount);
    std::vector<float> right(kElementCount);
    std::vector<float> result(kElementCount);
    for (int i = 0; i < kElementCount; ++i) {
        left[i] = static_cast<float>(i);
        right[i] = static_cast<float>(2 * i);
    }

    float* device_left = nullptr;
    float* device_right = nullptr;
    float* device_result = nullptr;

    if (!check_cuda(cudaMalloc(&device_left, kElementCount * sizeof(float)),
                    "cudaMalloc(left)") ||
        !check_cuda(cudaMalloc(&device_right, kElementCount * sizeof(float)),
                    "cudaMalloc(right)") ||
        !check_cuda(cudaMalloc(&device_result, kElementCount * sizeof(float)),
                    "cudaMalloc(result)")) {
        return EXIT_FAILURE;
    }

    const size_t data_size = kElementCount * sizeof(float);
    if (!check_cuda(cudaMemcpy(device_left, left.data(), data_size,
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy(left)") ||
        !check_cuda(cudaMemcpy(device_right, right.data(), data_size,
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy(right)")) {
        return EXIT_FAILURE;
    }

    constexpr int kThreadsPerBlock = 256;
    const int blocks =
        (kElementCount + kThreadsPerBlock - 1) / kThreadsPerBlock;
    add_vectors<<<blocks, kThreadsPerBlock>>>(device_left, device_right,
                                               device_result, kElementCount);

    if (!check_cuda(cudaGetLastError(), "Kernel-Start") ||
        !check_cuda(cudaDeviceSynchronize(), "Kernel-Ausführung") ||
        !check_cuda(cudaMemcpy(result.data(), device_result, data_size,
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy(result)")) {
        return EXIT_FAILURE;
    }

    for (int i = 0; i < kElementCount; ++i) {
        const float expected = left[i] + right[i];
        if (std::abs(result[i] - expected) > 1e-5f) {
            std::cerr << "Ergebnisfehler bei Index " << i << ": erwartet "
                      << expected << ", erhalten " << result[i] << ".\n";
            return EXIT_FAILURE;
        }
    }

    if (!check_cuda(cudaFree(device_left), "cudaFree(left)") ||
        !check_cuda(cudaFree(device_right), "cudaFree(right)") ||
        !check_cuda(cudaFree(device_result), "cudaFree(result)")) {
        return EXIT_FAILURE;
    }

    std::cout << "[OK] CUDA-Kernel hat " << kElementCount
              << " Additionen korrekt ausgeführt.\n"
              << "C++ und CUDA funktionieren.\n";
    return EXIT_SUCCESS;
}