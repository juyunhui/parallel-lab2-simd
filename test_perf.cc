#include <iostream>
#include <chrono>
#include "simd_flat.h"

int main() {
    size_t base_number = 100000;
    size_t vecdim = 96;
    size_t k = 10;
    
    float* base = new float[base_number * vecdim];
    float query[96];
    
    // 简单初始化
    for (int i = 0; i < base_number * vecdim; ++i) base[i] = (float)(i % 100) / 100.0f;
    for (int i = 0; i < vecdim; ++i) query[i] = (float)(i % 50) / 50.0f;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // 重复调用 100 次，增加测量精度
    for (int r = 0; r < 100; ++r) {
        auto res = flat_search_simd(base, query, base_number, vecdim, k);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    std::cout << "Total time (100 runs): " << duration << " us" << std::endl;
    std::cout << "Avg time per run: " << duration / 100.0 << " us" << std::endl;
    
    delete[] base;
    return 0;
}
