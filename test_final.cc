#include <iostream>
#include <chrono>
#include "simd_flat.h"

int main() {
    size_t base_number = 100000, vecdim = 96, k = 10;
    float* base = new float[base_number * vecdim];
    float query[96];
    for (int i = 0; i < base_number * vecdim; ++i) base[i] = (float)(i % 100) / 100.0f;
    for (int i = 0; i < vecdim; ++i) query[i] = (float)(i % 50) / 50.0f;
    
    auto start = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < 100; ++r)
        auto res = flat_search_simd(base, query, base_number, vecdim, k);
    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "Avg: " << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 100.0 << " us" << std::endl;
    delete[] base;
}
