#pragma once
#include <cstdint>
#include <cmath>
#include <algorithm>

// 对 base 向量做标量量化，输出 uint8 格式
void quantize_base(const float* base, uint8_t* base_q, size_t n, size_t d,
                   float& vmin, float& vmax) {
    // 找到全局最小最大值
    vmin = base[0], vmax = base[0];
    for (size_t i = 0; i < n * d; ++i) {
        if (base[i] < vmin) vmin = base[i];
        if (base[i] > vmax) vmax = base[i];
    }
    
    float range = vmax - vmin;
    if (range == 0) range = 1.0f;
    
    // 量化：q = round((x - vmin) / range * 255)
    for (size_t i = 0; i < n * d; ++i) {
        float norm = (base[i] - vmin) / range;
        base_q[i] = (uint8_t)std::min(255.0f, std::max(0.0f, roundf(norm * 255.0f)));
    }
}

// 对 query 向量做同样的量化
void quantize_query(const float* query, uint8_t* query_q, size_t d,
                    float vmin, float vmax) {
    float range = vmax - vmin;
    for (size_t i = 0; i < d; ++i) {
        float norm = (query[i] - vmin) / range;
        query_q[i] = (uint8_t)std::min(255.0f, std::max(0.0f, roundf(norm * 255.0f)));
    }
}
