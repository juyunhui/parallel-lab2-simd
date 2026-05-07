#pragma once
#include <queue>
#include <arm_neon.h>
#include <cstdint>
#include <vector>
#include <algorithm>
#include "sq_quantize.h"
#include "sq_search.h"
#include "simd_flat.h"

// 全局缓存量化后的 base
static uint8_t* g_base_q = nullptr;
static float g_vmin = 0, g_vmax = 0;
static size_t g_base_number_q = 0, g_vecdim_q = 0;

// 预量化 base（只需调用一次）
void precompute_sq(float* base, size_t base_number, size_t vecdim) {
    if (g_base_q) delete[] g_base_q;
    g_base_q = new uint8_t[base_number * vecdim];
    quantize_base(base, g_base_q, base_number, vecdim, g_vmin, g_vmax);
    g_base_number_q = base_number;
    g_vecdim_q = vecdim;
}

std::priority_queue<std::pair<float, uint32_t>> sq_flat_search(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k, size_t p) 
{
    // 首次调用或参数变化时重新预量化
    if (!g_base_q || g_base_number_q != base_number || g_vecdim_q != vecdim) {
        precompute_sq(base, base_number, vecdim);
    }
    
    // 量化 query
    uint8_t* query_q = new uint8_t[vecdim];
    quantize_query(query, query_q, vecdim, g_vmin, g_vmax);
    
    // 粗排：在量化空间筛出 top-p 候选
    std::vector<uint32_t> candidates = sq_coarse_search(g_base_q, query_q, base_number, vecdim, p);
    delete[] query_q;
    
    // 精排：对候选用 Flat-SIMD 精确计算
    std::priority_queue<std::pair<float, uint32_t>> q;
    
    for (uint32_t idx : candidates) {
        float* base_vec = base + idx * vecdim;
        
        float32x4_t sum0 = vdupq_n_f32(0.0f);
        float32x4_t sum1 = vdupq_n_f32(0.0f);
        float32x4_t sum2 = vdupq_n_f32(0.0f);
        float32x4_t sum3 = vdupq_n_f32(0.0f);
        
        int d = 0;
        for (; d + 15 < vecdim; d += 16) {
            float32x4_t b0 = vld1q_f32(base_vec + d);
            float32x4_t b1 = vld1q_f32(base_vec + d + 4);
            float32x4_t b2 = vld1q_f32(base_vec + d + 8);
            float32x4_t b3 = vld1q_f32(base_vec + d + 12);
            
            float32x4_t q0 = vld1q_f32(query + d);
            float32x4_t q1 = vld1q_f32(query + d + 4);
            float32x4_t q2 = vld1q_f32(query + d + 8);
            float32x4_t q3 = vld1q_f32(query + d + 12);
            
            sum0 = vmlaq_f32(sum0, b0, q0);
            sum1 = vmlaq_f32(sum1, b1, q1);
            sum2 = vmlaq_f32(sum2, b2, q2);
            sum3 = vmlaq_f32(sum3, b3, q3);
        }
        
        float32x4_t sum = vaddq_f32(sum0, sum1);
        sum = vaddq_f32(sum, sum2);
        sum = vaddq_f32(sum, sum3);
        
        float sum_arr[4];
        vst1q_f32(sum_arr, sum);
        float dis = sum_arr[0] + sum_arr[1] + sum_arr[2] + sum_arr[3];
        
        for (; d < vecdim; ++d) {
            dis += base_vec[d] * query[d];
        }
        dis = 1.0f - dis;
        
        if (q.size() < k) {
            q.push({dis, idx});
        } else if (dis < q.top().first) {
            q.pop();
            q.push({dis, idx});
        }
    }
    
    return q;
}