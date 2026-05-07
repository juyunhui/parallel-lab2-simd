#pragma once
#include <queue>
#include <arm_neon.h>
#include "pq_quantize.h"
#include "pq_search.h"
#include "simd_flat.h"

// 全局缓存
static float* g_codebook = nullptr;
static uint8_t* g_codes_pq = nullptr;
static int g_n_subspaces_pq = 4;
static int g_k_centroids_pq = 256;
static int g_d_sub_pq = 0;
static bool g_pq_done = false;

void precompute_pq(float* base, int base_number, int vecdim) {
    int d_sub = vecdim / g_n_subspaces_pq;
    g_d_sub_pq = d_sub;
    
    int cb_size = g_n_subspaces_pq * g_k_centroids_pq * d_sub;
    g_codebook = new float[cb_size];
    g_codes_pq = new uint8_t[g_n_subspaces_pq * base_number];
    
    pq_encode_base(base, base_number, vecdim,
                   g_n_subspaces_pq, g_k_centroids_pq,
                   g_codebook, g_codes_pq);
    g_pq_done = true;
}

std::priority_queue<std::pair<float, uint32_t>> pq_flat_search(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k, size_t p) 
{
    // 首次调用时预计算 PQ
    if (!g_pq_done) {
        precompute_pq(base, base_number, vecdim);
    }
    
    // 构建 LUT
    float* lut = new float[g_n_subspaces_pq * g_k_centroids_pq];
    build_lut(query, g_codebook, g_n_subspaces_pq, g_k_centroids_pq, g_d_sub_pq, lut);
    
    // 粗排
    std::vector<uint32_t> candidates = pq_coarse_search(
        g_codes_pq, lut, base_number, g_n_subspaces_pq, g_k_centroids_pq, p);
    delete[] lut;
    
    // 精排（复用 Flat-SIMD）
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
        for (; d < vecdim; ++d) dis += base_vec[d] * query[d];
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
