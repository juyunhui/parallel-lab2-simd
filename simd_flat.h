#pragma once
#include <queue>
#include <arm_neon.h>

std::priority_queue<std::pair<float, uint32_t>> flat_search_simd(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k) 
{
    std::priority_queue<std::pair<float, uint32_t>> q;

    for (int i = 0; i < base_number; ++i) {
        float* base_vec = base + i * vecdim;
        
        // 4 个累加器，共 16 路展开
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
        
        // 合并累加器
        float32x4_t sum = vaddq_f32(sum0, sum1);
        sum = vaddq_f32(sum, sum2);
        sum = vaddq_f32(sum, sum3);
        
        float sum_arr[4];
        vst1q_f32(sum_arr, sum);
        float dis = sum_arr[0] + sum_arr[1] + sum_arr[2] + sum_arr[3];
        
        // 处理剩余元素
        for (; d < vecdim; ++d) {
            dis += base_vec[d] * query[d];
        }
        
        dis = 1.0f - dis;

        if (q.size() < k) {
            q.push({dis, i});
        } else {
            if (dis < q.top().first) {
                q.push({dis, i});
                q.pop();
            }
        }
    }
    return q;
}