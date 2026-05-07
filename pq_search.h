#pragma once
#include <cstdint>
#include <vector>
#include <cstring>
#include <arm_neon.h>

// 构建 LUT：内积距离 = -Σ(q_sub * cent)（负号越大距离越远）
void build_lut(const float* query, const float* codebook,
               int n_subspaces, int k_centroids, int d_sub,
               float* lut) {
    for (int s = 0; s < n_subspaces; ++s) {
        const float* q_sub = query + s * d_sub;
        const float* cb_sub = codebook + s * k_centroids * d_sub;
        
        for (int c = 0; c < k_centroids; ++c) {
            const float* cent = cb_sub + c * d_sub;
            float ip = 0;
            
            int d = 0;
            float32x4_t sum_v = vdupq_n_f32(0.0f);
            for (; d + 3 < d_sub; d += 4) {
                float32x4_t qv = vld1q_f32(q_sub + d);
                float32x4_t cv = vld1q_f32(cent + d);
                sum_v = vmlaq_f32(sum_v, qv, cv);
            }
            float tmp[4];
            vst1q_f32(tmp, sum_v);
            ip = tmp[0] + tmp[1] + tmp[2] + tmp[3];
            for (; d < d_sub; ++d) {
                ip += q_sub[d] * cent[d];
            }
            lut[s * k_centroids + c] = -ip; // 负内积，越小越近
        }
    }
}

// PQ 粗排
std::vector<uint32_t> pq_coarse_search(
    const uint8_t* codes_pq, const float* lut,
    int base_number, int n_subspaces, int k_centroids, int p) {
    
    std::priority_queue<std::pair<float, uint32_t>> q;
    
    for (int i = 0; i < base_number; ++i) {
        float dist = 0;
        for (int s = 0; s < n_subspaces; ++s) {
            uint8_t code = codes_pq[s * base_number + i];
            dist += lut[s * k_centroids + code];
        }
        
        if (q.size() < p) {
            q.push({dist, (uint32_t)i});
        } else if (dist < q.top().first) {
            q.pop();
            q.push({dist, (uint32_t)i});
        }
    }
    
    std::vector<uint32_t> candidates;
    while (!q.empty()) {
        candidates.push_back(q.top().second);
        q.pop();
    }
    std::reverse(candidates.begin(), candidates.end());
    return candidates;
}
