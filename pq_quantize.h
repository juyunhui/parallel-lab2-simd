#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
#include <algorithm>
#include <random>

void kmeans_1d(const float* data, int n, int d_sub, int k_centroids,
               float* centroids, uint8_t* codes) {
    std::mt19937 rng(42);
    for (int c = 0; c < k_centroids; ++c) {
        int idx = rng() % n;
        memcpy(centroids + c * d_sub, data + idx * d_sub, d_sub * sizeof(float));
    }
    
    std::vector<int> assignments(n, 0);
    
    // 减少迭代次数到 5
    for (int iter = 0; iter < 5; ++iter) {
        for (int i = 0; i < n; ++i) {
            const float* vec = data + i * d_sub;
            float best_ip = -1e30f;  // 内积越大越近
            int best_c = 0;
            for (int c = 0; c < k_centroids; ++c) {
                const float* cent = centroids + c * d_sub;
                float ip = 0;
                for (int d = 0; d < d_sub; ++d) {
                    ip += vec[d] * cent[d];
                }
                if (ip > best_ip) {
                    best_ip = ip;
                    best_c = c;
                }
            }
            assignments[i] = best_c;
        }
        
        std::vector<int> counts(k_centroids, 0);
        std::vector<float> new_centroids(k_centroids * d_sub, 0.0f);
        
        for (int i = 0; i < n; ++i) {
            int c = assignments[i];
            counts[c]++;
            for (int d = 0; d < d_sub; ++d) {
                new_centroids[c * d_sub + d] += data[i * d_sub + d];
            }
        }
        for (int c = 0; c < k_centroids; ++c) {
            if (counts[c] > 0) {
                for (int d = 0; d < d_sub; ++d) {
                    centroids[c * d_sub + d] = new_centroids[c * d_sub + d] / counts[c];
                }
            }
        }
    }
    
    for (int i = 0; i < n; ++i) {
        const float* vec = data + i * d_sub;
        float best_ip = -1e30f;
        uint8_t best_c = 0;
        for (int c = 0; c < k_centroids; ++c) {
            const float* cent = centroids + c * d_sub;
            float ip = 0;
            for (int d = 0; d < d_sub; ++d) {
                ip += vec[d] * cent[d];
            }
            if (ip > best_ip) {
                best_ip = ip;
                best_c = c;
            }
        }
        codes[i] = best_c;
    }
}

void pq_encode_base(const float* base, int n, int d,
                    int n_subspaces, int k_centroids,
                    float* codebook, uint8_t* codes_pq) {
    int d_sub = d / n_subspaces;
    
    for (int s = 0; s < n_subspaces; ++s) {
        std::vector<float> sub_data(n * d_sub);
        for (int i = 0; i < n; ++i) {
            memcpy(sub_data.data() + i * d_sub,
                   base + i * d + s * d_sub,
                   d_sub * sizeof(float));
        }
        
        float* centroids = codebook + s * k_centroids * d_sub;
        uint8_t* sub_codes = codes_pq + s * n;
        kmeans_1d(sub_data.data(), n, d_sub, k_centroids, centroids, sub_codes);
    }
}
