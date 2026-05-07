#pragma once
#include <queue>
#include <arm_neon.h>
#include <cstdint>
#include <vector>
#include <algorithm>

// SQ 粗排：在量化空间用 SIMD 快速筛选 top-p
std::vector<uint32_t> sq_coarse_search(
    const uint8_t* base_q, const uint8_t* query_q,
    size_t base_number, size_t vecdim, size_t p) 
{
    // 使用最大堆维护 top-p 候选（存距离和索引）
    std::priority_queue<std::pair<int, uint32_t>> q;
    
    for (size_t i = 0; i < base_number; ++i) {
        const uint8_t* b = base_q + i * vecdim;
        int dist = 0;
        
        // NEON 加速：每次处理 16 个 uint8（128位寄存器可放16个8bit）
        int d = 0;
        for (; d + 15 < vecdim; d += 16) {
            uint8x16_t vb = vld1q_u8(b + d);
            uint8x16_t vq = vld1q_u8(query_q + d);
            
            // 计算差的绝对值
            uint8x16_t vdiff = vabdq_u8(vb, vq);
            
            // 累加到两个 64位变量
            uint16x8_t vdiff16_low = vmovl_u8(vget_low_u8(vdiff));
            uint16x8_t vdiff16_high = vmovl_u8(vget_high_u8(vdiff));
            
            uint32x4_t vdist_low = vpaddlq_u16(vdiff16_low);
            uint32x4_t vdist_high = vpaddlq_u16(vdiff16_high);
            
            uint32x4_t vsum = vaddq_u32(vdist_low, vdist_high);
            dist += vgetq_lane_u32(vsum, 0) + vgetq_lane_u32(vsum, 1)
                  + vgetq_lane_u32(vsum, 2) + vgetq_lane_u32(vsum, 3);
        }
        
        // 处理剩余元素
        for (; d < vecdim; ++d) {
            int diff = (int)b[d] - (int)query_q[d];
            dist += std::abs(diff);
        }
        
        // 用最大堆维护 top-p（堆顶是第 p 大的距离）
        if (q.size() < p) {
            q.push({dist, (uint32_t)i});
        } else if (dist < q.top().first) {
            q.pop();
            q.push({dist, (uint32_t)i});
        }
    }
    
    // 提取 top-p 的索引
    std::vector<uint32_t> candidates;
    while (!q.empty()) {
        candidates.push_back(q.top().second);
        q.pop();
    }
    std::reverse(candidates.begin(), candidates.end());
    return candidates;
}
