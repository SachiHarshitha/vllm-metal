// SPDX-License-Identifier: Apache-2.0
// Matches vLLM MRv2's FP32 Murmur3 Gumbel-max stream (seed, position, token).
// https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/sample/gumbel.py#L74-L206
// Keyed rows draw vLLM's text watermark (Philox4x32-10, philox4x32-10-v1).
// https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/sample/watermark.py#L509-L783
#include <metal_stdlib>
using namespace metal;

inline uint rotate32(uint x, uint n) { return (x << n) | (x >> (32 - n)); }
inline uint mix32(uint h, uint k) {
    k = rotate32(k * 0xCC9E2D51u, 15) * 0x1B873593u;
    return rotate32(h ^ k, 13) * 5u + 0xE6546B64u;
}
inline float uniform32(long seed, long position, uint token) {
    uint h = mix32(0, uint(seed));
    h = mix32(h, uint(ulong(seed) >> 32));
    h = mix32(h, uint(position));
    h = mix32(h, token) ^ 16u;
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h ^= h >> 16;
    return float(h >> 16) * 1.52587890625e-05f
         + (float(h & 0xFFFF) + 0.5f) * 2.3283064365386963e-10f;
}
inline float log1p_neg(float u) {
    float p = 1.0f / 8;
    for (int i = 7; i >= 1; --i) p = 1.0f / i + u * p;
    return u < 0.25f ? -u * p : log(max(1.0f - u, 5.960464477539063e-08f));
}

inline uint4 philox4x32_10(uint4 c, uint2 k) {
    for (int round = 0; round < 10; ++round) {
        uint high_0 = mulhi(0xD2511F53u, c.x), low_0 = 0xD2511F53u * c.x;
        uint high_1 = mulhi(0xCD9E8D57u, c.z), low_1 = 0xCD9E8D57u * c.z;
        c = uint4(high_1 ^ c.y ^ k.x, low_1, high_0 ^ c.w ^ k.y, low_0);
        k += uint2(0x9E3779B9u, 0xBB67AE85u);
    }
    return c;
}
// Absorbs the context four tokens per round; padding words are ~0 - lane.
inline uint4 philox_context_state(const device int* context, long width, uint2 key) {
    uint4 state = uint4(0x574D4358u, uint(width), 0u, 0u);
    for (long offset = 0; offset < width; offset += 4) {
        uint4 words;
        for (int lane = 0; lane < 4; ++lane)
            words[lane] = offset + lane < width ? uint(context[offset + lane]) : ~uint(lane);
        state = philox4x32_10(state ^ words, uint2(key.x ^ uint(offset), key.y));
    }
    return state;
}
// ((word >> 8) + 1) / (2^24 + 1), rounded to float32 as vLLM's Triton kernel.
inline float philox_uniform(uint word) {
    float scaled = float((word >> 8) + 1u) * 0x1p-24f;
    return as_type<float>(as_type<uint>(scaled) - 1u);
}

#define GUMBEL_SAMPLE_ARGS(T) \
    const device T* logits [[buffer(0)]], \
    const device long* mapping [[buffer(1)]], \
    const device long* seeds [[buffer(2)]], \
    const device long* positions [[buffer(3)]], \
    const device float* temperatures [[buffer(4)]], \
    device long* argmax [[buffer(5)]], \
    device float* maximum [[buffer(6)]], \
    constant long* logits_layout [[buffer(7)]], \
    constant long& block_size [[buffer(8)]], \
    constant long& blocks [[buffer(9)]], \
    constant long& apply_temperature [[buffer(10)]], \
    const device uint* token_ids [[buffer(11)]], \
    constant long& indexed [[buffer(12)]], \
    constant long& context_width [[buffer(13)]], \
    constant long* watermark_key [[buffer(14)]], \
    const device int* contexts [[buffer(15)]], \
    const device bool* keyed [[buffer(16)]], \
    uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_group [[simdgroup_index_in_threadgroup]]

// Rows with keyed[row] set (when context_width > 0) replace the seed/position
// noise with the watermark key and the row's context; the seed is unused.
template <typename T>
kernel void gumbel_sample(GUMBEL_SAMPLE_ARGS(T)) {
    long slot = mapping[group.y];
    float temp = slot < 0 ? 0.0f : temperatures[slot];
    long seed = slot < 0 ? 0 : seeds[slot];
    long position = positions[group.y];
    // Read padded or broadcast logits directly, without packing the rows.
    const long vocab = logits_layout[0];
    const device T* row = logits + long(group.y) * logits_layout[1];
    const long start = long(group.x) * block_size;
    const long end = min(vocab, start + block_size);
    float best = -INFINITY;
    uint index = UINT_MAX;
    threadgroup uint4 context_state;
    if (context_width > 0 && keyed[group.y]) {
        uint2 key = uint2(watermark_key[0], watermark_key[1]);
        if (tid == 0)
            context_state = philox_context_state(
                contexts + long(group.y) * context_width, context_width, key);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint4 state = context_state;
        key = uint2(key.x ^ state.w, key.y ^ 0x574D544Bu);
        // One Philox call yields the words of four consecutive token IDs.
        uint word_group = UINT_MAX;
        uint4 words = 0;
        for (long first = start + 4 * tid; first < end; first += 1024) {
            for (long col = first; col < min(first + 4, end); ++col) {
                float value = float(row[col * logits_layout[2]]);
                uint token = indexed ? token_ids[long(group.y) * vocab + col] : uint(col);
                if (token >> 2 != word_group) {
                    word_group = token >> 2;
                    words = philox4x32_10(uint4(word_group, state.xyz), key);
                }
                if (value != -INFINITY) {
                    // precise:: keeps the keyed draw IEEE-rounded whatever the fast-math
                    // setting, matching the float32 CPU reference the tests compare against.
                    if (apply_temperature && temp != 0.0f && temp != 1.0f)
                        value = precise::divide(value, temp);
                    value -= precise::log(-precise::log(philox_uniform(words[token & 3])));
                }
                if (isnan(value)) value = -INFINITY;
                if (value > best || (value == best && token < index)) {
                    best = value;
                    index = token;
                }
            }
        }
    } else {
        for (long col = start + tid; col < end; col += 256) {
            float value = float(row[col * logits_layout[2]]);
            uint token = indexed ? token_ids[long(group.y) * vocab + col] : uint(col);
            if (temp != 0.0f && value != -INFINITY) {
                if (apply_temperature && temp != 1.0f) value /= temp;
                value -= log(-log1p_neg(uniform32(seed, position, token)));
            }
            // Mask NaNs so an all-invalid row still selects its lowest candidate ID.
            if (isnan(value)) value = -INFINITY;
            if (value > best || (value == best && token < index)) {
                best = value;
                index = token;
            }
        }
    }
    threadgroup float maxima[8];
    threadgroup uint indices[8];
    float simd_best = simd_max(best);
    uint simd_index = simd_min(best == simd_best ? index : UINT_MAX);
    if (lane == 0) {
        maxima[simd_group] = simd_best;
        indices[simd_group] = simd_index;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        best = lane < 8 ? maxima[lane] : -INFINITY;
        index = lane < 8 ? indices[lane] : UINT_MAX;
        simd_best = simd_max(best);
        simd_index = simd_min(best == simd_best ? index : UINT_MAX);
        if (lane == 0) {
            long out = long(group.y) * blocks + group.x;
            maximum[out] = simd_best;
            argmax[out] = long(simd_index);
        }
    }
}

template [[host_name("gumbel_sample_half")]] kernel void gumbel_sample<half>(GUMBEL_SAMPLE_ARGS(half));
template [[host_name("gumbel_sample_bfloat16_t")]] kernel void gumbel_sample<bfloat>(GUMBEL_SAMPLE_ARGS(bfloat));
template [[host_name("gumbel_sample_float")]] kernel void gumbel_sample<float>(GUMBEL_SAMPLE_ARGS(float));
#undef GUMBEL_SAMPLE_ARGS
