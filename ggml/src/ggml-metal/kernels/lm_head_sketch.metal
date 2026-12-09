#include "common.h"
#include "dequantize.h"

// the lossy LM head (GGML_METAL_LM_HEAD_SKETCH), for one token:
//
//   build   - once per weight: each 256-element block of a row is turned by a randomized Hadamard transform and kept
//             as its 256 signs plus one scale (the sketch, 1 bit per weight)
//   prep    - the same transform on x, quantized to 4 bits and stored as 4 bit planes
//   score   - every row gets an estimate from popcounts of signs and planes, and a histogram of the estimates
//   cut     - the lowest histogram bin with at least topk rows at or above it
//   collect - the rows at or above the cut bin
//   refine  - the exact dot product for those rows
//
// the rows that are not refined keep their estimates

constant constexpr int LM_HEAD_SKETCH_BINS     = GGML_METAL_LM_HEAD_SKETCH_BINS;
constant constexpr int LM_HEAD_SKETCH_MAX_BLKS = GGML_METAL_LM_HEAD_SKETCH_MAX_BLKS;
constant constexpr int LM_HEAD_SKETCH_MAX_K    = GGML_METAL_LM_HEAD_SKETCH_MAX_K;
constant constexpr uint LM_HEAD_SKETCH_HDR     = GGML_METAL_LM_HEAD_SKETCH_HDR;

// at the start of the sketch
struct lm_head_sketch_hdr {
    atomic_uint max_row_bound; // float bits of the largest bound on |score| / |x| over the rows
};

// the scratch after dst
struct lm_head_sketch_scratch {
    uint32_t    x_planes[LM_HEAD_SKETCH_MAX_BLKS*32]; // per block: 4 bit planes of 8 words
    float       x_scale [LM_HEAD_SKETCH_MAX_BLKS];    // 2*step
    float       x_neg2a [LM_HEAD_SKETCH_MAX_BLKS];    // -2*amax
    float       x_cconst[LM_HEAD_SKETCH_MAX_BLKS];    // 256*amax - step*sum(q)
    float       hist_min;
    float       hist_inv_w;
    uint32_t    b_cut;
    atomic_uint k_count;
    atomic_uint hist[LM_HEAD_SKETCH_BINS];
    int32_t     topk_ids[LM_HEAD_SKETCH_MAX_K];
};

static_assert(sizeof(lm_head_sketch_scratch) <= GGML_METAL_LM_HEAD_SKETCH_SCRATCH, "GGML_METAL_LM_HEAD_SKETCH_SCRATCH is too small");

// the random sign of element k
inline float lm_head_sketch_sign(uint k) {
    uint h = (k + 1u)*0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

inline int lm_head_sketch_bin(float score, float hist_min, float hist_inv_w) {
    return clamp(int((score - hist_min)*hist_inv_w), 0, LM_HEAD_SKETCH_BINS - 1);
}

// the normalized 256-point Walsh-Hadamard transform of a block held by a simdgroup, 8 elements per lane
inline void lm_head_sketch_fwht256(thread float v[8], ushort tiisg) {
    // within the lane
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];

    float b0 = a0 + a2, b2 = a0 - a2;
    float b1 = a1 + a3, b3 = a1 - a3;
    float b4 = a4 + a6, b6 = a4 - a6;
    float b5 = a5 + a7, b7 = a5 - a7;

    v[0] = b0 + b4; v[4] = b0 - b4;
    v[1] = b1 + b5; v[5] = b1 - b5;
    v[2] = b2 + b6; v[6] = b2 - b6;
    v[3] = b3 + b7; v[7] = b3 - b7;

    // across the lanes
    for (ushort mask = 1; mask < 32; mask <<= 1) {
        const bool upper = (tiisg & mask) != 0;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            const float other = simd_shuffle_xor(v[j], mask);
            v[j] = upper ? (other - v[j]) : (v[j] + other);
        }
    }

    FOR_UNROLL (int j = 0; j < 8; ++j) {
        v[j] *= 0.0625f; // 1/sqrt(256)
    }
}

// 8 bits per lane -> 8 words, written by every 4th lane
inline void lm_head_sketch_pack(uint bits8, ushort tiisg, device uint32_t * dst) {
    const uint b0 = bits8;
    const uint b1 = simd_shuffle_xor(b0, 1);
    const uint b2 = simd_shuffle_xor(b0, 2);
    const uint b3 = simd_shuffle_xor(b1, 2);
    if ((tiisg & 3) == 0) {
        dst[tiisg >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// transform block b of a row (8 dequantized values per lane), store its signs and scale; returns the scale
inline float lm_head_sketch_store(thread float v[8], int b, ushort tiisg, device uint32_t * bits, device half * scale) {
    lm_head_sketch_fwht256(v, tiisg);

    float sum_abs = 0.0f;
    uint  bits8   = 0u;
    FOR_UNROLL (int j = 0; j < 8; ++j) {
        sum_abs += fabs(v[j]);
        bits8   |= (v[j] >= 0.0f ? 1u : 0u) << j;
    }

    // unbiased for Gaussian values: (pi/2) * mean(|w|)
    const float alpha = (1.5707963268f/256.0f)*simd_sum(sum_abs);
    if (tiisg == 0) {
        scale[b] = half(alpha);
    }

    lm_head_sketch_pack(bits8, tiisg, bits + b*8);

    return alpha;
}

// the bound on |score| / |x| of a row: 16 * |scales|, since a block of signs times its scale has norm 16 * alpha
inline void lm_head_sketch_bound(device char * sketch, float sum_alpha2, ushort tiisg) {
    if (tiisg == 0) {
        device lm_head_sketch_hdr * hdr = (device lm_head_sketch_hdr *) sketch;
        atomic_fetch_max_explicit(&hdr->max_row_bound, as_type<uint>(16.0f*sqrt(sum_alpha2)), memory_order_relaxed);
    }
}

// one row per simdgroup; the header must be zero before
kernel void kernel_lm_head_sketch_build_q6_K(
        constant ggml_metal_kargs_lm_head_sketch & args,
        device const char * src0,
        device       char * sketch,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int row = tgpig.x*4 + sgitg;
    if (row >= args.ne01) {
        return;
    }

    const int n_blks  = args.ne00/256;
    const int n_words = args.ne00/32;

    device uint32_t * bits  = (device uint32_t *) (sketch + LM_HEAD_SKETCH_HDR) + (uint64_t) row*n_words;
    device half     * scale = (device half     *) (sketch + args.scales_offs)   + (uint64_t) row*n_blks;

    device const block_q6_K * xb = (device const block_q6_K *) (src0 + (uint64_t) row*args.nb01);

    // lane tiisg holds elements 8*tiisg ... 8*tiisg + 7 of the block
    const uint half_blk = tiisg >> 4;
    const uint quad     = (tiisg >> 2) & 3u;
    const uint l0       = (tiisg & 3u) << 3;
    const uint is       = (tiisg & 3u) >> 1;

    const uint ql_off   = half_blk*64u + ((quad & 1u) ? 32u : 0u) + l0;
    const uint ql_shift = (quad & 2u) ? 4u : 0u;
    const uint qh_off   = half_blk*32u + l0;
    const uint qh_shift = quad*2u;
    const uint sc_idx   = half_blk*8u + is + quad*2u;

    float sum_alpha2 = 0.0f;

    for (int b = 0; b < n_blks; ++b) {
        const float d = float(xb[b].d)*float(xb[b].scales[sc_idx]);

        device const uint8_t * ql = xb[b].ql + ql_off;
        device const uint8_t * qh = xb[b].qh + qh_off;

        const uint k0 = b*256 + tiisg*8;

        float v[8];
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            const int q = int((ql[j] >> ql_shift) & 0xFu) | (int((qh[j] >> qh_shift) & 3u) << 4);
            v[j] = d*float(q - 32)*lm_head_sketch_sign(k0 + j);
        }

        const float alpha = lm_head_sketch_store(v, b, tiisg, bits, scale);
        sum_alpha2 += alpha*alpha;
    }

    lm_head_sketch_bound(sketch, sum_alpha2, tiisg);
}

kernel void kernel_lm_head_sketch_build_q8_0(
        constant ggml_metal_kargs_lm_head_sketch & args,
        device const char * src0,
        device       char * sketch,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int row = tgpig.x*4 + sgitg;
    if (row >= args.ne01) {
        return;
    }

    const int n_blks  = args.ne00/256;
    const int n_words = args.ne00/32;

    device uint32_t * bits  = (device uint32_t *) (sketch + LM_HEAD_SKETCH_HDR) + (uint64_t) row*n_words;
    device half     * scale = (device half     *) (sketch + args.scales_offs)   + (uint64_t) row*n_blks;

    device const block_q8_0 * xb = (device const block_q8_0 *) (src0 + (uint64_t) row*args.nb01);

    const uint sub = tiisg >> 2;
    const uint l0  = (tiisg & 3u) << 3;

    float sum_alpha2 = 0.0f;

    for (int b = 0; b < n_blks; ++b) {
        device const block_q8_0 & blk = xb[b*8 + sub];
        const float d = float(blk.d);

        const uint k0 = b*256 + tiisg*8;

        float v[8];
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            v[j] = d*float(blk.qs[l0 + j])*lm_head_sketch_sign(k0 + j);
        }

        const float alpha = lm_head_sketch_store(v, b, tiisg, bits, scale);
        sum_alpha2 += alpha*alpha;
    }

    lm_head_sketch_bound(sketch, sum_alpha2, tiisg);
}

// one threadgroup of 8 simdgroups: transform and quantize x, clear the histogram and the counter, set the histogram range
kernel void kernel_lm_head_sketch_prep(
        constant ggml_metal_kargs_lm_head_sketch & args,
        device const char * src1,
        device const char * sketch,
        device       char * extra,
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint tid = sgitg*32 + tiisg;

    device lm_head_sketch_scratch * sc = (device lm_head_sketch_scratch *) extra;

    for (uint i = tid; i < LM_HEAD_SKETCH_BINS; i += 256) {
        atomic_store_explicit(&sc->hist[i], 0u, memory_order_relaxed);
    }
    if (tid == 0) {
        atomic_store_explicit(&sc->k_count, 0u, memory_order_relaxed);
    }

    device const float * x = (device const float *) src1;

    const int n_blks = args.ne00/256;

    threadgroup float tg_norm2[LM_HEAD_SKETCH_MAX_BLKS];

    for (int b = sgitg; b < n_blks; b += 8) {
        const uint k0 = b*256 + tiisg*8;

        float v[8];
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            v[j] = x[k0 + j]*lm_head_sketch_sign(k0 + j);
        }

        lm_head_sketch_fwht256(v, tiisg);

        float sum2   = 0.0f;
        float amax_l = 0.0f;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            sum2  += v[j]*v[j];
            amax_l = max(amax_l, fabs(v[j]));
        }

        // 4-bit levels over [-amax, amax], with the outliers beyond 3.2 rms clipped
        const float blk_sum2 = simd_sum(sum2);
        const float rms      = sqrt(blk_sum2*(1.0f/256.0f));
        const float amax     = max(min(simd_max(amax_l), 3.2f*rms), 1e-8f);
        const float step     = 2.0f*amax/15.0f;
        const float inv_step = 15.0f/(2.0f*amax);

        uint bp0 = 0u, bp1 = 0u, bp2 = 0u, bp3 = 0u;
        int sum_q_l = 0;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            const float vc = clamp(v[j], -amax, amax);
            const int   q  = clamp(int(rint((vc + amax)*inv_step)), 0, 15);
            sum_q_l += q;
            bp0 |= uint((q >> 0) & 1) << j;
            bp1 |= uint((q >> 1) & 1) << j;
            bp2 |= uint((q >> 2) & 1) << j;
            bp3 |= uint((q >> 3) & 1) << j;
        }

        const int sum_q = simd_sum(sum_q_l);

        lm_head_sketch_pack(bp0, tiisg, &sc->x_planes[b*32 +  0]);
        lm_head_sketch_pack(bp1, tiisg, &sc->x_planes[b*32 +  8]);
        lm_head_sketch_pack(bp2, tiisg, &sc->x_planes[b*32 + 16]);
        lm_head_sketch_pack(bp3, tiisg, &sc->x_planes[b*32 + 24]);

        // with s = +-1 the signs of the row and x = step*q - amax: sum(s*x) = 2*step*sum(q, s=1) - 2*amax*count(s=1) - step*sum(q) + 256*amax
        if (tiisg == 0) {
            sc->x_scale [b] = 2.0f*step;
            sc->x_neg2a [b] = -2.0f*amax;
            sc->x_cconst[b] = 256.0f*amax - step*float(sum_q);
            tg_norm2[b] = blk_sum2;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float norm2 = 0.0f;
        for (int b = 0; b < n_blks; ++b) {
            norm2 += tg_norm2[b];
        }

        device const lm_head_sketch_hdr * hdr = (device const lm_head_sketch_hdr *) sketch;

        const float max_bound = max(as_type<float>(atomic_load_explicit(&hdr->max_row_bound, memory_order_relaxed)), 1e-4f);
        const float half_rng  = max(1.15f*max_bound*sqrt(norm2), 1e-3f);

        sc->hist_min   = -half_rng;
        sc->hist_inv_w = float(LM_HEAD_SKETCH_BINS)/(2.0f*half_rng);
    }
}

// the estimate of block b for the signs w2 of a row (two words per lane, 4 lanes per block)
inline float lm_head_sketch_dot(uint2 w2, uint2 xp0, uint2 xp1, uint2 xp2, uint2 xp3, float xs, float xn, float xc) {
    const uint c0 = popcount(w2.x & xp0.x) + popcount(w2.y & xp0.y);
    const uint c1 = popcount(w2.x & xp1.x) + popcount(w2.y & xp1.y);
    const uint c2 = popcount(w2.x & xp2.x) + popcount(w2.y & xp2.y);
    const uint c3 = popcount(w2.x & xp3.x) + popcount(w2.y & xp3.y);
    const uint ps = popcount(w2.x) + popcount(w2.y);
    const uint ws = c0 + (c1 << 1) + (c2 << 2) + (c3 << 3);

    return fma(xs, float(ws), fma(xn, float(ps), xc));
}

// 8 simdgroups per threadgroup, each threadgroup scores a contiguous slice of the rows into dst and adds to the histogram
kernel void kernel_lm_head_sketch_score(
        constant ggml_metal_kargs_lm_head_sketch & args,
        device const char * sketch,
        device       char * extra,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint3  ntg[[threadgroups_per_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint tid = sgitg*32 + tiisg;

    device lm_head_sketch_scratch * sc = (device lm_head_sketch_scratch *) extra;

    threadgroup atomic_uint tg_hist[LM_HEAD_SKETCH_BINS];
    for (uint i = tid; i < LM_HEAD_SKETCH_BINS; i += 256) {
        atomic_store_explicit(&tg_hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_blks = args.ne00/256;
    const int ne01   = args.ne01;

    device const uint2 * sb    = (device const uint2 *) (sketch + LM_HEAD_SKETCH_HDR);
    device const half  * scale = (device const half  *) (sketch + args.scales_offs);
    device const uint2 * xp    = (device const uint2 *) sc->x_planes;
    device       float * out   = (device       float *) dst;

    const float hist_min   = sc->hist_min;
    const float hist_inv_w = sc->hist_inv_w;

    const int rows_per_tg = ((ne01 + ntg.x - 1)/ntg.x + 7) & ~7;
    const int v_beg       = tgpig.x*rows_per_tg;
    const int v_end       = min(v_beg + rows_per_tg, ne01);

    const uint p = tiisg & 3u;

    if (n_blks == 8) {
        // 2048 elements: each lane keeps the planes of its block, two rows per iteration
        const uint b = tiisg >> 2;

        const uint2 xp0 = xp[b*16 +  0 + p];
        const uint2 xp1 = xp[b*16 +  4 + p];
        const uint2 xp2 = xp[b*16 +  8 + p];
        const uint2 xp3 = xp[b*16 + 12 + p];

        const float xs = sc->x_scale[b];
        const float xn = sc->x_neg2a[b];
        const float xc = p == 0 ? sc->x_cconst[b] : 0.0f;

        int v = v_beg + sgitg;
        for (; v + 8 < v_end; v += 16) {
            const float score_a = simd_sum(float(scale[(uint64_t)  v     *8 + b])*lm_head_sketch_dot(sb[(uint64_t)  v     *32 + tiisg], xp0, xp1, xp2, xp3, xs, xn, xc));
            const float score_b = simd_sum(float(scale[(uint64_t) (v + 8)*8 + b])*lm_head_sketch_dot(sb[(uint64_t) (v + 8)*32 + tiisg], xp0, xp1, xp2, xp3, xs, xn, xc));

            if (tiisg == 0) {
                out[v]     = score_a;
                out[v + 8] = score_b;
                atomic_fetch_add_explicit(&tg_hist[lm_head_sketch_bin(score_a, hist_min, hist_inv_w)], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg_hist[lm_head_sketch_bin(score_b, hist_min, hist_inv_w)], 1u, memory_order_relaxed);
            }
        }
        for (; v < v_end; v += 8) {
            const float score = simd_sum(float(scale[(uint64_t) v*8 + b])*lm_head_sketch_dot(sb[(uint64_t) v*32 + tiisg], xp0, xp1, xp2, xp3, xs, xn, xc));

            if (tiisg == 0) {
                out[v] = score;
                atomic_fetch_add_explicit(&tg_hist[lm_head_sketch_bin(score, hist_min, hist_inv_w)], 1u, memory_order_relaxed);
            }
        }
    } else {
        const uint n_u2 = args.ne00/64;

        for (int v = v_beg + sgitg; v < v_end; v += 8) {
            float acc = 0.0f;
            for (int b0 = 0; b0 < n_blks; b0 += 8) {
                const int b = b0 + (tiisg >> 2);
                if (b < n_blks) {
                    const float xc = p == 0 ? sc->x_cconst[b] : 0.0f;
                    acc += float(scale[(uint64_t) v*n_blks + b])*lm_head_sketch_dot(sb[(uint64_t) v*n_u2 + b*4 + p],
                            xp[b*16 + 0 + p], xp[b*16 + 4 + p], xp[b*16 + 8 + p], xp[b*16 + 12 + p], sc->x_scale[b], sc->x_neg2a[b], xc);
                }
            }

            const float score = simd_sum(acc);
            if (tiisg == 0) {
                out[v] = score;
                atomic_fetch_add_explicit(&tg_hist[lm_head_sketch_bin(score, hist_min, hist_inv_w)], 1u, memory_order_relaxed);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < LM_HEAD_SKETCH_BINS; i += 256) {
        const uint cnt = atomic_load_explicit(&tg_hist[i], memory_order_relaxed);
        if (cnt > 0u) {
            atomic_fetch_add_explicit(&sc->hist[i], cnt, memory_order_relaxed);
        }
    }
}

// one threadgroup of 256 threads, 4 bins per thread: a suffix scan of the histogram finds the cut bin
kernel void kernel_lm_head_sketch_cut(
        constant ggml_metal_kargs_lm_head_sketch & args,
        device char * extra,
        ushort tid[[thread_index_in_threadgroup]]) {
    device lm_head_sketch_scratch * sc = (device lm_head_sketch_scratch *) extra;

    threadgroup uint tg_suf[LM_HEAD_SKETCH_BINS];
    threadgroup uint tg_blk[256];

    const uint base = tid*4;

    uint local[4];
    uint s = 0u;
    for (int j = 3; j >= 0; --j) {
        s += atomic_load_explicit(&sc->hist[base + j], memory_order_relaxed);
        local[j] = s;
    }
    tg_blk[tid] = s;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // inclusive suffix scan of the 256 sums
    for (uint step = 1; step < 256; step <<= 1) {
        const uint add = tid + step < 256 ? tg_blk[tid + step] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_blk[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint after = tid < 255 ? tg_blk[tid + 1] : 0u;
    FOR_UNROLL (int j = 0; j < 4; ++j) {
        tg_suf[base + j] = after + local[j];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint topk  = args.topk;
    const uint k_max = args.k_max;

    // the suffix counts do not grow with the bin, so exactly one bin is the cut
    for (uint j = 0; j < 4; ++j) {
        const uint b        = base + j;
        const uint suf_cur  = tg_suf[b];
        const uint suf_next = b + 1 < LM_HEAD_SKETCH_BINS ? tg_suf[b + 1] : 0u;

        if ((suf_cur >= topk && suf_next < topk) || (b == 0 && suf_cur < topk)) {
            // when the cut bin would overflow k_max, take the bins above it if there are any
            sc->b_cut = suf_cur > k_max && suf_next > 0u ? b + 1 : b;
        }
    }
}

// one thread per row: the rows at or above the cut bin, at most k_max of them
kernel void kernel_lm_head_sketch_collect(
        constant ggml_metal_kargs_lm_head_sketch & args,
        device const char * dst,
        device       char * extra,
        uint gid[[thread_position_in_grid]]) {
    const int v = gid;
    if (v >= args.ne01) {
        return;
    }

    device lm_head_sketch_scratch * sc = (device lm_head_sketch_scratch *) extra;

    const float score = ((device const float *) dst)[v];

    if (uint(lm_head_sketch_bin(score, sc->hist_min, sc->hist_inv_w)) >= sc->b_cut) {
        const uint pos = atomic_fetch_add_explicit(&sc->k_count, 1u, memory_order_relaxed);
        if (pos < uint(args.k_max)) {
            sc->topk_ids[pos] = v;
        }
    }
}

// one collected row per simdgroup, 4 simdgroups per threadgroup
kernel void kernel_lm_head_sketch_refine_q6_K(
        constant ggml_metal_kargs_lm_head_sketch & args,
        device const char * src0,
        device const char * src1,
        device       char * extra,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    device lm_head_sketch_scratch * sc = (device lm_head_sketch_scratch *) extra;

    const uint k_sel = min(atomic_load_explicit(&sc->k_count, memory_order_relaxed), uint(args.k_max));
    const uint idx   = tgpig.x*4 + sgitg;
    if (idx >= k_sel) {
        return;
    }

    const int row = sc->topk_ids[idx];
    const int nb  = args.ne00/QK_K;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    device const block_q6_K * x  = (device const block_q6_K *) (src0 + (uint64_t) row*args.nb01);
    device const float      * yy = (device const float      *) src1;

    // the lane layout of kernel_mul_mv_q6_K_f32
    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    float sumf = 0.0f;
    float yl[16];

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * qs = x[i].scales + is;

        device const float * y = yy + i*QK_K + y_offset;

        FOR_UNROLL (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        float4 sums = { 0.0f, 0.0f, 0.0f, 0.0f };
        FOR_UNROLL (short l = 0; l < 4; ++l) {
            sums[0] += yl[4*l + 0]*((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
            sums[1] += yl[4*l + 1]*((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
            sums[2] += yl[4*l + 2]*((int8_t)((q1[l] >> 4)  | ((qh[l] & kmask3) << 0)) - 32);
            sums[3] += yl[4*l + 3]*((int8_t)((q2[l] >> 4)  | ((qh[l] & kmask4) >> 2)) - 32);
        }

        sumf += float(x[i].d)*(sums[0]*qs[0] + sums[1]*qs[2] + sums[2]*qs[4] + sums[3]*qs[6]);
    }

    const float sum_all = simd_sum(sumf);
    if (tiisg == 0) {
        ((device float *) dst)[row] = sum_all;
    }
}

kernel void kernel_lm_head_sketch_refine_q8_0(
        constant ggml_metal_kargs_lm_head_sketch & args,
        device const char * src0,
        device const char * src1,
        device       char * extra,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    device lm_head_sketch_scratch * sc = (device lm_head_sketch_scratch *) extra;

    const uint k_sel = min(atomic_load_explicit(&sc->k_count, memory_order_relaxed), uint(args.k_max));
    const uint idx   = tgpig.x*4 + sgitg;
    if (idx >= k_sel) {
        return;
    }

    const int row = sc->topk_ids[idx];
    const int nb  = args.ne00/QK8_0;

    device const block_q8_0 * x  = (device const block_q8_0 *) (src0 + (uint64_t) row*args.nb01);
    device const float      * yy = (device const float      *) src1;

    float sumf = 0.0f;
    for (int i = tiisg; i < nb; i += 32) {
        device const int8_t * qs = x[i].qs;
        device const float  * y  = yy + i*QK8_0;

        float acc = 0.0f;
        FOR_UNROLL (int j = 0; j < QK8_0; ++j) {
            acc += float(qs[j])*y[j];
        }
        sumf += float(x[i].d)*acc;
    }

    const float sum_all = simd_sum(sumf);
    if (tiisg == 0) {
        ((device float *) dst)[row] = sum_all;
    }
}
