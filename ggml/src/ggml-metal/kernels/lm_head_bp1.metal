#include "common.h"
#include "dequantize.h"

// Bit-planar Hadamard progressive LM head (1-bit Blk256 RHT sketch + exact Top-K refinement)

constant constexpr int LM_HEAD_BP1_HIST_BINS = 1024;
constant constexpr int LM_HEAD_BP1_MAX_BLKS  = 64;
constant constexpr int LM_HEAD_BP1_MAX_TOPK  = 5120;
constant constexpr uint LM_HEAD_BP1_HDR_BYTES = 256;

struct lm_head_bp1_hdr {
    atomic_uint max_row_bound_u;
};

struct lm_head_bp1_scratch {
    uint32_t x_planes[LM_HEAD_BP1_MAX_BLKS * 32]; // 4 bit-planes x 8 words per 256-elem block
    float    x_scale [LM_HEAD_BP1_MAX_BLKS];      // 2 * step_b
    float    x_neg2a [LM_HEAD_BP1_MAX_BLKS];      // -2 * amax_b
    float    x_cconst[LM_HEAD_BP1_MAX_BLKS];      // amax_b * 256 - step_b * sum_q_b
    float    hist_min;
    float    hist_inv_w;
    uint32_t b_cut;
    atomic_uint k_count;
    atomic_uint hist[LM_HEAD_BP1_HIST_BINS];
    int32_t  topk_ids[LM_HEAD_BP1_MAX_TOPK];
};

inline float lm_head_rht_sign(uint k) {
    uint h = (k + 1u) * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

inline int lm_head_score_to_bin(float score, float hist_min, float hist_inv_w) {
    int bin = int((score - hist_min) * hist_inv_w);
    return clamp(bin, 0, LM_HEAD_BP1_HIST_BINS - 1);
}

// In-register 256-point normalized FWHT across 32 simdgroup lanes (8 elements per lane)
inline void lm_head_fwht256_simd(thread float v[8], ushort tiisg) {
    // local 8-point FWHT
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

    // 32-lane butterfly across simdgroup
    for (ushort mask = 1; mask < 32; mask <<= 1) {
        const bool upper = (tiisg & mask) != 0;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            float other = simd_shuffle_xor(v[j], mask);
            v[j] = upper ? (other - v[j]) : (v[j] + other);
        }
    }

    FOR_UNROLL (int j = 0; j < 8; ++j) {
        v[j] *= 0.0625f; // 1 / sqrt(256)
    }
}

inline void lm_head_pack_bits8_to_word(uint bits8, ushort tiisg, device uint32_t * dst_words) {
    uint b0 = bits8;
    uint b1 = simd_shuffle_xor(b0, 1);
    uint b2 = simd_shuffle_xor(b0, 2);
    uint b3 = simd_shuffle_xor(b1, 2);
    if ((tiisg & 3) == 0) {
        dst_words[tiisg >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// One-time GPU build of 1-bit Blk256 RHT sketch for Q6_K weights
[[host_name("kernel_lm_head_bp1_build_q6_K")]]
kernel void kernel_lm_head_bp1_build_q6_K(
        constant ggml_metal_kargs_lm_head_bp1 & args,
        device const char * src0,
        device       char * sketch,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int row = int(tgpig.x) * 4 + int(sgitg);
    if (row >= args.ne01) {
        return;
    }

    const int n_blks  = args.ne00 / 256;
    const int n_words = args.ne00 / 32;

    device lm_head_bp1_hdr * hdr   = (device lm_head_bp1_hdr *) sketch;
    device uint32_t        * sbits = (device uint32_t *) (sketch + LM_HEAD_BP1_HDR_BYTES);
    device half            * sc_h  = (device half     *) (sketch + args.scales_offs);

    device const block_q6_K * xb = (device const block_q6_K *) (src0 + (uint64_t) row * args.nb01);

    const uint half_blk = tiisg >> 4;
    const uint quad     = (tiisg >> 2) & 3u;
    const uint l0       = (tiisg & 3u) << 3;
    const uint is       = (tiisg & 3u) >> 1;

    const uint ql_off   = half_blk * 64u + ((quad & 1u) ? 32u : 0u) + l0;
    const uint ql_shift = (quad & 2u) ? 4u : 0u;
    const uint qh_off   = half_blk * 32u + l0;
    const uint qh_shift = quad * 2u;
    const uint sc_idx   = half_blk * 8u + is + quad * 2u;

    float row_s2 = 0.0f;

    for (int b = 0; b < n_blks; ++b) {
        const float dsc = float(xb[b].d) * float(xb[b].scales[sc_idx]);
        device const uint8_t * ql = xb[b].ql + ql_off;
        device const uint8_t * qh = xb[b].qh + qh_off;

        float v[8];
        const uint k_base = uint(b * 256) + uint(tiisg) * 8u;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            int q = int((ql[j] >> ql_shift) & 0xFu) | (int((qh[j] >> qh_shift) & 3u) << 4);
            v[j] = dsc * float(q - 32) * lm_head_rht_sign(k_base + uint(j));
        }

        lm_head_fwht256_simd(v, tiisg);

        float sum_abs = 0.0f;
        uint bits8 = 0u;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            sum_abs += fabs(v[j]);
            if (v[j] >= 0.0f) {
                bits8 |= (1u << j);
            }
        }

        const float tot_abs = simd_sum(sum_abs);
        // unbiased 1-bit Gaussian scale: (pi / 2) * mean(|w_rot|)
        const float alpha = (1.5707963268f / 256.0f) * tot_abs;
        if (tiisg == 0) {
            sc_h[(uint64_t) row * n_blks + b] = half(alpha);
            row_s2 += alpha * alpha;
        }

        lm_head_pack_bits8_to_word(bits8, tiisg, sbits + (uint64_t) row * n_words + b * 8);
    }

    if (tiisg == 0) {
        const float row_bound = 16.0f * sqrt(row_s2);
        atomic_fetch_max_explicit(&hdr->max_row_bound_u, as_type<uint>(row_bound), memory_order_relaxed);
    }
}

// One-time GPU build of 1-bit Blk256 RHT sketch for Q8_0 weights
[[host_name("kernel_lm_head_bp1_build_q8_0")]]
kernel void kernel_lm_head_bp1_build_q8_0(
        constant ggml_metal_kargs_lm_head_bp1 & args,
        device const char * src0,
        device       char * sketch,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int row = int(tgpig.x) * 4 + int(sgitg);
    if (row >= args.ne01) {
        return;
    }

    const int n_blks  = args.ne00 / 256;
    const int n_words = args.ne00 / 32;

    device lm_head_bp1_hdr * hdr   = (device lm_head_bp1_hdr *) sketch;
    device uint32_t        * sbits = (device uint32_t *) (sketch + LM_HEAD_BP1_HDR_BYTES);
    device half            * sc_h  = (device half     *) (sketch + args.scales_offs);

    device const block_q8_0 * xb = (device const block_q8_0 *) (src0 + (uint64_t) row * args.nb01);

    const uint sub = tiisg >> 2;
    const uint l0  = (tiisg & 3u) << 3;

    float row_s2 = 0.0f;

    for (int b = 0; b < n_blks; ++b) {
        device const block_q8_0 & blk = xb[b * 8 + sub];
        const float d = float(blk.d);

        float v[8];
        const uint k_base = uint(b * 256) + uint(tiisg) * 8u;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            v[j] = d * float(blk.qs[l0 + j]) * lm_head_rht_sign(k_base + uint(j));
        }

        lm_head_fwht256_simd(v, tiisg);

        float sum_abs = 0.0f;
        uint bits8 = 0u;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            sum_abs += fabs(v[j]);
            if (v[j] >= 0.0f) {
                bits8 |= (1u << j);
            }
        }

        const float tot_abs = simd_sum(sum_abs);
        const float alpha = (1.5707963268f / 256.0f) * tot_abs;
        if (tiisg == 0) {
            sc_h[(uint64_t) row * n_blks + b] = half(alpha);
            row_s2 += alpha * alpha;
        }

        lm_head_pack_bits8_to_word(bits8, tiisg, sbits + (uint64_t) row * n_words + b * 8);
    }

    if (tiisg == 0) {
        const float row_bound = 16.0f * sqrt(row_s2);
        atomic_fetch_max_explicit(&hdr->max_row_bound_u, as_type<uint>(row_bound), memory_order_relaxed);
    }
}

// Stage 0: rotate x with Blk256 RHT, pack 4 bit-planes, zero histogram and counter
[[host_name("kernel_lm_head_bp1_prep_x")]]
kernel void kernel_lm_head_bp1_prep_x(
        constant ggml_metal_kargs_lm_head_bp1 & args,
        device const char * src1,
        device       char * sketch,
        device       char * extra,
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint tid = uint(sgitg) * 32u + uint(tiisg);
    device lm_head_bp1_scratch * sc = (device lm_head_bp1_scratch *) extra;

    // 256 threads zero 2048 histogram bins (8 each)
    for (uint i = tid; i < LM_HEAD_BP1_HIST_BINS; i += 256u) {
        atomic_store_explicit(&sc->hist[i], 0u, memory_order_relaxed);
    }
    if (tid == 0) {
        atomic_store_explicit(&sc->k_count, 0u, memory_order_relaxed);
    }

    device const float * x = (device const float *) src1;
    const int n_blks = args.ne00 / 256;

    threadgroup float tg_norm2[LM_HEAD_BP1_MAX_BLKS];

    for (int b = int(sgitg); b < n_blks; b += 8) {
        float v[8];
        const uint k_base = uint(b * 256) + uint(tiisg) * 8u;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            v[j] = x[k_base + uint(j)] * lm_head_rht_sign(k_base + uint(j));
        }

        lm_head_fwht256_simd(v, tiisg);

        float sum2 = 0.0f;
        float amax_l = 0.0f;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            sum2 += v[j] * v[j];
            amax_l = max(amax_l, fabs(v[j]));
        }

        const float blk_sum2 = simd_sum(sum2);
        const float rms      = sqrt(blk_sum2 * (1.0f / 256.0f));
        const float amax_raw = simd_max(amax_l);
        const float amax     = max(min(amax_raw, 3.2f * rms), 1e-8f);
        const float step     = (2.0f * amax) * (1.0f / 15.0f);
        const float inv_step = 15.0f / (2.0f * amax);

        uint bp0 = 0u, bp1 = 0u, bp2 = 0u, bp3 = 0u;
        int sum_q_l = 0;
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            float vc = clamp(v[j], -amax, amax);
            int q = clamp(int(rint((vc + amax) * inv_step)), 0, 15);
            sum_q_l += q;
            if (q & 1) bp0 |= (1u << j);
            if (q & 2) bp1 |= (1u << j);
            if (q & 4) bp2 |= (1u << j);
            if (q & 8) bp3 |= (1u << j);
        }

        const int sum_q = simd_sum(sum_q_l);

        lm_head_pack_bits8_to_word(bp0, tiisg, &sc->x_planes[b * 32 +  0]);
        lm_head_pack_bits8_to_word(bp1, tiisg, &sc->x_planes[b * 32 +  8]);
        lm_head_pack_bits8_to_word(bp2, tiisg, &sc->x_planes[b * 32 + 16]);
        lm_head_pack_bits8_to_word(bp3, tiisg, &sc->x_planes[b * 32 + 24]);

        if (tiisg == 0) {
            sc->x_scale [b] = 2.0f * step;
            sc->x_neg2a [b] = -2.0f * amax;
            sc->x_cconst[b] = amax * 256.0f - step * float(sum_q);
            tg_norm2[b] = blk_sum2;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tot_norm2 = 0.0f;
        for (int b = 0; b < n_blks; ++b) {
            tot_norm2 += tg_norm2[b];
        }
        const float x_norm = sqrt(tot_norm2);
        device lm_head_bp1_hdr * hdr = (device lm_head_bp1_hdr *) sketch;
        const float max_bound = max(as_type<float>(atomic_load_explicit(&hdr->max_row_bound_u, memory_order_relaxed)), 1e-4f);
        const float half_rng  = max(max_bound * x_norm * 1.15f, 1e-3f);
        sc->hist_min   = -half_rng;
        sc->hist_inv_w = float(LM_HEAD_BP1_HIST_BINS) / (2.0f * half_rng);
    }
}

    // Stage 1: score all vocab rows with 1-bit x 4-bit popcount and build histogram
[[host_name("kernel_lm_head_bp1_score")]]
kernel void kernel_lm_head_bp1_score(
        constant ggml_metal_kargs_lm_head_bp1 & args,
        device const char * sketch,
        device       char * extra,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint3  ntg[[threadgroups_per_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint tid = uint(sgitg) * 32u + uint(tiisg);
    device lm_head_bp1_scratch * sc = (device lm_head_bp1_scratch *) extra;

    // 4 KiB threadgroup histogram shared by 8 simdgroups (256 threads) for full GPU occupancy
    threadgroup atomic_uint tg_hist[LM_HEAD_BP1_HIST_BINS];
    for (uint i = tid; i < LM_HEAD_BP1_HIST_BINS; i += 256u) {
        atomic_store_explicit(&tg_hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_blks  = args.ne00 / 256;
    const int n_words = args.ne00 / 32;
    const int ne01    = args.ne01;

    device const uint2 * sb_u2 = (device const uint2 *) (sketch + LM_HEAD_BP1_HDR_BYTES);
    device const half  * sc_h  = (device const half  *) (sketch + args.scales_offs);
    device float       * out   = (device float       *) dst;

    const float hist_min   = sc->hist_min;
    const float hist_inv_w = sc->hist_inv_w;

    // contiguous row slice per threadgroup keeps S_bits and S_scales cache-line sequential
    const int rows_per_tg = ((ne01 + int(ntg.x) - 1) / int(ntg.x) + 7) & ~7;
    const int v_beg       = int(tgpig.x) * rows_per_tg;
    const int v_end       = min(v_beg + rows_per_tg, ne01);

    if (n_blks == 8) {
        const uint b = tiisg >> 2;
        const uint p = tiisg & 3u;
        device const uint2 * xp_u2 = (device const uint2 *) sc->x_planes;

        const uint2 xp0 = xp_u2[b * 16u +  0u + p];
        const uint2 xp1 = xp_u2[b * 16u +  4u + p];
        const uint2 xp2 = xp_u2[b * 16u +  8u + p];
        const uint2 xp3 = xp_u2[b * 16u + 12u + p];

        const float xs = sc->x_scale[b];
        const float xn = sc->x_neg2a[b];
        const float xc = (p == 0u) ? sc->x_cconst[b] : 0.0f;

        int v = v_beg + int(sgitg);
        for (; v + 8 < v_end; v += 16) {
            const uint2 w2_a = sb_u2[(uint64_t) v * 32u + tiisg];
            const uint2 w2_b = sb_u2[(uint64_t) (v + 8) * 32u + tiisg];
            const float sb_a = float(sc_h[(uint64_t) v * 8u + b]);
            const float sb_b = float(sc_h[(uint64_t) (v + 8) * 8u + b]);

            const uint c0_a = popcount(w2_a.x & xp0.x) + popcount(w2_a.y & xp0.y);
            const uint c1_a = popcount(w2_a.x & xp1.x) + popcount(w2_a.y & xp1.y);
            const uint c2_a = popcount(w2_a.x & xp2.x) + popcount(w2_a.y & xp2.y);
            const uint c3_a = popcount(w2_a.x & xp3.x) + popcount(w2_a.y & xp3.y);
            const uint ps_a = popcount(w2_a.x) + popcount(w2_a.y);
            const uint ws_a = c0_a + (c1_a << 1) + (c2_a << 2) + (c3_a << 3);

            const uint c0_b = popcount(w2_b.x & xp0.x) + popcount(w2_b.y & xp0.y);
            const uint c1_b = popcount(w2_b.x & xp1.x) + popcount(w2_b.y & xp1.y);
            const uint c2_b = popcount(w2_b.x & xp2.x) + popcount(w2_b.y & xp2.y);
            const uint c3_b = popcount(w2_b.x & xp3.x) + popcount(w2_b.y & xp3.y);
            const uint ps_b = popcount(w2_b.x) + popcount(w2_b.y);
            const uint ws_b = c0_b + (c1_b << 1) + (c2_b << 2) + (c3_b << 3);

            const float score_a = simd_sum(sb_a * fma(xs, float(ws_a), fma(xn, float(ps_a), xc)));
            const float score_b = simd_sum(sb_b * fma(xs, float(ws_b), fma(xn, float(ps_b), xc)));

            if (tiisg == 0) {
                out[v]     = score_a;
                out[v + 8] = score_b;
                atomic_fetch_add_explicit(&tg_hist[lm_head_score_to_bin(score_a, hist_min, hist_inv_w)], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg_hist[lm_head_score_to_bin(score_b, hist_min, hist_inv_w)], 1u, memory_order_relaxed);
            }
        }
        for (; v < v_end; v += 8) {
            const uint2 w2 = sb_u2[(uint64_t) v * 32u + tiisg];
            const uint c0  = popcount(w2.x & xp0.x) + popcount(w2.y & xp0.y);
            const uint c1  = popcount(w2.x & xp1.x) + popcount(w2.y & xp1.y);
            const uint c2  = popcount(w2.x & xp2.x) + popcount(w2.y & xp2.y);
            const uint c3  = popcount(w2.x & xp3.x) + popcount(w2.y & xp3.y);
            const uint ps  = popcount(w2.x) + popcount(w2.y);
            const uint ws  = c0 + (c1 << 1) + (c2 << 2) + (c3 << 3);

            const float score = simd_sum(float(sc_h[(uint64_t) v * 8u + b]) * fma(xs, float(ws), fma(xn, float(ps), xc)));
            if (tiisg == 0) {
                out[v] = score;
                atomic_fetch_add_explicit(&tg_hist[lm_head_score_to_bin(score, hist_min, hist_inv_w)], 1u, memory_order_relaxed);
            }
        }
    } else {
        device const uint2 * xp_u2 = (device const uint2 *) sc->x_planes;
        const uint n_u2 = uint(n_words >> 1);
        const uint p    = tiisg & 3u;

        for (int v = v_beg + int(sgitg); v < v_end; v += 8) {
            float acc = 0.0f;
            for (int b0 = 0; b0 < n_blks; b0 += 8) {
                const int b = b0 + int(tiisg >> 2);
                if (b < n_blks) {
                    const uint2 w2  = sb_u2[(uint64_t) v * n_u2 + uint(b) * 4u + p];
                    const uint2 xp0 = xp_u2[uint(b) * 16u +  0u + p];
                    const uint2 xp1 = xp_u2[uint(b) * 16u +  4u + p];
                    const uint2 xp2 = xp_u2[uint(b) * 16u +  8u + p];
                    const uint2 xp3 = xp_u2[uint(b) * 16u + 12u + p];

                    const uint c0  = popcount(w2.x & xp0.x) + popcount(w2.y & xp0.y);
                    const uint c1  = popcount(w2.x & xp1.x) + popcount(w2.y & xp1.y);
                    const uint c2  = popcount(w2.x & xp2.x) + popcount(w2.y & xp2.y);
                    const uint c3  = popcount(w2.x & xp3.x) + popcount(w2.y & xp3.y);
                    const uint ps  = popcount(w2.x) + popcount(w2.y);
                    const uint wsum = c0 + (c1 << 1) + (c2 << 2) + (c3 << 3);

                    const float xc = (p == 0u) ? sc->x_cconst[b] : 0.0f;
                    const float bdot = fma(sc->x_scale[b], float(wsum), fma(sc->x_neg2a[b], float(ps), xc));
                    acc += float(sc_h[(uint64_t) v * uint(n_blks) + uint(b)]) * bdot;
                }
            }

            const float score = simd_sum(acc);
            if (tiisg == 0) {
                out[v] = score;
                atomic_fetch_add_explicit(&tg_hist[lm_head_score_to_bin(score, hist_min, hist_inv_w)], 1u, memory_order_relaxed);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < LM_HEAD_BP1_HIST_BINS; i += 256u) {
        const uint cnt = atomic_load_explicit(&tg_hist[i], memory_order_relaxed);
        if (cnt > 0u) {
            atomic_fetch_add_explicit(&sc->hist[i], cnt, memory_order_relaxed);
        }
    }
}

// Stage 2a: suffix-scan histogram to find exact integer bin cutoff b_cut for Top-K
[[host_name("kernel_lm_head_bp1_thresh")]]
kernel void kernel_lm_head_bp1_thresh(
        constant ggml_metal_kargs_lm_head_bp1 & args,
        device char * extra,
        ushort tid[[thread_index_in_threadgroup]]) {
    device lm_head_bp1_scratch * sc = (device lm_head_bp1_scratch *) extra;

    threadgroup uint tg_suf[LM_HEAD_BP1_HIST_BINS];
    threadgroup uint tg_blk[256];

    const uint base = uint(tid) * 4u;
    uint local[4];
    uint s = 0u;
    for (int j = 3; j >= 0; --j) {
        s += atomic_load_explicit(&sc->hist[base + uint(j)], memory_order_relaxed);
        local[j] = s;
    }
    tg_blk[tid] = s;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // inclusive suffix scan across 256 block sums
    for (uint step = 1u; step < 256u; step <<= 1) {
        uint add = (uint(tid) + step < 256u) ? tg_blk[uint(tid) + step] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_blk[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint after = (tid < 255u) ? tg_blk[tid + 1u] : 0u;
    FOR_UNROLL (int j = 0; j < 4; ++j) {
        tg_suf[base + uint(j)] = after + local[j];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint target_k = uint(args.target_k);
    const uint k_max    = uint(args.k_max);

    for (uint j = 0u; j < 4u; ++j) {
        const uint b = base + j;
        const uint suf_cur  = tg_suf[b];
        const uint suf_next = (b + 1u < LM_HEAD_BP1_HIST_BINS) ? tg_suf[b + 1u] : 0u;
        const bool is_cut   = (suf_cur >= target_k && suf_next < target_k) || (b == 0u && suf_cur < target_k);
        if (is_cut) {
            uint chosen = b;
            // if a massive tie in bin b overflows k_max, prefer strictly higher bins when non-empty
            if (suf_cur > k_max && b + 1u < LM_HEAD_BP1_HIST_BINS && suf_next > 0u) {
                chosen = b + 1u;
            }
            sc->b_cut = chosen;
        }
    }
}

// Stage 2b: collect vocab indices whose Stage 1 bin >= b_cut
[[host_name("kernel_lm_head_bp1_collect")]]
kernel void kernel_lm_head_bp1_collect(
        constant ggml_metal_kargs_lm_head_bp1 & args,
        device const char * dst,
        device       char * extra,
        uint gid[[thread_position_in_grid]]) {
    const int v = int(gid);
    if (v >= args.ne01) {
        return;
    }

    device lm_head_bp1_scratch * sc = (device lm_head_bp1_scratch *) extra;
    device const float * scores = (device const float *) dst;

    const int bin = lm_head_score_to_bin(scores[v], sc->hist_min, sc->hist_inv_w);
    if (uint(bin) >= sc->b_cut) {
        const uint pos = atomic_fetch_add_explicit(&sc->k_count, 1u, memory_order_relaxed);
        if (pos < uint(args.k_max)) {
            sc->topk_ids[pos] = v;
        }
    }
}

// Stage 3: exact Q6_K mat-vec only on shortlisted topk_ids
[[host_name("kernel_lm_head_bp1_refine_q6_K")]]
kernel void kernel_lm_head_bp1_refine_q6_K(
        constant ggml_metal_kargs_lm_head_bp1 & args,
        device const char * src0,
        device const char * src1,
        device       char * extra,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    device lm_head_bp1_scratch * sc = (device lm_head_bp1_scratch *) extra;
    const uint k_sel = min(atomic_load_explicit(&sc->k_count, memory_order_relaxed), uint(args.k_max));
    const uint idx   = tgpig.x * 4u + uint(sgitg);
    if (idx >= k_sel) {
        return;
    }

    const int row = sc->topk_ids[idx];
    const int nb  = args.ne00 / QK_K;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    device const block_q6_K * x  = (device const block_q6_K *) (src0 + (uint64_t) row * args.nb01);
    device const float      * yy = (device const float      *) src1;

    float sumf = 0.0f;
    float yl[16];

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * qs = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        FOR_UNROLL (short l = 0; l < 4; ++l) {
            yl[4 * l + 0] = y[l +  0];
            yl[4 * l + 1] = y[l + 32];
            yl[4 * l + 2] = y[l + 64];
            yl[4 * l + 3] = y[l + 96];
        }

        float4 sums = { 0.0f, 0.0f, 0.0f, 0.0f };
        FOR_UNROLL (short l = 0; l < 4; ++l) {
            sums[0] += yl[4 * l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
            sums[1] += yl[4 * l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
            sums[2] += yl[4 * l + 2] * ((int8_t)((q1[l] >> 4)  | ((qh[l] & kmask3) << 0)) - 32);
            sums[3] += yl[4 * l + 3] * ((int8_t)((q2[l] >> 4)  | ((qh[l] & kmask4) >> 2)) - 32);
        }

        sumf += float(dh[0]) * (sums[0] * qs[0] + sums[1] * qs[2] + sums[2] * qs[4] + sums[3] * qs[6]);
    }

    const float sum_all = simd_sum(sumf);
    if (tiisg == 0) {
        ((device float *) dst)[row] = sum_all;
    }
}

// Stage 3: exact Q8_0 mat-vec only on shortlisted topk_ids
[[host_name("kernel_lm_head_bp1_refine_q8_0")]]
kernel void kernel_lm_head_bp1_refine_q8_0(
        constant ggml_metal_kargs_lm_head_bp1 & args,
        device const char * src0,
        device const char * src1,
        device       char * extra,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    device lm_head_bp1_scratch * sc = (device lm_head_bp1_scratch *) extra;
    const uint k_sel = min(atomic_load_explicit(&sc->k_count, memory_order_relaxed), uint(args.k_max));
    const uint idx   = tgpig.x * 4u + uint(sgitg);
    if (idx >= k_sel) {
        return;
    }

    const int row = sc->topk_ids[idx];
    const int nb  = args.ne00 / QK8_0;

    device const block_q8_0 * x  = (device const block_q8_0 *) (src0 + (uint64_t) row * args.nb01);
    device const float      * yy = (device const float      *) src1;

    float sumf = 0.0f;
    for (int i = int(tiisg); i < nb; i += 32) {
        device const int8_t * qs = x[i].qs;
        device const float  * y  = yy + i * QK8_0;
        float acc = 0.0f;
        FOR_UNROLL (int j = 0; j < QK8_0; ++j) {
            acc += float(qs[j]) * y[j];
        }
        sumf += float(x[i].d) * acc;
    }

    const float sum_all = simd_sum(sumf);
    if (tiisg == 0) {
        ((device float *) dst)[row] = sum_all;
    }
}
