#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rep  [[function_constant(FC_GATED_DELTA_NET + 3)]];

#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            s_k = simd_sum(s_k);

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] += k_t[is]*d;
            }
        }

        if (args.keep) {
            device float * dst_state = (device float *)state_out + state_out_base;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                dst_state[is] = ls[j];
            }
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = simd_sum(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = simd_sum(y);

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    // replay with keep: the state output is the state after the replay
    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

// Chunkwise WY-representation Gated DeltaNet for D=128, scalar decay (G=1), K=1.
// Each threadgroup owns V=32 rows of one head and keeps its [32, 128] state in simdgroup_float8x8 registers.
kernel void kernel_gated_delta_net_wy_f32(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    constexpr short D   = 128;
    constexpr short C   = 32;
    constexpr short V   = 32;
    constexpr short NSG = 4;
    constexpr short NTG = 128;

    const uint slice = tgpig.x;
    const uint i21   = tgpig.y; // V head
    const uint i23   = tgpig.z; // sequence
    const uint v0    = slice * V;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float) D);

    device const char  * q_base = q + (uint64_t) i23 * args.nb03 + (uint64_t) i01 * args.nb01;
    device const char  * k_base = k + (uint64_t) i23 * args.nb13 + (uint64_t) i11 * args.nb11;
    device const char  * v_base = v + (uint64_t) i23 * args.nb23 + (uint64_t) i21 * args.nb21;
    device const float * b_base = (device const float *) b + ((uint64_t) i23 * args.ne22 * args.ne21 + i21);
    device const float * g_base = (device const float *) g + ((uint64_t) i23 * args.ne22 * args.ne21 + i21);

    device float * dst_attn = (device float *) dst + ((uint64_t) i23 * args.ne22 * args.ne21 + i21) * D;

    const uint64_t state_base = ((uint64_t) i23 * args.ne21 + i21) * D * D + v0 * D;
    const uint64_t attn_size  = (uint64_t) args.ne22 * args.ne21 * D * args.ne23;
    const bool     fused      = args.nb_out > 0;

    device const float * s_in  = (device const float *) s + state_base;
    device       float * s_out = (fused ? (device float *) dst_fuse : (device float *) dst + attn_size) + state_base;

    // 7328 floats (28.625 KiB)
    threadgroup float * sk       = shmem;                // [32, 128]
    threadgroup float * s_m0     = sk       + C * D;     // [32, 32] G_KK -> A, then P
    threadgroup float * s_m1     = s_m0     + C * C;     // [32, 32] T, then sq_strip[8, 128], then y/pd tiles
    threadgroup float * s_v0     = s_m1     + C * C;     // [32, 32] M0*K^T -> Delta^T -> D^T -> D_tilde^T
    threadgroup float * s_prefix = s_v0     + V * C;     // [32]
    threadgroup float * s_beta   = s_prefix + C;         // [32]
    threadgroup float * s_exp_g  = s_beta   + C;         // [32]
    threadgroup float * s_diag   = s_exp_g  + C;         // [64] 8x8 diagonal decay tile

    simdgroup_float8x8 ms[16];
    FOR_UNROLL (short ik = 0; ik < 16; ++ik) {
        simdgroup_load(ms[ik], s_in + sgitg * 8 * D + ik * 8, D, 0, false);
    }

    if (tiitg < 64) {
        s_diag[tiitg] = 0.0f;
    }

    constexpr short lower_ib[10] = { 0, 1, 1, 2, 2, 2, 3, 3, 3, 3 };
    constexpr short lower_jb[10] = { 0, 0, 1, 0, 1, 2, 0, 1, 2, 3 };

    for (int t0 = 0; t0 < args.ne22; t0 += C) {
        const int valid = min((int) C, args.ne22 - t0);

        for (short t = sgitg; t < C; t += NSG) {
            if (t < valid) {
                device const float * kt = (device const float *) (k_base + (uint64_t) (t0 + t) * args.nb12);
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    const short d = tiisg + j * 32;
                    sk[t * D + d] = kt[d];
                }
            } else {
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    const short d = tiisg + j * 32;
                    sk[t * D + d] = 0.0f;
                }
            }
        }

        if (sgitg == 0) {
            float g_val = (tiisg < valid) ? g_base[(uint64_t) (t0 + tiisg) * args.ne21] : 0.0f;
            const float b_val = (tiisg < valid) ? b_base[(uint64_t) (t0 + tiisg) * args.ne21] : 0.0f;
            FOR_UNROLL (short off = 1; off < 32; off <<= 1) {
                const float prev = simd_shuffle_up(g_val, off);
                if (tiisg >= off) {
                    g_val += prev;
                }
            }
            s_prefix[tiisg] = g_val;
            s_beta[tiisg]   = b_val;
            s_exp_g[tiisg]  = exp(g_val);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Lower triangle of K*K^T -> s_m0
        for (short tid = sgitg; tid < 10; tid += NSG) {
            const short ib = lower_ib[tid];
            const short jb = lower_jb[tid];
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short ik = 0; ik < 16; ++ik) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, sk + (ib * 8) * D + ik * 8, D, 0, false);
                simdgroup_load(mb, sk + (jb * 8) * D + ik * 8, D, 0, true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, s_m0 + (ib * 8) * C + jb * 8, C, 0, false);
        }

        // M0*K^T -> s_v0 [32, 32]
        FOR_UNROLL (short it = 0; it < 4; ++it) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short ik = 0; ik < 16; ++ik) {
                simdgroup_float8x8 mk;
                simdgroup_load(mk, sk + (it * 8) * D + ik * 8, D, 0, true);
                simdgroup_multiply_accumulate(acc, ms[ik], mk, acc);
            }
            simdgroup_store(acc, s_v0 + (sgitg * 8) * C + it * 8, C, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // A = strict_tril(beta * decay * K*K^T) in s_m0
        for (short idx = tiitg; idx < C * C; idx += NTG) {
            const short r = idx / C;
            const short c = idx % C;
            s_m0[idx] = (r < valid && c < r) ? s_m0[idx] * s_beta[r] * exp(s_prefix[r] - s_prefix[c]) : 0.0f;
        }

        // Delta^T = beta * (V^T - exp(Gamma) * M0*K^T) in s_v0
        for (short t = sgitg; t < C; t += NSG) {
            const float vv = (t < valid) ? ((device const float *) (v_base + (uint64_t) (t0 + t) * args.nb22))[v0 + tiisg] : 0.0f;
            const float ks = s_v0[tiisg * C + t];
            s_v0[tiisg * C + t] = (t < valid) ? s_beta[t] * (vv - s_exp_g[t] * ks) : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // T = (I + A)^-1 in s_m1; rows are independent so each simdgroup solves 8 rows in registers
        for (short r = sgitg; r < C; r += NSG) {
            const short c = tiisg;
            float x = (c == r) ? 1.0f : (c < r ? -s_m0[r * C + c] : 0.0f);
            for (short p = r - 1; p > 0; --p) {
                const float xp = simd_shuffle(x, p);
                if (c < p) {
                    x -= xp * s_m0[p * C + c];
                }
            }
            s_m1[r * C + c] = x;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // D^T = Delta^T * T^T
        simdgroup_float8x8 m_d[4];
        FOR_UNROLL (short it = 0; it < 4; ++it) {
            m_d[it] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short jb = 0; jb <= it; ++jb) {
                simdgroup_float8x8 mdel, mt;
                simdgroup_load(mdel, s_v0 + (sgitg * 8) * C + jb * 8, C, 0, false);
                simdgroup_load(mt,   s_m1 + (it * 8) * C + jb * 8,    C, 0, true);
                simdgroup_multiply_accumulate(m_d[it], mdel, mt, m_d[it]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short it = 0; it < 4; ++it) {
            simdgroup_store(m_d[it], s_v0 + (sgitg * 8) * C + it * 8, C, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stream Q in four 8-row strips into s_m1: build P in s_m0 and M0*Q^T in m_y
        simdgroup_float8x8 m_y[4];
        FOR_UNROLL (short qs = 0; qs < 4; ++qs) {
            for (short lr = sgitg; lr < 8; lr += NSG) {
                const short t = qs * 8 + lr;
                if (t < valid) {
                    device const float * qt = (device const float *) (q_base + (uint64_t) (t0 + t) * args.nb02);
                    FOR_UNROLL (short j = 0; j < 4; ++j) {
                        const short d = tiisg + j * 32;
                        s_m1[lr * D + d] = qt[d] * scale;
                    }
                } else {
                    FOR_UNROLL (short j = 0; j < 4; ++j) {
                        const short d = tiisg + j * 32;
                        s_m1[lr * D + d] = 0.0f;
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgitg <= qs) {
                const short jb = sgitg;
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
                FOR_UNROLL (short ik = 0; ik < 16; ++ik) {
                    simdgroup_float8x8 mq, mk;
                    simdgroup_load(mq, s_m1 + ik * 8,              D, 0, false);
                    simdgroup_load(mk, sk + (jb * 8) * D + ik * 8, D, 0, true);
                    simdgroup_multiply_accumulate(acc, mq, mk, acc);
                }
                simdgroup_store(acc, s_m0 + (qs * 8) * C + jb * 8, C, 0, false);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                for (short e = tiisg; e < 64; e += 32) {
                    const short lr = e >> 3;
                    const short lc = e & 7;
                    const short r  = qs * 8 + lr;
                    const short c  = jb * 8 + lc;
                    s_m0[r * C + c] = (r < valid && c <= r) ? s_m0[r * C + c] * exp(s_prefix[r] - s_prefix[c]) : 0.0f;
                }
            }

            m_y[qs] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short ik = 0; ik < 16; ++ik) {
                simdgroup_float8x8 mq;
                simdgroup_load(mq, s_m1 + ik * 8, D, 0, true);
                simdgroup_multiply_accumulate(m_y[qs], ms[ik], mq, m_y[qs]);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Y^T = exp(Gamma) * M0*Q^T + D^T * P^T
        threadgroup float * tile_y  = s_m1 + sgitg * 128;
        threadgroup float * tile_pd = tile_y + 64;

        FOR_UNROLL (short qs = 0; qs < 4; ++qs) {
            simdgroup_float8x8 m_pd = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short jb = 0; jb <= qs; ++jb) {
                simdgroup_float8x8 md, mp;
                simdgroup_load(md, s_v0 + (sgitg * 8) * C + jb * 8, C, 0, false);
                simdgroup_load(mp, s_m0 + (qs * 8) * C + jb * 8,    C, 0, true);
                simdgroup_multiply_accumulate(m_pd, md, mp, m_pd);
            }
            simdgroup_store(m_y[qs], tile_y,  8, 0, false);
            simdgroup_store(m_pd,    tile_pd, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (short e = tiisg; e < 64; e += 32) {
                const short rv = e & 7;
                const short rt = e >> 3;
                const short t  = qs * 8 + rt;
                if (t < valid) {
                    const short idx = rv * 8 + rt;
                    dst_attn[(uint64_t) (t0 + t) * args.ne21 * D + (v0 + sgitg * 8 + rv)] =
                        s_exp_g[t] * tile_y[idx] + tile_pd[idx];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // State update: M = exp(g_end) * M + D_tilde^T * K
        const float g_end = s_prefix[valid - 1];
        if (tiitg < 8) {
            s_diag[tiitg * 9] = exp(g_end);
        }
        for (short idx = tiitg; idx < V * C; idx += NTG) {
            const short t = idx % C;
            s_v0[idx] = (t < valid) ? s_v0[idx] * exp(g_end - s_prefix[t]) : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 m_decay;
        simdgroup_load(m_decay, s_diag, 8, 0, false);

        simdgroup_float8x8 m_dt[4];
        FOR_UNROLL (short it = 0; it < 4; ++it) {
            simdgroup_load(m_dt[it], s_v0 + (sgitg * 8) * C + it * 8, C, 0, false);
        }

        FOR_UNROLL (short ik = 0; ik < 16; ++ik) {
            simdgroup_float8x8 tmp;
            simdgroup_multiply(tmp, m_decay, ms[ik]);
            FOR_UNROLL (short it = 0; it < 4; ++it) {
                simdgroup_float8x8 mk;
                simdgroup_load(mk, sk + (it * 8) * D + ik * 8, D, 0, false);
                simdgroup_multiply_accumulate(tmp, m_dt[it], mk, tmp);
            }
            ms[ik] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short ik = 0; ik < 16; ++ik) {
        simdgroup_store(ms[ik], s_out + sgitg * 8 * D + ik * 8, D, 0, false);
    }
}

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif
