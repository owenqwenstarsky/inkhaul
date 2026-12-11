#include "common.h"

#ifdef GGML_METAL_HAS_TENSOR

// chunked (C = 32) WY form of the gated delta net in two passes, D = 128, scalar gate, one snapshot
// see ggml_metal_op_gated_delta_net_wy_tensor_extra for the layout of the [T, P] pairs

// pass 1, one threadgroup per (chunk, K head, seq): Q*K^T and K*K^T once, then P and T = (I + A)^-1 for each V head of the K head
kernel void kernel_gated_delta_net_wy_prep_f32(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * g,
        device const char * b,
        device       char * extra,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    constexpr short D   = 128;
    constexpr short C   = 32;
    constexpr short NSG = 4;

    const uint ic  = tgpig.x;
    const uint hk  = tgpig.y;
    const uint i23 = tgpig.z;

    const uint n_chunks = ((uint) args.ne22 + C - 1) / C;
    const int  t0       = (int) ic * C;
    const int  valid    = min((int) C, args.ne22 - t0);
    const float scale   = 1.0f / sqrt((float) D);

    device float * q_base = (device float *) (q + (uint64_t) i23 * args.nb03 + (uint64_t) hk * args.nb01);
    device float * k_base = (device float *) (k + (uint64_t) i23 * args.nb13 + (uint64_t) hk * args.nb11);

    auto tq = tensor(q_base + (uint64_t) t0 * args.ns02, dextents<int32_t, 2>(D, valid), array<int, 2>({1, args.ns02}));
    auto tk = tensor(k_base + (uint64_t) t0 * args.ns12, dextents<int32_t, 2>(D, valid), array<int, 2>({1, args.ns12}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(C, C, D, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_32;

    // GGML_METAL_GDN_WY_PREP_SMEM floats: s_buf [32, 32], s_tmp [2, 16, 16], 4 vectors of 32
    threadgroup float * s_buf       = shmem;
    threadgroup float * s_tmp       = s_buf       + C * C;
    threadgroup float * s_prefix    = s_tmp       + 512;
    threadgroup float * s_beta      = s_prefix    + C;
    threadgroup float * s_exp_g     = s_beta      + C;
    threadgroup float * s_inv_exp_g = s_exp_g     + C;

    auto co_qk = mm_32.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    mm_32.run(tq, tk, co_qk);

    auto co_kk = mm_32.template get_destination_cooperative_tensor<decltype(tk), decltype(tk), float>();
    mm_32.run(tk, tk, co_kk);

    for (uint h = hk; h < (uint) args.ne21; h += (uint) args.ne01) {
        device const float * g_base = (device const float *) g + ((uint64_t) i23 * args.ne22 * args.ne21 + h);
        device const float * b_base = (device const float *) b + ((uint64_t) i23 * args.ne22 * args.ne21 + h);

        if (sgitg == 0) {
            float g_val = (tiisg < valid) ? g_base[(uint64_t) (t0 + tiisg) * args.ne21] : 0.0f;
            const float b_val = (tiisg < valid) ? b_base[(uint64_t) (t0 + tiisg) * args.ne21] : 0.0f;
            FOR_UNROLL (short off = 1; off < 32; off <<= 1) {
                const float prev = simd_shuffle_up(g_val, off);
                if (tiisg >= off) {
                    g_val += prev;
                }
            }
            const float eg = exp(g_val);
            s_prefix[tiisg]    = g_val;
            s_beta[tiisg]      = b_val;
            s_exp_g[tiisg]     = eg;
            s_inv_exp_g[tiisg] = (eg > 1e-20f) ? (1.0f / eg) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool fast_exp = (s_prefix[valid - 1] > -40.0f) && (s_prefix[0] < 40.0f);

        FOR_UNROLL (short i = 0; i < co_qk.get_capacity(); ++i) {
            if (co_qk.is_valid_element(i)) {
                auto idx = co_qk.get_multidimensional_index(i);
                const short c = idx[0];
                const short r = idx[1];
                float pv = 0.0f;
                if (r < valid && c <= r) {
                    const float dec = fast_exp ? (s_exp_g[r] * s_inv_exp_g[c]) : exp(s_prefix[r] - s_prefix[c]);
                    pv = co_qk[i] * scale * dec;
                }
                s_buf[r * C + c] = pv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float * T_out = (device float *) extra + (((uint64_t) i23 * args.ne21 + h) * n_chunks + ic) * (2 * C * C);
        device float * P_out = T_out + C * C;
        for (short r = sgitg; r < C; r += NSG) {
            P_out[r * C + tiisg] = s_buf[r * C + tiisg];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short i = 0; i < co_kk.get_capacity(); ++i) {
            if (co_kk.is_valid_element(i)) {
                auto idx = co_kk.get_multidimensional_index(i);
                const short c = idx[0];
                const short r = idx[1];
                float av = 0.0f;
                if (r < valid && c < r) {
                    const float dec = fast_exp ? (s_exp_g[r] * s_inv_exp_g[c]) : exp(s_prefix[r] - s_prefix[c]);
                    av = co_kk[i] * s_beta[r] * dec;
                }
                s_buf[r * C + c] = av;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // invert (I + A) via two 16x16 diagonal blocks and T_10 = -T_11 * (A_10 * T_00)
        {
            const short b         = sgitg >> 1;
            const short sub       = sgitg & 1;
            const short base      = b * 16;
            const short half_lane = tiisg >> 4;
            const short c         = tiisg & 15;
            const short lane_base = half_lane << 4;

            for (short r = sub * 2 + half_lane; r < 16; r += 4) {
                float x = (c == r) ? 1.0f : (c < r ? -s_buf[(base + r) * C + (base + c)] : 0.0f);
                for (short p = r - 1; p > 0; --p) {
                    const float xp = simd_shuffle(x, lane_base | p);
                    if (c < p) {
                        x -= xp * s_buf[(base + p) * C + (base + c)];
                    }
                }
                s_tmp[b * 256 + r * 16 + c] = x;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const short b         = sgitg >> 1;
            const short sub       = sgitg & 1;
            const short base      = b * 16;
            const short half_lane = tiisg >> 4;
            const short c         = tiisg & 15;
            for (short r = sub * 2 + half_lane; r < 16; r += 4) {
                s_buf[(base + r) * C + (base + c)] = s_tmp[b * 256 + r * 16 + c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const short ri = (sgitg >> 1) * 8;
            const short ci = (sgitg & 1) * 8;

            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            FOR_UNROLL (short k = 0; k < 16; k += 8) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, s_buf + (16 + ri) * C + k, C);
                simdgroup_load(mb, s_buf + k * C + ci, C);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, s_tmp + ri * 16 + ci, 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const short ri = (sgitg >> 1) * 8;
            const short ci = (sgitg & 1) * 8;

            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            FOR_UNROLL (short k = 0; k < 16; k += 8) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, s_buf + (16 + ri) * C + (16 + k), C);
                simdgroup_load(mb, s_tmp + k * 16 + ci, 16);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, s_tmp + 256 + ri * 16 + ci, 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short r = sgitg; r < C; r += NSG) {
            const float tv = (r >= 16 && tiisg < 16) ? -s_tmp[256 + (r - 16) * 16 + tiisg] : s_buf[r * C + tiisg];
            T_out[r * C + tiisg] = tv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// pass 2, one threadgroup per (32 rows of the state, V head, seq): the chunks in order with the T and P of pass 1
kernel void kernel_gated_delta_net_wy_scan_f32(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device       char * extra,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    constexpr short D   = 128;
    constexpr short C   = 32;
    constexpr short V   = 32;
    constexpr short NSG = 4;

    const uint slice = tgpig.x;
    const uint i21   = tgpig.y;
    const uint i23   = tgpig.z;
    const uint v0    = slice * V;

    const uint i01      = i21 % args.ne01;
    const uint i11      = i21 % args.ne11;
    const uint n_chunks = ((uint) args.ne22 + C - 1) / C;
    const float scale   = 1.0f / sqrt((float) D);

    device float * q_base = (device float *) (q + (uint64_t) i23 * args.nb03 + (uint64_t) i01 * args.nb01);
    device float * k_base = (device float *) (k + (uint64_t) i23 * args.nb13 + (uint64_t) i11 * args.nb11);
    device const char  * v_base = v + (uint64_t) i23 * args.nb23 + (uint64_t) i21 * args.nb21;
    device const float * b_base = (device const float *) b + ((uint64_t) i23 * args.ne22 * args.ne21 + i21);
    device const float * g_base = (device const float *) g + ((uint64_t) i23 * args.ne22 * args.ne21 + i21);

    device float * dst_attn = (device float *) dst + ((uint64_t) i23 * args.ne22 * args.ne21 + i21) * D;

    const uint64_t state_base = ((uint64_t) i23 * args.ne21 + i21) * D * D + v0 * D;
    const uint64_t attn_size  = (uint64_t) args.ne22 * args.ne21 * D * args.ne23;
    const bool     fused      = args.nb_out > 0;

    device const float * s_in  = (device const float *) s + state_base;
    device       float * s_out = (fused ? (device float *) dst_fuse : (device float *) dst + attn_size) + state_base;

    device float * extra_head = (device float *) extra + ((uint64_t) i23 * args.ne21 + i21) * n_chunks * (2 * C * C);

    // GGML_METAL_GDN_WY_SCAN_SMEM floats: s_M [32, 128] (also s_D and s_Dtilde), s_B [32, 33], 4 vectors of 32
    constexpr short SB_STRIDE = C + 1; // odd stride: no bank conflicts on column access
    threadgroup float * s_M       = shmem;
    threadgroup float * s_D       = s_M;
    threadgroup float * s_Dtilde  = s_M       + V * C;
    threadgroup float * s_B       = s_M       + V * D;
    threadgroup float * s_prefix  = s_B       + V * SB_STRIDE;
    threadgroup float * s_beta    = s_prefix  + C;
    threadgroup float * s_exp_g   = s_beta    + C;
    threadgroup float * s_exp_end = s_exp_g   + C;

    auto tState  = tensor(s_M,      dextents<int32_t, 2>(D, V));
    auto tD      = tensor(s_D,      dextents<int32_t, 2>(C, V));
    auto tDtilde = tensor(s_Dtilde, dextents<int32_t, 2>(C, V));
    auto tB      = tensor(s_B,      dextents<int32_t, 2>(C, V), array<int, 2>({1, SB_STRIDE}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(V, C, D, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_128_mul;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(V, C, C, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_32_mul;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(V, C, C, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_32_acc;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(V, D, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_upd;

    auto tk_dummy = tensor(k_base, dextents<int32_t, 2>(D, C), array<int, 2>({1, args.ns12}));
    auto co_state = mm_upd.template get_destination_cooperative_tensor<decltype(tDtilde), decltype(tk_dummy), float>();

    FOR_UNROLL (short i = 0; i < co_state.get_capacity(); ++i) {
        if (co_state.is_valid_element(i)) {
            auto idx = co_state.get_multidimensional_index(i);
            co_state[i] = s_in[idx[1] * D + idx[0]];
        }
    }

    if (args.n_pend > 0) {
        const int n_r = ((device const int32_t *) n_rep)[i23];
        if (n_r > 0) {
            co_state.store(tState);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const char * pk_ptr  = pk  + (uint64_t) i23 * args.nb63 + (uint64_t) i11 * args.nb61;
            device const char * pv_ptr  = pv  + (uint64_t) i23 * args.nb73 + (uint64_t) i21 * args.nb71;
            device const char * pgb_ptr = pgb + (uint64_t) i23 * args.nb83 + (uint64_t) i21 * args.nb81;

            for (int t = 0; t < n_r; ++t) {
                device const float * k_t = (device const float *) (pk_ptr  + (uint64_t) t * args.nb62);
                device const float * v_t = (device const float *) (pv_ptr  + (uint64_t) t * args.nb72);
                const float g_exp  = exp(*(device const float *) (pgb_ptr + (uint64_t) t * args.nb82));
                const float beta_t = *(device const float *) (pgb_ptr + (uint64_t) (args.n_pend + t) * args.nb82);

                const short c0 = tiisg * 4;
                const float4 kv = float4(k_t[c0], k_t[c0 + 1], k_t[c0 + 2], k_t[c0 + 3]);

                for (short r = sgitg; r < V; r += NSG) {
                    threadgroup float4 * row = (threadgroup float4 *) (s_M + r * D);
                    const float4 sv = row[tiisg] * g_exp;
                    const float  sk = simd_sum(dot(sv, kv));
                    const float  d  = (v_t[v0 + r] - sk) * beta_t;
                    row[tiisg] = sv + kv * d;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < co_state.get_capacity(); ++i) {
                if (co_state.is_valid_element(i)) {
                    auto idx = co_state.get_multidimensional_index(i);
                    co_state[i] = s_M[idx[1] * D + idx[0]];
                }
            }
        }
        if (args.keep) {
            auto ts_out = tensor(s_out, dextents<int32_t, 2>(D, V), array<int, 2>({1, D}));
            co_state.store(ts_out);
        }
    }

    for (uint ic = 0; ic < n_chunks; ++ic) {
        const int t0    = (int) ic * C;
        const int valid = min((int) C, args.ne22 - t0);

        auto tk = tensor(k_base + (uint64_t) t0 * args.ns12, dextents<int32_t, 2>(D, valid), array<int, 2>({1, args.ns12}));
        auto tq = tensor(q_base + (uint64_t) t0 * args.ns02, dextents<int32_t, 2>(D, valid), array<int, 2>({1, args.ns02}));

        device float * T_ptr = extra_head + ic * (2 * C * C);
        device float * P_ptr = T_ptr + C * C;
        auto tT = tensor(T_ptr, dextents<int32_t, 2>(C, C), array<int, 2>({1, C}));
        auto tP = tensor(P_ptr, dextents<int32_t, 2>(C, C), array<int, 2>({1, C}));

        if (sgitg == 0) {
            float g_val = (tiisg < valid) ? g_base[(uint64_t) (t0 + tiisg) * args.ne21] : 0.0f;
            const float b_val = (tiisg < valid) ? b_base[(uint64_t) (t0 + tiisg) * args.ne21] : 0.0f;
            FOR_UNROLL (short off = 1; off < 32; off <<= 1) {
                const float prev = simd_shuffle_up(g_val, off);
                if (tiisg >= off) {
                    g_val += prev;
                }
            }
            const float g_end_s = simd_shuffle(g_val, valid - 1);
            s_prefix[tiisg]  = g_val;
            s_beta[tiisg]    = b_val;
            s_exp_g[tiisg]   = exp(g_val);
            s_exp_end[tiisg] = (tiisg < valid) ? exp(g_end_s - g_val) : 0.0f;
        }
        co_state.store(tState);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm_128_mul.run(tState, tk, tB);
        auto co_qs = mm_128_mul.template get_destination_cooperative_tensor<decltype(tState), decltype(tq), float>();
        mm_128_mul.run(tState, tq, co_qs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = sgitg; t < C; t += NSG) {
            if (t < valid) {
                const float v_val = ((device const float *) (v_base + (uint64_t) (t0 + t) * args.nb22))[v0 + tiisg];
                s_B[tiisg * SB_STRIDE + t] = s_beta[t] * (v_val - s_exp_g[t] * s_B[tiisg * SB_STRIDE + t]);
            } else {
                s_B[tiisg * SB_STRIDE + t] = 0.0f;
            }
        }
        FOR_UNROLL (short i = 0; i < co_qs.get_capacity(); ++i) {
            if (co_qs.is_valid_element(i)) {
                auto idx = co_qs.get_multidimensional_index(i);
                co_qs[i] *= scale * s_exp_g[idx[0]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm_32_mul.run(tB, tT, tD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm_32_acc.run(tD, tP, co_qs);
        for (short r = sgitg; r < V; r += NSG) {
            s_Dtilde[r * C + tiisg] = s_D[r * C + tiisg] * s_exp_end[tiisg];
        }
        const float decay = exp(s_prefix[valid - 1]);
        FOR_UNROLL (short i = 0; i < co_state.get_capacity(); ++i) {
            if (co_state.is_valid_element(i)) {
                co_state[i] *= decay;
            }
        }
        co_qs.store(tB);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm_upd.run(tDtilde, tk, co_state);
        for (short t = sgitg; t < valid; t += NSG) {
            dst_attn[(uint64_t) (t0 + t) * args.ne21 * D + (v0 + tiisg)] = s_B[tiisg * SB_STRIDE + t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!(args.n_pend > 0 && args.keep)) {
        auto ts_out = tensor(s_out, dextents<int32_t, 2>(D, V), array<int, 2>({1, D}));
        co_state.store(ts_out);
    }
}

#endif // GGML_METAL_HAS_TENSOR
