#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void fill_random_f32(float * dst, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < n; ++i) {
        dst[i] = dist(rng);
    }
}

static void set_tensor_random(ggml_tensor * t, uint32_t seed) {
    const int64_t ne = ggml_nelements(t);
    std::vector<float> tmp((size_t) ne);
    fill_random_f32(tmp.data(), tmp.size(), seed);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, tmp.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<uint8_t> qbuf(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, tmp.data(), qbuf.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        ggml_backend_tensor_set(t, qbuf.data(), 0, qbuf.size());
    }
}

static ggml_backend_buffer_type_t get_repack_buft() {
    ggml_backend_reg_t reg = ggml_backend_cpu_reg();
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!fn) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_buffer_type_t * bufts = fn(dev);
    if (!bufts) {
        return nullptr;
    }
    for (int i = 0; bufts[i] != nullptr; ++i) {
        if (std::strstr(ggml_backend_buft_name(bufts[i]), "REPACK") != nullptr) {
            return bufts[i];
        }
    }
    return nullptr;
}

static void check_graph_all_threads(
        ggml_cgraph * gf,
        const std::vector<ggml_tensor *> & outputs,
        const char * label,
        float tol,
        int repeat_iters = 4) {
    const int thread_counts[] = { 1, 2, 3, 4, 7, 8, 10 };
    std::vector<std::vector<float>> ref(outputs.size());

    for (size_t ti = 0; ti < sizeof(thread_counts) / sizeof(thread_counts[0]); ++ti) {
        const int nt = thread_counts[ti];
        ggml_threadpool_params tpp = ggml_threadpool_params_default(nt);
        ggml_threadpool * tp = ggml_threadpool_new(&tpp);
        GGML_ASSERT(tp != nullptr);

        ggml_cplan cplan = ggml_graph_plan(gf, nt, tp);
        std::vector<uint8_t> work(cplan.work_size + 128);
        cplan.work_data = work.data();

        const int iters = (nt == 1) ? 1 : repeat_iters;
        for (int it = 0; it < iters; ++it) {
            for (ggml_tensor * out : outputs) {
                std::memset(out->data, 0xcd, ggml_nbytes(out));
            }
            const ggml_status st = ggml_graph_compute(gf, &cplan);
            if (st != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "FAIL [%s] nt=%d it=%d: status=%d\n", label, nt, it, (int) st);
                std::exit(1);
            }
        }

        for (size_t oi = 0; oi < outputs.size(); ++oi) {
            std::vector<float> got((size_t) ggml_nelements(outputs[oi]));
            ggml_backend_tensor_get(outputs[oi], got.data(), 0, got.size() * sizeof(float));
            if (nt == 1) {
                ref[oi] = std::move(got);
            } else {
                float max_diff = 0.0f;
                for (size_t k = 0; k < got.size(); ++k) {
                    if (std::isnan(got[k]) || std::isinf(got[k])) {
                        fprintf(stderr, "FAIL [%s] nt=%d out=%zu idx=%zu: non-finite value\n", label, nt, oi, k);
                        std::exit(1);
                    }
                    const float d = std::fabs(got[k] - ref[oi][k]);
                    if (d > max_diff) {
                        max_diff = d;
                    }
                }
                if (max_diff > tol) {
                    fprintf(stderr, "FAIL [%s] nt=%d out=%zu: max_diff=%.6g > tol=%.6g\n",
                            label, nt, oi, max_diff, tol);
                    std::exit(1);
                }
            }
        }

        ggml_threadpool_free(tp);
    }
}

static void test_mul_mat_case(const char * label, ggml_type wtype, bool repack,
                              int64_t K, int64_t N, int64_t M, int64_t ne02, int64_t ne12) {
    ggml_init_params p = { ggml_tensor_overhead() * 16 + 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w = ggml_new_tensor_3d(ctx, wtype, K, N, ne02);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, M, ne12);

    ggml_backend_buffer_type_t w_buft = repack ? get_repack_buft() : ggml_backend_cpu_buffer_type();
    if (!w_buft) {
        w_buft = ggml_backend_cpu_buffer_type();
    }

    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(w_buft, ggml_backend_buft_get_alloc_size(w_buft, w));
    ggml_backend_tensor_alloc(w_buf, w, ggml_backend_buffer_get_base(w_buf));
    set_tensor_random(w, 11);

    ggml_backend_buffer_t x_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(x));
    ggml_backend_tensor_alloc(x_buf, x, ggml_backend_buffer_get_base(x_buf));
    set_tensor_random(x, 22);

    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_backend_buffer_t y_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(y));
    ggml_backend_tensor_alloc(y_buf, y, ggml_backend_buffer_get_base(y_buf));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    check_graph_all_threads(gf, { y }, label, 1e-4f, 6);

    ggml_backend_buffer_free(y_buf);
    ggml_backend_buffer_free(x_buf);
    ggml_backend_buffer_free(w_buf);
    ggml_free(ctx);
}

static void test_mul_mat_id_case(const char * label, ggml_type wtype, bool repack,
                                 int64_t K, int64_t N, int64_t n_exp, int64_t n_used,
                                 int64_t ne11, int64_t n_tok, int mode) {
    // mode: 0 = skewed with skips, 1 = all -1 skipped, 2 = duplicate expert ids in 1 token
    ggml_init_params p = { ggml_tensor_overhead() * 16 + 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w   = ggml_new_tensor_3d(ctx, wtype, K, N, n_exp);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);

    ggml_backend_buffer_type_t w_buft = repack ? get_repack_buft() : ggml_backend_cpu_buffer_type();
    if (!w_buft) {
        w_buft = ggml_backend_cpu_buffer_type();
    }

    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(w_buft, ggml_backend_buft_get_alloc_size(w_buft, w));
    ggml_backend_tensor_alloc(w_buf, w, ggml_backend_buffer_get_base(w_buf));
    set_tensor_random(w, 33);

    ggml_backend_buffer_t x_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(x));
    ggml_backend_tensor_alloc(x_buf, x, ggml_backend_buffer_get_base(x_buf));
    set_tensor_random(x, 44);

    ggml_backend_buffer_t ids_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(ids));
    ggml_backend_tensor_alloc(ids_buf, ids, ggml_backend_buffer_get_base(ids_buf));
    {
        std::vector<int32_t> id_data((size_t)(n_used * n_tok), -1);
        std::mt19937 rng(55);
        if (mode == 0) {
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t u = 0; u < n_used; ++u) {
                    if ((t + u) % 11 == 0) {
                        id_data[(size_t)(t * n_used + u)] = -1;
                    } else if ((rng() % 10) < 6) {
                        id_data[(size_t)(t * n_used + u)] = (int32_t)(rng() % std::min<int64_t>(n_exp, 4));
                    } else {
                        id_data[(size_t)(t * n_used + u)] = (int32_t)(rng() % n_exp);
                    }
                }
            }
        } else if (mode == 2) {
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t u = 0; u < n_used; ++u) {
                    id_data[(size_t)(t * n_used + u)] = (u < n_used - 1) ? 0 : (int32_t)(n_exp - 1);
                }
            }
        }
        ggml_backend_tensor_set(ids, id_data.data(), 0, ggml_nbytes(ids));
    }

    ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_backend_buffer_t y_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(y));
    ggml_backend_tensor_alloc(y_buf, y, ggml_backend_buffer_get_base(y_buf));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    check_graph_all_threads(gf, { y }, label, 1e-4f, 6);

    ggml_backend_buffer_free(y_buf);
    ggml_backend_buffer_free(ids_buf);
    ggml_backend_buffer_free(x_buf);
    ggml_backend_buffer_free(w_buf);
    ggml_free(ctx);
}

static void test_sibling_mul_mat_case(const char * label, ggml_type wtype, bool repack,
                                      int64_t K, int64_t n0, int64_t n1, int64_t n2, int64_t M) {
    ggml_init_params p = { ggml_tensor_overhead() * 32 + 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_backend_buffer_type_t w_buft = repack ? get_repack_buft() : ggml_backend_cpu_buffer_type();
    if (!w_buft) {
        w_buft = ggml_backend_cpu_buffer_type();
    }

    ggml_tensor * w0 = ggml_new_tensor_2d(ctx, wtype, K, n0);
    ggml_tensor * w1 = ggml_new_tensor_2d(ctx, wtype, K, n1);
    ggml_tensor * w2 = ggml_new_tensor_2d(ctx, wtype, K, n2);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);

    std::vector<ggml_backend_buffer_t> bufs;
    auto alloc_t = [&](ggml_tensor * t, ggml_backend_buffer_type_t bt, uint32_t seed) {
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(bt, ggml_backend_buft_get_alloc_size(bt, t));
        ggml_backend_tensor_alloc(b, t, ggml_backend_buffer_get_base(b));
        if (seed) {
            set_tensor_random(t, seed);
        }
        bufs.push_back(b);
    };

    alloc_t(w0, w_buft, 101);
    alloc_t(w1, w_buft, 102);
    alloc_t(w2, w_buft, 103);
    alloc_t(x, ggml_backend_cpu_buffer_type(), 104);

    ggml_tensor * y0 = ggml_mul_mat(ctx, w0, x);
    ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
    ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x);
    // insert a reshape NOP between sibling outputs to test NOP-skipping span
    ggml_tensor * y1_r = ggml_reshape_1d(ctx, y1, n1 * M);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y0);
    ggml_build_forward_expand(gf, y1_r);
    ggml_build_forward_expand(gf, y2);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_gallocr_alloc_graph(allocr, gf);

    check_graph_all_threads(gf, { y0, y1, y2 }, label, 1e-4f, 6);

    ggml_gallocr_free(allocr);
    for (auto b : bufs) {
        ggml_backend_buffer_free(b);
    }
    ggml_free(ctx);
}

static void test_transformer_and_dag_case(const char * label, ggml_type wtype, bool repack, int64_t n_tok) {
    const int n_layers = 3;
    const int64_t d = 512;
    const int64_t d_kv = 256;
    const int64_t d_ff = 1024;

    ggml_init_params p = { ggml_tensor_overhead() * 256 + 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_backend_buffer_type_t w_buft = repack ? get_repack_buft() : ggml_backend_cpu_buffer_type();
    if (!w_buft) {
        w_buft = ggml_backend_cpu_buffer_type();
    }

    std::vector<ggml_backend_buffer_t> bufs;
    auto alloc_t = [&](ggml_tensor * t, ggml_backend_buffer_type_t bt, uint32_t seed) {
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(bt, ggml_backend_buft_get_alloc_size(bt, t));
        ggml_backend_tensor_alloc(b, t, ggml_backend_buffer_get_base(b));
        if (seed) {
            set_tensor_random(t, seed);
        }
        bufs.push_back(b);
    };

    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n_tok);
    alloc_t(inp, ggml_backend_cpu_buffer_type(), 201);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    alloc_t(pos, ggml_backend_cpu_buffer_type(), 0);
    {
        std::vector<int32_t> pd((size_t) n_tok);
        for (int64_t i = 0; i < n_tok; ++i) {
            pd[(size_t) i] = (int32_t) i;
        }
        ggml_backend_tensor_set(pos, pd.data(), 0, ggml_nbytes(pos));
    }

    ggml_tensor * cur = inp;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);
    std::vector<ggml_tensor *> outs;

    for (int l = 0; l < n_layers; ++l) {
        ggml_tensor * an = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
        ggml_tensor * wq = ggml_new_tensor_2d(ctx, wtype, d, d);
        ggml_tensor * wk = ggml_new_tensor_2d(ctx, wtype, d, d_kv);
        ggml_tensor * wv = ggml_new_tensor_2d(ctx, wtype, d, d_kv);
        ggml_tensor * wo = ggml_new_tensor_2d(ctx, wtype, d, d);
        ggml_tensor * fn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
        ggml_tensor * wg = ggml_new_tensor_2d(ctx, wtype, d, d_ff);
        ggml_tensor * wu = ggml_new_tensor_2d(ctx, wtype, d, d_ff);
        ggml_tensor * wd = ggml_new_tensor_2d(ctx, wtype, d_ff, d);

        alloc_t(an, ggml_backend_cpu_buffer_type(), 300 + l * 10 + 1);
        alloc_t(wq, w_buft, 300 + l * 10 + 2);
        alloc_t(wk, w_buft, 300 + l * 10 + 3);
        alloc_t(wv, w_buft, 300 + l * 10 + 4);
        alloc_t(wo, w_buft, 300 + l * 10 + 5);
        alloc_t(fn, ggml_backend_cpu_buffer_type(), 300 + l * 10 + 6);
        alloc_t(wg, w_buft, 300 + l * 10 + 7);
        alloc_t(wu, w_buft, 300 + l * 10 + 8);
        alloc_t(wd, w_buft, 300 + l * 10 + 9);

        ggml_tensor * n1 = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-5f), an);
        ggml_tensor * q  = ggml_mul_mat(ctx, wq, n1);
        ggml_tensor * k  = ggml_mul_mat(ctx, wk, n1);
        ggml_tensor * v  = ggml_mul_mat(ctx, wv, n1);
        q = ggml_rope_inplace(ctx, ggml_reshape_3d(ctx, q, 64, d / 64, n_tok), pos, 64, 0);
        k = ggml_rope(ctx, ggml_reshape_3d(ctx, k, 64, d_kv / 64, n_tok), pos, 64, 0);
        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, v);
        outs.push_back(k);
        outs.push_back(v);

        ggml_tensor * o = ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, q, d, n_tok));
        cur = ggml_add(ctx, cur, o);

        ggml_tensor * n2  = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-5f), fn);
        ggml_tensor * g   = ggml_mul_mat(ctx, wg, n2);
        ggml_tensor * u   = ggml_mul_mat(ctx, wu, n2);
        ggml_tensor * act = ggml_swiglu_split(ctx, g, u);
        ggml_tensor * dn  = ggml_mul_mat(ctx, wd, act);
        cur = ggml_add(ctx, cur, dn);
    }
    ggml_build_forward_expand(gf, cur);
    outs.push_back(cur);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_gallocr_alloc_graph(allocr, gf);

    check_graph_all_threads(gf, outs, label, 1e-4f, 6);

    ggml_gallocr_free(allocr);
    for (auto b : bufs) {
        ggml_backend_buffer_free(b);
    }
    ggml_free(ctx);
}

static void test_view_aliasing_and_cpy() {
    ggml_init_params p = { ggml_tensor_overhead() * 32 + 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    const int64_t n = 256;
    ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 8);
    ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 8);
    ggml_tensor * buf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 8);

    std::vector<ggml_backend_buffer_t> bufs;
    auto alloc_t = [&](ggml_tensor * t, uint32_t seed) {
        ggml_backend_buffer_t mb = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(t));
        ggml_backend_tensor_alloc(mb, t, ggml_backend_buffer_get_base(mb));
        if (seed) {
            set_tensor_random(t, seed);
        }
        bufs.push_back(mb);
    };
    alloc_t(a, 401);
    alloc_t(b, 402);
    alloc_t(buf, 403);

    // write first half via CPY into view of buf, then read full buf in ADD
    ggml_tensor * v0  = ggml_view_2d(ctx, buf, n, 4, buf->nb[1], 0);
    ggml_tensor * v1  = ggml_view_2d(ctx, buf, n, 4, buf->nb[1], 4 * buf->nb[1]);
    ggml_tensor * a0  = ggml_view_2d(ctx, a,   n, 4, a->nb[1],   0);
    ggml_tensor * b1  = ggml_view_2d(ctx, b,   n, 4, b->nb[1],   4 * b->nb[1]);
    ggml_tensor * c0  = ggml_cpy(ctx, a0, v0);
    ggml_tensor * c1  = ggml_cpy(ctx, b1, v1);
    ggml_tensor * sum = ggml_add(ctx, buf, a);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c0);
    ggml_build_forward_expand(gf, c1);
    ggml_build_forward_expand(gf, sum);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_gallocr_alloc_graph(allocr, gf);

    check_graph_all_threads(gf, { sum }, "view_aliasing_cpy", 1e-5f, 4);

    ggml_gallocr_free(allocr);
    for (auto mb : bufs) {
        ggml_backend_buffer_free(mb);
    }
    ggml_free(ctx);
}

struct abort_ctx {
    int calls;
    int abort_at;
};

static bool test_abort_cb(void * data) {
    abort_ctx * ac = (abort_ctx *) data;
    ac->calls++;
    return ac->calls >= ac->abort_at;
}

static void test_abort_and_pool_reuse() {
    ggml_init_params p = { ggml_tensor_overhead() * 32 + 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w0 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 512, 256);
    ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 512, 256);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1);

    std::vector<ggml_backend_buffer_t> bufs;
    auto alloc_t = [&](ggml_tensor * t, uint32_t seed) {
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(t));
        ggml_backend_tensor_alloc(b, t, ggml_backend_buffer_get_base(b));
        set_tensor_random(t, seed);
        bufs.push_back(b);
    };
    alloc_t(w0, 501);
    alloc_t(w1, 502);
    alloc_t(x,  503);

    ggml_tensor * y0  = ggml_mul_mat(ctx, w0, x);
    ggml_tensor * y1  = ggml_mul_mat(ctx, w1, x);
    ggml_tensor * out = ggml_add(ctx, y0, y1);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_gallocr_alloc_graph(allocr, gf);

    ggml_threadpool_params tpp = ggml_threadpool_params_default(10);
    ggml_threadpool * tp = ggml_threadpool_new(&tpp);

    // 1. abort callback must cleanly abort mid-graph
    {
        ggml_cplan cplan = ggml_graph_plan(gf, 8, tp);
        std::vector<uint8_t> work(cplan.work_size + 128);
        cplan.work_data = work.data();
        abort_ctx ac = { 0, 1 };
        cplan.abort_callback = test_abort_cb;
        cplan.abort_callback_data = &ac;
        const ggml_status st = ggml_graph_compute(gf, &cplan);
        if (st != GGML_STATUS_ABORTED) {
            fprintf(stderr, "FAIL [abort_callback]: expected GGML_STATUS_ABORTED, got %d\n", (int) st);
            std::exit(1);
        }
    }

    // 2. reuse the same threadpool across varying active thread counts and many iterations
    std::vector<float> ref((size_t) ggml_nelements(out));
    {
        ggml_cplan cplan = ggml_graph_plan(gf, 1, tp);
        std::vector<uint8_t> work(cplan.work_size + 128);
        cplan.work_data = work.data();
        GGML_ASSERT(ggml_graph_compute(gf, &cplan) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, ref.data(), 0, ref.size() * sizeof(float));
    }

    const int seq_nts[] = { 10, 4, 7, 2, 10, 8, 3, 10 };
    for (int round = 0; round < 5; ++round) {
        for (int nt : seq_nts) {
            ggml_cplan cplan = ggml_graph_plan(gf, nt, tp);
            std::vector<uint8_t> work(cplan.work_size + 128);
            cplan.work_data = work.data();
            GGML_ASSERT(ggml_graph_compute(gf, &cplan) == GGML_STATUS_SUCCESS);
            std::vector<float> got(ref.size());
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
            for (size_t k = 0; k < ref.size(); ++k) {
                if (std::fabs(got[k] - ref[k]) > 1e-4f) {
                    fprintf(stderr, "FAIL [pool_reuse] round=%d nt=%d idx=%zu\n", round, nt, k);
                    std::exit(1);
                }
            }
        }
    }

    ggml_threadpool_free(tp);
    ggml_gallocr_free(allocr);
    for (auto b : bufs) {
        ggml_backend_buffer_free(b);
    }
    ggml_free(ctx);
}

int main() {
    ggml_cpu_init();

    // Phase 1: MUL_MAT std & repack (odd/prime/aligned/broadcast/decode/prefill)
    test_mul_mat_case("mm_f32_odd_m1",     GGML_TYPE_F32,  false, 256, 17,  1,  1, 1);
    test_mul_mat_case("mm_f32_odd_m7",     GGML_TYPE_F32,  false, 256, 63,  7,  1, 1);
    test_mul_mat_case("mm_q4k_std_m1",     GGML_TYPE_Q4_K, false, 512, 257, 1,  1, 1);
    test_mul_mat_case("mm_q4k_std_m35",    GGML_TYPE_Q4_K, false, 512, 257, 35, 1, 1);
    test_mul_mat_case("mm_q4k_std_bcast",  GGML_TYPE_Q4_K, false, 256, 128, 7,  2, 4);
    test_mul_mat_case("mm_q4k_rpk_m1",     GGML_TYPE_Q4_K, true,  512, 256, 1,  1, 1);
    test_mul_mat_case("mm_q4k_rpk_m35",    GGML_TYPE_Q4_K, true,  512, 256, 35, 1, 1);
    test_mul_mat_case("mm_q40_rpk_m48",    GGML_TYPE_Q4_0, true,  512, 512, 48, 1, 1);

    // Phase 2: MUL_MAT_ID std & repack (decode, prefill, skips, all-skip, duplicate ids)
    test_mul_mat_id_case("mmid_q4k_std_dec_n1",  GGML_TYPE_Q4_K, false, 512, 257, 16, 4, 1, 1,  0);
    test_mul_mat_id_case("mmid_q4k_std_dec_nu",  GGML_TYPE_Q4_K, false, 512, 257, 16, 4, 4, 1,  0);
    test_mul_mat_id_case("mmid_q4k_std_pp_skew", GGML_TYPE_Q4_K, false, 512, 257, 16, 4, 1, 37, 0);
    test_mul_mat_id_case("mmid_q4k_std_allskip", GGML_TYPE_Q4_K, false, 512, 128, 8,  4, 1, 5,  1);
    test_mul_mat_id_case("mmid_q4k_rpk_dec_n1",  GGML_TYPE_Q4_K, true,  512, 256, 16, 4, 1, 1,  0);
    test_mul_mat_id_case("mmid_q4k_rpk_dec_nu",  GGML_TYPE_Q4_K, true,  512, 256, 16, 4, 4, 1,  0);
    test_mul_mat_id_case("mmid_q4k_rpk_pp_skew", GGML_TYPE_Q4_K, true,  512, 256, 16, 4, 1, 37, 0);
    test_mul_mat_id_case("mmid_q4k_rpk_pp_nu",   GGML_TYPE_Q4_K, true,  512, 256, 16, 4, 4, 29, 0);
    test_mul_mat_id_case("mmid_q40_rpk_pp_skew", GGML_TYPE_Q4_0, true,  512, 256, 16, 4, 1, 37, 0);
    test_mul_mat_id_case("mmid_q4k_rpk_allskip", GGML_TYPE_Q4_K, true,  512, 128, 8,  4, 1, 5,  1);
    test_mul_mat_id_case("mmid_q4k_rpk_dup_t1",  GGML_TYPE_Q4_K, true,  512, 256, 8,  6, 1, 1,  2);

    // Phase 3: sibling MUL_MAT co-scheduling, DAG barrier elision, views, abort, pool reuse
    test_sibling_mul_mat_case("sib_q4k_std_odd_m1",  GGML_TYPE_Q4_K, false, 512, 33,  65,  17,  1);
    test_sibling_mul_mat_case("sib_q4k_std_odd_m35", GGML_TYPE_Q4_K, false, 512, 33,  65,  17,  35);
    test_sibling_mul_mat_case("sib_q4k_rpk_m1",      GGML_TYPE_Q4_K, true,  512, 512, 128, 128, 1);
    test_sibling_mul_mat_case("sib_q4k_rpk_m35",     GGML_TYPE_Q4_K, true,  512, 512, 128, 128, 35);
    test_sibling_mul_mat_case("sib_f32_std_m1",      GGML_TYPE_F32,  false, 256, 128, 64,  64,  1);

    test_transformer_and_dag_case("dag_3l_q4k_std_t1",  GGML_TYPE_Q4_K, false, 1);
    test_transformer_and_dag_case("dag_3l_q4k_std_t17", GGML_TYPE_Q4_K, false, 17);
    test_transformer_and_dag_case("dag_3l_q4k_rpk_t1",  GGML_TYPE_Q4_K, true,  1);
    test_transformer_and_dag_case("dag_3l_q4k_rpk_t17", GGML_TYPE_Q4_K, true,  17);

    test_view_aliasing_and_cpy();
    test_abort_and_pool_reuse();

    printf("test-cpu-work-split: ALL PASSED\n");
    return 0;
}
