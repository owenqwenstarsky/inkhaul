// checks how the Metal backend groups the rows of a MUL_MAT_ID by matrix, or by the logical ids if there are too many matrices:
// the ops that the map kernel can group, the scratch sizes, and the matrix of every output row
// host code only, it does not use a Metal device
#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-ops.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static constexpr int64_t n_embd     = 64; // the fewest columns of the mat-mat path
static constexpr int64_t n_ff       = 2;
static constexpr int64_t n_rows_max = 32; // rows per tile, NR1 of kernel_mul_mm_id

static int n_fail = 0;

static void check(bool ok, const std::string & what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what.c_str());
        n_fail++;
    }
}

struct op_params {
    int64_t   n_mats;
    int64_t   n_expert; // of the hint, 0 = no hint
    int64_t   n_used;
    int64_t   n_tokens;
    bool      broadcast = false;
    ggml_type type_b    = GGML_TYPE_F32;
    int64_t   k         = n_embd;
};

static ggml_context_ptr make_ctx(bool no_alloc) {
    ggml_init_params params = { /*.mem_size =*/ 8*1024*1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ no_alloc };
    return ggml_context_ptr(ggml_init(params));
}

static ggml_tensor * build_op(ggml_context * ctx, const op_params & p) {
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, p.k, n_ff, p.n_mats);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, p.type_b, p.k, p.broadcast ? 1 : p.n_used, p.n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.n_used, p.n_tokens);
    ggml_tensor * op  = ggml_mul_mat_id(ctx, as, b, ids);
    if (p.n_expert > 0) {
        op->src[3] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.n_used, p.n_tokens);
        ggml_set_op_params_i32(op, 4, (int32_t) p.n_expert);
    }
    return op;
}

static void test_eligibility() {
    struct eligibility_case {
        const char * name;
        op_params    params;
        bool         logical;
        bool         use_mm;
    };
    const std::vector<eligibility_case> cases = {
        { "1024 matrices, no hint",          { 1024,    0,  8,  32 }, false, true  },
        { "1024 matrices, hint not needed",  { 1024,  256,  8,  32 }, false, true  },
        { "1025 matrices, no hint",          { 1025,    0,  8,  32 }, false, false },
        { "1025 matrices",                   { 1025,  256,  8,  32 }, true,  true  },
        { "1025 matrices, 31 tokens",        { 1025,  256,  8,  31 }, true,  false },
        { "3072 matrices",                   { 3072,  256,  8,  32 }, true,  true  },
        { "3072 matrices, 31 tokens",        { 3072,  256,  8,  31 }, true,  false },
        { "3072 matrices, 128 tokens",       { 3072,  256,  8, 128 }, true,  true  },
        { "1024 experts",                    { 3072, 1024, 10,  32 }, true,  true  },
        { "too many experts",                { 3072, 1025,  8,  32 }, false, false },
        { "too much threadgroup memory",     { 3072, 1024, 16,  32 }, false, false },
        { "no map kernel for 7 experts",     { 3072,  256,  7,  32 }, false, false },
        { "F16 src1",                        { 3072,  256,  8,  32, false, GGML_TYPE_F16 }, false, false },
        { "too few columns",                 { 3072,  256,  8,  32, false, GGML_TYPE_F32, 32 }, true, false },
        // 32 KiB of threadgroup memory hold the map of up to 819 experts with 16 ids per token, or 630 with 22
        { "819 experts, 16 used",            { 3072,  819, 16,  32 }, true,  true  },
        { "820 experts, 16 used",            { 3072,  820, 16,  32 }, false, false },
        // the same limits without a hint, as for the experts of one layer in a preloaded bank
        { "256 matrices, 8 used, no hint",   {  256,    0,  8,  32 }, false, true  },
        { "256 matrices, 7 used, no hint",   {  256,    0,  7,  32 }, false, false },
        { "1024 matrices, 10 used, no hint", { 1024,    0, 10,  32 }, false, true  },
        { "1024 matrices, 16 used, no hint", { 1024,    0, 16,  32 }, false, false },
        { "819 matrices, 16 used, no hint",  {  819,    0, 16,  32 }, false, true  },
        { "820 matrices, 16 used, no hint",  {  820,    0, 16,  32 }, false, false },
        { "630 matrices, 22 used, no hint",  {  630,    0, 22,  32 }, false, true  },
        { "631 matrices, 22 used, no hint",  {  631,    0, 22,  32 }, false, false },
        // F16 src1 has no other path, so the device supports these ops only with use_mm
        { "F16 src1, 256 matrices, 8 used",   {  256,   0,  8,  32, false, GGML_TYPE_F16 }, false, true  },
        { "F16 src1, 256 matrices, 7 used",   {  256,   0,  7,  32, false, GGML_TYPE_F16 }, false, false },
        { "F16 src1, 819 matrices, 16 used",  {  819,   0, 16,  32, false, GGML_TYPE_F16 }, false, true  },
        { "F16 src1, 1024 matrices, 16 used", { 1024,   0, 16,  32, false, GGML_TYPE_F16 }, false, false },
    };
    for (const eligibility_case & c : cases) {
        ggml_context_ptr ctx = make_ctx(true);
        const ggml_tensor * op = build_op(ctx.get(), c.params);
        check(ggml_metal_op_mul_mat_id_use_logical(op) == c.logical, std::string(c.name) + ": use_logical");
        check(ggml_metal_op_mul_mat_id_use_mm(op, true) == c.use_mm, std::string(c.name) + ": use_mm");
        check(!ggml_metal_op_mul_mat_id_use_mm(op, false),           std::string(c.name) + ": use_mm without simdgroup matrices");
        check(ggml_metal_op_mul_mat_id_n_expert(op) == (c.logical ? c.params.n_expert : c.params.n_mats), std::string(c.name) + ": n_expert");
    }

    // the ids per token that have a map kernel
    for (int64_t n_used = 1; n_used <= 32; ++n_used) {
        const std::vector<int64_t> supported = { 1, 2, 4, 5, 6, 8, 9, 10, 16, 22 };
        const bool expected = std::find(supported.begin(), supported.end(), n_used) != supported.end();
        for (int64_t n_mats : { 256, 3072 }) {
            ggml_context_ptr ctx = make_ctx(true);
            const ggml_tensor * op = build_op(ctx.get(), { n_mats, n_mats > 1024 ? 256 : 0, n_used, 32 });
            check(ggml_metal_op_mul_mat_id_use_mm(op, true) == expected, std::to_string(n_mats) + " matrices, " + std::to_string(n_used) + " used: use_mm");
        }
    }

    // a hint that does not match the ids is not used
    ggml_context_ptr ctx = make_ctx(true);
    ggml_tensor * op = build_op(ctx.get(), { 3072, 256, 8, 32 });
    op->src[3] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 8, 31);
    check(!ggml_metal_op_mul_mat_id_use_logical(op), "logical ids of another shape");
    op->src[3] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 32);
    check(!ggml_metal_op_mul_mat_id_use_logical(op), "logical ids of another type");

    // the scratch depends on the experts, not on the depth of the bank
    const ggml_tensor * op_1025 = build_op(ctx.get(), { 1025, 256, 8, 128 });
    const ggml_tensor * op_3072 = build_op(ctx.get(), { 3072, 256, 8, 128 });
    const ggml_tensor * op_256  = build_op(ctx.get(), {  256,   0, 8, 128 });
    for (const ggml_tensor * t : { op_1025, op_3072 }) {
        check(ggml_metal_op_mul_mat_id_extra_tpe(t) == ggml_metal_op_mul_mat_id_extra_tpe(op_256), "scratch of the tiles");
        check(ggml_metal_op_mul_mat_id_extra_ids(t) == ggml_metal_op_mul_mat_id_extra_ids(op_256), "scratch of the entries");
    }
}

struct tile {
    int32_t im;    // matrix of src0
    int64_t first; // entry
    int64_t n;     // rows
};

struct row_map {
    std::vector<tile>    tiles;
    std::vector<int32_t> entries; // token*n_used + index of the id, -1 = padding
};

// what kernel_mul_mm_id_map0 writes, one expert at a time
static row_map map_rows(const ggml_tensor * op) {
    const bool    logical = ggml_metal_op_mul_mat_id_use_logical(op);
    const int32_t * ids   = (const int32_t *) op->src[2]->data;
    const int32_t * lids  = logical ? (const int32_t *) op->src[3]->data : ids;
    const int64_t n_rows  = ggml_nelements(op->src[2]);

    row_map res;
    for (int32_t e = 0; e < ggml_metal_op_mul_mat_id_n_expert(op); ++e) {
        const int64_t base = res.entries.size();
        int32_t im = e;
        for (int64_t i = 0; i < n_rows; ++i) {
            if (ids[i] != -1 && lids[i] == e) {
                im = ids[i];
                res.entries.push_back((int32_t) i);
            }
        }
        const int64_t n = (int64_t) res.entries.size() - base;
        for (int64_t k = 0; k < n; k += n_rows_max) {
            res.tiles.push_back({ im, base + k, std::min(n - k, n_rows_max) });
        }
        res.entries.push_back(-1);
    }
    return res;
}

// out = as[im] @ b for one row of the output
static void mul_row(const ggml_tensor * op, int32_t im, int64_t i, float * out) {
    const ggml_tensor * as = op->src[0];
    const ggml_tensor * b  = op->src[1];
    const int64_t n_used = op->src[2]->ne[0];
    const float * a_data = (const float *) as->data + im*n_embd*n_ff;
    const float * b_data = (const float *) b->data + (i/n_used*b->ne[1] + (i%n_used)%b->ne[1])*n_embd;
    for (int64_t r = 0; r < n_ff; ++r) {
        out[r] = 0.0f;
        for (int64_t c = 0; c < n_embd; ++c) {
            out[r] += a_data[r*n_embd + c]*b_data[c];
        }
    }
}

// skip: some ids are -1
static void test_map(const op_params & p, bool skip) {
    const std::string name = std::to_string(p.n_mats) + " matrices, " + std::to_string(p.n_expert) + " experts, " + std::to_string(p.n_used) + " used, " +
        std::to_string(p.n_tokens) + " tokens" + (p.broadcast ? ", broadcast" : "") + (skip ? ", skipped ids" : "");

    ggml_context_ptr ctx = make_ctx(false);
    ggml_tensor * op = build_op(ctx.get(), p);

    std::mt19937 rng(1234);
    for (ggml_tensor * t : { op->src[0], op->src[1] }) {
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = (float) (int32_t) (rng() % 17) - 8.0f;
        }
    }

    // the matrices of the experts are spread over the bank, from its last one down
    const int64_t n_expert = p.n_expert > 0 ? p.n_expert : p.n_mats;
    const int64_t stride   = p.n_mats/n_expert;
    int32_t * ids = (int32_t *) op->src[2]->data;
    for (int64_t i = 0; i < p.n_used*p.n_tokens; ++i) {
        // a few experts get many rows, others few or none, and a token can select one twice
        const int32_t e = rng() % 2 == 0 ? rng() % 3 : rng() % n_expert;
        const bool skipped = skip && rng() % 5 == 0;
        ids[i] = skipped ? -1 : (int32_t) (p.n_mats - 1 - e*stride);
        if (op->src[3] != nullptr) {
            ((int32_t *) op->src[3]->data)[i] = e;
        }
    }

    if (!ggml_metal_op_mul_mat_id_use_mm(op, true)) {
        check(p.n_tokens < n_rows_max, name + ": the rows are grouped from 32 tokens");
        return;
    }

    const row_map map = map_rows(op);
    check(sizeof(uint32_t)*(1 + 3*map.tiles.size()) <= ggml_metal_op_mul_mat_id_extra_tpe(op), name + ": the tiles fit the scratch");
    check(sizeof(int32_t)*map.entries.size()        <= ggml_metal_op_mul_mat_id_extra_ids(op), name + ": the entries fit the scratch");

    std::vector<float> ref(ggml_nelements(op), 0.0f);
    std::vector<float> out(ggml_nelements(op), 0.0f);
    std::vector<int>   n_written(p.n_used*p.n_tokens, 0);
    bool has_partial = false;
    bool has_full    = false;
    for (int64_t i = 0; i < p.n_used*p.n_tokens; ++i) {
        if (ids[i] != -1) {
            mul_row(op, ids[i], i, ref.data() + i*n_ff);
        }
    }
    for (const tile & t : map.tiles) {
        has_partial = has_partial || t.n < n_rows_max;
        has_full    = has_full || t.n == n_rows_max;
        for (int64_t j = 0; j < t.n; ++j) {
            const int32_t i = map.entries[t.first + j];
            if (i < 0) {
                check(false, name + ": a tile reads the padding");
                return;
            }
            mul_row(op, t.im, i, out.data() + i*n_ff);
            n_written[i]++;
        }
    }
    bool once = true;
    for (int64_t i = 0; i < p.n_used*p.n_tokens; ++i) {
        once = once && n_written[i] == (ids[i] != -1 ? 1 : 0);
    }
    check(once, name + ": every selected row is in one tile, the skipped ones in none");
    check(has_partial && has_full, name + ": has full and partial tiles");
    check(out == ref, name + ": the output matches the scalar one");
}

int main() {
    test_eligibility();

    for (int64_t n_mats : { 1024, 1025, 3072 }) {
        for (int64_t n_tokens : { 31, 32, 128 }) {
            for (bool broadcast : { false, true }) {
                for (bool skip : { false, true }) {
                    test_map({ n_mats, n_mats > 1024 ? 256 : 0, 8, n_tokens, broadcast }, skip);
                    test_map({ n_mats, n_mats > 1024 ? 1024 : 0, 10, n_tokens, broadcast }, skip);
                }
            }
        }
    }

    // the largest map without a hint
    test_map({ 819, 0, 16, 32 }, false);
    test_map({ 819, 0, 16, 128 }, true);

    if (n_fail > 0) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
