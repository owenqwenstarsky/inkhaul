#include "models.h"

// ViT with RMS norm, SwiGLU and 2D RoPE, then a 3x3 patch merge and a GELU MLP
// the output is the whole token block: [START] ([IMAGE]*n_llm_w [NEWLINE])*n_llm_h [END]
// ref: inference/vision.py and inference/image_processor.py of DeepSeek-V4.1-Flash
ggml_cgraph * mtmd_graph_deepseek41v::build() {
    const int n_merge = hparams.n_merge;
    const int n_llm_w = MTMD_ALIGN(n_patches_x, n_merge) / n_merge;
    const int n_llm_h = MTMD_ALIGN(n_patches_y, n_merge) / n_merge;

    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches * 4);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    ggml_tensor * layout_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, dsv41_n_block_tokens(n_llm_w, n_llm_h));
    ggml_set_name(layout_idx, "layout_idx");
    ggml_set_input(layout_idx);

    int sections[4] = { d_head/4, d_head/4, 0, 0 };
    auto add_pos = [&](ggml_tensor * x, const mtmd_layer &) {
        return ggml_rope_multi(ctx0, x, positions, nullptr,
            d_head/2, sections, GGML_ROPE_TYPE_VISION, 0, hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };

    ggml_tensor * cur = build_inp();
    cur = build_vit(cur, n_patches, NORM_TYPE_RMS, hparams.ffn_op, nullptr, add_pos);
    cb(cur, "vit_out", -1);

    // zero-pad the patch grid to a multiple of n_merge
    cur = ggml_reshape_3d(ctx0, cur, n_embd, n_patches_x, n_patches_y);
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 2, 0, 1, 3)); // [n_patches_x, n_patches_y, n_embd]
    cur = ggml_pad(ctx0, cur, n_llm_w * n_merge - n_patches_x, n_llm_h * n_merge - n_patches_y, 0, 0);

    // im2col only reads the shape of the kernel, the output is [n_embd * n_merge * n_merge, n_llm_w, n_llm_h]
    ggml_tensor * kernel = ggml_view_3d(ctx0, cur, n_merge, n_merge, n_embd,
            ggml_row_size(cur->type, n_merge), ggml_row_size(cur->type, n_merge * n_merge), 0);
    cur = ggml_im2col(ctx0, kernel, cur, n_merge, n_merge, 0, 0, 1, 1, true, GGML_TYPE_F32);
    cur = ggml_reshape_2d(ctx0, cur, cur->ne[0], n_llm_w * n_llm_h);
    cb(cur, "patch_merge", -1);

    cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_2_w, model.mm_2_b, FFN_GELU_ERF, -1);
    cb(cur, "projected", -1);

    // the row order is the one of layout_idx
    for (ggml_tensor * tok : { model.token_embd_img_start, model.token_embd_img_end, model.image_newline }) {
        tok = ggml_reshape_2d(ctx0, tok, cur->ne[0], 1);
        if (tok->type != cur->type) {
            tok = ggml_cast(ctx0, tok, cur->type);
        }
        cur = ggml_concat(ctx0, cur, tok, 1);
    }
    cur = ggml_get_rows(ctx0, cur, layout_idx);
    cb(cur, "token_block", -1);

    ggml_build_forward_expand(gf, cur);
    return gf;
}
