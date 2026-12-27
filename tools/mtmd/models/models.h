#pragma once

#include "../mtmd-graph.h"

#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

/*
 * IMPORTANT: The mtmd module does NOT accept pull requests that are fully or predominantly AI-generated.
 * We encourage human contributors to ensure the quality and reliability of the codebase.
 */

struct mtmd_graph_inkling2v : mtmd_graph {
    using mtmd_graph::mtmd_graph;
    ggml_cgraph * build() override;
};

struct mtmd_graph_qwen3vl : mtmd_graph {
    using mtmd_graph::mtmd_graph;
    ggml_cgraph * build() override;
};

struct mtmd_graph_hy_v4 : mtmd_graph {
    using mtmd_graph::mtmd_graph;
    ggml_cgraph * build() override;
};

struct mtmd_graph_deepseek41v : mtmd_graph {
    using mtmd_graph::mtmd_graph;
    ggml_cgraph * build() override;
};
