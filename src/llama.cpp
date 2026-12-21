#include "llama.h"

#include "llama-impl.h"
#include "llama-version.h"

#include "llama-context.h"
#include "llama-mmap.h"
#include "llama-vocab.h"
#include "llama-model-loader.h"
#include "llama-model-saver.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

//
// interface implementation
//

const char * llama_flash_attn_type_name(enum llama_flash_attn_type flash_attn_type) {
    switch (flash_attn_type) {
        case LLAMA_FLASH_ATTN_TYPE_AUTO:
            return "auto";
        case LLAMA_FLASH_ATTN_TYPE_DISABLED:
            return "disabled";
        case LLAMA_FLASH_ATTN_TYPE_ENABLED:
            return "enabled";
    }
    GGML_ABORT("fatal error");
}

const char * llama_load_mode_name(enum llama_load_mode load_mode) {
    switch (load_mode) {
        case LLAMA_LOAD_MODE_AUTO:
            return "auto";
        case LLAMA_LOAD_MODE_NONE:
            return "none";
        case LLAMA_LOAD_MODE_MMAP:
            return "mmap";
        case LLAMA_LOAD_MODE_MLOCK:
            return "mlock";
        case LLAMA_LOAD_MODE_MMAP_MLOCK:
            return "mmap+mlock";
        case LLAMA_LOAD_MODE_DIRECT_IO:
            return "dio";
    }
    GGML_ABORT("fatal error");
}

enum llama_load_mode llama_load_mode_from_str(const char * str) {
    if (std::strcmp(str, "auto")       == 0) { return LLAMA_LOAD_MODE_AUTO;       }
    if (std::strcmp(str, "none")       == 0) { return LLAMA_LOAD_MODE_NONE;       }
    if (std::strcmp(str, "mmap")       == 0) { return LLAMA_LOAD_MODE_MMAP;       }
    if (std::strcmp(str, "mlock")      == 0) { return LLAMA_LOAD_MODE_MLOCK;      }
    if (std::strcmp(str, "mmap+mlock") == 0) { return LLAMA_LOAD_MODE_MMAP_MLOCK; }
    if (std::strcmp(str, "dio")        == 0) { return LLAMA_LOAD_MODE_DIRECT_IO;  }
    GGML_ABORT("unknown load mode: %s", str);
}

struct llama_sampler_chain_params llama_sampler_chain_default_params() {
    struct llama_sampler_chain_params result = {
        /*.no_perf =*/ true,
    };

    return result;
}

size_t llama_max_devices(void) {
    return 16;
}

size_t llama_max_tensor_buft_overrides() {
    return 4096;
}

bool llama_supports_mmap(void) {
    return llama_mmap::SUPPORTED;
}

bool llama_supports_mlock(void) {
    return llama_mlock::SUPPORTED;
}

bool llama_supports_gpu_offload(void) {
    if (!ggml_backend_reg_count()) {
        ggml_backend_load_all();
    }
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr ||
           ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU) != nullptr ||
           llama_supports_rpc();
}

bool llama_supports_rpc(void) {
    if (!ggml_backend_reg_count()) {
        ggml_backend_load_all();
    }
    return ggml_backend_reg_by_name("RPC") != nullptr;
}

const char * llama_version(void) {
    return LLAMA_VERSION;
}

void llama_backend_init(void) {
    ggml_time_init();

    // needed to initialize f16 tables
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    if (!ggml_backend_reg_count()) {
        ggml_backend_load_all();
    }
}

void llama_numa_init(enum ggml_numa_strategy numa) {
    if (numa != GGML_NUMA_STRATEGY_DISABLED) {
        auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        GGML_ASSERT(dev && "CPU backend is not loaded");
        auto * reg = ggml_backend_dev_backend_reg(dev);
        auto * numa_init_fn = (decltype(ggml_numa_init) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_numa_init");
        if (numa_init_fn) {
            numa_init_fn(numa);
        }
    }
}

void llama_backend_free(void) {
    ggml_quantize_free();
}

int64_t llama_time_us(void) {
    return ggml_time_us();
}

// returns true on success
static bool llama_prepare_model_devices(const llama_model_params & params, llama_model * model) {
    ggml_backend_dev_t store = params.longhaul_store;
    if (store != nullptr) {
        const auto type = ggml_backend_dev_type(store);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(store);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            LLAMA_LOG_ERROR("%s: the LongHaul store %s is not a GPU\n", __func__, ggml_backend_dev_name(store));
            return false;
        }
        if (reg != nullptr && strcmp(ggml_backend_reg_name(reg), "RPC") == 0) {
            LLAMA_LOG_ERROR("%s: the LongHaul store %s is an RPC device, it must be a local GPU\n", __func__, ggml_backend_dev_name(store));
            return false;
        }
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR || params.split_mode == LLAMA_SPLIT_MODE_EXPERT) {
            LLAMA_LOG_ERROR("%s: the LongHaul store needs split_mode = layer or none\n", __func__);
            return false;
        }
        if (params.devices) {
            for (ggml_backend_dev_t * dev = params.devices; *dev; ++dev) {
                if (*dev == store) {
                    LLAMA_LOG_ERROR("%s: the LongHaul store %s must not be a device of the model, leave it out of the devices\n", __func__, ggml_backend_dev_name(store));
                    return false;
                }
            }
        }
    }

    // create list of devices to use with this model
    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        // one meta device over the given devices, or over all GPUs (RPC first, like the other modes)
        std::vector<ggml_backend_dev_t> devs;
        if (params.devices) {
            for (ggml_backend_dev_t * dev = params.devices; *dev; ++dev) {
                devs.push_back(*dev);
            }
        } else {
            std::vector<ggml_backend_dev_t> rpc;
            std::vector<ggml_backend_dev_t> gpus;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                const auto type = ggml_backend_dev_type(dev);
                if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    continue;
                }
                const bool is_rpc = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) == std::string("RPC");
                (is_rpc ? rpc : gpus).push_back(dev);
            }
            devs = rpc;
            devs.insert(devs.end(), gpus.begin(), gpus.end());
        }
        if (devs.empty()) {
            LLAMA_LOG_ERROR("%s: LLAMA_SPLIT_MODE_TENSOR needs >= 1 GPU devices\n", __func__);
            return false;
        }
        if (devs.size() > GGML_BACKEND_META_MAX_DEVICES) {
            LLAMA_LOG_ERROR("%s: LLAMA_SPLIT_MODE_TENSOR supports at most %d devices\n", __func__, GGML_BACKEND_META_MAX_DEVICES);
            return false;
        }
        // the servers sum between each other only when every device is an RPC device
        size_t n_rpc = 0;
        for (ggml_backend_dev_t dev : devs) {
            n_rpc += ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) == std::string("RPC");
        }
        if (n_rpc > 0 && n_rpc < devs.size()) {
            LLAMA_LOG_WARN("%s: RPC and local devices are mixed, so the sums of every layer go through this process (slow); "
                "run an RPC server on this machine too and give only RPC devices, e.g. -dev RPC0,RPC1\n", __func__);
        }
        LLAMA_LOG_INFO("%s: creating a meta device for tensor parallelism from %zu devices:\n", __func__, devs.size());
        for (size_t i = 0; i < devs.size(); ++i) {
            LLAMA_LOG_INFO("%s: - device %zu: %s (%s)\n", __func__, i, ggml_backend_dev_name(devs[i]), ggml_backend_dev_description(devs[i]));
        }
        model->get_split_state_ud.n_devices = devs.size();
        model->get_split_state_ud.model     = model;
        model->devices.push_back({
            true, ggml_backend_meta_device(devs.data(), devs.size(), llama_meta_device_get_split_state, &model->get_split_state_ud)
        });
    } else if (params.devices) {
        for (ggml_backend_dev_t * dev = params.devices; *dev; ++dev) {
            model->devices.push_back({false, *dev});
        }
    } else {
        // default device selection

        // build list of available devices
        std::vector<llama_device> gpus;
        std::vector<llama_device> igpus;
        std::vector<llama_device> rpc_servers;

        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (dev == store) {
                continue;
            }
            switch (ggml_backend_dev_type(dev)) {
                case GGML_BACKEND_DEVICE_TYPE_CPU:
                case GGML_BACKEND_DEVICE_TYPE_ACCEL:
                    // skip CPU backends since they are handled separately
                    break;

                case GGML_BACKEND_DEVICE_TYPE_GPU: {
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                    if (ggml_backend_reg_name(reg) == std::string("RPC")) {
                        rpc_servers.push_back({false, dev});
                    } else {
                        // check if there is already a GPU with the same device id
                        ggml_backend_dev_props props;
                        ggml_backend_dev_get_props(dev, &props);
                        auto it = std::find_if(gpus.begin(), gpus.end(), [&props](const llama_device & d) {
                            ggml_backend_dev_props d_props;
                            ggml_backend_dev_get_props(d.dev, &d_props);
                            if (props.device_id && d_props.device_id) {
                                return strcmp(props.device_id, d_props.device_id) == 0;
                            }
                            return false;
                        });

                        if (it != gpus.end()) {
                            LLAMA_LOG_INFO("%s: skipping device %s (%s) with id %s - already using device %s (%s) with the same id\n",
                                    __func__,
                                    ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                                    props.device_id ? props.device_id : "unknown id",
                                    ggml_backend_dev_name(it->dev), ggml_backend_dev_description(it->dev));
                        } else {
                            gpus.push_back({false, dev});
                        }
                    }
                    break;
                }

                case GGML_BACKEND_DEVICE_TYPE_IGPU:
                    // igpus.empty() - workaround for integrated devices seen by multiple backends
                    // ref: https://github.com/ggml-org/llama.cpp/pull/23897
                    // ggml_backend_dev_backend_reg - allow devices of the same backend regardless if integrated
                    // ref: https://github.com/ggml-org/llama.cpp/pull/23897#issuecomment-5264222997
                    if (igpus.empty() || ggml_backend_dev_backend_reg(dev) == ggml_backend_dev_backend_reg(igpus.back().dev)) {
                        igpus.push_back({false, dev});
                    }
                    break;
                case GGML_BACKEND_DEVICE_TYPE_META:
                    GGML_ABORT("fatal error");
            }
        }

        // add RPC servers at the front of the list to minimize network transfers
        model->devices.insert(model->devices.begin(), rpc_servers.begin(), rpc_servers.end());

        // add GPUs
        model->devices.insert(model->devices.end(), gpus.begin(), gpus.end());

        // add integrated GPUs only if no discrete GPUs were found
        // (RPC servers do not count, otherwise the local iGPU would be dropped on iGPU+RPC setups)
        if (gpus.empty()) {
            model->devices.insert(model->devices.end(), igpus.begin(), igpus.end());
        }
    }

    // kv_gpu: a device for the KV cache and the attention of the full-attention layers, it gets no layers
    if (params.kv_gpu >= 0) {
        if (params.kv_gpu >= (int) model->devices.size()) {
            LLAMA_LOG_ERROR("%s: invalid value for kv_gpu: %d (available devices: %zu)\n", __func__, params.kv_gpu, model->devices.size());
            return false;
        }
        if (params.split_mode != LLAMA_SPLIT_MODE_LAYER && params.split_mode != LLAMA_SPLIT_MODE_NONE) {
            LLAMA_LOG_ERROR("%s: kv_gpu needs split_mode = layer or none\n", __func__);
            return false;
        }
        if (params.split_mode == LLAMA_SPLIT_MODE_NONE && params.main_gpu == params.kv_gpu) {
            LLAMA_LOG_ERROR("%s: kv_gpu must not be the main_gpu, which holds the layers\n", __func__);
            return false;
        }
        model->kv_dev = model->devices[params.kv_gpu].dev;
    }
    if (params.tokenize_on_kv_gpu && model->kv_dev == nullptr) {
        LLAMA_LOG_ERROR("%s: tokenize_on_kv_gpu needs kv_gpu\n", __func__);
        return false;
    }

    // if using single GPU mode, remove all except the main GPU
    if (params.split_mode == LLAMA_SPLIT_MODE_NONE && !model->devices.empty()) {
        if (params.main_gpu < 0) {
            model->devices.clear();
        } else {
            if (params.main_gpu >= (int)model->devices.size()) {
                LLAMA_LOG_ERROR("%s: invalid value for main_gpu: %d (available devices: %zu)\n", __func__, params.main_gpu, model->devices.size());
                return false;
            }
            llama_device main_gpu = model->devices[params.main_gpu];
            model->devices.clear();
            model->devices.push_back(main_gpu);
        }
        // the KV device stays, last
        if (model->kv_dev != nullptr) {
            model->devices.push_back({false, model->kv_dev});
        }
    }

    if (model->kv_dev != nullptr) {
        size_t n_layer_devs = 0;
        for (const auto & dev : model->devices) {
            n_layer_devs += dev.dev != model->kv_dev;
        }
        if (n_layer_devs == 0) {
            LLAMA_LOG_ERROR("%s: kv_gpu needs another device for the layers\n", __func__);
            return false;
        }
        LLAMA_LOG_INFO("%s: the KV cache and the attention of the full-attention layers are on %s, it holds no layers\n",
                __func__, ggml_backend_dev_name(model->kv_dev));
    }

    // the expert split keeps all devices, main_gpu is the device of the layers
    if (params.split_mode == LLAMA_SPLIT_MODE_EXPERT && (params.main_gpu < 0 || params.main_gpu >= (int) model->devices.size())) {
        LLAMA_LOG_ERROR("%s: invalid value for main_gpu with split_mode = expert: %d (available devices: %zu)\n", __func__, params.main_gpu, model->devices.size());
        return false;
    }

    if (store != nullptr) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(store, &props);
        // a second handle of the same GPU (same device id) would hold the store and the layers in one memory
        for (const auto & dev : model->devices) {
            ggml_backend_dev_props d_props;
            ggml_backend_dev_get_props(dev.dev, &d_props);
            if (props.device_id && d_props.device_id && strcmp(props.device_id, d_props.device_id) == 0) {
                LLAMA_LOG_ERROR("%s: the LongHaul store %s is the same GPU as %s (id %s), use a second GPU\n", __func__,
                        ggml_backend_dev_name(store), ggml_backend_dev_name(dev.dev), props.device_id);
                return false;
            }
        }
        LLAMA_LOG_INFO("%s: LongHaul store on device %s (%s) - %zu MiB free, it holds no layers\n", __func__,
                ggml_backend_dev_name(store), ggml_backend_dev_description(store), props.memory_free/1024/1024);
    }

    for (const auto & dev : model->devices) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev.dev, &props);
        LLAMA_LOG_INFO("%s: using device %s (%s) (%s) - %zu MiB free\n", __func__,
                ggml_backend_dev_name(dev.dev), ggml_backend_dev_description(dev.dev),
                props.device_id ? props.device_id : "unknown id",
                props.memory_free/1024/1024);
    }

    return true;
}

// Returns 0 on success, -1 on error, and -2 on cancellation via llama_progress_callback
static std::pair<int, llama_model *> llama_model_load(struct gguf_context * metadata, llama_model_set_tensor_data_t set_tensor_data, void * set_tensor_data_ud,
        const std::string & fname, std::vector<std::string> & splits, FILE * file, llama_model_params & params) {
    try {
        llama_model_loader ml(metadata, set_tensor_data, set_tensor_data_ud, fname, splits, file, params.load_mode,
            params.check_tensors, params.no_alloc, params.kv_overrides, params.tensor_buft_overrides);

        ml.lazy.mode = params.lazy_mode;

        ml.print_info();
        std::unique_ptr<llama_model> model_ptr(llama_model_create(ml, params));

        bool ok = llama_prepare_model_devices(params, model_ptr.get());
        if (!ok) {
            return {-1, nullptr};
        }

        auto * model = dynamic_cast<llama_model_base *>(model_ptr.get());
        if (model == nullptr) {
            GGML_ABORT("fatal error: model does not implement llama_model_base");
        }

        // loading time will be recalculated after the first eval, so
        // we take page faults deferred by mmap() into consideration
        model->t_load_us = 0;
        time_meas tm(model->t_load_us);

        model->t_start_us = tm.t_start_us;

        model->hparams.vocab_only = params.vocab_only;

        try {
            model->load_hparams(ml);
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model hyperparameters: " + std::string(e.what()));
        }
        if (model->arch == LLM_ARCH_CLIP) {
            throw std::runtime_error("CLIP cannot be used as main model, use it with --mmproj instead");
        }
        try {
            model->load_vocab(ml);
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model vocabulary: " + std::string(e.what()));
        }

        model->load_stats(ml);
        model->print_info();

        if (params.vocab_only) {
            LLAMA_LOG_INFO("%s: vocab only - skipping tensors\n", __func__);
            return {0, model_ptr.release()};
        }

        if (!model->load_tensors(ml)) {
            return {-2, nullptr};
        }
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
            model->log_tensor_split();
        }
        // not for a model that only simulates its allocations (e.g. the memory measurements of --fit)
        if (params.tokenize_on_kv_gpu && !params.no_alloc) {
            llama_vocab_set_remote(model->vocab, model->kv_dev, fname);
        }

        return {0, model_ptr.release()};
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading model: %s\n", __func__, err.what());
        return {-1, nullptr};
    }
}

static struct llama_model * llama_model_load_from_file_impl(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & path_model,
        std::vector<std::string> & splits,
        FILE * file,
        struct llama_model_params params) {
    {
        int n_sources_defined = 0;
        if (metadata != nullptr) {
            n_sources_defined++;
        }
        if (!path_model.empty()) {
            n_sources_defined++;
        }
        if (file != nullptr) {
            n_sources_defined++;
        }
        if (n_sources_defined != 1) {
            LLAMA_LOG_ERROR("%s: exactly one out metadata, path_model, and file must be defined\n", __func__);
            return nullptr;
        }
    }
    // TODO: remove
    ggml_time_init();

    if (!params.vocab_only && ggml_backend_reg_count() == 0) {
        LLAMA_LOG_ERROR("%s: no backends are loaded. hint: use ggml_backend_load() or ggml_backend_load_all() to load a backend before calling this function\n", __func__);
        return nullptr;
    }

    unsigned cur_percentage = 0;
    if (params.progress_callback == NULL) {
        params.progress_callback_user_data = &cur_percentage;
        params.progress_callback = [](float progress, void * ctx) {
            unsigned * cur_percentage_p = (unsigned *) ctx;
            unsigned percentage = (unsigned) (100 * progress);
            while (percentage > *cur_percentage_p) {
                *cur_percentage_p = percentage;
                LLAMA_LOG_CONT(".");
                if (percentage >= 100) {
                    LLAMA_LOG_CONT("\n");
                }
            }
            return true;
        };
    }

    const auto [status, model] = llama_model_load(metadata, set_tensor_data, set_tensor_data_ud, path_model, splits, file, params);
    GGML_ASSERT(status <= 0);
    if (status < 0) {
        if (status == -1) {
            LLAMA_LOG_ERROR("%s: failed to load model\n", __func__);
        } else if (status == -2) {
            LLAMA_LOG_INFO("%s: cancelled model load\n", __func__);
        }

        if (model) {
            llama_model_free(model);
        }
        return nullptr;
    }

    return model;
}

struct llama_model * llama_model_init_from_user(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        struct llama_model_params params) {
    GGML_ASSERT(metadata != nullptr);
    std::string path_model;
    std::vector<std::string> splits = {};
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.use_extra_bufts = false;
    return llama_model_load_from_file_impl(metadata, set_tensor_data, set_tensor_data_ud, path_model, splits, /*file*/ nullptr, params);
}

struct llama_model * llama_model_load_from_file(
        const char * path_model,
        struct llama_model_params params) {
    std::vector<std::string> splits = {};
    return llama_model_load_from_file_impl(nullptr, nullptr, nullptr, path_model, splits, /*file*/ nullptr, params);
}

struct llama_model * llama_model_load_from_splits(
        const char ** paths,
        size_t n_paths,
        struct llama_model_params params) {
    std::vector<std::string> splits;
    if (n_paths == 0) {
        LLAMA_LOG_ERROR("%s: list of splits is empty\n", __func__);
        return nullptr;
    }
    splits.reserve(n_paths);
    for (size_t i = 0; i < n_paths; ++i) {
        splits.push_back(paths[i]);
    }
    return llama_model_load_from_file_impl(nullptr, nullptr, nullptr, splits.front(), splits, /*file*/ nullptr, params);
}

struct llama_model * llama_model_load_from_file_ptr(FILE * file, struct llama_model_params params) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }
    std::string path_model;
    std::vector<std::string> splits = {};
    return llama_model_load_from_file_impl(nullptr, nullptr, nullptr, path_model, splits, file, params);
}

void llama_model_save_to_file(const struct llama_model * model, const char * path_model) {
    llama_model_saver ms(model);
    ms.add_kv_from_model();
    ms.add_tensors_from_model();
    ms.save(path_model);
}

void llama_model_save_with_meta(const struct llama_model * model, const struct gguf_context * meta, const char * path_model) {
    gguf_context_ptr ctx(gguf_init_empty());
    gguf_set_kv(ctx.get(), meta);
    for (const auto & [name, t] : model->tensors_by_name) {
        if (gguf_find_tensor(ctx.get(), name.c_str()) < 0) {
            gguf_add_tensor(ctx.get(), t);
        }
    }
    gguf_write_to_file(ctx.get(), path_model, false);
}

//
// chat templates
//

// the built-in (non-jinja) templates are removed, chat templates go through the jinja engine in common
int32_t llama_chat_apply_template(
                              const char * tmpl,
         const struct llama_chat_message * chat,
                                  size_t   n_msg,
                                    bool   add_ass,
                                    char * buf,
                                 int32_t   length) {
    GGML_UNUSED(tmpl);
    GGML_UNUSED(chat);
    GGML_UNUSED(n_msg);
    GGML_UNUSED(add_ass);
    GGML_UNUSED(buf);
    GGML_UNUSED(length);
    return -1;
}

int32_t llama_chat_builtin_templates(const char ** output, size_t len) {
    GGML_UNUSED(output);
    GGML_UNUSED(len);
    return 0;
}

//
// model split
//

int32_t llama_split_path(
    char * split_path,
    size_t maxlen,
    const char * path_prefix,
    int32_t split_no,
    int32_t split_count) {

    static const char * const SPLIT_PATH_FORMAT = "%s-%05d-of-%05d.gguf";

    const int written = snprintf(
        split_path,
        maxlen,
        SPLIT_PATH_FORMAT,
        path_prefix,
        split_no + 1,
        split_count
    );

    if (written < 0 || (size_t) written >= maxlen) {
        return 0;
    }

    return (int32_t) written;
}

int32_t llama_split_prefix(
    char * split_prefix,
    size_t maxlen,
    const char * split_path,
    int32_t split_no,
    int32_t split_count) {

    const std::string str_split_path(split_path);

    char postfix[32];
    snprintf(postfix, sizeof(postfix), "-%05d-of-%05d.gguf", split_no + 1, split_count);

    const std::string str_postfix(postfix);
    if (str_split_path.size() <= str_postfix.size()) {
        return 0;
    }

    const size_t size_prefix = str_split_path.size() - str_postfix.size();

    if (str_split_path.compare(size_prefix, std::string::npos, str_postfix) == 0) {
        const size_t copy_len = std::min(size_prefix + 1, maxlen);
        snprintf(split_prefix, copy_len, "%s", split_path);

        return (int32_t) size_prefix;
    }

    return 0;
}

const char * llama_print_system_info(void) {
    static std::string s;
    s.clear(); // Clear the string, since it's static, otherwise it will accumulate data from previous calls.

    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        auto * reg = ggml_backend_reg_get(i);
        auto * get_features_fn = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
        if (get_features_fn) {
            ggml_backend_feature * features = get_features_fn(reg);
            s += ggml_backend_reg_name(reg);
            s += " : ";
            for (; features->name; features++) {
                s += features->name;
                s += " = ";
                s += features->value;
                s += " | ";
            }
        }
    }

    return s.c_str();
}

