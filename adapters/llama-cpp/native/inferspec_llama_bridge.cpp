#include "inferspec_llama_bridge.h"

#include "ggml-backend.h"
#include "llama.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {

constexpr uint32_t kAbiVersion = 1;
constexpr uint32_t kContext = 4;
constexpr uint32_t kVocabulary = 3;
constexpr uint32_t kMaximumTokens = 5;

static_assert(sizeof(float) == sizeof(uint32_t));
static_assert(std::is_same<llama_token, int32_t>::value);

std::atomic<uint64_t> g_model_load_count{0};
std::once_flag g_backend_once;

void discard_log(enum ggml_log_level, const char *, void *) {}

float float_from_bits(uint32_t bits) {
    float value = 0.0f;
    static_assert(sizeof(value) == sizeof(bits));
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t float_bits(float value) {
    uint32_t bits = 0;
    static_assert(sizeof(value) == sizeof(bits));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

class owned_file {
  public:
    explicit owned_file(intptr_t handle) {
#if defined(_WIN32)
        const auto native = reinterpret_cast<HANDLE>(handle);
        const int descriptor = _open_osfhandle(handle, _O_RDONLY | _O_BINARY);
        if (descriptor < 0) {
            CloseHandle(native);
            return;
        }
        file_ = _fdopen(descriptor, "rb");
        if (file_ == nullptr) {
            _close(descriptor);
        }
#else
        const int descriptor = static_cast<int>(handle);
        file_ = fdopen(descriptor, "rb");
        if (file_ == nullptr) {
            close(descriptor);
        }
#endif
    }

    owned_file(const owned_file &) = delete;
    owned_file & operator=(const owned_file &) = delete;

    ~owned_file() {
        if (file_ != nullptr) {
            fclose(file_);
        }
    }

    FILE * get() const { return file_; }

  private:
    FILE * file_ = nullptr;
};

struct model_deleter {
    void operator()(llama_model * model) const { llama_model_free(model); }
};

struct context_deleter {
    void operator()(llama_context * context) const { llama_free(context); }
};

using model_ptr = std::unique_ptr<llama_model, model_deleter>;
using context_ptr = std::unique_ptr<llama_context, context_deleter>;

bool valid_input(const inferspec_llama_input & input) {
    if (input.prompt_length == 0 || input.prompt_length > kContext ||
        input.new_tokens > kContext ||
        input.prompt_length + (input.new_tokens == 0 ? 0 : input.new_tokens - 1) > kContext) {
        return false;
    }
    for (uint32_t index = 0; index < input.prompt_length; ++index) {
        if (input.tokens[index] < 0 || input.tokens[index] >= static_cast<int32_t>(kVocabulary)) {
            return false;
        }
    }
    return input.rope_base_bits == float_bits(10'000.0f);
}

bool initialize_backend(inferspec_llama_effective_evidence & evidence) {
    std::call_once(g_backend_once, [] {
        llama_log_set(discard_log, nullptr);
        llama_backend_init();
    });
    const size_t count = ggml_backend_dev_count();
    size_t cpu_count = 0;
    for (size_t index = 0; index < count; ++index) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(index)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            ++cpu_count;
        }
    }
    evidence.device_count = static_cast<uint32_t>(count);
    evidence.cpu_device_count = static_cast<uint32_t>(cpu_count);
    evidence.gpu_offload = llama_supports_gpu_offload() ? 1U : 0U;
    evidence.rpc = llama_supports_rpc() ? 1U : 0U;
    return count == 1 && cpu_count == 1 && evidence.gpu_offload == 0 && evidence.rpc == 0;
}

llama_model_params model_parameters(
    std::array<ggml_backend_dev_t, 2> & devices,
    inferspec_llama_submitted_evidence & evidence) {
    devices = {ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr};
    llama_model_params params = llama_model_default_params();
    params.devices = devices.data();
    params.tensor_buft_overrides = nullptr;
    params.n_gpu_layers = 0;
    params.split_mode = LLAMA_SPLIT_MODE_NONE;
    params.main_gpu = 0;
    params.tensor_split = nullptr;
    params.progress_callback = nullptr;
    params.progress_callback_user_data = nullptr;
    params.kv_overrides = nullptr;
    params.vocab_only = false;
    params.use_mmap = false;
    params.use_direct_io = false;
    params.use_mlock = false;
    params.check_tensors = true;
    params.use_extra_bufts = false;
    params.no_host = false;
    params.no_alloc = false;

    evidence.model_devices = params.devices != nullptr && params.devices[0] != nullptr &&
                                     params.devices[1] == nullptr
                                 ? 1U
                                 : 0U;
    evidence.gpu_layers = params.n_gpu_layers;
    evidence.split_mode = static_cast<int32_t>(params.split_mode);
    evidence.main_gpu = params.main_gpu;
    evidence.null_tensor_buffer_overrides = params.tensor_buft_overrides == nullptr ? 1U : 0U;
    evidence.null_tensor_split = params.tensor_split == nullptr ? 1U : 0U;
    evidence.null_progress_callback = params.progress_callback == nullptr ? 1U : 0U;
    evidence.null_progress_user_data = params.progress_callback_user_data == nullptr ? 1U : 0U;
    evidence.null_metadata_overrides = params.kv_overrides == nullptr ? 1U : 0U;
    evidence.vocabulary_only = params.vocab_only ? 1U : 0U;
    evidence.mmap = params.use_mmap ? 1U : 0U;
    evidence.direct_io = params.use_direct_io ? 1U : 0U;
    evidence.mlock = params.use_mlock ? 1U : 0U;
    evidence.check_tensors = params.check_tensors ? 1U : 0U;
    evidence.extra_buffers = params.use_extra_bufts ? 1U : 0U;
    evidence.no_host = params.no_host ? 1U : 0U;
    evidence.no_allocation = params.no_alloc ? 1U : 0U;
    return params;
}

llama_context_params context_parameters(
    const inferspec_llama_input & input,
    inferspec_llama_submitted_evidence & evidence) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx = kContext;
    params.n_batch = input.prompt_length;
    params.n_ubatch = input.prompt_length;
    params.n_seq_max = 1;
    params.n_rs_seq = 0;
    params.n_outputs_max = 1;
    params.n_threads = 1;
    params.n_threads_batch = 1;
    params.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_NONE;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    params.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.rope_freq_base = float_from_bits(input.rope_base_bits);
    params.rope_freq_scale = 1.0f;
    params.yarn_ext_factor = 0.0f;
    params.yarn_attn_factor = 1.0f;
    params.yarn_beta_fast = 0.0f;
    params.yarn_beta_slow = 0.0f;
    params.yarn_orig_ctx = kContext;
    params.defrag_thold = 0.0f;
    params.cb_eval = nullptr;
    params.cb_eval_user_data = nullptr;
    params.type_k = GGML_TYPE_F32;
    params.type_v = GGML_TYPE_F32;
    params.abort_callback = nullptr;
    params.abort_callback_data = nullptr;
    params.embeddings = false;
    params.offload_kqv = false;
    params.no_perf = true;
    params.op_offload = false;
    params.swa_full = true;
    params.kv_unified = false;
    params.samplers = nullptr;
    params.n_samplers = 0;
    params.ctx_other = nullptr;

    evidence.context = params.n_ctx;
    evidence.batch = params.n_batch;
    evidence.microbatch = params.n_ubatch;
    evidence.sequences = params.n_seq_max;
    evidence.recurrent_snapshots = params.n_rs_seq;
    evidence.maximum_outputs = params.n_outputs_max;
    evidence.threads = params.n_threads;
    evidence.batch_threads = params.n_threads_batch;
    evidence.context_type = static_cast<int32_t>(params.ctx_type);
    evidence.rope_scaling_type = static_cast<int32_t>(params.rope_scaling_type);
    evidence.pooling_type = static_cast<int32_t>(params.pooling_type);
    evidence.attention_type = static_cast<int32_t>(params.attention_type);
    evidence.flash_attention_type = static_cast<int32_t>(params.flash_attn_type);
    evidence.rope_base_bits = float_bits(params.rope_freq_base);
    evidence.rope_scale_bits = float_bits(params.rope_freq_scale);
    evidence.yarn_extension_bits = float_bits(params.yarn_ext_factor);
    evidence.yarn_attention_bits = float_bits(params.yarn_attn_factor);
    evidence.yarn_beta_fast_bits = float_bits(params.yarn_beta_fast);
    evidence.yarn_beta_slow_bits = float_bits(params.yarn_beta_slow);
    evidence.yarn_original_context = params.yarn_orig_ctx;
    evidence.defragmentation_bits = float_bits(params.defrag_thold);
    evidence.null_evaluation_callback = params.cb_eval == nullptr ? 1U : 0U;
    evidence.null_evaluation_user_data = params.cb_eval_user_data == nullptr ? 1U : 0U;
    evidence.key_type = static_cast<int32_t>(params.type_k);
    evidence.value_type = static_cast<int32_t>(params.type_v);
    evidence.null_abort_callback = params.abort_callback == nullptr ? 1U : 0U;
    evidence.null_abort_user_data = params.abort_callback_data == nullptr ? 1U : 0U;
    evidence.embeddings = params.embeddings ? 1U : 0U;
    evidence.offload_kqv = params.offload_kqv ? 1U : 0U;
    evidence.performance_disabled = params.no_perf ? 1U : 0U;
    evidence.operation_offload = params.op_offload ? 1U : 0U;
    evidence.full_swa = params.swa_full ? 1U : 0U;
    evidence.unified_kv = params.kv_unified ? 1U : 0U;
    evidence.null_samplers = params.samplers == nullptr ? 1U : 0U;
    evidence.sampler_count = static_cast<uint32_t>(params.n_samplers);
    evidence.null_other_context = params.ctx_other == nullptr ? 1U : 0U;
    return params;
}

bool valid_model(const llama_model * model, inferspec_llama_model_evidence & evidence) {
    const llama_vocab * vocabulary = llama_model_get_vocab(model);
    const int32_t vocabulary_size = vocabulary == nullptr ? -1 : llama_vocab_n_tokens(vocabulary);
    const int32_t training_context = llama_model_n_ctx_train(model);
    const int32_t embedding_length = llama_model_n_embd(model);
    const int32_t layer_count = llama_model_n_layer(model);
    const int32_t query_heads = llama_model_n_head(model);
    const int32_t kv_heads = llama_model_n_head_kv(model);
    if (vocabulary_size != 3 || training_context != 4 || embedding_length != 4 ||
        layer_count != 1 || query_heads != 2 || kv_heads != 1) {
        return false;
    }
    evidence.training_context = static_cast<uint32_t>(training_context);
    evidence.embedding_length = static_cast<uint32_t>(embedding_length);
    evidence.layer_count = static_cast<uint32_t>(layer_count);
    evidence.query_heads = static_cast<uint32_t>(query_heads);
    evidence.kv_heads = static_cast<uint32_t>(kv_heads);
    evidence.vocabulary_size = static_cast<uint32_t>(vocabulary_size);
    return true;
}

bool capture_effective(llama_context * context, inferspec_llama_effective_evidence & evidence) {
    evidence.context = llama_n_ctx(context);
    evidence.context_per_sequence = llama_n_ctx_seq(context);
    evidence.batch = llama_n_batch(context);
    evidence.microbatch = llama_n_ubatch(context);
    evidence.sequences = llama_n_seq_max(context);
    evidence.threads = llama_n_threads(context);
    evidence.batch_threads = llama_n_threads_batch(context);
    return evidence.context == 256 && evidence.context_per_sequence == 256 &&
           evidence.sequences == 1 && evidence.threads == 1 && evidence.batch_threads == 1;
}

bool decode(
    llama_context * context,
    const int32_t * tokens,
    uint32_t count,
    uint32_t first_position) {
    std::array<llama_pos, kContext> positions{};
    std::array<int32_t, kContext> sequence_counts{};
    std::array<llama_seq_id, kContext> sequence_ids{};
    std::array<llama_seq_id *, kContext> sequence_pointers{};
    std::array<int8_t, kContext> logits{};
    for (uint32_t index = 0; index < count; ++index) {
        positions[index] = static_cast<llama_pos>(first_position + index);
        sequence_counts[index] = 1;
        sequence_pointers[index] = &sequence_ids[index];
    }
    logits[count - 1] = 1;
    llama_batch batch{};
    batch.n_tokens = static_cast<int32_t>(count);
    batch.token = const_cast<llama_token *>(tokens);
    batch.embd = nullptr;
    batch.pos = positions.data();
    batch.n_seq_id = sequence_counts.data();
    batch.seq_id = sequence_pointers.data();
    batch.logits = logits.data();
    return llama_decode(context, batch) == 0;
}

bool copy_logits(llama_context * context, std::array<float, kVocabulary> & logits) {
    const float * source = llama_get_logits_ith(context, -1);
    if (source == nullptr) {
        return false;
    }
    for (uint32_t index = 0; index < kVocabulary; ++index) {
        if (!std::isfinite(source[index])) {
            return false;
        }
        logits[index] = source[index];
    }
    return true;
}

int32_t greedy_token(const std::array<float, kVocabulary> & logits) {
    int32_t best = 0;
    for (int32_t index = 1; index < static_cast<int32_t>(kVocabulary); ++index) {
        if (logits[static_cast<size_t>(index)] > logits[static_cast<size_t>(best)]) {
            best = index;
        }
    }
    return best;
}

int32_t stock_run(
    FILE * file,
    const inferspec_llama_input & input,
    inferspec_llama_output & output) {
    std::memset(&output, 0, sizeof(output));
    output.abi_version = kAbiVersion;
    if (!valid_input(input)) {
        return INFERSPEC_LLAMA_INVALID_ARGUMENT;
    }
    if (file == nullptr || fseek(file, 0, SEEK_SET) != 0) {
        return INFERSPEC_LLAMA_INVALID_HANDLE;
    }
    if (!initialize_backend(output.effective)) {
        return INFERSPEC_LLAMA_BACKEND_FAILURE;
    }
    std::array<ggml_backend_dev_t, 2> devices{};
    llama_model_params model_params = model_parameters(devices, output.submitted);
    g_model_load_count.fetch_add(1, std::memory_order_relaxed);
    model_ptr model(llama_model_load_from_file_ptr(file, model_params));
    if (!model || !valid_model(model.get(), output.model)) {
        return INFERSPEC_LLAMA_MODEL_FAILURE;
    }

    llama_context_params context_params = context_parameters(input, output.submitted);
    context_ptr context(llama_init_from_model(model.get(), context_params));
    if (!context || !capture_effective(context.get(), output.effective)) {
        return INFERSPEC_LLAMA_CONTEXT_FAILURE;
    }
    if (output.effective.batch != input.prompt_length ||
        output.effective.microbatch != input.prompt_length) {
        return INFERSPEC_LLAMA_CONTEXT_FAILURE;
    }

    if (!decode(context.get(), input.tokens, input.prompt_length, 0)) {
        return INFERSPEC_LLAMA_DECODE_FAILURE;
    }
    std::array<float, kVocabulary> logits{};
    if (!copy_logits(context.get(), logits)) {
        return INFERSPEC_LLAMA_OUTPUT_FAILURE;
    }

    output.token_count = input.prompt_length;
    output.committed_positions = input.prompt_length;
    for (uint32_t index = 0; index < input.prompt_length; ++index) {
        output.tokens[index] = input.tokens[index];
    }
    for (uint32_t emission = 0; emission < input.new_tokens; ++emission) {
        const int32_t token = greedy_token(logits);
        if (output.token_count >= kMaximumTokens) {
            return INFERSPEC_LLAMA_OUTPUT_FAILURE;
        }
        output.tokens[output.token_count++] = token;
        if (emission + 1 < input.new_tokens) {
            if (!decode(context.get(), &token, 1, output.committed_positions)) {
                return INFERSPEC_LLAMA_DECODE_FAILURE;
            }
            ++output.committed_positions;
            if (!copy_logits(context.get(), logits)) {
                return INFERSPEC_LLAMA_OUTPUT_FAILURE;
            }
        }
    }
    std::memcpy(output.logits, logits.data(), sizeof(output.logits));
    return INFERSPEC_LLAMA_OK;
}

} // namespace

extern "C" int32_t inferspec_llama_stock_run(
    intptr_t owned_native_handle,
    const inferspec_llama_input * input,
    inferspec_llama_output * output) {
    try {
        owned_file file(owned_native_handle);
        if (input == nullptr || output == nullptr) {
            return INFERSPEC_LLAMA_INVALID_ARGUMENT;
        }
        return stock_run(file.get(), *input, *output);
    } catch (...) {
        return INFERSPEC_LLAMA_EXCEPTION;
    }
}

extern "C" uint64_t inferspec_llama_model_load_count(void) {
    return g_model_load_count.load(std::memory_order_relaxed);
}

extern "C" int32_t inferspec_llama_force_exception(void) {
    try {
        throw std::runtime_error("forced bridge exception");
    } catch (...) {
        return INFERSPEC_LLAMA_EXCEPTION;
    }
}
