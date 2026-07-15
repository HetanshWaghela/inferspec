#ifndef INFERSPEC_LLAMA_BRIDGE_H
#define INFERSPEC_LLAMA_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum inferspec_llama_status {
    INFERSPEC_LLAMA_OK = 0,
    INFERSPEC_LLAMA_INVALID_ARGUMENT = 1,
    INFERSPEC_LLAMA_INVALID_HANDLE = 2,
    INFERSPEC_LLAMA_BACKEND_FAILURE = 3,
    INFERSPEC_LLAMA_MODEL_FAILURE = 4,
    INFERSPEC_LLAMA_CONTEXT_FAILURE = 5,
    INFERSPEC_LLAMA_DECODE_FAILURE = 6,
    INFERSPEC_LLAMA_OUTPUT_FAILURE = 7,
    INFERSPEC_LLAMA_EXCEPTION = 8,
};

struct inferspec_llama_input {
    uint32_t prompt_length;
    uint32_t new_tokens;
    uint32_t rope_base_bits;
    int32_t tokens[4];
};

struct inferspec_llama_model_evidence {
    uint32_t training_context;
    uint32_t embedding_length;
    uint32_t layer_count;
    uint32_t query_heads;
    uint32_t kv_heads;
    uint32_t vocabulary_size;
};

struct inferspec_llama_submitted_evidence {
    uint32_t model_devices;
    int32_t gpu_layers;
    int32_t split_mode;
    int32_t main_gpu;
    uint32_t null_tensor_buffer_overrides;
    uint32_t null_tensor_split;
    uint32_t null_progress_callback;
    uint32_t null_progress_user_data;
    uint32_t null_metadata_overrides;
    uint32_t vocabulary_only;
    uint32_t mmap;
    uint32_t direct_io;
    uint32_t mlock;
    uint32_t check_tensors;
    uint32_t extra_buffers;
    uint32_t no_host;
    uint32_t no_allocation;
    uint32_t context;
    uint32_t batch;
    uint32_t microbatch;
    uint32_t sequences;
    uint32_t recurrent_snapshots;
    uint32_t maximum_outputs;
    int32_t threads;
    int32_t batch_threads;
    int32_t context_type;
    int32_t rope_scaling_type;
    int32_t pooling_type;
    int32_t attention_type;
    int32_t flash_attention_type;
    uint32_t rope_base_bits;
    uint32_t rope_scale_bits;
    uint32_t yarn_extension_bits;
    uint32_t yarn_attention_bits;
    uint32_t yarn_beta_fast_bits;
    uint32_t yarn_beta_slow_bits;
    uint32_t yarn_original_context;
    uint32_t defragmentation_bits;
    uint32_t null_evaluation_callback;
    uint32_t null_evaluation_user_data;
    int32_t key_type;
    int32_t value_type;
    uint32_t null_abort_callback;
    uint32_t null_abort_user_data;
    uint32_t embeddings;
    uint32_t offload_kqv;
    uint32_t performance_disabled;
    uint32_t operation_offload;
    uint32_t full_swa;
    uint32_t unified_kv;
    uint32_t null_samplers;
    uint32_t sampler_count;
    uint32_t null_other_context;
};

struct inferspec_llama_effective_evidence {
    uint32_t context;
    uint32_t context_per_sequence;
    uint32_t batch;
    uint32_t microbatch;
    uint32_t sequences;
    int32_t threads;
    int32_t batch_threads;
    uint32_t device_count;
    uint32_t cpu_device_count;
    uint32_t gpu_offload;
    uint32_t rpc;
};

struct inferspec_llama_output {
    uint32_t abi_version;
    uint32_t token_count;
    uint32_t committed_positions;
    float logits[3];
    int32_t tokens[5];
    struct inferspec_llama_model_evidence model;
    struct inferspec_llama_submitted_evidence submitted;
    struct inferspec_llama_effective_evidence effective;
};

#define INFERSPEC_LLAMA_SIGNATURE_BYTES 4096

struct inferspec_llama_instrumented_output {
    struct inferspec_llama_output execution;
    float query[4];
    float key[2];
    float value[2];
    float final_norm[4];
    uint32_t observation_mask;
    uint32_t phase_mask;
    uint32_t prefill_signature_length;
    uint32_t decode_signature_length;
    uint8_t prefill_signature[INFERSPEC_LLAMA_SIGNATURE_BYTES];
    uint8_t decode_signature[INFERSPEC_LLAMA_SIGNATURE_BYTES];
};

int32_t inferspec_llama_stock_run(
    intptr_t owned_native_handle,
    const struct inferspec_llama_input * input,
    struct inferspec_llama_output * output);

int32_t inferspec_llama_instrumented_run(
    intptr_t owned_native_handle,
    const struct inferspec_llama_input * input,
    struct inferspec_llama_instrumented_output * output);

uint64_t inferspec_llama_model_load_count(void);

int32_t inferspec_llama_graph_layout_probe(
    size_t graph_size,
    uint32_t grads,
    size_t * overhead,
    size_t * used);

int32_t inferspec_llama_force_exception(void);

void inferspec_llama_set_instrumentation_fault(uint32_t fault);

#ifdef __cplusplus
}
#endif

#endif
