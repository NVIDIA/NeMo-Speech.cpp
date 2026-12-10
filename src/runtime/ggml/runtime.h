// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from parakeet.cpp:
// Copyright (c) 2025 Jason Ni
// Licensed under the MIT License. See THIRD_PARTY_NOTICES.md.
#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>

// CUDA paths that use operations added by patches/ (see patches/README.md).
#if defined(NEMO_SPEECH_GGML_PATCHED) && defined(GGML_USE_CUDA)
#define NEMO_SPEECH_CUDA_FAST_PATHS 1
#endif

#include <array>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#ifdef __GNUC__
#ifdef __MINGW32__
#define GGMLF_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#else
#define GGMLF_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#endif
#else
#define GGMLF_ATTRIBUTE_FORMAT(...)
#endif

namespace ggml_runtime {
GGMLF_ATTRIBUTE_FORMAT(5, 6)
void log_internal(
    ggml_log_level level, const char* file, int line, const char* func, const char* format, ...);

// printf-style std::string. Not in the global namespace: llama-impl.cpp defines ::format().
std::string format(const char* fmt, ...);
}  // namespace ggml_runtime

#define GGMLF_LOG_ERROR(...) \
    ::ggml_runtime::log_internal(GGML_LOG_LEVEL_ERROR, __FILE__, __LINE__, __func__, __VA_ARGS__)
#define GGMLF_LOG_WARN(...) \
    ::ggml_runtime::log_internal(GGML_LOG_LEVEL_WARN, __FILE__, __LINE__, __func__, __VA_ARGS__)
#define GGMLF_LOG_INFO(...) \
    ::ggml_runtime::log_internal(GGML_LOG_LEVEL_INFO, __FILE__, __LINE__, __func__, __VA_ARGS__)

struct llama_file;
struct llama_mmap;

namespace ggml_runtime {

// ggml_conv_1d with the batch axis kept apart from the output channels for a batch
// (b->ne[2]) > 1, which ggml_conv_1d mixes up (ggml-org/llama.cpp#28738).
// Use ggml_conv_1d again once that fix is in the pinned llama.cpp.
inline ggml_tensor*
conv_1d(
    ggml_context* ctx, ggml_tensor* a, ggml_tensor* b, int s0, int p0, int d0,
    ggml_prec prec = GGML_PREC_DEFAULT) {
    ggml_tensor* im2col = ggml_im2col(
        ctx, a, b, s0, 0, p0, 0, d0, 0, false,
        a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16);  // [N, OL, IC * K]
    ggml_tensor* result = ggml_mul_mat(
        ctx, ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]),
        ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1], a->ne[2]));  // [N * OL, OC]
    if (prec != GGML_PREC_DEFAULT) {
        ggml_prec_set_acc(result, prec);
    }
    if (im2col->ne[2] == 1) {
        return ggml_reshape_3d(ctx, result, im2col->ne[1], a->ne[2], 1);
    }
    result = ggml_reshape_3d(ctx, result, im2col->ne[1], im2col->ne[2], a->ne[2]);
    return ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));  // [OL, OC, N]
}

// The keys of a GGUF's header alone: no tensor data is read and no buffer is sized for it (as
// GGUFLoader does). Empty when the file is not a readable GGUF.
class GgufHeader {
   public:
    explicit GgufHeader(const std::string& path) {
        gguf_init_params params{};
        params.no_alloc = true;
        params.ctx = nullptr;
        ctx_ = gguf_init_from_file(path.c_str(), params);
    }
    ~GgufHeader() {
        if (ctx_)
            gguf_free(ctx_);
    }
    GgufHeader(const GgufHeader&) = delete;
    GgufHeader& operator=(const GgufHeader&) = delete;

    explicit operator bool() const { return ctx_ != nullptr; }
    std::string str(const char* key) const {
        const int64_t id = ctx_ ? gguf_find_key(ctx_, key) : -1;
        return id >= 0 && gguf_get_kv_type(ctx_, id) == GGUF_TYPE_STRING
                   ? gguf_get_val_str(ctx_, id)
                   : "";
    }
    // Whether the string array `key` holds `value`.
    bool lists(const char* key, std::string_view value) const {
        const int64_t id = ctx_ ? gguf_find_key(ctx_, key) : -1;
        if (id < 0 || gguf_get_kv_type(ctx_, id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(ctx_, id) != GGUF_TYPE_STRING)
            return false;
        for (size_t i = 0; i < gguf_get_arr_n(ctx_, id); ++i)
            if (value == gguf_get_arr_str(ctx_, id, i))
                return true;
        return false;
    }

   private:
    gguf_context* ctx_ = nullptr;
};

class GGUFLoader {
   public:
    explicit GGUFLoader(const std::string& path);
    // Out-of-line so the unique_ptr<llama_file> deleter sees the complete
    // llama_file type (defined in loader.cpp).
    ~GGUFLoader();

    const char* get_tensor_file_data(const std::string& tensor_name, size_t size);
    // Releases file-backed resources while retaining metadata; tensor reads reopen on demand.
    void release_file_resources();
    ggml_type get_tensor_type(const std::string& tensor_name);
    // Returns the on-disk rank (1-4), or 0 when the tensor is absent.
    int get_tensor_n_dims(const std::string& tensor_name) const;
    // Returns the on-disk extents in GGML order, or an empty vector when the
    // tensor is absent. Modules whose geometry is data-defined (rather than
    // fully described by metadata keys) use this when declaring weights.
    std::vector<int64_t> get_tensor_ne(const std::string& tensor_name) const;
    bool has_tensor(const std::string& tensor_name) const;

    // False when mmap is unsupported or failed; use get_tensor_file_data() then.
    bool is_mmapped() const;
    // Absolute file offset (includes the GGUF data offset); the mapping starts
    // at file offset 0, so mapped_base() + offset addresses the tensor.
    uint64_t get_tensor_offset(const std::string& tensor_name) const;
    // Pointer to `size` bytes of the tensor in the mapping. Throws logic_error
    // without a mapping, runtime_error ("out of range") past the end of the file.
    void* mapped_tensor_ptr(const std::string& tensor_name, size_t size) const;
    void* mapped_base() const;
    // Null when not mapped. Hold this while keeping pointers into the mapping.
    std::shared_ptr<void> mapping_handle() const;

    // Metadata accessors (return `def` if key missing).
    uint32_t get_u32(const std::string& key, uint32_t def = 0) const;
    int32_t get_i32(const std::string& key, int32_t def = 0) const;
    float get_f32(const std::string& key, float def = 0.0f) const;
    bool get_bool(const std::string& key, bool def = false) const;
    std::string get_str(const std::string& key, const std::string& def = "") const;
    std::vector<int32_t> get_i32_array(const std::string& key) const;
    std::vector<std::string> get_str_array(const std::string& key) const;
    bool has_key(const std::string& key) const;

   private:
    std::string m_path;
    gguf_context_ptr m_context;
    std::unique_ptr<llama_file> m_file;
    // Out-of-line dtor sees the complete llama_mmap type; released by
    // release_file_resources() when unshared (no zero-copy container holds it).
    std::shared_ptr<llama_mmap> m_mapping;
    std::map<std::string, std::tuple<ggml_type, uint64_t>> m_tensor_infos;
    // Per-tensor on-disk dimensionality.
    std::map<std::string, int> m_tensor_n_dims;
    std::map<std::string, std::vector<int64_t>> m_tensor_ne;
    std::vector<char> m_tensor_buffer;
};

// Whether the GGUF holds a model of architecture `arch`: its general.architecture, or one of the
// models listed in nemo_speech.components (a speech-LLM's encoder file holds its speech encoder and
// CTC timestamp head).
bool gguf_holds(const GGUFLoader& loader, const std::string& arch);

using buft_list_t = std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_type_t>>;

struct ggml_bf_tensor {
    ggml_tensor* tensor;
    ggml_backend_buffer_type_t buft;

    ggml_bf_tensor(ggml_tensor* tensor, ggml_backend_buffer_type_t buft)
        : tensor(tensor), buft(buft) {}
};
using ggml_bf_tensor_t = ggml_bf_tensor*;

// Non-owning reference to tensor data already resident in a backend buffer.
// The producer owns both the tensor and its buffer; consumers may bind a
// contiguous subrange by setting byte_offset.
struct DeviceTensor {
    ggml_tensor* tensor = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    size_t byte_offset = 0;

    bool valid() const {
        return tensor != nullptr && buft != nullptr && tensor->buffer != nullptr &&
               tensor->data != nullptr;
    }
};

struct ggml_bf_context {
    ggml_context* ctx;
    ggml_backend_buffer_type_t buft;

    ggml_bf_context(ggml_context* ctx, ggml_backend_buffer_type_t buft) : ctx(ctx), buft(buft) {}
};
using ggml_bf_context_t = ggml_bf_context*;

using buft_ctx_map_t = std::map<ggml_backend_buffer_type_t, ggml_bf_context>;

class TensorBag {
   public:
    TensorBag();
    ~TensorBag() = default;

    void add_tensor(ggml_bf_tensor tensor);
    ggml_bf_tensor get_tensor(size_t index) const;
    size_t tensor_count() const;
    void set_first_tensor(ggml_bf_tensor tensor);

   private:
    std::vector<ggml_bf_tensor> tensors;
};

class Session;
class TensorContainer;

class Module {
   public:
    virtual ~Module() = default;
    // Declare persistent model tensors.
    virtual void define_tensors(Session* session) = 0;
    // Build the forward graph for one input shape. Must be idempotent
    // and side-effect-free outside the per-call TensorContainer — the
    // runtime calls build_graph TWICE per cache miss (probe pass to
    // measure arena size, real pass to populate the cached container).
    virtual TensorBag build_graph(
        Session* session, TensorBag input_tensors, TensorContainer* session_tensor_container) = 0;
    // Upload values into tensors declared by define_tensors().
    virtual void set_data(Session* session) = 0;
};

// Process-wide settings for the patched CUDA backend (see patches/README.md). They
// are read when a CUDA backend is created, so call them before loading models, and
// they leave a value the user already set in the environment alone.
//
// Keep captured CUDA graphs instead of evicting ones idle for 10 s. For TTS and
// VoiceChat, whose per-frame graphs must stay resident between requests.
void keep_cuda_graphs_resident();
// Repack skinny-Q8 encoder weights into a separate buffer instead of in place. The
// in-place copy races with llama.cpp's multi-stream scheduler in the same process.
void keep_skinny_q8_weights_separate();

// Whether NEMO_SPEECH_TRIM_WORKING_SET=1 is set in the environment (default off).
bool trim_process_working_set_enabled();
// On Windows, asks the OS to trim clean/unused pages from the process working
// set when NEMO_SPEECH_TRIM_WORKING_SET=1 is set (via kernel32
// SetProcessWorkingSetSizeEx, requiring no extra psapi.lib link). Returns false
// when disabled or on non-Windows platforms.
bool trim_process_working_set();

struct Params {
    bool use_gpu = false;
    int gpu_device_idx = 0;
    char* pe_bin_path = nullptr;
    int n_threads = 4;  // CPU backend threads
};

// Owns ggml backend handles shared by one or more Sessions.
class BackendManager {
   public:
    explicit BackendManager(Params params);
    // Reuse an already initialized GPU backend owned by another pipeline object. The manager
    // creates/owns only its auxiliary backends (for example CPU fallback); the borrowed handle
    // must outlive this manager and every Session created from it.
    BackendManager(Params params, ggml_backend_t borrowed_gpu_backend);
    // Out-of-line so ggml_backend_ptr's deleter is instantiated in the implementation TU.
    ~BackendManager();

    BackendManager(const BackendManager&) = delete;
    BackendManager& operator=(const BackendManager&) = delete;

    void init_backends();
    buft_list_t get_buft_list();
    // Non-owning view of the registered backend handles, suitable for
    // ggml_backend_sched_new. The returned ggml_backend_t handles remain
    // owned by this BackendManager.
    std::vector<ggml_backend_t> get_backends();
    const Params& get_params() const { return params; }

    // Sessions sharing a manager serialize backend setup and compute. Use
    // separate managers for independent execution lanes.
    std::mutex& compute_mutex() { return compute_mu_; }

    // Non-owning handle to this manager's GPU backend, or nullptr for CPU-only use.
    ggml_backend_t gpu_backend_handle() const { return gpu_backend; }

   private:
    Params params;
    ggml_backend_t borrowed_gpu_backend_ = nullptr;
    std::vector<ggml_backend_ptr> backends;
    // Non-owning alias into `backends`.
    ggml_backend_t gpu_backend = nullptr;
    buft_list_t buft_list;
    std::mutex compute_mu_;
};

// Grow-only device buffers shared by every cached run's named tensors (inputs and registered aux
// outputs). Valid only when runs are serialized and no run's named tensors are read after the next
// run starts: then each cached run places its named tensors at the start of the same buffers
// instead of owning a buffer per input shape (whose cudaMalloc/cudaFree on every LRU miss
// synchronized the device). Growth bumps *generation so older placements are rebuilt before reuse.
struct SharedNamedArena {
    std::map<ggml_backend_buffer_type_t, ggml_backend_buffer_ptr> bufs;
    uint64_t* generation = nullptr;
};

class TensorContainer {
   public:
    // Arena sizes for metadata and buffer-type-specific graph contexts.
    struct ArenaSizes {
        SharedNamedArena* shared_named = nullptr;      // sched_managed only
        size_t temp_ctx_bytes = 64 * 1024 * 1024;      // 64 MB virtual default
        size_t default_buft_bytes = 64 * 1024 * 1024;  // 64 MB virtual default
        std::map<ggml_backend_buffer_type_t, size_t> per_buft;
        // Leave unnamed intermediates to the scheduler's liveness allocator.
        bool sched_managed = false;
    };

    TensorContainer(buft_list_t buft_list, ArenaSizes sizes);
    ~TensorContainer() = default;

    // Reports metadata arena use after graph construction.
    struct Measurement {
        size_t temp_ctx_bytes;
        std::map<ggml_backend_buffer_type_t, size_t> per_buft_bytes;
    };
    Measurement measure() const;

    size_t total_backend_buffer_bytes() const;

    void dump_largest_tensors(size_t top_n) const;

    ggml_context* get_temp_ctx();
    ggml_bf_context get_ctx_of_buffer_type(ggml_backend_buffer_type_t buft);
    void allocate_tensors_on_backend_buffers();
    void free_temp_ctx();

    // Opt in to zero-copy weight binding for GGUF-backed tensors on
    // eligible bufts; see allocate_tensors_on_backend_buffers.
    void set_mmap_loader(GGUFLoader* loader) { mmap_loader_ = loader; }
    // Non-null once allocate_tensors_on_backend_buffers() built a
    // zero-copy buffer for this buft.
    ggml_backend_buffer_t mmap_buffer_for(ggml_backend_buffer_type_t buft) const;
    ggml_bf_tensor get_tensor_by_name(const std::string& name);
    bool has_tensor_by_name(const std::string& name);
    void cache_tensor(std::string name, ggml_bf_tensor tensor);

    // Register storage owned outside this TensorContainer. Imported tensors participate in graph
    // construction like ordinary model tensors but are never allocated or freed by the runtime.
    ggml_bf_tensor import_tensor(std::string name, ggml_tensor* tensor);

    // Declares tensors on the primary device's main buffer type.
    ggml_bf_tensor create_tensor_1d(std::string name, ggml_type data_type, int64_t ne0);
    ggml_bf_tensor create_tensor_2d(
        std::string name, ggml_type data_type, int64_t ne0, int64_t ne1);
    ggml_bf_tensor create_tensor_3d(
        std::string name, ggml_type data_type, int64_t ne0, int64_t ne1, int64_t ne2);
    ggml_bf_tensor create_tensor_4d(
        std::string name, ggml_type data_type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);

   private:
    ArenaSizes sizes_;
    // Lazily materializes tensor metadata before backend buffer allocation.
    ggml_context_ptr temp_ctx;
    buft_list_t buft_list;
    // Per-buffer-type owning storage for the activation/weight contexts
    // built in get_ctx_of_buffer_type(). ctx_map below holds raw views
    // (the ggml_bf_context.ctx field) into these contexts.
    std::vector<ggml_context_ptr> owned_ctxs_;
    buft_ctx_map_t ctx_map;
    // Outlives backend_buffers (declared first) so mmap-backed buffers stay valid.
    std::shared_ptr<void> mmap_keepalive_;
    std::vector<ggml_backend_buffer_ptr> backend_buffers;
    std::map<std::string, ggml_bf_tensor> tensor_lookup;
    // Non-owning, used only while allocating; see set_mmap_loader(). Null unless opted in.
    GGUFLoader* mmap_loader_ = nullptr;
    // Non-owning views into backend_buffers, keyed by buft; see mmap_buffer_for().
    std::map<ggml_backend_buffer_type_t, ggml_backend_buffer_t> mmap_bufs_;

    ggml_bf_tensor m_create_tensor(ggml_tensor* meta, std::string& name);
};

// Per-stream device storage for a Session's state tensors. The state must
// outlive any run that binds it.
class SessionState {
   public:
    SessionState() = default;
    explicit SessionState(std::unique_ptr<TensorContainer> tc) : tc_(std::move(tc)) {}
    bool valid() const { return tc_ != nullptr; }
    TensorContainer* container() const { return tc_.get(); }

   private:
    std::unique_ptr<TensorContainer> tc_;
};

class Session {
   public:
    Params params;

    explicit Session(BackendManager& backend_manager, Module* module, GGUFLoader* gguf_loader);
    // Out-of-line so ggml deleters are instantiated in the implementation TU.
    ~Session();

    int setup();

    // Allows exact dtype copies and F32-to-F16 conversion.
    void load_weight(const std::string& gguf_key);

    // Verbatim bind-or-copy of a GGUF tensor, for set_data() overrides that
    // read GGUF directly instead of going through load_weight().
    void bind_or_copy_tensor(ggml_bf_tensor t, const std::string& gguf_key);

    // Import a model tensor whose storage is owned by the embedding pipeline. Call only from
    // Module::define_tensors(); the tensor and its backend buffer must outlive this Session.
    ggml_bf_tensor import_model_tensor(const std::string& name, ggml_tensor* tensor);

    // Invoked before upload so model code can annotate destination storage.
    // Install before setup(), which loads the model weights.
    using WeightLoadHook =
        std::function<void(const std::string& gguf_key, ggml_bf_tensor& t, GGUFLoader* loader)>;
    void set_weight_load_hook(WeightLoadHook hook) { weight_load_hook_ = std::move(hook); }

    // Persistent inputs must already exist in model_tensor_container.
    struct Input {
        std::string name;
        ggml_type dtype;
        const void* host_data;
        std::vector<int64_t> shape;  // ne[0..N], 1 <= N <= 4
        // Bind an existing named model tensor instead of allocating a per-call input.
        bool persistent = false;
        // False when persistent device contents are already current.
        bool upload = true;
        // Complete the host-to-device copy before launching the graph. This
        // permits a device-only graph to return asynchronously even when the
        // caller's host buffer does not outlive run().
        bool synchronous_upload = false;
        // Bind an existing backend tensor instead of allocating and uploading
        // a host input. The referenced storage must outlive this Session run.
        const DeviceTensor* device_tensor = nullptr;
        // Fill the input from device memory instead of host_data: each range copies `bytes` from
        // `src` (at src_offset past its own offset) to byte dst_offset of the input, on the
        // input's backend before the graph runs. The ranges must cover the input.
        struct DeviceRange {
            const DeviceTensor* src = nullptr;
            size_t src_offset = 0;
            size_t dst_offset = 0;
            size_t bytes = 0;
        };
        std::vector<DeviceRange> gather = {};
    };

    // Select by exactly one of TensorBag index or cached name. nbytes is the
    // host-buffer capacity; out_shape receives the resolved dimensions.
    struct Output {
        int index = -1;
        std::string name;
        void* host_buffer = nullptr;
        size_t nbytes = 0;
        int64_t out_shape[4] = {0, 0, 0, 0};
        // When non-null, receives a non-owning backend reference without
        // synchronizing the graph merely to copy the output to the host.
        DeviceTensor* device_tensor = nullptr;
        // Download only the tensor's leading bytes (0 = all of it), e.g. the real items of a batch
        // padded to a reusable shape.
        size_t download_bytes = 0;
    };

    // Reuse a SessionState across calls to preserve device-updated stream state;
    // separate handles isolate streams.
    void run(
        const std::vector<Input>& inputs, std::vector<Output>& outputs,
        SessionState* state = nullptr);

    // Declares persistent graph state backed by a per-run SessionState.
    ggml_bf_tensor create_state_tensor_1d(const std::string& name, ggml_type t, int64_t ne0);
    ggml_bf_tensor create_state_tensor_2d(
        const std::string& name, ggml_type t, int64_t ne0, int64_t ne1);
    ggml_bf_tensor create_state_tensor_3d(
        const std::string& name, ggml_type t, int64_t ne0, int64_t ne1, int64_t ne2);

    // Call after setup().
    SessionState make_session_state();

    // Zero an existing state's buffers without reallocating them.
    void reset_session_state(SessionState& state);

    // Reads a persistent model tensor under the backend compute lock; nbytes is
    // the destination capacity and must cover the tensor.
    void read_model_tensor(const std::string& name, void* host_buffer, size_t nbytes);

    // Reports cached graph placement and CPU fallbacks.
    void dump_schedule(std::ostream& out, const std::string& session_label) const;

    // Module-internal state; external callers should use run().
    std::unique_ptr<TensorContainer> model_tensor_container;
    // Declared state tensors live here (objects the graph references); their
    // device buffers come from a per-run SessionState, not from this container's
    // bulk allocation (it is never allocate_tensors_on_backend_buffers()'d).
    std::unique_ptr<TensorContainer> state_tensor_container;
    GGUFLoader* gguf_loader;

   private:
    void init_schedule();

    // Creates the scheduler sized for a graph of `graph_tensors` tensors, or replaces an
    // existing one whose capacity is too small. Called from the graph-build path with the
    // measured tensor count of the graph about to be run, so capacity tracks real graphs
    // instead of a worst-case constant (issue #103). Never shrinks: the pools of a larger
    // scheduler are already paid for.
    void ensure_sched_capacity(size_t graph_tensors);

    WeightLoadHook weight_load_hook_;

    // Called under the compute mutex before graph allocation.
    void bind_state(SessionState* state);

    // Finds graph views that must be rebound for each SessionState.
    void collect_state_views(ggml_cgraph* gf, std::vector<ggml_tensor*>& out) const;

    struct StateSpec {
        std::string name;
        ggml_type type;
        int ndim;
        int64_t ne[4];
    };
    std::vector<StateSpec> state_specs_;

    void run_impl(
        uint64_t key,
        const std::function<TensorBag(Session*, TensorContainer*)>& define_input_tensors,
        const std::function<bool(Session*, TensorContainer*)>& set_input_data,
        const std::function<bool(Session*, TensorBag, TensorContainer*)>& return_output,
        SessionState* state);

    BackendManager* backend_manager_;
    Module* root_module;
    buft_list_t buft_list;
    std::vector<ggml_backend_t> backends;

    ggml_backend_sched_ptr sched;
    // Node capacity of `sched`. Zero until the first graph build creates it; see
    // ensure_sched_capacity().
    size_t sched_capacity_ = 0;
    std::vector<uint8_t> sched_meta;

    // Captured when a graph is built and reused by dump_schedule().
    struct NodeAssignment {
        std::string op;
        std::string name;
        std::string backend;
    };

    // Per-input-shape graph cache, bounded by LRU eviction.
    struct CachedRun {
        std::unique_ptr<TensorContainer> container;
        TensorBag input_tensors;
        TensorBag output_tensors;
        std::vector<uint8_t> sched_meta;  // backing for gf
        ggml_cgraph* gf;
        std::vector<NodeAssignment> schedule;
        // Cleared before allocation so views bind to the current SessionState.
        std::vector<ggml_tensor*> state_views;
        // The backend scheduler rewrites a node's src[] pointers in the graph it
        // is handed, and allocates the replacement tensors in per-split context
        // storage that is torn down and rebuilt on the next split. A cached graph
        // reused after a different input shape has been split would therefore keep
        // pointing at recycled tensors of the wrong shape. Snapshot the pristine
        // sources at build time and restore them before every run.
        //
        // Keyed by the node pointer, not by graph index: the scheduler also *inserts*
        // nodes (cross-backend copies) into the graph it is given, so index i does not
        // denote the same node after a run. The node pointers themselves are stable.
        struct SrcSnapshot {
            ggml_tensor* node = nullptr;
            std::array<ggml_tensor*, GGML_MAX_SRC> src{};
        };
        std::vector<SrcSnapshot> src_snapshot;
        // Entries with stale scheduler-pool placements are rebuilt.
        uint64_t pool_generation = 0;
        // Single-backend graphs without state views can bypass the scheduler.
        bool direct_ok = false;
        ggml_backend_t direct_backend = nullptr;
    };
    std::unordered_map<uint64_t, CachedRun> run_cache_;
    std::vector<uint64_t> run_cache_lru_;  // back() = most-recent
    size_t run_cache_capacity_ = 4;
    size_t run_cache_misses_ = 0;
    size_t run_cache_stale_ = 0;
    // Pool growth invalidates cached device placements.
    std::vector<size_t> sched_pool_sizes_;
    uint64_t sched_pool_generation_ = 0;

   public:
    SharedNamedArena shared_named_;
    bool share_named_ = false;

   public:
    // Maximum number of cached input shapes.
    void set_run_cache_capacity(size_t cap) { run_cache_capacity_ = cap; }
    // Graphs built for input shapes that were not cached (diagnostics).
    size_t run_cache_misses() const { return run_cache_misses_; }
    // Of those, rebuilds of cached shapes whose placements went stale when the pool grew.
    size_t run_cache_stale() const { return run_cache_stale_; }
    // Place every cached run's named tensors in one shared grow-only arena (see SharedNamedArena).
    void set_shared_named_arena(bool on) { share_named_ = on; }
};

}  // namespace ggml_runtime
