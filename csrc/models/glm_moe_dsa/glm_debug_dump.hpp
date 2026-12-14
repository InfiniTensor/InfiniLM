#pragma once

// Env-gated eager-mode tensor dumps for GLM numerical debugging. Disabled unless
// INFINILM_GLM_W8A8_DEBUG is set; never active during graph recording.

#include "execution/graph/graph.hpp"
#include "runtime/runtime.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace infinilm::models::glm_moe_dsa::debug {

inline bool w8a8_dump_enabled() {
    static const bool enabled = std::getenv("INFINILM_GLM_W8A8_DEBUG") != nullptr;
    return enabled;
}

// Number of leading eager q_a_proj calls to ignore before the two dumped calls.
inline int w8a8_dump_skip() {
    static const int skip = [] {
        const char *raw = std::getenv("INFINILM_GLM_W8A8_DEBUG_SKIP");
        return raw ? std::atoi(raw) : 0;
    }();
    return skip;
}

// TP ranks are threads inside one stage process, so counters and dump paths are per thread.
inline std::string dump_dir() {
    thread_local const std::string dir = [] {
        const char *root = std::getenv("INFINILM_GLM_W8A8_DEBUG_DIR");
        const std::string base = root ? root : "/tmp/w8dbg";
        const std::string process_dir = base + "/" + std::to_string(::getpid());
        ::mkdir(base.c_str(), 0755);
        ::mkdir(process_dir.c_str(), 0755);
        const std::string full = process_dir + "/t" + std::to_string(::gettid());
        ::mkdir(full.c_str(), 0755);
        return full;
    }();
    return dir;
}

inline void record_dump(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &tensor,
                        const std::string &name);
inline std::string dump_name(const std::string &name);

// Writes raw little-endian bytes of a contiguous tensor; shape/dtype are implied by the name.
inline void dump_tensor(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &tensor,
                        const std::string &name) {
    if (!tensor) {
        return;
    }
    if (runtime.isGraphRecording()) {
        if (tensor->is_contiguous()) {
            record_dump(runtime, tensor, name);
        }
        return;
    }
    if (!tensor->is_contiguous()) {
        std::fprintf(stderr, "[w8dbg] skip non-contiguous tensor %s\n", name.c_str());
        return;
    }
    runtime.syncStream();
    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    auto host = tensor->device() == cpu ? tensor : tensor->to(runtime, cpu);
    const std::string path = dump_dir() + "/" + dump_name(name) + ".bin";
    FILE *file = std::fopen(path.c_str(), "wb");
    if (!file) {
        std::fprintf(stderr, "[w8dbg] cannot open %s\n", path.c_str());
        return;
    }
    std::fwrite(host->data(), 1, host->nbytes(), file);
    std::fclose(file);
    std::fprintf(stderr, "[w8dbg] wrote %s (%zu bytes)\n", path.c_str(), host->nbytes());
}

// Layer-wise residual-stream dumps (INFINILM_GLM_LAYER_DUMP for the first eager prefill,
// INFINILM_GLM_DECODE_LAYER_DUMP for the first decode forward/replay), mirroring the legacy
// InfiniLM `layer_N_{input_norm,attn,post_attn_norm,mlp}` dump names.
inline bool prefill_dump_enabled(infinilm::runtime::Runtime &runtime, size_t num_tokens) {
    static const bool enabled = std::getenv("INFINILM_GLM_LAYER_DUMP") != nullptr;
    return enabled && !runtime.isGraphRecording() && num_tokens > 1;
}

inline bool decode_dump_enabled() {
    static const bool enabled = std::getenv("INFINILM_GLM_DECODE_LAYER_DUMP") != nullptr;
    return enabled;
}

inline bool &forward_dump_flag() {
    thread_local bool active = false;
    return active;
}

inline int &decode_dump_index() {
    thread_local int index = 0;
    return index;
}

inline int &recorded_dump_count() {
    thread_local int count = 0;
    return count;
}

inline void dump_tensor(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &tensor,
                        const std::string &name);

// During graph recording a dump becomes a host-replay operator, so the tensor is written
// on the first replay of the recorded graph rather than at record time.
inline void record_dump(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &tensor,
                        const std::string &name) {
    infinilm::execution::graph::GraphTensor snapshot{runtime, tensor};
    ++recorded_dump_count();
    runtime.addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(
        [runtime_owner = runtime.shared_from_this(), snapshot = std::move(snapshot), name]() mutable {
            // Recorded dumps fire in program order; one replay consumes exactly the number of
            // dump operators recorded for the graph. Keep the first two replays, tagged r1_/r2_.
            thread_local int replay_index = 0;
            thread_local int dumps_this_replay = 0;
            if (dumps_this_replay >= recorded_dump_count()) {
                ++replay_index;
                dumps_this_replay = 0;
            }
            if (replay_index >= 2) {
                return;
            }
            ++dumps_this_replay;
            dump_tensor(*runtime_owner, static_cast<const infinilm::runtime::Tensor &>(snapshot),
                        "r" + std::to_string(replay_index + 1) + "_" + name);
        },
        false, true, "debug_dump"));
}

// The model forward calls this once per forward; submodules read prefill_dump_active().
inline bool begin_prefill_dump(infinilm::runtime::Runtime &runtime, size_t num_tokens) {
    forward_dump_flag() = false;
    decode_dump_index() = 0;
    bool active = false;
    if (prefill_dump_enabled(runtime, num_tokens)) {
        thread_local bool prefill_done = false;
        if (!prefill_done) {
            prefill_done = true;
            active = true;
        }
    } else if (decode_dump_enabled() && num_tokens == 1) {
        thread_local int eager_decode_forwards = 0;
        thread_local bool record_done = false;
        if (runtime.isGraphRecording()) {
            if (!record_done) {
                record_done = true;
                active = true;
                decode_dump_index() = 1;
            }
        } else if (eager_decode_forwards < 2) {
            ++eager_decode_forwards;
            active = true;
            decode_dump_index() = eager_decode_forwards;
        }
    }
    forward_dump_flag() = active;
    return active;
}

inline bool prefill_dump_active() {
    return forward_dump_flag();
}

// Eager decode dumps get a `d<N>_` prefix so they never overwrite the prefill dumps.
inline std::string dump_name(const std::string &name) {
    const int index = decode_dump_index();
    return (index > 0 ? "d" + std::to_string(index) + "_" : "") + name;
}

// One-shot claim per thread and slot id, used to dump a submodule once per dump forward.
inline bool claim_dump_slot(int slot) {
    thread_local bool claimed[16] = {};
    if (slot < 0 || slot >= 16 || claimed[slot]) {
        return false;
    }
    claimed[slot] = true;
    return true;
}

// Dumps a tensor, materializing a contiguous copy first when it is a strided view.
inline void dump_any(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &tensor,
                     const std::string &name) {
    if (!tensor) {
        return;
    }
    if (tensor->is_contiguous()) {
        dump_tensor(runtime, tensor, name);
        return;
    }
    dump_tensor(runtime, tensor->contiguous(runtime), name);
}

inline void dump_layer(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &tensor,
                       size_t layer_idx, const char *tag) {
    dump_tensor(runtime, tensor, "layer_" + std::to_string(layer_idx) + "_" + tag);
}

// Dumps the q_a_proj output as observed by the attention layer, once per layer for the first eager forward.
inline void maybe_dump_q_lora(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &q_lora,
                              size_t layer_idx, size_t seq_len) {
    if (!w8a8_dump_enabled() || runtime.isGraphRecording() || layer_idx > 1 || seq_len > 64) {
        return;
    }
    thread_local int dumped = 0;
    if (dumped++ >= 2) {
        return;
    }
    dump_tensor(runtime, q_lora, "l" + std::to_string(layer_idx) + "_q_lora_after");
}

} // namespace infinilm::models::glm_moe_dsa::debug
