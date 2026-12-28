// Standalone host test: c++ -std=c++17 -Icsrc test/native/v2/rank_protocol_test.cpp
#include "v2/engine/rank_protocol.hpp"
#include <cassert>

using namespace infinilm::v2::engine;

int main() {
    StepPlan plan;
    plan.input_ids = {111, 222, 333};
    plan.position_ids = {3, 0, 1};
    plan.slot_mapping = {3, 64, 65};
    plan.initial_states = {2, 0};
    plan.final_states = {2, 1};
    plan.past_lengths = {3, 0};
    plan.total_lengths = {4, 2};
    plan.input_offsets = {0, 1, 3};
    plan.cu_seqlens = {0, 4, 6};
    plan.previous = {9};
    plan.source_rows = {1};
    plan.table_version = 17;
    plan.table_width = 1;
    plan.pages = {0, 1};
    plan.sampling_rows = {{0, 1, 1}, {0.6f, 0.9f, 32, 0.76f, 5, true}};
    plan.replica_tokens = {3, 0};
    plan.global_has_prefill = true;
    auto message = ipc::encode(10, plan);
    assert(message.get<uint64_t>() == 10);
    auto copy = ipc::decode(message, 10);
    assert(copy.previous.sequence == 9 && copy.source_rows == plan.source_rows);
    assert(copy.table_version == 17 && copy.pages == plan.pages);
    assert(copy.input_ids == plan.input_ids && copy.sampling_rows == plan.sampling_rows);
    assert(copy.initial_states == plan.initial_states && copy.final_states == plan.final_states);
    assert(copy.replica_tokens == plan.replica_tokens && copy.global_has_prefill);

    auto stale = ipc::encode(11, plan);
    stale.get<uint64_t>();
    try {
        ipc::decode(stale, 11);
        return 1;
    } catch (const std::logic_error &) {}
    plan.sampling_rows.pop_back();
    auto short_packet = ipc::encode(10, plan);
    short_packet.get<uint64_t>();
    try {
        ipc::decode(short_packet, 10);
        return 2;
    } catch (const std::runtime_error &) {}

    StepPlan idle;
    idle.replica_tokens = {3, 0};
    auto empty = ipc::encode(11, idle);
    empty.get<uint64_t>();
    auto peer = ipc::decode(empty, 11);
    assert(peer.input_ids.empty() && peer.replica_tokens == idle.replica_tokens);
}
