#pragma once
#include "../scheduler/scheduler.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace infinilm::v2 {
inline pybind11::dict sample_event(const Scheduler::Event &event) {
    pybind11::dict item;
    item["request_id"] = event.request_id;
    item["token_id"] = event.token_id;
    item["finished"] = event.finished;
    item["finish_reason"] = event.finish_reason;
    item["prompt_tokens"] = event.prompt_tokens;
    item["completion_tokens"] = event.completion_tokens;
    item["admission_to_first_schedule_ms"] = event.admission_to_first_schedule_ms;
    if (event.score) {
        const auto &s = *event.score;
        item["logprob"] = s.logprob;
        item["sampling_logprob"] = s.sampling_logprob;
        item["support"] = s.support;
        item["candidate_ids"] = s.ids;
        item["candidate_logprobs"] = s.logprobs;
    }
    return item;
}
} // namespace infinilm::v2
