#pragma once

#include <utility>

namespace infinilm::models::fm9gv {
// Publish both graphs and their backing tensors together. Failed captures
// release the temporary state, so the same model can retry initialization.
template <class State, class Prepare>
void prepare_state(State &state, Prepare prepare) {
    if (state.decode.graph && state.prefill.graph) {
        return;
    }
    State next{};
    prepare(next);
    state = std::move(next);
}
} // namespace infinilm::models::fm9gv
