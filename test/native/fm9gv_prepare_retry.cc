#include "prepare_state.hpp"

#include <cassert>
#include <memory>
#include <stdexcept>

struct Pass {
    std::shared_ptr<int> graph;
};
struct State {
    Pass decode, prefill;
    std::shared_ptr<int> cache;
};

int main() {
    using infinilm::models::fm9gv::prepare_state;
    for (int fail : {1, 2}) {
        State state;
        int calls = 0;
        std::weak_ptr<int> allocated;
        auto prepare = [&](State &next) {
            ++calls;
            next.cache = std::make_shared<int>(0);
            allocated = next.cache;
            if (calls == 1 && fail == 1) {
                throw std::runtime_error("decode");
            }
            next.decode.graph = std::make_shared<int>(1);
            if (calls == 1) {
                throw std::runtime_error("prefill");
            }
            next.prefill.graph = std::make_shared<int>(2);
        };
        try {
            prepare_state(state, prepare);
            return 1;
        } catch (const std::runtime_error &) {
            assert(!state.cache && !state.decode.graph && !state.prefill.graph);
            assert(allocated.expired());
        }
        prepare_state(state, prepare);
        prepare_state(state, prepare);
        assert(calls == 2 && state.cache && state.decode.graph && state.prefill.graph);
    }
}
