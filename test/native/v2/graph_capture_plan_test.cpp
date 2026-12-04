#include "v2/engine/graph/capture_plan.hpp"

#include <stdexcept>

int main() {
    using namespace infinilm::v2;
    for (size_t cap : {1, 7, 32}) {
        const auto plan = graph_capture_plan(cap);
        if (plan.size() != cap) {
            throw std::logic_error("missing decode shapes");
        }
        for (size_t i = 0; i < cap; ++i) {
            if (plan[i] != GraphShape{cap - i, cap - i}) {
                throw std::logic_error("decode capture must be exact and largest first");
            }
        }
    }
    if (graph_capture_plan(4, "2:2,1:16,2:16,1:16") != std::vector<GraphShape>{{2, 16}, {1, 16}, {2, 2}}) {
        throw std::logic_error("incorrect explicit capture plan");
    }
    for (auto invalid : {"", "0:1", "1", "5:5", "2:1"}) {
        try {
            (void)graph_capture_plan(4, invalid);
        } catch (const std::invalid_argument &) { continue; }
        throw std::logic_error("accepted invalid graph shape");
    }
}
