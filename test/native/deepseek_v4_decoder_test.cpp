#ifdef NDEBUG
#undef NDEBUG
#endif

#include "models/deepseek_v4/deepseek_v4_decoder.hpp"

#include <cassert>
#include <stdexcept>
#include <vector>

using namespace infinilm::models::deepseek_v4;

int main() {
    std::vector<int> trace;
    const auto output = forward_decoder_layers(1, 3, [&](size_t index, int input) {
        trace.push_back(static_cast<int>(index));
        return forward_decoder_layer(
            input,
            [&](Sublayer kind, int residual) {
                trace.push_back(kind == Sublayer::Attention ? 10 : 20);
                return residual + 1;
            },
            [&](int value) {
                trace.push_back(11);
                return value * 2;
            },
            [&](int value) {
                trace.push_back(21);
                return value * 3;
            },
            [&](Sublayer kind, int residual, int mix, int result) {
                assert(mix == residual + 1);
                trace.push_back(kind == Sublayer::Attention ? 12 : 22);
                return residual + result;
            });
    });
    // Each layer computes (3x + 2) * 4 + 3.
    assert(output == 3455);
    assert((trace == std::vector<int>{0, 10, 11, 12, 20, 21, 22, 1, 10, 11, 12, 20, 21, 22, 2, 10, 11, 12, 20, 21, 22}));
    assert(forward_decoder_layers(7, 0, [](size_t, int) { return -1; }) == 7);
    bool failed = false;
    try {
        forward_decoder_layers(1, 2, [](size_t index, int) -> int {
            assert(index == 0);
            throw std::runtime_error("cache unavailable");
        });
    } catch (const std::runtime_error &) {
        failed = true;
    }
    assert(failed);
}
