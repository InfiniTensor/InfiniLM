#ifdef NDEBUG
#undef NDEBUG
#endif

#include "engine/compiler/paged_prepare_inputs.hpp"

#include <cassert>
#include <stdexcept>
#include <string>

namespace {

struct TestStream {
    int pending = 0;
    int drains = 0;

    void syncStream() {
        ++drains;
        pending = 0;
    }
};

void test_partial_submission() {
    TestStream stream;
    const std::runtime_error failure("Invalid input view.");
    try {
        infinilm::engine::copy_paged_graph_inputs(stream, [&] {
            ++stream.pending;
            throw failure;
        });
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(error.what() == std::string(failure.what()));
        assert(stream.pending == 0);
        assert(stream.drains == 1);
    }
}

void test_success() {
    TestStream stream;
    infinilm::engine::copy_paged_graph_inputs(stream, [&] {
        ++stream.pending;
        ++stream.pending;
        assert(stream.drains == 0);
    });
    assert(stream.pending == 0);
    assert(stream.drains == 1);
}

} // namespace

int main() {
    test_partial_submission();
    test_success();
}
