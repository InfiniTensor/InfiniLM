#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"

#include <array>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace infinilm::runtime;

void require(bool condition, const char *message = "tensor empty view assertion failed") {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class Error, class Function>
void expect_error(Function function) {
    try {
        function();
    } catch (const Error &) { return; }
    throw std::runtime_error("expected view exception was not raised");
}

void run() {
    const Device cpu{Device::Type::kCpu, 0};
    auto owner = std::make_shared<std::vector<float>>(8, 17.0F);
    std::weak_ptr<std::vector<float>> weak_owner = owner;
    auto base = Tensor::from_blob(owner->data(), {8}, DataType::kFloat32, cpu, owner);
    auto *end = reinterpret_cast<std::byte *>(owner->data() + 8);
    auto empty = base->narrow({{0, 8, 0}});
    auto flat = empty->view({0});
    auto multi = empty->view({2, 0, 3, 0});
    require(flat->data() == end && multi->data() == end);
    require(flat->strides() == Strides{1});
    require(multi->strides() == Strides({3, 3, 1, 1}));
    require(multi->numel() == 0 && multi->nbytes() == 0);
    expect_error<std::invalid_argument>([&] { (void)empty->view({}); });
    expect_error<std::invalid_argument>([&] { (void)empty->view({1}); });
    const auto max_size = std::numeric_limits<Size>::max();
    expect_error<std::length_error>([&] { (void)empty->view({max_size, 2}); });
    expect_error<std::length_error>([&] { (void)empty->view({0, max_size}); });
    owner.reset();
    base.reset();
    empty.reset();
    flat.reset();
    require(!weak_owner.expired());
    multi.reset();
    require(weak_owner.expired());

    // Preserve custom strides when the empty shape is unchanged.
    auto custom = Tensor::strided_from_blob(nullptr, {0, 3}, {9, 2}, DataType::kFloat32, cpu);
    require(custom->view({0, 3})->strides() == Strides({9, 2}));
    require(custom->view({0})->numel() == 0);

    float value = 31.0F;
    auto scalar = Tensor::from_blob(&value, {}, DataType::kFloat32, cpu);
    const Shape overflow{max_size / 2 + 1, 2};
    expect_error<std::length_error>([&] {
        (void)Tensor::strided_from_blob(&value, overflow, {0, 0}, DataType::kFloat32, cpu);
    });
    expect_error<std::length_error>([&] { (void)scalar->as_strided(overflow, {0, 0}); });
    auto broadcast = scalar->as_strided({max_size / sizeof(value) + 1}, {0});
    require(broadcast->numel() == max_size / sizeof(value) + 1);
    expect_error<std::length_error>([&] { (void)broadcast->nbytes(); });
    auto zero = scalar->as_strided({max_size, 2, 0}, {0, 0, 0});
    require(zero->numel() == 0 && zero->view().numel() == 0);
    auto singleton = scalar->view({1, 1});
    require(scalar->numel() == 1);
    require(singleton->strides() == Strides({1, 1}));
    require(singleton->data() == reinterpret_cast<std::byte *>(&value));
    require(singleton->view({})->shape().empty());
    require(scalar->view({})->strides().empty());
    expect_error<std::invalid_argument>([&] { (void)scalar->view({0}); });
    expect_error<std::invalid_argument>([&] { (void)scalar->view({2}); });

    std::vector<float> values(12);
    auto ordinary = Tensor::from_blob(values.data(), {3, 4}, DataType::kFloat32, cpu);
    auto reshaped = ordinary->view({2, 6});
    require(reshaped->strides() == Strides({6, 1}));
    require(reshaped->data() == ordinary->data());
    auto offset = ordinary->narrow({{0, 1, 2}})->view({8});
    require(offset->data() == reinterpret_cast<std::byte *>(values.data() + 4));
    expect_error<std::invalid_argument>([&] { (void)ordinary->view({11}); });
    expect_error<std::length_error>([&] { (void)ordinary->view({max_size, max_size}); });
    auto transposed = ordinary->permute({1, 0});
    require(transposed->numel() == 12);
    expect_error<std::runtime_error>([&] { (void)transposed->view({12}); });
}

void run_borrowed_cuda_view() {
    const Device device{Device::Type::kNvidia, 0};
    const auto runtime = Runtime::create(device);
    constexpr std::array<float, 12> data{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    constexpr std::array<float, 8> expected{8, 16, 10, 18, 12, 20, 14, 22};
    auto storage = runtime->allocateParameterMemory(sizeof(data));
    const std::weak_ptr<Memory> weak_storage = storage;
    runtime->memcpyH2D(storage->data(), data.data(), sizeof(data), false);

    auto input = Tensor::from_blob(storage->data(), {3, 4}, DataType::kFloat32, device, storage)
                     ->narrow({{0, 1, 2}})
                     ->permute({1, 0});
    const auto view = input->view();
    require(view.data() == storage->data() + 4 * sizeof(float), "Borrowed CUDA view lost the storage offset.");
    require(view.shape() == Shape{4, 2} && view.strides() == Strides{1, 4}, "Borrowed CUDA view changed shape or strides.");

    auto output = Tensor::empty(*runtime, {4, 2}, DataType::kFloat32);
    const auto config = infini::ops::Add::DefaultConfig(device.type());
    const auto submit_add = [&] {
        infinilm::execution::submit<infini::ops::Add>(*runtime, config, input, input, output);
    };
    const auto check_output = [&](const char *message, const auto &reference) {
        std::array<float, expected.size()> actual{};
        runtime->syncStream();
        runtime->memcpyD2H(actual.data(), output->data(), sizeof(actual));
        require(actual == reference, message);
    };

    submit_add();
    check_output("Eager CUDA add read the wrong borrowed elements.", expected);

    runtime->startGraphRecording(/*require_device_graph=*/true);
    submit_add();
    auto graph = runtime->stopGraphRecording();
    require(graph->execution_report().device_graph_segments == 1, "Expected one captured CUDA graph segment.");
    input.reset();
    storage.reset();
    require(!weak_storage.expired(), "CUDA graph dropped the borrowed allocation before replay.");

    runtime->setDeviceMemory(output->data(), 0, output->nbytes());
    graph->run();
    check_output("CUDA graph replay read the wrong borrowed elements.", expected);
    // Change the input through the last owner and verify a fresh replay.
    auto replay_data = data;
    auto replay_expected = expected;
    for (auto &value : replay_data) {
        value += 1;
    }
    for (auto &value : replay_expected) {
        value += 2;
    }
    runtime->memcpyH2D(weak_storage.lock()->data(), replay_data.data(), sizeof(replay_data), false);
    graph->run();
    check_output("CUDA graph replay used stale input.", replay_expected);
    graph.reset();
    require(weak_storage.expired(), "Borrowed allocation outlived the CUDA graph.");
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view{argv[1]} == "--cuda") {
            run_borrowed_cuda_view();
            std::puts("tensor_empty_view_test --cuda: PASS");
            return 0;
        }
        require(argc == 1, "Usage: tensor_empty_view_test [--cuda]");
        run();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "tensor_empty_view_test: %s\n", error.what());
        return 1;
    }
    std::puts("tensor_empty_view_test: PASS");
    return 0;
}
