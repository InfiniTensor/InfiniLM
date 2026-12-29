#include "runtime/runtime.hpp"
#include "weights/weights.hpp"

#include <stdexcept>
#include <string>

namespace {
struct Tree : infinilm::weights::ModelWeights {
    using ModelWeights::bind_child;
    using ModelWeights::bind_weight;
};
} // namespace

int main() {
    using namespace infinilm::weights;
    auto runtime = Runtime::create({infinilm::runtime::Device::Type::kCpu, 0});
    const auto scalar = [&]() {
        Weight weight(*runtime, {1}, DataType::kFloat32);
        *reinterpret_cast<float *>(weight->data()) = 0;
        return weight;
    };
    Tree root;
    auto layer = root.bind_child("layers", std::make_shared<Tree>());
    auto nested = root.bind_child("layers.0", std::make_shared<Tree>());
    auto empty = root.bind_child("", std::make_shared<Tree>());
    auto local = root.bind_weight("layers.0.w", scalar());
    auto first = layer->bind_weight("0.w", scalar());
    auto second = nested->bind_weight("w", scalar());
    auto extra = empty->bind_weight("scale", scalar());
    auto source = scalar();
    *reinterpret_cast<float *>(source->data()) = 1;
    auto expected = root.state_dict().at("layers.0.w");
    root.load_parameters_no_sync(*runtime, {{"layers.0.w", source}, {".scale", source}});
    for (auto tensor : {local, first, second, extra}) {
        const bool loaded = tensor->data() == expected->data() || tensor->data() == extra->data();
        if (*reinterpret_cast<float *>(tensor->data()) != (loaded ? 1.0f : 0.0f)) {
            throw std::runtime_error("Batch lookup diverged from state_dict");
        }
    }
    root.load_parameters_no_sync(*runtime, {{"layers.0.unknown", source}}, false);
    try {
        root.load_parameters_no_sync(*runtime, {{"layers.0.unknown", source}});
    } catch (const std::runtime_error &error) {
        return std::string(error.what()).find("layers.0.unknown") == std::string::npos;
    }
    throw std::runtime_error("Strict loading accepted an unknown name");
}
