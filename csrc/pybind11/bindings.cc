#if defined(INFINILM_V4_DYNAMIC_OFFSET)
#include <cmath>
#endif
#include <infini/ops.h>
#include <pybind11/pybind11.h>
#include <stdexcept>

#include "cache/cache.hpp"
#include "engine/engine.hpp"

namespace py = pybind11;

namespace infinilm::runtime {
void bind_runtime(py::module_ &m);
}

PYBIND11_MODULE(_infinilm, m) {
    m.doc() = "InfiniLM Python bindings";
#if defined(INFINILM_V4_BLOCK_FP8)
    m.attr("_v4_profile") = "block_fp8";
#elif defined(INFINILM_V4_CHANNEL_INT8)
    m.attr("_v4_profile") = "channel_int8";
#elif defined(INFINILM_V4_FULL_INT8)
    m.attr("_v4_profile") = "full_int8";
#elif defined(INFINILM_V4_DYNAMIC_OFFSET)
    m.attr("_v4_profile") = "dynamic_offset";
#elif defined(INFINILM_V4_PACKED_INT4)
    m.attr("_v4_profile") = "packed_int4";
#elif defined(INFINILM_V4_DSPARK)
    m.attr("_v4_profile") = "dspark";
#else
    m.attr("_v4_profile") = "";
#endif

    auto core = m.def_submodule("_core");
    infinilm::runtime::bind_runtime(core);

    infinilm::cache::bind_cache(m);
    infinilm::engine::bind_hook_registry(m);
    infinilm::engine::distributed::bind_dist_config(m);
#if defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4)

    py::class_<infinilm::engine::MtpHiddenPack>(m, "_MtpHiddenPack");
    m.def("_mtp_span_pack", [](
                                const std::vector<infinilm::runtime::Tensor> &source,
                                const std::vector<std::pair<size_t, size_t>> &bounds) {
        if (source.size() != 8 || bounds.empty()) {
            throw py::value_error("packed HC requires eight ranks and valid rows");
        }
        infinilm::engine::MtpHiddenPack result;
        result.by_rank.reserve(source.size());
        for (const auto &t : source) {
            if (!t || t->ndim() != 3) {
                throw py::value_error("packed HC requires a 3D tensor on each rank");
            }
            auto &rank = result.by_rank.emplace_back();
            rank.reserve(bounds.size());
            for (const auto &[start, count] : bounds) {
                if (!count || start > t->size(0) || count > t->size(0) - start) {
                    throw py::value_error("invalid HC row span");
                }
                rank.emplace_back(t->narrow({{0, start, count}}));
            }
        }
        return result;
    });
#endif
    infinilm::engine::bind_infer_engine(m);

    // Loading-only CPU conversion. Storage stays with the caller; numerical
    // conversion and validation belong to Ops, not a second LM implementation.
    m.def("_cast_checkpoint_tensor_", [](infinilm::runtime::Tensor input, infinilm::runtime::Tensor output) {
        const auto checkpoint_float = [](infinilm::runtime::DataType dtype) {
            return dtype == infinilm::runtime::DataType::kFloat32
                || dtype == infinilm::runtime::DataType::kFloat16
                || dtype == infinilm::runtime::DataType::kBFloat16;
        };
        if (!input || !output
            || input->device().type() != infinilm::runtime::Device::Type::kCpu
            || output->device() != input->device()
            || input->shape() != output->shape()
            || !checkpoint_float(input->dtype()) || !checkpoint_float(output->dtype())) {
            throw std::invalid_argument("checkpoint Cast requires matching CPU shapes and FP32/FP16/BF16 tensors");
}
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        // A checkpoint conversion cannot overwrite unread source bytes.
        const auto src = reinterpret_cast<uintptr_t>(input->data());
        const auto dst = reinterpret_cast<uintptr_t>(output->data());
        if (input->numel() && (src <= dst ? dst - src < input->nbytes() : src - dst < output->nbytes())) {
            throw std::invalid_argument("checkpoint Cast requires disjoint input and output storage");
        }
#endif
        if (input->numel() != 0 && input->data() == output->data()
            && input->dtype() != output->dtype()) {
            throw std::invalid_argument("checkpoint dtype conversion requires distinct storage");
        }
        const infini::ops::Tensor input_view{input->view()};
        const infini::ops::Tensor output_view{output->view()};
        infini::ops::Cast::Call(input_view, output_view); }, py::arg("input"), py::arg("output"), py::call_guard<py::gil_scoped_release>());

    m.def("_scale_checkpoint_tensor_", [](infinilm::runtime::Tensor input, double alpha, infinilm::runtime::Tensor output) {
        if (!input || !output
            || input->device().type() != infinilm::runtime::Device::Type::kCpu
            || output->device() != input->device()
            || input->shape() != output->shape() || input->dtype() != output->dtype()
            || (input->dtype() != infinilm::runtime::DataType::kFloat32
                && input->dtype() != infinilm::runtime::DataType::kFloat16
                && input->dtype() != infinilm::runtime::DataType::kBFloat16)) {
            throw std::invalid_argument("checkpoint scalar Mul requires matching CPU shapes and FP32/FP16/BF16 dtype");
        }
        const infini::ops::Tensor input_view{input->view()};
        const infini::ops::Tensor output_view{output->view()};
        infini::ops::Mul::Call(input_view, alpha, output_view); }, py::arg("input"), py::arg("alpha"), py::arg("output"), py::call_guard<py::gil_scoped_release>());

    m.def("_normalize_checkpoint_tensor_", [](infinilm::runtime::Tensor input, double eps, infinilm::runtime::Tensor output) {
        if (!input || !output
            || input->device().type() != infinilm::runtime::Device::Type::kCpu
            || output->device() != input->device()
            || input->shape() != output->shape() || input->ndim() != 2
            || input->dtype() != output->dtype()
            || (input->dtype() != infinilm::runtime::DataType::kFloat32
                && input->dtype() != infinilm::runtime::DataType::kFloat16
                && input->dtype() != infinilm::runtime::DataType::kBFloat16)) {
            throw std::invalid_argument("checkpoint RowL2Normalize requires matching rank2 CPU shapes and FP32/FP16/BF16 dtype");
        }
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        if (input->dtype() != infinilm::runtime::DataType::kFloat32) {
            throw std::invalid_argument("checkpoint RowL2Normalize fallback currently requires FP32 CPU tensors");
        }
        const auto rows = input->shape().at(0);
        const auto cols = input->shape().at(1);
        const auto *src = reinterpret_cast<const float *>(input->data());
        auto *dst = reinterpret_cast<float *>(output->data());
        for (size_t row = 0; row < rows; ++row) {
            double sum = 0.0;
            for (size_t col = 0; col < cols; ++col) {
                const double value = src[row * cols + col];
                sum += value * value;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(sum + eps));
            for (size_t col = 0; col < cols; ++col) {
                dst[row * cols + col] = src[row * cols + col] * inv;
            }
        } }, py::arg("input"), py::arg("eps"), py::arg("output"), py::call_guard<py::gil_scoped_release>());
#else
        const infini::ops::Tensor input_view{input->view()};
        const infini::ops::Tensor output_view{output->view()};
        infini::ops::RowL2Normalize::Call(input_view, eps, output_view); }, py::arg("input"), py::arg("eps"), py::arg("output"), py::call_guard<py::gil_scoped_release>());
#endif
}
