#include "base_quantization.hpp"
#include <fstream>
#include "execution/submit.hpp"

#include "../../engine/distributed/communication_group.hpp"

namespace infinilm::quantization {

infinilm::runtime::Tensor BaseQuantization::forward_allreduce(
    infinilm::runtime::Runtime &runtime,
    const ParamsMap &params,
    const infinilm::runtime::Tensor &input,
    bool has_bias,
    infinicclComm_t communicator,
    float alpha) const {
    auto output = forward(runtime, params, input, false, alpha);
    if (std::getenv("INFINILM_QWEN4_PROJ_SCAN") != nullptr) {
        static thread_local bool reported = false;
        if (!reported) {
            runtime.syncStream();
            const auto flat = output->view({output->numel() / output->size(output->ndim() - 1), output->size(output->ndim() - 1)});
            std::ofstream report("/tmp/qwen4_proj_local_" + std::to_string(runtime.device().index()) + ".log");
            report << "device=" << runtime.device().index() << " shape=" << flat->shape().at(0)
                   << "," << flat->shape().at(1) << " first=" << flat->narrow({{0, 0, 1}, {1, 0, 8}}) << std::endl;
            reported = true;
        }
    }
    infinilm::engine::distributed::allreduce_(
        runtime, output, output, infinicclSum, communicator);
    if (has_bias) {
        {
            const auto ops_other = params.at("bias");
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), output, ops_other, output);
            INFINILM_TRACE_OP(Add, output);
        }
    }
    return output;
}

} // namespace infinilm::quantization
