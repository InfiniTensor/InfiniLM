#include "mlp.hpp"
#include "../quantization/none_quantization.hpp"
#include "../../global_state/global_state.hpp"
#include "../../weights/weights.hpp"
#include "../moe/ep/ep_config.hpp"
#include "fused_activation.hpp"
#include "runtime/runtime.hpp"
#include "../bw_ops.hpp"
#include <exception>
#include <limits>

namespace infinilm::layers::mlp {

// Align only the TP8 down projection. The matching SwiGLU kernel
// writes the 16 padding elements with the activation, including prefill.
class HygonDown5 final : public quantization::NoneQuantization {
public:
    std::shared_ptr<quantization::BaseQuantization> process_weights_after_loading(
        runtime::Runtime &rt, quantization::ParamsMap &params, bool transpose, int dim) const override {
        auto src=params.at("weight");
        if (transpose || dim!=1 || src->shape()!=runtime::Shape{8192,3696} ||
            src->dtype()!=runtime::DataType::kBFloat16 || src->device()!=rt.device())
            throw std::invalid_argument("incompatible FM9G down projection");
        auto w=runtime::Tensor::empty_parameter(rt,{8192,3712},src->dtype());
        try {
            rt.setDeviceMemoryAsync(w->data(),0,w->nbytes(),rt.stream());
            w->narrow({{1,0,3696}})->copy_from(rt,src);
            rt.syncStream();
        } catch (...) {
            try { rt.syncStream(); } catch (...) { std::terminate(); }
            throw;
        }
        params.at("weight")=w;
        return std::const_pointer_cast<quantization::BaseQuantization>(shared_from_this());
    }
};

MLP::MLP(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
         size_t layer_idx, const engine::distributed::RankInfo &rank_info,
         backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config) {
    (void)layer_idx;
    (void)attention_backend;
    (void)ep_config; // MLP does not consume EP resources.
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("MLP construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit MLP construction resources");
    }
    if (model_config->get<int64_t>("hidden_size") <= 0 || model_config->get<int64_t>("intermediate_size") <= 0) {
        throw std::invalid_argument("Explicit MLP requires positive dimensions");
    }
    hidden_size_ = model_config->get<size_t>("hidden_size");
    intermediate_size_ = model_config->get<size_t>("intermediate_size");
    const auto dtype = model_config->get_dtype();
    const size_t bytes = infinilm::runtime::dsize(dtype), limit = std::numeric_limits<size_t>::max();
    if (intermediate_size_ % static_cast<size_t>(rank_info.tp_size) != 0 || intermediate_size_ > limit / 2
        || hidden_size_ > limit / (2 * intermediate_size_)
        || 2 * intermediate_size_ * hidden_size_ > limit / bytes) {
        throw std::length_error("Explicit MLP projection size or TP geometry is invalid");
    }
    use_bias_ = model_config->get_or<bool>("mlp_bias", false);
    auto quantization_method = model_config->get_quantization_method();
    try {
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); };
        // Failed GateUp construction drains its own still-live BaseLinear parameters before returning an error.
        gate_up_proj_ = std::make_shared<layers::linear::GateUpParallelLinear>(
            runtime, hidden_size_, intermediate_size_, "gate_proj", "up_proj", register_fn,
            quantization_method, use_bias_, dtype, rank_info);
        if (std::getenv("BW_FM_PAD5") && runtime.device().type()==infinilm::runtime::Device::Type::kHygon &&
            model_config->get_or<std::string>("model_type","")=="qwen2" &&
            rank_info.tp_size==8 && !use_bias_ && hidden_size_==8192 && intermediate_size_==29568 &&
            dtype==infinilm::runtime::DataType::kBFloat16 && quantization_method &&
            quantization_method->get_quant_scheme()==infinilm::quantization::QuantScheme::NONE) {
            quantization_method=std::make_shared<HygonDown5>();
        }
        down_proj_ = std::make_shared<layers::linear::RowParallelLinear>(
            runtime, intermediate_size_, hidden_size_, quantization_method,
            use_bias_, dtype, rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
        // Keep the member owner alive if map insertion throws.
        this->bind_child("down_proj", down_proj_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor MLP::forward(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &hidden_states) const {
    auto hidden_states_mutable = hidden_states;
    // GateUpParallelLinear produces the packed [gate, up] layout expected here.
    auto gate_up = gate_up_proj_->forward(runtime, hidden_states_mutable);
    auto activation_shape = gate_up->shape();
    if (activation_shape.empty() || activation_shape.back() % 2 != 0) {
        throw std::runtime_error("SiluAndMul input last dim must be even.");
    }
    activation_shape.back() /= 2;
    if (activation_shape.back()==3696 && std::getenv("BW_FM_PAD5") &&
        runtime.device().type()==infinilm::runtime::Device::Type::kHygon &&
        gate_up->dtype()==infinilm::runtime::DataType::kBFloat16 &&
        down_proj_->weight()->shape()==infinilm::runtime::Shape{8192,3712}) {
        using Launch=int(*)(void*,const void*,void*,int);
        static Launch fn=reinterpret_cast<Launch>(dlsym(RTLD_DEFAULT,"bw_pad5"));
        auto rows=gate_up->numel()/7392;
        if (!fn || !gate_up->is_contiguous() || rows>65536)
            throw std::runtime_error("BW_FM_PAD5 launch unavailable");
        activation_shape.back()=3712;
        auto tiled=infinilm::runtime::Tensor::empty(runtime,activation_shape,gate_up->dtype());
        auto launch=[&runtime,rows](infinilm::runtime::Tensor x,infinilm::runtime::Tensor y) {
            if(fn(reinterpret_cast<void*>(runtime.stream()),x->data(),y->data(),int(rows)))
                throw std::runtime_error("BW_FM_PAD5 SwiGLU failed");
        };
        if (runtime.isGraphRecording()) {
            using namespace infinilm::execution::graph;
            GraphTensor g(runtime,gate_up),y(runtime,tiled);
            runtime.addGraphOperator(std::make_shared<RecordedCall>(
                [=]() mutable {launch(g,y);},true,false));
        } else launch(gate_up,tiled);
        static thread_local bool log=true;
        if(log){std::fprintf(stderr,"BW_FM_PAD5 verified width=3712 rows=%zu\n",rows);log=false;}
        return down_proj_->forward(runtime,tiled);
    }
    auto intermediate = infinilm::runtime::Tensor::empty(runtime, activation_shape, gate_up->dtype());
    if (!bw::point(runtime,2,intermediate,gate_up,{},0))
        infinilm::layers::mlp::packed_activation_into(runtime, intermediate, gate_up);
    auto output = down_proj_->forward(runtime, intermediate);
    return output;
}
} // namespace infinilm::layers::mlp
