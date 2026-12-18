#pragma once

#include <cstddef>

namespace infinilm::models::deepseek_v4 {

// A cache-only NextN pass and a full target pass both propagate the layer
// output, including the empty result of a terminal cache write.
template <class Tensor, class Forward>
Tensor forward_decoder_layers(Tensor hidden_states, std::size_t num_layers, Forward forward) {
    for (std::size_t layer = 0; layer < num_layers; ++layer) {
        hidden_states = forward(layer, hidden_states);
    }
    return hidden_states;
}

enum class Sublayer { Attention,
                      FeedForward };

// Keep the mHC coefficients alive through post-processing. The caller owns
// quantization, cache updates and any fused collective + post operation.
template <class Tensor, class Prepare, class Attention, class FeedForward, class Post>
Tensor forward_decoder_layer(const Tensor &input, Prepare prepare, Attention attention,
                             FeedForward feed_forward, Post post) {
    auto run = [&](Sublayer branch, const Tensor &residual, auto &compute) {
        auto mix = prepare(branch, residual);
        auto output = compute(mix);
        return post(branch, residual, mix, output);
    };
    auto hidden_states = run(Sublayer::Attention, input, attention);
    return run(Sublayer::FeedForward, hidden_states, feed_forward);
}

} // namespace infinilm::models::deepseek_v4
