// CPU dispatch regression. Link like deepseek_v4_attention_test.cpp.
#include "../request.hpp"
#include "decoder.hpp"

#include <algorithm>

using namespace infinilm::models::deepseek_v4;

static bool project(void *owner, void *out, void *, void *, void *,
                    size_t rows, size_t n, size_t) noexcept {
    *static_cast<size_t *>(owner) = rows;
    std::fill_n(static_cast<at::BFloat16 *>(out), rows * n, at::BFloat16(1.0f));
    return true;
}

int main() {
    const nlohmann::json cfg;
    for (bool packed : {false, true}) {
        const auto weight = at::zeros({32, packed ? 16 : 32}, at::kChar);
        const auto scale = at::ones({32}, at::kFloat);
        size_t submitted = 0;
        Request request{};
        request.owner = &submitted;
        const Context ctx{cfg, 0, 1, [&](const std::string &name) {
                              return name == "p.weight" ? weight : scale;
                          },
                          &request};
        for (int m : {1, 2, 16, 17}) {
            const auto x = at::zeros({m, 32}, at::kBFloat16);
            const bool native = m == 1 || (packed && m < 17);
            submitted = 0;
            request.i4_projection = request.i8_projection = project;
            const auto y = linear(ctx, x, "p", packed);
            TORCH_CHECK(y.sizes() == x.sizes() && y.eq(native ? 1 : 0).all().item<bool>());
            TORCH_CHECK(submitted == (native ? size_t(m) : 0));
            request.i4_projection = request.i8_projection = nullptr;
            TORCH_CHECK(linear(ctx, x, "p", packed).eq(0).all().item<bool>());
        }
    }
}
