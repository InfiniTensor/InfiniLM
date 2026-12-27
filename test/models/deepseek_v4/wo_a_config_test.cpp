#include "../../../csrc/models/deepseek_v4/deepseek_v4_common.hpp"

#include <cassert>
#include <fstream>

using infinilm::models::deepseek_v4::uses_wo_a_w8a16;
using nlohmann::json;

int main(int argc, char **argv) {
    json config;
    assert(!uses_wo_a_w8a16(config));
    auto &groups = config["quantization_config"]["config_groups"];
    groups["dense_linears"] = json::object();
    assert(!uses_wo_a_w8a16(config));

    auto &group = groups["wo_a_w8a16"];
    group = {{"targets", {R"(re:.*\.attn\.wo_a$)"}},
             {"input_activations", nullptr},
             {"weights", {{"type", "int"}, {"num_bits", 8}, {"strategy", "channel"}, {"symmetric", true}}}};
    assert(uses_wo_a_w8a16(config));
    const auto valid = group;
    auto reject = [&](const char *field, const json &value) {
        group[json::json_pointer(field)] = value;
        try {
            uses_wo_a_w8a16(config);
            assert(false);
        } catch (const std::invalid_argument &) {
        }
        group = valid;
    };
    reject("/weights/type", "float");
    reject("/weights/num_bits", 4);
    reject("/weights/symmetric", false);
    reject("/weights/strategy", "group");
    reject("/targets", json::array({"wo_b"}));
    reject("/input_activations", {{"num_bits", 8}});

    if (argc == 2) {
        assert(uses_wo_a_w8a16(json::parse(std::ifstream(argv[1]))));
    }
}
