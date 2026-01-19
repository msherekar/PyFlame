#include "pyflame/nn/linear.hpp"

#include <cmath>
#include <sstream>

namespace pyflame::nn {

Linear::Linear(int64_t in_features, int64_t out_features, bool bias)
    : in_features_(in_features)
    , out_features_(out_features)
    , use_bias_(bias)
{
    set_name("Linear");

    // Kaiming/He initialization for ReLU networks
    // std = sqrt(2 / fan_in)
    float std = std::sqrt(2.0f / static_cast<float>(in_features));

    // Weight: [out_features, in_features]
    weight_ = register_parameter("weight", Tensor::randn({out_features, in_features}) * std);

    // Bias: [out_features]
    if (use_bias_) {
        bias_ = register_parameter("bias", Tensor::zeros({out_features}));
    }
}

Tensor Linear::forward(const Tensor& input) {
    // input: [..., in_features]
    // weight: [out_features, in_features]
    // output: [..., out_features]

    // y = x @ weight^T
    auto weight_t = weight_.transpose(0, 1);  // [in_features, out_features]
    auto output = matmul(input, weight_t);

    if (use_bias_) {
        output = output + bias_;
    }

    return output;
}

void Linear::load_state_dict(const std::map<std::string, Tensor>& dict) {
    // Call base class to copy data into parameters_ map
    Module::load_state_dict(dict);
    
    // Re-assign weight_ and bias_ from state_dict() to ensure they're in sync.
    // Even though weight_ and parameters_["weight"] should share the same TensorImpl
    // after the data copy, we reassign to be absolutely sure they're synchronized.
    auto updated_state = state_dict();
    if (updated_state.count("weight") > 0) {
        weight_ = updated_state["weight"];
        // Force materialization to ensure the data is actually there
        weight_.eval();
    }
    if (use_bias_ && updated_state.count("bias") > 0) {
        bias_ = updated_state["bias"];
        bias_.eval();
    }
}

std::string Linear::to_string() const {
    std::ostringstream oss;
    oss << "Linear(in_features=" << in_features_
        << ", out_features=" << out_features_
        << ", bias=" << (use_bias_ ? "true" : "false")
        << ")";
    return oss.str();
}

}  // namespace pyflame::nn
