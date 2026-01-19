#include "pyflame/core/tensor_impl.hpp"
#include "pyflame/ir/shape_inference.hpp"
#include <cmath>
#include <algorithm>
#include <memory>

namespace pyflame {

void* TensorImpl::materialize() {
    if (data_) {
        return data_.get();
    }

    // For now, we execute operations eagerly on the CPU
    // In the full implementation, this would compile to CSL and run on WSE

    if (node_->is_constant() && node_->has_constant_data()) {
        // Copy constant data
        size_t bytes = node_->output_spec().size_bytes();
        data_ = std::shared_ptr<uint8_t>(
            static_cast<uint8_t*>(Allocator::allocate(bytes)),
            [](uint8_t* p) { Allocator::deallocate(p); }
        );
        std::memcpy(data_.get(), node_->constant_data().data(), bytes);
        node_->mark_evaluated();
        return data_.get();
    }

    // Execute the operation on CPU (reference implementation)
    if (node_->is_operation()) {
        execute_cpu();
    }

    return data_.get();
}

// CPU reference implementation for operations
void TensorImpl::execute_cpu() {
    const auto& inputs = node_->inputs();
    auto op = node_->op_type();
    int64_t numel = node_->numel();
    size_t bytes = node_->output_spec().size_bytes();

    // Allocate output
    data_ = std::shared_ptr<uint8_t>(
        static_cast<uint8_t*>(Allocator::allocate(bytes)),
        [](uint8_t* p) { Allocator::deallocate(p); }
    );

    // Get input data (forces their materialization)
    // Keep input TensorImpls alive to prevent data deallocation
    std::vector<std::shared_ptr<TensorImpl>> input_impls;
    std::vector<const float*> input_data;
    for (const auto& input : inputs) {
        if (input->has_constant_data()) {
            input_data.push_back(input->constant_data_as<float>());
            input_impls.push_back(nullptr);  // No need to keep constant impl
        } else {
            // Create TensorImpl to materialize input
            auto input_impl = std::make_shared<TensorImpl>();
            input_impl->graph_ = graph_;
            input_impl->node_ = input;
            input_impl->materialize();  // This will recursively materialize
            input_impls.push_back(input_impl);  // Keep alive
            input_data.push_back(reinterpret_cast<const float*>(input_impl->data()));
        }
    }

    float* output = reinterpret_cast<float*>(data_.get());

    switch (op) {
        // Binary elementwise ops
        case ir::OpType::ADD:
            if (input_data[0] && input_data[1]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = input_data[0][i] + input_data[1][i];
                }
            }
            break;

        case ir::OpType::SUB:
            if (input_data[0] && input_data[1]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = input_data[0][i] - input_data[1][i];
                }
            }
            break;

        case ir::OpType::MUL:
            if (input_data[0] && input_data[1]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = input_data[0][i] * input_data[1][i];
                }
            }
            break;

        case ir::OpType::DIV:
            if (input_data[0] && input_data[1]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = input_data[0][i] / input_data[1][i];
                }
            }
            break;

        // Unary ops
        case ir::OpType::NEG:
            if (input_data[0]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = -input_data[0][i];
                }
            }
            break;

        case ir::OpType::ABS:
            if (input_data[0]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = std::abs(input_data[0][i]);
                }
            }
            break;

        case ir::OpType::SQRT:
            if (input_data[0]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = std::sqrt(input_data[0][i]);
                }
            }
            break;

        case ir::OpType::EXP:
            if (input_data[0]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = std::exp(input_data[0][i]);
                }
            }
            break;

        case ir::OpType::LOG:
            if (input_data[0]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = std::log(input_data[0][i]);
                }
            }
            break;

        case ir::OpType::SIN:
            if (input_data[0]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = std::sin(input_data[0][i]);
                }
            }
            break;

        case ir::OpType::COS:
            if (input_data[0]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = std::cos(input_data[0][i]);
                }
            }
            break;

        case ir::OpType::TANH:
            if (input_data[0]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = std::tanh(input_data[0][i]);
                }
            }
            break;

        // Activation functions
        case ir::OpType::RELU:
            if (input_data[0]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = std::max(0.0f, input_data[0][i]);
                }
            }
            break;

        case ir::OpType::SIGMOID:
            if (input_data[0]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = 1.0f / (1.0f + std::exp(-input_data[0][i]));
                }
            }
            break;

        case ir::OpType::GELU:
            if (input_data[0]) {
                // Approximate GELU: x * sigmoid(1.702 * x)
                for (int64_t i = 0; i < numel; ++i) {
                    float x = input_data[0][i];
                    output[i] = x * (1.0f / (1.0f + std::exp(-1.702f * x)));
                }
            }
            break;

        case ir::OpType::SILU:
            if (input_data[0]) {
                // SiLU: x * sigmoid(x)
                for (int64_t i = 0; i < numel; ++i) {
                    float x = input_data[0][i];
                    output[i] = x / (1.0f + std::exp(-x));
                }
            }
            break;

        // Softmax operations
        case ir::OpType::SOFTMAX: {
            if (input_data[0]) {
                constexpr float EPSILON = 1e-7f;
                auto shape = inputs[0]->shape();
                int dim_attr = node_->get_attr<int>("dim", -1);
                
                // Handle negative dimension (count from end)
                int dim_idx = (dim_attr < 0) ? static_cast<int>(shape.size()) + dim_attr : dim_attr;
                if (dim_idx < 0 || dim_idx >= static_cast<int>(shape.size())) {
                    throw std::runtime_error("Softmax dimension out of range");
                }
                
                // Compute batch size and dimension size
                int64_t dim_size = shape[dim_idx];
                int64_t batch_size = numel / dim_size;
                
                if (dim_size <= 0) {
                    throw std::invalid_argument("Softmax dimension must be positive");
                }
                
                // For now, handle only softmax over last dimension (simplified)
                // Full implementation would need to handle arbitrary dimensions
                if (dim_idx == static_cast<int>(shape.size()) - 1) {
                    for (int64_t b = 0; b < batch_size; ++b) {
                        const float* row = input_data[0] + b * dim_size;
                        float* out_row = output + b * dim_size;
                        
                        // Find max for numerical stability
                        float max_val = row[0];
                        for (int64_t i = 1; i < dim_size; ++i) {
                            max_val = std::max(max_val, row[i]);
                        }
                        
                        // Compute exp and sum
                        float sum = 0.0f;
                        for (int64_t i = 0; i < dim_size; ++i) {
                            out_row[i] = std::exp(row[i] - max_val);
                            sum += out_row[i];
                        }
                        
                        // Normalize with epsilon to avoid division by zero
                        if (sum < EPSILON) {
                            sum = EPSILON;
                        }
                        for (int64_t i = 0; i < dim_size; ++i) {
                            out_row[i] /= sum;
                        }
                    }
                } else {
                    throw std::runtime_error("Softmax over non-last dimension not yet implemented in CPU executor");
                }
            }
            break;
        }

        case ir::OpType::LOG_SOFTMAX: {
            if (input_data[0]) {
                constexpr float EPSILON = 1e-7f;
                auto shape = inputs[0]->shape();
                int dim_attr = node_->get_attr<int>("dim", -1);
                
                // Handle negative dimension (count from end)
                int dim_idx = (dim_attr < 0) ? static_cast<int>(shape.size()) + dim_attr : dim_attr;
                if (dim_idx < 0 || dim_idx >= static_cast<int>(shape.size())) {
                    throw std::runtime_error("Log-softmax dimension out of range");
                }
                
                // Compute batch size and dimension size
                int64_t dim_size = shape[dim_idx];
                int64_t batch_size = numel / dim_size;
                
                if (dim_size <= 0) {
                    throw std::invalid_argument("Log-softmax dimension must be positive");
                }
                
                // For now, handle only log-softmax over last dimension (simplified)
                if (dim_idx == static_cast<int>(shape.size()) - 1) {
                    for (int64_t b = 0; b < batch_size; ++b) {
                        const float* row = input_data[0] + b * dim_size;
                        float* out_row = output + b * dim_size;
                        
                        // Find max for numerical stability
                        float max_val = row[0];
                        for (int64_t i = 1; i < dim_size; ++i) {
                            max_val = std::max(max_val, row[i]);
                        }
                        
                        // Compute log-sum-exp
                        float sum_exp = 0.0f;
                        for (int64_t i = 0; i < dim_size; ++i) {
                            sum_exp += std::exp(row[i] - max_val);
                        }
                        float log_sum_exp = std::log(std::max(sum_exp, EPSILON)) + max_val;
                        
                        // Compute log-softmax
                        for (int64_t i = 0; i < dim_size; ++i) {
                            out_row[i] = row[i] - log_sum_exp;
                        }
                    }
                } else {
                    throw std::runtime_error("Log-softmax over non-last dimension not yet implemented in CPU executor");
                }
            }
            break;
        }

        // Reductions
        case ir::OpType::SUM: {
            if (input_data[0]) {
                int64_t input_numel = inputs[0]->numel();
                float sum = 0.0f;
                for (int64_t i = 0; i < input_numel; ++i) {
                    sum += input_data[0][i];
                }
                output[0] = sum;
            }
            break;
        }

        case ir::OpType::MEAN: {
            if (input_data[0]) {
                int64_t input_numel = inputs[0]->numel();
                float sum = 0.0f;
                for (int64_t i = 0; i < input_numel; ++i) {
                    sum += input_data[0][i];
                }
                output[0] = sum / static_cast<float>(input_numel);
            }
            break;
        }

        case ir::OpType::MAX: {
            if (input_data[0]) {
                int64_t input_numel = inputs[0]->numel();
                float max_val = input_data[0][0];
                for (int64_t i = 1; i < input_numel; ++i) {
                    max_val = std::max(max_val, input_data[0][i]);
                }
                output[0] = max_val;
            }
            break;
        }

        case ir::OpType::MIN: {
            if (input_data[0]) {
                int64_t input_numel = inputs[0]->numel();
                float min_val = input_data[0][0];
                for (int64_t i = 1; i < input_numel; ++i) {
                    min_val = std::min(min_val, input_data[0][i]);
                }
                output[0] = min_val;
            }
            break;
        }

        case ir::OpType::MATMUL: {
            if (input_data[0] && input_data[1]) {
                // Get shapes: A [M, K], B [K, N], C [M, N]
                const auto& a_shape = inputs[0]->output_spec().shape;
                const auto& b_shape = inputs[1]->output_spec().shape;
                
                int64_t M = a_shape[0];
                int64_t K = a_shape.size() > 1 ? a_shape[1] : 1;
                int64_t N = b_shape.size() > 1 ? b_shape[1] : 1;
                
                // Simple matrix multiplication
                for (int64_t i = 0; i < M; ++i) {
                    for (int64_t j = 0; j < N; ++j) {
                        float sum = 0.0f;
                        for (int64_t k = 0; k < K; ++k) {
                            sum += input_data[0][i * K + k] * input_data[1][k * N + j];
                        }
                        output[i * N + j] = sum;
                    }
                }
            }
            break;
        }

        case ir::OpType::TRANSPOSE: {
            if (input_data[0]) {
                const auto& in_shape = inputs[0]->output_spec().shape;
                
                // For 2D transpose: swap rows and columns
                if (in_shape.size() == 2) {
                    int64_t M = in_shape[0];
                    int64_t N = in_shape[1];
                    for (int64_t i = 0; i < M; ++i) {
                        for (int64_t j = 0; j < N; ++j) {
                            output[j * M + i] = input_data[0][i * N + j];
                        }
                    }
                } else {
                    // For higher dimensions, copy as-is (simplified)
                    for (int64_t i = 0; i < numel; ++i) {
                        output[i] = input_data[0][i];
                    }
                }
            }
            break;
        }

        // Comparison operations
        case ir::OpType::LT:
        case ir::OpType::LESS: {
            if (input_data[0] && input_data[1]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = (input_data[0][i] < input_data[1][i]) ? 1.0f : 0.0f;
                }
            }
            break;
        }

        // Element-wise maximum/minimum
        case ir::OpType::MAX_BINARY:
        case ir::OpType::MAXIMUM: {
            if (input_data[0] && input_data[1]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = std::max(input_data[0][i], input_data[1][i]);
                }
            }
            break;
        }

        case ir::OpType::MIN_BINARY:
        case ir::OpType::MINIMUM: {
            if (input_data[0] && input_data[1]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = std::min(input_data[0][i], input_data[1][i]);
                }
            }
            break;
        }

        case ir::OpType::WHERE: {
            // WHERE(condition, x, y): output[i] = condition[i] ? x[i] : y[i]
            if (input_data[0] && input_data[1] && input_data[2]) {
                for (int64_t i = 0; i < numel; ++i) {
                    output[i] = (input_data[0][i] != 0.0f) ? input_data[1][i] : input_data[2][i];
                }
            }
            break;
        }

        case ir::OpType::CROSS_ENTROPY_LOSS: {
            if (input_data[0] && input_data[1]) {
                // input: [N, C] logits, target: [N] class indices
                auto input_shape = inputs[0]->shape();
                auto target_shape = inputs[1]->shape();
                
                if (input_shape.size() != 2) {
                    throw std::runtime_error("CrossEntropyLoss expects 2D input [batch, classes]");
                }
                
                int64_t batch_size = input_shape[0];
                int64_t num_classes = input_shape[1];
                int64_t ignore_index = node_->get_attr<int64_t>("ignore_index", -100);
                float label_smoothing = node_->get_attr<float>("label_smoothing", 0.0f);
                
                const float* logits = input_data[0];
                
                // Target might be int32 or float32 - handle both
                // Check dtype or cast appropriately
                int32_t target_class = 0;
                
                // Compute cross entropy: -log(softmax(logits)[target])
                // For numerical stability: log_softmax then negate at target
                for (int64_t n = 0; n < batch_size; ++n) {
                    const float* logit_row = logits + n * num_classes;
                    
                    // Get target class - handle both int32 and float32
                    if (inputs[1]->dtype() == DType::Int32) {
                        const int32_t* targets = reinterpret_cast<const int32_t*>(input_data[1]);
                        target_class = targets[n];
                    } else {
                        // Float32 - cast to int
                        target_class = static_cast<int32_t>(input_data[1][n]);
                    }
                    float* loss_val = output + n;
                    
                    // Skip if ignore_index
                    if (target_class == ignore_index) {
                        *loss_val = 0.0f;
                        continue;
                    }
                    
                    // Validate target
                    if (target_class < 0 || target_class >= num_classes) {
                        throw std::runtime_error("Target class out of range: " + 
                            std::to_string(target_class) + " >= " + std::to_string(num_classes));
                    }
                    
                    // Compute log-softmax for numerical stability
                    // Find max for stability
                    float max_logit = logit_row[0];
                    for (int64_t c = 1; c < num_classes; ++c) {
                        max_logit = std::max(max_logit, logit_row[c]);
                    }
                    
                    // Compute log-sum-exp
                    float sum_exp = 0.0f;
                    for (int64_t c = 0; c < num_classes; ++c) {
                        sum_exp += std::exp(logit_row[c] - max_logit);
                    }
                    constexpr float EPSILON = 1e-7f;
                    float log_sum_exp = std::log(std::max(sum_exp, EPSILON)) + max_logit;
                    
                    // Cross entropy = -log_softmax[target] = -(logit[target] - log_sum_exp)
                    float log_prob = logit_row[target_class] - log_sum_exp;
                    
                    // Apply label smoothing if needed
                    if (label_smoothing > 0.0f) {
                        float smooth_weight = label_smoothing / num_classes;
                        float true_weight = 1.0f - label_smoothing;
                        // Smoothed loss: -sum(weight * log_prob)
                        float smoothed_loss = 0.0f;
                        for (int64_t c = 0; c < num_classes; ++c) {
                            float weight = (c == target_class) ? true_weight : smooth_weight;
                            float c_log_prob = logit_row[c] - log_sum_exp;
                            smoothed_loss -= weight * c_log_prob;
                        }
                        *loss_val = smoothed_loss;
                    } else {
                        *loss_val = -log_prob;
                    }
                }
            }
            break;
        }

        default:
            throw std::runtime_error("Unsupported operation for CPU execution: " +
                                    ir::op_type_name(op));
    }

    node_->mark_evaluated();
}

std::shared_ptr<TensorImpl> TensorImpl::apply_unary(ir::OpType op) const {
    auto result = std::make_shared<TensorImpl>();
    result->graph_ = graph_;

    // Infer output spec
    auto output_spec = ir::infer_unary_op_spec(node_->output_spec(), op);

    // Create operation node
    result->node_ = graph_->create_op(
        op,
        {node_},
        output_spec,
        ir::op_type_name(op) + "_" + std::to_string(graph_->num_nodes())
    );

    return result;
}

std::shared_ptr<TensorImpl> TensorImpl::apply_binary(
    ir::OpType op,
    std::shared_ptr<TensorImpl> other
) const {
    auto result = std::make_shared<TensorImpl>();
    result->graph_ = graph_;

    // Infer output spec
    auto output_spec = ir::infer_binary_op_spec(
        node_->output_spec(),
        other->node_->output_spec(),
        op
    );

    // Create operation node
    result->node_ = graph_->create_op(
        op,
        {node_, other->node_},
        output_spec,
        ir::op_type_name(op) + "_" + std::to_string(graph_->num_nodes())
    );

    return result;
}

std::shared_ptr<TensorImpl> TensorImpl::apply_reduction(
    ir::OpType op,
    std::optional<int> dim,
    bool keepdim
) const {
    auto result = std::make_shared<TensorImpl>();
    result->graph_ = graph_;

    // Infer output spec
    auto output_spec = ir::infer_reduction_spec(node_->output_spec(), dim, keepdim);

    // Create operation node
    auto node = graph_->create_op(
        op,
        {node_},
        output_spec,
        ir::op_type_name(op) + "_" + std::to_string(graph_->num_nodes())
    );

    // Store reduction parameters
    if (dim.has_value()) {
        node->set_attr("dim", dim.value());
    }
    node->set_attr("keepdim", keepdim);

    result->node_ = node;
    return result;
}

std::shared_ptr<TensorImpl> TensorImpl::apply_reshape(
    const std::vector<int64_t>& new_shape
) const {
    auto result = std::make_shared<TensorImpl>();
    result->graph_ = graph_;

    // Infer output spec
    auto output_spec = ir::infer_reshape_spec(node_->output_spec(), new_shape);

    // Create operation node
    auto node = graph_->create_op(
        ir::OpType::RESHAPE,
        {node_},
        output_spec,
        "reshape_" + std::to_string(graph_->num_nodes())
    );

    node->set_attr("new_shape", new_shape);
    result->node_ = node;

    return result;
}

std::shared_ptr<TensorImpl> TensorImpl::apply_transpose(int dim0, int dim1) const {
    auto result = std::make_shared<TensorImpl>();
    result->graph_ = graph_;

    // Infer output spec
    auto output_spec = ir::infer_transpose_spec(node_->output_spec(), dim0, dim1);

    // Create operation node
    auto node = graph_->create_op(
        ir::OpType::TRANSPOSE,
        {node_},
        output_spec,
        "transpose_" + std::to_string(graph_->num_nodes())
    );

    node->set_attr("dim0", dim0);
    node->set_attr("dim1", dim1);
    result->node_ = node;

    return result;
}

}  // namespace pyflame
