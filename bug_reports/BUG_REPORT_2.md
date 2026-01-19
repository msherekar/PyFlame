# Bug Report: Missing CPU Executor Implementations for Neural Network Operations

## Summary
Fixed critical missing implementations in the CPU executor (`TensorImpl::execute_cpu()`) that prevented basic neural network training examples from running. The executor was missing support for `SOFTMAX`, `LOG_SOFTMAX`, and `CROSS_ENTROPY_LOSS` operations, causing runtime errors when attempting to evaluate tensors containing these operations.

## Affected Components
- **File**: `src/core/tensor_impl.cpp`
- **Function**: `TensorImpl::execute_cpu()`
- **Operations**: `OpType::SOFTMAX`, `OpType::LOG_SOFTMAX`, `OpType::CROSS_ENTROPY_LOSS`

## Bug Details

### Issue 1: Missing SOFTMAX Implementation
**Error Message:**
```
RuntimeError: Unsupported operation for CPU execution: softmax
```

**Root Cause:**
The `TensorImpl::execute_cpu()` method's switch statement did not include a case for `ir::OpType::SOFTMAX`, even though:
- The operation was defined in `ir/op_type.hpp`
- The operation was implemented in `src/ops/elementwise.cpp` (for backend executor)
- The operation was exposed via Python bindings in `python/pyflame/__init__.py`

**Impact:**
Any code attempting to evaluate a tensor containing a softmax operation would fail with an "Unsupported operation" error.

### Issue 2: Missing LOG_SOFTMAX Implementation
**Error Message:**
```
RuntimeError: Unsupported operation for CPU execution: log_softmax
```

**Root Cause:**
Similar to SOFTMAX, `LOG_SOFTMAX` was missing from the CPU executor's switch statement.

**Impact:**
Operations requiring log-softmax (commonly used in loss functions) would fail during evaluation.

### Issue 3: Missing CROSS_ENTROPY_LOSS Implementation
**Error Message:**
```
RuntimeError: Unsupported operation for CPU execution: cross_entropy_loss
```

**Root Cause:**
The `CROSS_ENTROPY_LOSS` operation was completely missing from the CPU executor, even though:
- The loss function class `CrossEntropyLoss` was fully implemented in `src/nn/loss.cpp`
- The operation type was defined in `ir/op_type.hpp`
- Python bindings were present in `python/nn_bindings.cpp`

**Impact:**
Any neural network training code using `nn.CrossEntropyLoss()` would fail when attempting to evaluate the loss tensor.

## Fix Implementation

### Changes Made to `src/core/tensor_impl.cpp`

1. **Added SOFTMAX case** (lines ~208-260):
   - Implemented softmax computation with numerical stability (subtract max before exp)
   - Handles softmax over the last dimension
   - Includes epsilon guard to prevent division by zero
   - Validates dimension parameters

2. **Added LOG_SOFTMAX case** (lines ~263-312):
   - Implemented log-softmax using log-sum-exp trick for numerical stability
   - Handles log-softmax over the last dimension
   - Similar validation and error handling as SOFTMAX

3. **Added CROSS_ENTROPY_LOSS case** (lines ~452-533):
   - Computes cross-entropy loss as `-log(softmax(logits)[target])`
   - Uses log-softmax for numerical stability
   - Handles both int32 and float32 target tensors
   - Supports `ignore_index` attribute
   - Supports `label_smoothing` attribute
   - Validates target class indices

### Implementation Details

All implementations follow the pattern:
- Extract input data from materialized tensors
- Validate shapes and parameters
- Perform computation with numerical stability considerations
- Write results to output buffer
- Mark node as evaluated

## Testing

### Test Case: `examples/python/network.py`
A simple MLP training example that:
1. Creates a 2-layer MLP (784 → 256 → 10)
2. Uses ReLU activation
3. Computes CrossEntropyLoss
4. Runs backward pass
5. Updates parameters with Adam optimizer

**Before Fix:**
- Failed with "Unsupported operation" errors
- Could not evaluate loss tensor

**After Fix:**
- Successfully completes forward pass
- Computes loss value
- Computes gradients
- Updates parameters
- Displays statistics

## Additional Issues Fixed

### Memory Management Issue
**Problem:** Attempted to add Python subclassing support for `nn.Module` using a trampoline class, which caused malloc errors during cleanup.

**Solution:** Removed the trampoline approach. The `nn.Module` class cannot be directly subclassed from Python due to `std::shared_ptr` memory management complexities. Created a workaround using plain Python classes that manually manage `nn.Linear` sub-modules.

**Files Modified:**
- `python/nn_bindings.cpp`: Removed `PyModule` trampoline class
- `examples/python/network.py`: Changed to use plain Python class instead of inheriting from `nn.Module`

### Missing Functionality
- `pf.randint()` doesn't exist - used `numpy.random.randint()` with `pf.from_numpy()` as workaround
- `tensor.backward()` doesn't exist - used `pf.autograd.backward(tensor)` instead

## Files Modified

1. `src/core/tensor_impl.cpp`
   - Added `case ir::OpType::SOFTMAX`
   - Added `case ir::OpType::LOG_SOFTMAX`
   - Added `case ir::OpType::CROSS_ENTROPY_LOSS`

2. `examples/python/network.py`
   - Fixed to work around `nn.Module` subclassing limitations
   - Added loss value and parameter statistics display
   - Fixed backward() call and randint usage

3. `python/nn_bindings.cpp`
   - Removed problematic trampoline class for `nn.Module`

## Verification

After fixes, the example script successfully:
- ✅ Creates model and optimizer
- ✅ Runs forward pass
- ✅ Computes loss (displays actual value)
- ✅ Computes gradients
- ✅ Updates parameters
- ✅ Displays parameter statistics

## Recommendations

1. **Add unit tests** for CPU executor operations to catch missing implementations early
2. **Consider code generation** or macro-based approach to ensure all operation types have corresponding CPU executor cases
3. **Document** which operations are supported in the CPU executor vs. backend executor
4. **Add CI checks** to verify all defined operation types have CPU executor implementations

## Related Issues

- The CPU executor appears to be a reference implementation for development/testing
- Full WSE implementations exist in `src/ops/elementwise.cpp` and `src/backend/executor.cpp`
- This suggests the CPU executor may have been incomplete or not kept in sync with operation definitions

## Status
✅ **FIXED** - All three missing operations have been implemented and tested.

