# Bug Report: Multiple Issues Preventing PyFlame from Running

## Environment

- **OS**: macOS 14.0 (Darwin 23.6.0, ARM64)
- **Python**: 3.10.17 (conda-forge)
- **Commit**: Latest main branch

## Summary

After building PyFlame from source following the README instructions, multiple issues prevent the examples and documented API from working. These include a pybind11 binding error, missing exports, unimplemented CPU operations, and documentation showing non-existent API.

---

## Issue 1: pybind11 Type Registration Order Bug

**File**: `python/nn_bindings.cpp` (lines 452-485)

**Error**:
```
ImportError: generic_type: type "DType" is already registered!
```

Or when importing directly:
```
ImportError: arg(): could not convert default argument 'mode: ' in method
'<class '_pyflame_cpp.optim.ReduceLROnPlateau'>.__init__' into a Python object
(type not registered yet?)
```

**Cause**: Two enum types are registered AFTER the classes that use them as default arguments:

1. `ReduceLROnPlateau::Mode` enum is registered at line 477, but `ReduceLROnPlateau` class (which uses `Mode::MIN` as default) is defined at line 466.
2. `OneCycleLR::AnnealStrategy` enum is registered at line 489, but `OneCycleLR` class (which uses `AnnealStrategy::COS` as default) is defined at line 481.

In pybind11, types used as default argument values must be registered first.

**Fix**: Move enum registrations before the class definitions:

```cpp
// Register enums BEFORE classes that use them as default arguments
py::enum_<ReduceLROnPlateau::Mode>(optim_m, "ReduceLROnPlateauMode")
    .value("MIN", ReduceLROnPlateau::Mode::MIN)
    .value("MAX", ReduceLROnPlateau::Mode::MAX)
    .export_values();

py::class_<ReduceLROnPlateau>(optim_m, "ReduceLROnPlateau")
    // ... rest of definition

py::enum_<OneCycleLR::AnnealStrategy>(optim_m, "AnnealStrategy")
    .value("COS", OneCycleLR::AnnealStrategy::COS)
    .value("LINEAR", OneCycleLR::AnnealStrategy::LINEAR)
    .export_values();

py::class_<OneCycleLR, LRScheduler>(optim_m, "OneCycleLR")
    // ... rest of definition
```

---

## Issue 2: Missing Submodule Exports in __init__.py

**File**: `python/pyflame/__init__.py`

**Error**:
```
ImportError: cannot import name 'nn' from 'pyflame'
```

**Cause**: The `nn`, `optim`, and `autograd` submodules are created in C++ but never exported from the Python package's `__init__.py`.

**Fix**: Add to `__init__.py`:

```python
# After the existing imports from ._pyflame_cpp
from ._pyflame_cpp import nn, optim, autograd
```

And add to `__all__`:
```python
__all__ = [
    # ... existing exports ...
    "nn",
    "optim",
    "autograd",
]
```

---

## Issue 3: examples/python/mlp.py Uses Unimplemented Operation

**File**: `examples/python/mlp.py` (line 77)

**Error**:
```
RuntimeError: Unsupported operation for CPU execution: softmax
```

**Cause**: The example uses `pf.softmax()`, but softmax is not implemented in the CPU executor (`src/backend/executor.cpp`). The switch statement handling operations doesn't include a case for `OpType::SOFTMAX`.

**Impact**: The shipped example cannot run on the CPU reference implementation.

**Fix options**:
1. Implement softmax in `executor.cpp`
2. Or remove/comment out the softmax usage in `mlp.py` with a note that it requires Cerebras hardware

---

## Issue 4: README Documents Non-Existent API

**File**: `README.md` (Training a Neural Network section)

**Problem**: The README shows this example:

```python
from pyflame import nn, optim

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 10)
)

optimizer = optim.Adam(model.parameters(), lr=0.001)
```

However:
- `nn.ReLU()` does not exist (no activation wrapper modules are defined)
- `optim.Adam(model.parameters(), ...)` won't work because `model.parameters()` returns `std::vector<Tensor*>` in C++, but the Python optimizer bindings expect this format which requires proper module integration

**Impact**: Users following the README will encounter errors immediately.

**Fix options**:
1. Implement the missing `nn.ReLU`, `nn.Sigmoid`, `nn.Tanh`, `nn.GELU` wrapper modules
2. Or update the README to show the actual working API (as demonstrated in `mlp.py` which defines its own classes)

---

## Suggested Priority

1. **Critical** (blocks all usage): Issue 1 - pybind11 registration order
2. **Critical** (blocks imports): Issue 2 - missing submodule exports
3. **High** (breaks shipped example): Issue 3 - softmax not implemented
4. **Medium** (misleading docs): Issue 4 - README shows non-existent API

---

## Steps to Reproduce

```bash
git clone https://github.com/CTO92/PyFlame.git
cd PyFlame
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
pip install -e .

# Issue 1 & 2: Try importing
python -c "from pyflame import nn, optim"

# Issue 3: Try running example
cd ../examples/python
python mlp.py

# Issue 4: Try README example
python -c "
from pyflame import nn
model = nn.Sequential(nn.Linear(784, 256), nn.ReLU())
"
```
