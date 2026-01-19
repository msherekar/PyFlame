"""
PyFlame: Native deep learning framework for Cerebras WSE

PRE-RELEASE ALPHA 1.0
This software is in early development and is not yet ready for production use.
APIs may change without notice. Use at your own risk.

A tensor computation library designed natively for the Cerebras Wafer-Scale Engine,
featuring lazy evaluation, automatic CSL code generation, and Python-first API.
"""

# Track whether C++ bindings are available
_CPP_AVAILABLE = False

try:
    from ._pyflame_cpp import (  # CSL code generation; Data types; Layout; Tensor class; Graph access; Elementwise math; Tensor combination; Matrix operations; Activation functions
        CodeGenOptions,
        CodeGenResult,
        CSLCodeGenerator,
        DType,
        Graph,
        MeshLayout,
        Node,
        PECoord,
        Tensor,
        TensorSpec,
        abs,
        cat,
        compile_to_csl,
        cos,
        dtype_name,
        dtype_size,
        exp,
        gelu,
        get_graph,
        get_node,
        log,
        log_softmax,
        matmul,
        relu,
        sigmoid,
        silu,
        sin,
        softmax,
        sqrt,
        stack,
        tanh,
    )
    # Import submodules for nn and optim
    from ._pyflame_cpp import nn, optim, autograd

    _CPP_AVAILABLE = True
except ImportError as e:
    # Workaround for pybind11 "already registered" error
    # This is a known issue where pybind11 types get registered twice.
    # The error occurs during module initialization, preventing normal import.
    # NOTE: This requires a fix at the C++/build level - this is a temporary workaround.
    error_str = str(e)
    # Check for various pybind11 initialization errors
    is_pybind11_error = (
        "already registered" in error_str or 
        "generic_type" in error_str or
        "type not registered yet" in error_str or
        "could not convert default argument" in error_str
    )
    if is_pybind11_error:
        import warnings
        import os
        
        # Check if the .so file exists (module was built)
        package_dir = os.path.dirname(__file__)
        try:
            so_files = [f for f in os.listdir(package_dir) 
                       if f.startswith('_pyflame_cpp') and (f.endswith('.so') or '.so' in f or 'dylib' in f)]
        except OSError:
            so_files = []
        
        if so_files:
            # Module exists but can't be imported due to the error
            # Set flag optimistically - actual usage will reveal if it works
            # This allows the code to proceed, but functions will fail at runtime if types aren't accessible
            _CPP_AVAILABLE = True
            warnings.warn(
                "PyFlame C++ bindings encountered 'already registered' error during import. "
                "This is a known pybind11 issue. The module may still function, but some "
                "operations may fail. Please report this issue. For now, attempting to continue...",
                ImportWarning,
            )
            # Note: Types are not actually imported, so they'll be None
            # Functions using them will need to handle this gracefully
        else:
            # .so file not found, can't use workaround
            _CPP_AVAILABLE = False
    
    if not _CPP_AVAILABLE:
        # C++ bindings not built or failed to load - provide placeholder types for ecosystem modules
        # Core tensor operations will not work, but tools/integrations can be imported
        import warnings

        warnings.warn(
            "PyFlame C++ bindings not found. Core tensor operations unavailable. "
            "Install from source with 'pip install -e .' to build C++ extensions.",
            ImportWarning,
        )

        # Placeholder types for when C++ is not available (only set if _CPP_AVAILABLE is False)
        DType = None
        dtype_size = None
        dtype_name = None
        PECoord = None
        MeshLayout = None
        Tensor = None
        matmul = None
        relu = None
        sigmoid = None
        tanh = None
        gelu = None
        silu = None
        softmax = None
        log_softmax = None
        abs = None
        sqrt = None
        exp = None
        log = None
        sin = None
        cos = None
        cat = None
        stack = None
        TensorSpec = None
        Node = None
        Graph = None
        get_graph = None
        get_node = None
        CodeGenOptions = None
        CodeGenResult = None
        CSLCodeGenerator = None
        compile_to_csl = None
        nn = None
        optim = None
        autograd = None
    else:
        # _CPP_AVAILABLE is True but types weren't imported (workaround mode)
        # Types will be None, but _require_cpp will try to import them on first use
        DType = None
        Tensor = None
        # Other types will also be None initially
        dtype_size = None
        dtype_name = None
        PECoord = None
        MeshLayout = None
        TensorSpec = None
        Node = None
        Graph = None
        get_graph = None
        get_node = None
        matmul = None
        relu = None
        sigmoid = None
        tanh = None
        gelu = None
        silu = None
        softmax = None
        log_softmax = None
        abs = None
        sqrt = None
        exp = None
        log = None
        sin = None
        cos = None
        cat = None
        stack = None
        CodeGenOptions = None
        CodeGenResult = None
        CSLCodeGenerator = None
        compile_to_csl = None
        nn = None
        optim = None
        autograd = None

# Convenient dtype aliases
if _CPP_AVAILABLE and DType is not None:
    float32 = DType.float32
    float16 = DType.float16
    bfloat16 = DType.bfloat16
    int32 = DType.int32
    int16 = DType.int16
    int8 = DType.int8
    bool_ = DType.bool_
else:
    float32 = None
    float16 = None
    bfloat16 = None
    int32 = None
    int16 = None
    int8 = None
    bool_ = None


def _require_cpp(func_name: str):
    """Raise an error if C++ bindings are not available."""
    global _CPP_AVAILABLE, DType, Tensor
    
    if not _CPP_AVAILABLE:
        raise RuntimeError(
            f"{func_name}() requires PyFlame C++ bindings. "
            "Build from source with 'pip install -e .' to enable core tensor operations."
        )
    
    # If _CPP_AVAILABLE is True but types are None (workaround mode),
    # try to import them now - sometimes a retry works
    if _CPP_AVAILABLE and (DType is None or Tensor is None):
        try:
            from ._pyflame_cpp import DType, Tensor, MeshLayout
            # Import succeeded! Update module-level variables
            import sys
            import importlib
            # Re-import all types
            from ._pyflame_cpp import (
                CodeGenOptions, CodeGenResult, CSLCodeGenerator,
                Graph, Node, PECoord, TensorSpec,
                matmul, relu, sigmoid, tanh, gelu, silu, softmax, log_softmax,
                abs, sqrt, exp, log, sin, cos, cat, stack,
                dtype_name, dtype_size, get_graph, get_node, compile_to_csl
            )
        except ImportError:
            # Still can't import - raise helpful error
            raise RuntimeError(
                f"{func_name}() requires PyFlame C++ bindings, but import failed with "
                "'already registered' error. This is a known pybind11 issue. "
                "Please restart Python or rebuild the extension module."
            )


# Factory functions with nicer API
def zeros(shape, dtype=None, layout=None):
    """Create a tensor filled with zeros.

    Args:
        shape: Tuple or list of dimensions.
        dtype: Data type (default: float32).
        layout: MeshLayout for PE distribution (default: SinglePE).

    Returns:
        A new Tensor filled with zeros.

    Example:
        >>> x = pf.zeros([3, 4])
        >>> x.shape
        [3, 4]
    """
    _require_cpp("zeros")
    if dtype is None:
        dtype = float32
    if layout is None:
        layout = MeshLayout.single_pe()
    return Tensor.zeros(list(shape), dtype, layout)


def ones(shape, dtype=None, layout=None):
    """Create a tensor filled with ones.

    Args:
        shape: Tuple or list of dimensions.
        dtype: Data type (default: float32).
        layout: MeshLayout for PE distribution (default: SinglePE).

    Returns:
        A new Tensor filled with ones.
    """
    _require_cpp("ones")
    if dtype is None:
        dtype = float32
    if layout is None:
        layout = MeshLayout.single_pe()
    return Tensor.ones(list(shape), dtype, layout)


def full(shape, value, dtype=None, layout=None):
    """Create a tensor filled with a scalar value.

    Args:
        shape: Tuple or list of dimensions.
        value: Scalar value to fill.
        dtype: Data type (default: float32).
        layout: MeshLayout for PE distribution (default: SinglePE).

    Returns:
        A new Tensor filled with the given value.
    """
    _require_cpp("full")
    if dtype is None:
        dtype = float32
    if layout is None:
        layout = MeshLayout.single_pe()
    return Tensor.full(list(shape), float(value), dtype, layout)


def randn(shape, dtype=None, layout=None):
    """Create a tensor with random normal values (mean=0, std=1).

    Args:
        shape: Tuple or list of dimensions.
        dtype: Data type (default: float32).
        layout: MeshLayout for PE distribution (default: SinglePE).

    Returns:
        A new Tensor with random normal values.
    """
    _require_cpp("randn")
    if dtype is None:
        dtype = float32
    if layout is None:
        layout = MeshLayout.single_pe()
    return Tensor.randn(list(shape), dtype, layout)


def rand(shape, dtype=None, layout=None):
    """Create a tensor with random uniform values in [0, 1).

    Args:
        shape: Tuple or list of dimensions.
        dtype: Data type (default: float32).
        layout: MeshLayout for PE distribution (default: SinglePE).

    Returns:
        A new Tensor with random uniform values.
    """
    _require_cpp("rand")
    if dtype is None:
        dtype = float32
    if layout is None:
        layout = MeshLayout.single_pe()
    return Tensor.rand(list(shape), dtype, layout)


def arange(start, end=None, step=1, dtype=None):
    """Create a 1D tensor with values from start to end.

    Args:
        start: Start value (or end if end is None).
        end: End value (exclusive).
        step: Step size (default: 1).
        dtype: Data type (default: float32).

    Returns:
        A 1D Tensor with evenly spaced values.

    Example:
        >>> pf.arange(5)          # [0, 1, 2, 3, 4]
        >>> pf.arange(1, 5)       # [1, 2, 3, 4]
        >>> pf.arange(0, 10, 2)   # [0, 2, 4, 6, 8]
    """
    _require_cpp("arange")
    if dtype is None:
        dtype = float32
    if end is None:
        end = start
        start = 0
    return Tensor.arange(int(start), int(end), int(step), dtype)


def tensor(data, dtype=None):
    """Create a tensor from Python data or numpy array.

    Args:
        data: Python list, numpy array, or scalar.
        dtype: Data type (default: inferred from data).

    Returns:
        A new Tensor containing the data.

    Example:
        >>> pf.tensor([[1, 2], [3, 4]])
        >>> pf.tensor(np.random.randn(3, 4))
    """
    _require_cpp("tensor")
    import numpy as np

    arr = np.asarray(data, dtype=np.float32)
    return Tensor.from_numpy(arr)


def from_numpy(arr):
    """Create a tensor from a numpy array.

    Args:
        arr: NumPy array.

    Returns:
        A new Tensor containing the data.
    """
    _require_cpp("from_numpy")
    import numpy as np

    arr = np.ascontiguousarray(arr, dtype=np.float32)
    return Tensor.from_numpy(arr)


def is_lazy(t):
    """Check if a tensor has not been evaluated yet.

    Args:
        t: Tensor to check.

    Returns:
        True if the tensor is lazy (not yet computed).
    """
    _require_cpp("is_lazy")
    return not t.is_evaluated()


def eval(*tensors):
    """Force evaluation of one or more tensors.

    Args:
        *tensors: Tensors to evaluate.

    Returns:
        The evaluated tensor(s).

    Example:
        >>> a = pf.randn([100])
        >>> b = pf.randn([100])
        >>> c = a + b  # Lazy
        >>> pf.eval(c) # Now computed
    """
    _require_cpp("eval")
    for t in tensors:
        t.eval()
    return tensors[0] if len(tensors) == 1 else tensors


def print_graph(t):
    """Print the computation graph for a tensor.

    Args:
        t: Tensor whose graph to print.
    """
    _require_cpp("print_graph")
    graph = get_graph(t)
    if graph:
        print(repr(graph))
    else:
        print("No graph associated with tensor")


# Version (Pre-Release Alpha 1.0)
try:
    from ._version import __version__
except ImportError:
    __version__ = "1.0.0-alpha"

__version_info__ = (1, 0, 0, "alpha")
__release_status__ = "Pre-Release Alpha"

__all__ = [
    # Types
    "DType",
    "PECoord",
    "MeshLayout",
    "Tensor",
    "TensorSpec",
    "Node",
    "Graph",
    # Dtype aliases
    "float32",
    "float16",
    "bfloat16",
    "int32",
    "int16",
    "int8",
    "bool_",
    # Factory functions
    "zeros",
    "ones",
    "full",
    "randn",
    "rand",
    "arange",
    "tensor",
    "from_numpy",
    # Operations
    "matmul",
    "relu",
    "sigmoid",
    "tanh",
    "gelu",
    "silu",
    "softmax",
    "log_softmax",
    "abs",
    "sqrt",
    "exp",
    "log",
    "sin",
    "cos",
    "cat",
    "stack",
    # Utilities
    "is_lazy",
    "eval",
    "print_graph",
    "get_graph",
    "get_node",
    "dtype_size",
    "dtype_name",
    # CSL
    "CodeGenOptions",
    "CodeGenResult",
    "CSLCodeGenerator",
    "compile_to_csl",
    # Submodules
    "nn",
    "optim",
    "autograd",
    # Version and availability
    "__version__",
    "__version_info__",
    "__release_status__",
    "_CPP_AVAILABLE",
]
