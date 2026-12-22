from ._version import __version__
# Import C++ bindings module built by pybind11_add_module (intentionalrl_core).
# The core runs in float32 project-wide (optimizer scalars run in double, like
# the reference's Python-float math).
from intentionalrl_core import (
    Tensor,
    sparse_init,
    IntentionalOptimizer, IntentionalOptimizerPolicy, IntentionalOptimizerValue,
    SampleMeanStd, NormalizeObservation, ScaleReward,
    Linear, LayerNorm, LeakyReLU, Softplus, Conv2d, Flatten,
    IntentionalAC, ConvSpec, IntentionalQ,
    avx2_enabled,
)

__all__ = [
    "__version__",
    "Tensor",
    "sparse_init",
    "IntentionalOptimizer", "IntentionalOptimizerPolicy", "IntentionalOptimizerValue",
    "SampleMeanStd", "NormalizeObservation", "ScaleReward",
    "Linear", "LayerNorm", "LeakyReLU", "Softplus", "Conv2d", "Flatten",
    "IntentionalAC", "ConvSpec", "IntentionalQ",
    "avx2_enabled",
]
