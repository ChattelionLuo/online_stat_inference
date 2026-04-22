"""
Adaptive Debiased Lasso (ADL) for High-Dimensional Online Statistical Inference.

This module provides a production-ready implementation of the ADL algorithm
for online statistical inference in generalized linear models (GLMs) with
streaming data.

Main Classes:
    OnlineADL: Main estimator class for online inference
    
Submodules:
    glm: GLM family classes and link functions
    algorithms: RADAR and Adaptive RADAR algorithms
    regularizers: Penalization functions
    utils: Utilities for validation, sparse matrices, and data generation
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .estimator import OnlineADL
from .exceptions import (
    ADLError,
    InputValidationError,
    NotFittedError,
    DataShapeError,
)
from .glm.families import BinomialFamily, GaussianFamily, PoissonFamily
from .hyperparameter_tuning import HyperparameterTuner, fit_with_hyperparameter_tuning

__all__ = [
    "OnlineADL",
    "BinomialFamily",
    "GaussianFamily",
    "PoissonFamily",
    "ADLError",
    "InputValidationError",
    "NotFittedError",
    "DataShapeError",
    "HyperparameterTuner",
    "fit_with_hyperparameter_tuning",
]
