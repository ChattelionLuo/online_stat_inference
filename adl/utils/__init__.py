"""Package initialization for utils module."""

from .validation import check_X_y, check_X, check_n_features_in, check_hyperparameters
from .sparse import is_sparse, to_csr, row_slice, column_drop, get_n_features
from .data import generate_glm_data, generate_sparse_beta, generate_correlation_matrix

__all__ = [
    "check_X_y",
    "check_X",
    "check_n_features_in",
    "check_hyperparameters",
    "is_sparse",
    "to_csr",
    "row_slice",
    "column_drop",
    "get_n_features",
    "generate_glm_data",
    "generate_sparse_beta",
    "generate_correlation_matrix",
]
