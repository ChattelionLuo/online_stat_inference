"""Utilities for sparse matrix handling."""

import numpy as np
from scipy import sparse
from typing import Union, Tuple

ArrayLike = Union[np.ndarray, sparse.spmatrix]


def is_sparse(X: ArrayLike) -> bool:
    """
    Check if input is a sparse matrix.

    Parameters
    ----------
    X : ArrayLike
        Input array or matrix.

    Returns
    -------
    is_sparse : bool
        True if X is sparse.
    """
    return sparse.issparse(X)


def to_csr(X: ArrayLike) -> ArrayLike:
    """
    Convert to CSR (Compressed Sparse Row) format.

    Parameters
    ----------
    X : ArrayLike
        Input array or matrix.

    Returns
    -------
    X_csr : sp.csr_matrix or np.ndarray
        CSR matrix or dense array.
    """
    if sparse.issparse(X):
        return X.tocsr()
    return np.asarray(X, dtype=np.float64)


def get_shape(X: ArrayLike) -> Tuple[int, int]:
    """
    Get shape of array or matrix.

    Parameters
    ----------
    X : ArrayLike
        Input array or matrix.

    Returns
    -------
    shape : Tuple[int, int]
        Shape of X.
    """
    return X.shape


def get_n_features(X: ArrayLike) -> int:
    """
    Get number of features (columns).

    Parameters
    ----------
    X : ArrayLike
        Feature matrix.

    Returns
    -------
    n_features : int
        Number of columns.
    """
    return get_shape(X)[1]


def get_n_samples(X: ArrayLike) -> int:
    """
    Get number of samples (rows).

    Parameters
    ----------
    X : ArrayLike
        Feature matrix.

    Returns
    -------
    n_samples : int
        Number of rows.
    """
    return get_shape(X)[0]


def row_slice(X: ArrayLike, row_idx: int) -> ArrayLike:
    """
    Extract single row as 2D (1, n_features), preserving sparsity format.

    Parameters
    ----------
    X : ArrayLike
        Feature matrix.
    row_idx : int
        Row index.

    Returns
    -------
    row : ArrayLike
        Row as 2D array (1, n_features). Sparse if input is sparse, dense otherwise.
    """
    if sparse.issparse(X):
        # Keep as sparse (2D matrix with 1 row)
        return X[row_idx]
    else:
        # Dense: return as (1, n_features)
        return np.asarray(X[row_idx]).reshape(1, -1)


def column_subset(X: ArrayLike, col_indices: np.ndarray) -> ArrayLike:
    """
    Extract subset of columns.

    Parameters
    ----------
    X : ArrayLike
        Feature matrix.
    col_indices : np.ndarray
        Column indices to keep.

    Returns
    -------
    X_subset : ArrayLike
        Subset of columns (sparse if input is sparse).
    """
    if sparse.issparse(X):
        return X[:, col_indices]
    return X[:, col_indices]


def column_drop(X: ArrayLike, col_idx: int) -> ArrayLike:
    """
    Drop a single column (for nodewise regression).

    Parameters
    ----------
    X : ArrayLike
        Feature matrix.
    col_idx : int
        Column to drop.

    Returns
    -------
    X_dropped : ArrayLike
        Matrix without specified column.
    """
    n_cols = X.shape[1]
    col_indices = np.arange(n_cols) != col_idx
    return column_subset(X, col_indices)
