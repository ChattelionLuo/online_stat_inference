"""Input validation utilities."""

import numpy as np
from typing import Tuple, Union, List
from scipy import sparse

from ..exceptions import (
    InputValidationError,
    DataShapeError,
    HyperparameterError,
)

ArrayLike = Union[np.ndarray, sparse.spmatrix]


def check_X_y(
    X: ArrayLike, y: ArrayLike, accept_sparse: bool = True
) -> Tuple[ArrayLike, np.ndarray]:
    """
    Validate and standardize X and y inputs.

    Parameters
    ----------
    X : ArrayLike
        Feature matrix, shape (n_samples, n_features).
    y : ArrayLike
        Target vector, shape (n_samples,) or (n_samples, 1).
    accept_sparse : bool, default=True
        Whether to accept sparse matrices.

    Returns
    -------
    X_checked : ArrayLike
        Validated X.
    y_checked : np.ndarray
        Validated y, shape (n_samples,).

    Raises
    ------
    InputValidationError
        If inputs are invalid.
    """
    # Check X
    if sparse.issparse(X):
        if not accept_sparse:
            raise InputValidationError("Sparse matrices not accepted")
        X_checked = X.tocsr()  # Convert to CSR for efficiency
    else:
        X_checked = np.asarray(X, dtype=np.float64)
        if X_checked.ndim != 2:
            raise DataShapeError(f"X must be 2D, got shape {X_checked.shape}")

    # Check y
    y_checked = np.asarray(y, dtype=np.float64).ravel()

    # Check shapes match
    n_samples_X = X_checked.shape[0]
    n_samples_y = len(y_checked)

    if n_samples_X != n_samples_y:
        raise DataShapeError(
            f"X and y have inconsistent first dimension: "
            f"{n_samples_X} vs {n_samples_y}"
        )

    return X_checked, y_checked


def check_X(X: ArrayLike, accept_sparse: bool = True) -> ArrayLike:
    """
    Validate X input.

    Parameters
    ----------
    X : ArrayLike
        Feature matrix, shape (n_samples, n_features).
    accept_sparse : bool, default=True
        Whether to accept sparse matrices.

    Returns
    -------
    X_checked : ArrayLike
        Validated X.

    Raises
    ------
    InputValidationError
        If X is invalid.
    """
    if sparse.issparse(X):
        if not accept_sparse:
            raise InputValidationError("Sparse matrices not accepted")
        return X.tocsr()

    X_checked = np.asarray(X, dtype=np.float64)
    if X_checked.ndim != 2:
        raise DataShapeError(f"X must be 2D, got shape {X_checked.shape}")

    return X_checked


def check_n_features_in(n_features_X: int, n_features_expected: int) -> None:
    """
    Check that feature dimension matches fitted model.

    Parameters
    ----------
    n_features_X : int
        Number of features in input.
    n_features_expected : int
        Number of features in fitted model.

    Raises
    ------
    DataShapeError
        If dimensions don't match.
    """
    if n_features_X != n_features_expected:
        raise DataShapeError(
            f"X has {n_features_X} features but this model was fitted "
            f"with {n_features_expected} features."
        )


def check_hyperparameters(
    n_endpoints: int = None,
    learning_rate: float = None,
    radius_main: float = None,
    radius_nodewise: float = None,
    regularization_params: Union[float, List[float]] = None,
) -> None:
    """
    Validate hyperparameters.

    Parameters
    ----------
    n_endpoints : int, optional
        Number of endpoints to estimate.
    learning_rate : float, optional
        Learning rate.
    radius_main : float, optional
        Radius for main RADAR.
    radius_nodewise : float, optional
        Radius for adaptive RADAR.
    regularization_params : Union[float, List[float]], optional
        Regularization parameters.

    Raises
    ------
    HyperparameterError
        If hyperparameters are invalid.
    """
    if n_endpoints is not None:
        if not isinstance(n_endpoints, int) or n_endpoints <= 0:
            raise HyperparameterError(f"n_endpoints must be positive int, got {n_endpoints}")

    if learning_rate is not None:
        if not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
            raise HyperparameterError(f"learning_rate must be positive, got {learning_rate}")

    if radius_main is not None:
        if not isinstance(radius_main, (int, float)) or radius_main <= 0:
            raise HyperparameterError(f"radius_main must be positive, got {radius_main}")

    if radius_nodewise is not None:
        if not isinstance(radius_nodewise, (int, float)) or radius_nodewise <= 0:
            raise HyperparameterError(
                f"radius_nodewise must be positive, got {radius_nodewise}"
            )

    if regularization_params is not None:
        reg_params = (
            regularization_params
            if isinstance(regularization_params, (list, np.ndarray))
            else [regularization_params]
        )
        for param in reg_params:
            if not isinstance(param, (int, float)) or param < 0:
                raise HyperparameterError(
                    f"regularization parameters must be non-negative, got {param}"
                )
