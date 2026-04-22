"""Data generation utilities for testing and demonstrations."""

import numpy as np
from scipy import linalg
from scipy.stats import invgauss
from typing import Tuple, Optional


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def generate_correlation_matrix(
    p: int, corr_type: str = "ar1", rho: float = 0.5
) -> np.ndarray:
    """
    Generate correlation/covariance matrix.

    Parameters
    ----------
    p : int
        Dimension.
    corr_type : str, default='ar1'
        Type: 'independent', 'ar1', or 'equi'.
    rho : float, default=0.5
        Correlation parameter.

    Returns
    -------
    Root : np.ndarray
        Cholesky root for generating correlated data.
    """
    if corr_type == "independent":
        return np.eye(p)

    elif corr_type == "ar1":
        Root = np.zeros((p, p))
        Root[0, :] = rho ** np.arange(p)
        c = np.sqrt(1 - rho ** 2)
        R2 = c * Root[0, :]
        for j in range(1, p):
            Root[j, j:] = R2[:p-j]
        return Root.T

    elif corr_type == "equi":
        Sigma = rho * np.ones((p, p)) + (1 - rho) * np.eye(p)
        return linalg.cholesky(Sigma)

    else:
        raise ValueError(f"Unknown corr_type: {corr_type}")


def generate_sparse_beta(
    p: int, k: int, signal_values: Tuple = (1.0, -1.0), random_state: Optional[int] = None
) -> np.ndarray:
    """
    Generate sparse beta vector.

    Parameters
    ----------
    p : int
        Dimension.
    k : int
        Number of non-zero entries.
    signal_values : Tuple, default=(1.0, -1.0)
        Values for non-zero entries.
    random_state : Optional[int]
        Random seed.

    Returns
    -------
    beta : np.ndarray
        Sparse beta vector.
    """
    if random_state is not None:
        np.random.seed(random_state)

    beta = np.zeros(p)
    support = np.random.choice(p, size=k, replace=False)

    if k % 2 == 0:
        signal = np.repeat(signal_values, k // 2)
    else:
        signal = np.concatenate([
            np.tile(signal_values, (k - 1) // 2),
            [signal_values[0]]
        ])

    beta[support] = signal
    return beta


def generate_glm_data(
    n_samples: int,
    p: int,
    k: int,
    family: str = "binomial",
    corr_type: str = "ar1",
    rho: float = 0.5,
    scale_X: float = 1.0,
    signal_values: Tuple = (1.0, -1.0),
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate GLM data.

    Parameters
    ----------
    n_samples : int
        Number of samples.
    p : int
        Number of features.
    k : int
        Number of non-zero beta coefficients.
    family : str, default='binomial'
        GLM family: 'binomial', 'gaussian', or 'poisson'.
    corr_type : str, default='ar1'
        Correlation type.
    rho : float, default=0.5
        Correlation parameter.
    scale_X : float, default=1.0
        Scaling factor for X.
    signal_values : Tuple, default=(1.0, -1.0)
        Signal values in beta.
    random_state : Optional[int]
        Random seed.

    Returns
    -------
    X : np.ndarray
        Feature matrix, shape (n_samples, p).
    y : np.ndarray
        Response vector, shape (n_samples,).
    beta_true : np.ndarray
        True beta vector, shape (p,).
    """
    if random_state is not None:
        np.random.seed(random_state)

    # Generate beta
    beta_true = generate_sparse_beta(p, k, signal_values)

    # Generate X
    Root = generate_correlation_matrix(p, corr_type, rho)
    X = (Root @ np.random.normal(0, 1, size=(p, n_samples))).T * scale_X

    # Generate y according to family
    eta = X @ beta_true

    if family == "binomial":
        y = np.random.binomial(1, sigmoid(eta))
    elif family == "gaussian":
        y = eta + np.random.normal(0, 1, size=n_samples)
    elif family == "poisson":
        y = np.random.poisson(np.exp(np.clip(eta, -10, 10)))
    else:
        raise ValueError(f"Unknown family: {family}")

    return X, y, beta_true
