"""Link functions and their derivatives for GLM families."""

import numpy as np
from typing import Union

ArrayLike = Union[np.ndarray, float]


def sigmoid(eta: ArrayLike) -> ArrayLike:
    """
    Sigmoid (logistic) link function.

    Parameters
    ----------
    eta : ArrayLike
        Linear predictor.

    Returns
    -------
    result : ArrayLike
        Sigmoid of eta.
    """
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -500, 500)))


def sigmoid_derivative(eta: ArrayLike) -> ArrayLike:
    """
    Derivative of sigmoid function (variance function for binomial).

    Parameters
    ----------
    eta : ArrayLike
        Linear predictor.

    Returns
    -------
    result : ArrayLike
        Derivative of sigmoid.
    """
    sig = sigmoid(eta)
    return sig * (1.0 - sig)


def sigmoid_second_derivative(eta: ArrayLike) -> ArrayLike:
    """
    Second derivative of sigmoid function (Hessian diagonal for binomial).

    Parameters
    ----------
    eta : ArrayLike
        Linear predictor.

    Returns
    -------
    result : ArrayLike
        Second derivative of sigmoid.
    """
    sig = sigmoid(eta)
    return sig * (1.0 - sig) * (1.0 - 2.0 * sig)


def log_mean(eta: ArrayLike) -> ArrayLike:
    """
    Log link function for Poisson GLM.

    Parameters
    ----------
    eta : ArrayLike
        Linear predictor.

    Returns
    -------
    result : ArrayLike
        exp(eta).
    """
    return np.exp(np.clip(eta, -500, 500))


def log_mean_derivative(eta: ArrayLike) -> ArrayLike:
    """
    Derivative of log link function (variance for Poisson).

    Parameters
    ----------
    eta : ArrayLike
        Linear predictor.

    Returns
    -------
    result : ArrayLike
        exp(eta).
    """
    return np.exp(np.clip(eta, -500, 500))


def identity_link(eta: ArrayLike) -> ArrayLike:
    """Identity link function for Gaussian GLM."""
    return eta


def identity_link_derivative(eta: ArrayLike) -> ArrayLike:
    """Derivative of identity link (variance for Gaussian with var=1)."""
    if isinstance(eta, np.ndarray):
        return np.ones_like(eta)
    return 1.0


# Cumulant function derivatives (for computing -y*eta + Phi(eta))
def log_partition_binomial(eta: ArrayLike) -> ArrayLike:
    """
    Log partition function for binomial: log(1 + exp(eta)).

    Parameters
    ----------
    eta : ArrayLike
        Linear predictor.

    Returns
    -------
    result : ArrayLike
        log(1 + exp(eta)).
    """
    return np.log1p(np.exp(np.clip(eta, -500, 500)))


def log_partition_poisson(eta: ArrayLike) -> ArrayLike:
    """Log partition function for Poisson: exp(eta)."""
    return np.exp(np.clip(eta, -500, 500))


def log_partition_gaussian(eta: ArrayLike) -> ArrayLike:
    """Log partition function for Gaussian: 0.5 * eta^2."""
    return 0.5 * (eta ** 2)
