"""GLM family classes defining loss functions and derivatives."""

import numpy as np
from abc import ABC, abstractmethod
from typing import Union
import warnings

from . import link_functions as lf

ArrayLike = Union[np.ndarray, float]


class GLMFamily(ABC):
    """
    Base class for GLM families.

    Defines interface for calculating mean, variance, and derivatives needed
    by RADAR and Adaptive RADAR algorithms.
    """

    @abstractmethod
    def mean(self, eta: ArrayLike) -> ArrayLike:
        """
        Mean function mu(eta).

        Parameters
        ----------
        eta : ArrayLike
            Linear predictor.

        Returns
        -------
        result : ArrayLike
            Conditional mean E[Y|X].
        """
        pass

    @abstractmethod
    def variance(self, eta: ArrayLike) -> ArrayLike:
        """
        Variance function v(eta) = Var[Y|X].

        Parameters
        ----------
        eta : ArrayLike
            Linear predictor.

        Returns
        -------
        result : ArrayLike
            Conditional variance.
        """
        pass

    @abstractmethod
    def log_partition(self, eta: ArrayLike) -> ArrayLike:
        """
        Cumulant function Phi(eta) for -y*eta + Phi(eta) loss.

        Parameters
        ----------
        eta : ArrayLike
            Linear predictor.

        Returns
        -------
        result : ArrayLike
            log partition function value.
        """
        pass

    def residual(self, y: ArrayLike, mu: ArrayLike) -> ArrayLike:
        """
        Deviance residuals: y - mu.

        Parameters
        ----------
        y : ArrayLike
            Observed responses.
        mu : ArrayLike
            Fitted means.

        Returns
        -------
        result : ArrayLike
            Residuals.
        """
        return y - mu


class BinomialFamily(GLMFamily):
    """
    Binomial GLM family with logistic link.

    For binary classification: P(Y=1|X) = sigmoid(X*beta).
    """

    def __init__(self, link: str = "logit"):
        """
        Initialize Binomial family.

        Parameters
        ----------
        link : str, default='logit'
            Link function. Currently only 'logit' is supported.
        """
        if link != "logit":
            raise ValueError(f"Binomial family only supports 'logit' link, got {link}")
        self.link = link
        self.name = "binomial"

    def mean(self, eta: ArrayLike) -> ArrayLike:
        """Sigmoid link function."""
        return lf.sigmoid(eta)

    def variance(self, eta: ArrayLike) -> ArrayLike:
        """Variance: mu(1-mu) = sigmoid(eta) * (1 - sigmoid(eta))."""
        return lf.sigmoid_derivative(eta)

    def log_partition(self, eta: ArrayLike) -> ArrayLike:
        """Cumulant function: log(1 + exp(eta))."""
        return lf.log_partition_binomial(eta)

    def __repr__(self) -> str:
        return f"BinomialFamily(link='{self.link}')"


class GaussianFamily(GLMFamily):
    """
    Gaussian GLM family with identity link.

    Linear regression: Y = X*beta + epsilon, epsilon ~ N(0, sigma^2).
    """

    def __init__(self, link: str = "identity", variance: float = 1.0):
        """
        Initialize Gaussian family.

        Parameters
        ----------
        link : str, default='identity'
            Link function. Currently only 'identity' is supported.
        variance : float, default=1.0
            Error variance (assumed known).
        """
        if link != "identity":
            raise ValueError(f"Gaussian family only supports 'identity' link, got {link}")
        self.link = link
        self.variance_param = variance
        self.name = "gaussian"

    def mean(self, eta: ArrayLike) -> ArrayLike:
        """Identity link function: returns eta."""
        return lf.identity_link(eta)

    def variance(self, eta: ArrayLike) -> ArrayLike:
        """Variance: constant (assumed 1 or set parameter)."""
        if isinstance(eta, np.ndarray):
            return np.ones_like(eta) * self.variance_param
        return self.variance_param

    def log_partition(self, eta: ArrayLike) -> ArrayLike:
        """Cumulant function: 0.5 * eta^2 / variance."""
        return lf.log_partition_gaussian(eta) / self.variance_param

    def __repr__(self) -> str:
        return f"GaussianFamily(link='{self.link}', variance={self.variance_param})"


class PoissonFamily(GLMFamily):
    """
    Poisson GLM family with log link.

    For count data: E[Y|X] = exp(X*beta).
    """

    def __init__(self, link: str = "log"):
        """
        Initialize Poisson family.

        Parameters
        ----------
        link : str, default='log'
            Link function. Currently only 'log' is supported.
        """
        if link != "log":
            raise ValueError(f"Poisson family only supports 'log' link, got {link}")
        self.link = link
        self.name = "poisson"

    def mean(self, eta: ArrayLike) -> ArrayLike:
        """Log link: exp(eta)."""
        return lf.log_mean(eta)

    def variance(self, eta: ArrayLike) -> ArrayLike:
        """Variance: mu = exp(eta)."""
        return lf.log_mean_derivative(eta)

    def log_partition(self, eta: ArrayLike) -> ArrayLike:
        """Cumulant function: exp(eta)."""
        return lf.log_partition_poisson(eta)

    def __repr__(self) -> str:
        return f"PoissonFamily(link='{self.link}')"


def get_family(family_name: str) -> GLMFamily:
    """
    Get GLM family instance by name.

    Parameters
    ----------
    family_name : str
        Name of GLM family: 'binomial', 'gaussian', or 'poisson'.

    Returns
    -------
    family : GLMFamily
        Instance of requested family.

    Raises
    ------
    ValueError
        If family_name is not recognized.
    """
    families = {
        "binomial": BinomialFamily(),
        "gaussian": GaussianFamily(),
        "poisson": PoissonFamily(),
    }

    if family_name.lower() not in families:
        raise ValueError(f"Unknown family: {family_name}. Choose from {list(families.keys())}")

    return families[family_name.lower()]
