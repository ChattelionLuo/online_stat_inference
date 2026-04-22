"""Regularization penalties (L1, SCAD, MCP)."""

import numpy as np
from typing import Union, Callable

ArrayLike = Union[np.ndarray, float]


def l1_penalty(coef: ArrayLike, lam: float) -> ArrayLike:
    """
    L1 penalty: lam * ||coef||_1.

    Parameters
    ----------
    coef : ArrayLike
        Coefficients.
    lam : float
        Regularization parameter.

    Returns
    -------
    penalty : ArrayLike
        L1 penalty value.
    """
    return lam * np.sum(np.abs(coef))


def l1_gradient(coef: ArrayLike, lam: float) -> ArrayLike:
    """
    L1 subgradient: lam * sign(coef).

    Parameters
    ----------
    coef : ArrayLike
        Coefficients, shape (p, 1).
    lam : float
        Regularization parameter.

    Returns
    -------
    gradient : ArrayLike
        L1 subgradient, same shape as coef.
    """
    return lam * np.sign(coef)


def scad_penalty(coef: ArrayLike, lam: float, gamma: float = 2.7) -> ArrayLike:
    """
    SCAD penalty (Smoothly Clipped Absolute Deviation).

    Parameters
    ----------
    coef : ArrayLike
        Coefficients.
    lam : float
        Regularization parameter.
    gamma : float, default=2.7
        SCAD concavity parameter.

    Returns
    -------
    penalty : ArrayLike
        SCAD penalty value.
    """
    abs_coef = np.abs(coef)

    penalty = np.where(
        abs_coef <= lam,
        lam * abs_coef,
        np.where(
            abs_coef <= gamma * lam,
            -(abs_coef**2 - 2 * gamma * lam * abs_coef + lam**2) / (2 * (gamma - 1)),
            (gamma + 1) * lam**2 / 2,
        ),
    )

    return np.sum(penalty)


def scad_gradient(coef: ArrayLike, lam: float, gamma: float = 2.7) -> ArrayLike:
    """
    SCAD subgradient.

    Parameters
    ----------
    coef : ArrayLike
        Coefficients, shape (p, 1).
    lam : float
        Regularization parameter.
    gamma : float, default=2.7
        SCAD concavity parameter.

    Returns
    -------
    gradient : ArrayLike
        SCAD gradient, same shape as coef.
    """
    abs_coef = np.abs(coef)
    sign_coef = np.sign(coef)

    gradient = np.where(
        abs_coef <= lam,
        lam * sign_coef,
        np.where(
            abs_coef <= gamma * lam,
            -(abs_coef - gamma * lam) * sign_coef / (gamma - 1),
            0,
        ),
    )

    return gradient


def mcp_penalty(coef: ArrayLike, lam: float, gamma: float = 1.0) -> ArrayLike:
    """
    MCP (Minimax Concave Penalty).

    Parameters
    ----------
    coef : ArrayLike
        Coefficients.
    lam : float
        Regularization parameter.
    gamma : float, default=1.0
        MCP concavity parameter.

    Returns
    -------
    penalty : ArrayLike
        MCP penalty value.
    """
    abs_coef = np.abs(coef)
    threshold = gamma * lam

    penalty = np.where(
        abs_coef <= threshold,
        lam * abs_coef - abs_coef**2 / (2 * gamma),
        threshold**2 / 2,
    )

    return np.sum(penalty)


def mcp_gradient(coef: ArrayLike, lam: float, gamma: float = 1.0) -> ArrayLike:
    """
    MCP subgradient.

    Parameters
    ----------
    coef : ArrayLike
        Coefficients, shape (p, 1).
    lam : float
        Regularization parameter.
    gamma : float, default=1.0
        MCP concavity parameter.

    Returns
    -------
    gradient : ArrayLike
        MCP gradient, same shape as coef.
    """
    abs_coef = np.abs(coef)
    sign_coef = np.sign(coef)
    threshold = gamma * lam

    gradient = np.where(
        abs_coef <= threshold,
        (lam - abs_coef / gamma) * sign_coef,
        0,
    )

    return gradient


def get_penalty_gradient(penalty_type: str, **kwargs) -> Callable:
    """
    Get penalty gradient function by name.

    Parameters
    ----------
    penalty_type : str
        Penalty type: 'l1', 'scad', or 'mcp'.
    **kwargs
        Additional arguments (e.g., gamma for SCAD/MCP).

    Returns
    -------
    gradient_func : Callable
        Penalty gradient function.
    """
    if penalty_type.lower() == "l1":
        return lambda coef, lam: l1_gradient(coef, lam)
    elif penalty_type.lower() == "scad":
        gamma = kwargs.get("gamma", 2.7)
        return lambda coef, lam: scad_gradient(coef, lam, gamma)
    elif penalty_type.lower() == "mcp":
        gamma = kwargs.get("gamma", 1.0)
        return lambda coef, lam: mcp_gradient(coef, lam, gamma)
    else:
        raise ValueError(f"Unknown penalty: {penalty_type}")
