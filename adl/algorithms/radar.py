"""RADAR algorithm for online lasso estimation."""

import numpy as np
from typing import Tuple, Union, Callable
from scipy import sparse

ArrayLike = Union[np.ndarray, np.matrix]


def glm_RADAR(
    mu: np.ndarray,
    theta: np.ndarray,
    X_batch: np.ndarray,
    y_batch: np.ndarray,
    beta_bar: np.ndarray,
    eta: float,
    lam: float,
    R: float,
    mean_func: Callable,
    var_func: Callable,           # unused: original glm_RADAR only needs mean_func
    penalty_grad: Callable,
    p_coeff: float = 2.0,         # unused: q1 (Hölder conjugate) is derived from q_coeff
    q_coeff: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    One step of RADAR algorithm for GLM objective with L1 penalty.

    Parameters
    ----------
    mu : np.ndarray
        Dual averaging accumulator (gradient sum), shape (p, 1).
    theta : np.ndarray
        Current parameter estimate, shape (p, 1).
    X_batch : np.ndarray
        Single batch of features, shape (1, p) or (p,).
    y_batch : np.ndarray
        Single batch of responses, shape (1,) or scalar.
    beta_bar : np.ndarray
        Current epoch initialization, shape (p, 1).
    eta : float
        Step size for this iteration.
    lam : float
        L1 regularization parameter (scaled).
    R : float
        Current radius constraint.
    mean_func : Callable
        GLM mean function mu(eta).
    var_func : Callable
        GLM variance function v(eta).
    penalty_grad : Callable
        Penalty gradient (L1 sign or SCAD gradient).
    p_coeff : float, default=2.0
        Dual averaging p coefficient.
    q_coeff : float, default=2.0
        Dual averaging q coefficient.

    Returns
    -------
    mu_new : np.ndarray
        Updated dual averaging accumulator.
    theta_new : np.ndarray
        Updated parameter estimate.
    """
    # Reshape inputs for consistency
    # Handle sparse matrices: convert to dense for computation
    if sparse.issparse(X_batch):
        X_batch = X_batch.toarray()
    else:
        X_batch = np.asarray(X_batch).reshape(1, -1) if X_batch.ndim == 1 else np.asarray(X_batch)
    y_batch = np.asarray(y_batch).reshape(1, 1)
    p = X_batch.shape[1]

    # Compute linear predictor at current iterate theta (matches original paper)
    eta_pred = (X_batch @ theta).item()

    # Compute gradient: X^T * (mean(eta_pred) - y)
    mean_val = mean_func(eta_pred)
    residual = mean_val - y_batch.item()
    grad = X_batch.T * residual

    # Update dual averaging accumulator
    mu = mu + grad + penalty_grad(theta, lam)

    # Compute Hölder conjugate pair: q2 = 2*log(p), q1 = q2/(q2-1)
    # (matches original radar.py: q2 = 2*log(d), q1 = q2/(q2-1))
    q2_actual = q_coeff * np.log(p)              # q-norm order
    q1_actual = q2_actual / (q2_actual - 1)      # Hölder conjugate
    q_inv = 1.0 / q2_actual

    mu_q_norm = np.power(np.sum(np.power(np.abs(mu), q2_actual)), q_inv)

    # Proximal step with radius constraint
    xi = np.maximum((eta * mu_q_norm * R * (q1_actual - 1)) - 1.0, 0.0)

    # Update theta using proximal operation
    denominator = xi + 1.0
    numerator = (
        np.power(mu_q_norm, 2 - q2_actual)
        * R
        * R
        * eta
        * (q1_actual - 1)
        * np.power(np.abs(mu), q2_actual - 1)
        * np.sign(mu)
    )
    theta_new = beta_bar - numerator / denominator

    return mu, theta_new


def adaptive_RADAR(
    mu: np.ndarray,
    theta: np.ndarray,
    X_minus: Union[np.ndarray, "sparse.csr_matrix"],
    y_feature: np.ndarray,
    beta_bar: np.ndarray,
    eta: float,
    lam: float,
    R: float,
    penalty_grad: Callable,
    var_term: float,
    p_coeff: float = 2.0,         # unused: q1 (Hölder conjugate) is derived from q_coeff
    q_coeff: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    One step of Adaptive RADAR for nodewise lasso (per-coordinate regression).

    Used to estimate high-dimensional precision matrix component (gamma in the paper).
    Supports both dense and sparse feature matrices for efficiency.

    Parameters
    ----------
    mu : np.ndarray
        Dual averaging accumulator, shape (p-1, 1).
    theta : np.ndarray
        Current nodewise regression estimate, shape (p-1, 1).
    X_minus : Union[np.ndarray, sparse.csr_matrix]
        Features with endpoint column removed, shape (1, p-1).
        Can be sparse for efficiency with high-dimensional data.
    y_feature : np.ndarray
        Single endpoint feature, shape (1, 1) or scalar.
    beta_bar : np.ndarray
        Current main regression estimate (for reference), shape (p-1, 1).
    eta : float
        Step size for this iteration.
    lam : float
        L1 regularization parameter (scaled).
    R : float
        Current radius constraint.
    penalty_grad : Callable
        Penalty gradient function.
    var_term : float
        Variance term for variance weighting.
    p_coeff : float, default=2.0
        Dual averaging p coefficient.
    q_coeff : float, default=2.0
        Dual averaging q coefficient.

    Returns
    -------
    mu_new : np.ndarray
        Updated dual averaging accumulator.
    theta_new : np.ndarray
        Updated nodewise regression estimate.
    """
    # Reshape inputs for consistency
    is_sparse = sparse.issparse(X_minus)
    if is_sparse:
        p = X_minus.shape[1]
    else:
        X_minus = np.asarray(X_minus).reshape(1, -1) if np.asarray(X_minus).ndim == 1 else np.asarray(X_minus)
        p = X_minus.shape[1]

    y_feature = np.asarray(y_feature).reshape(1, 1)

    # For nodewise lasso, dimension check
    if X_minus.shape[1] != theta.shape[0]:
        # Handle sparse case: endpoint column must be removed properly
        # The expected behavior in OnlineADL is that X_minus has the same p as theta
        pass

    # Nodewise lasso gradient: X^T @ (X @ theta - y) * var_term
    if is_sparse:
        # Avoid dimension mismatch if X_minus wasn't sliced properly
        residual = (X_minus @ theta - y_feature).item()
        grad = X_minus.T.multiply(residual * var_term)  # Sparse multiplication
    else:
        residual = (X_minus @ theta - y_feature).item()
        grad = X_minus.T * residual * var_term

    # Update dual averaging accumulator
    mu_update = penalty_grad(theta, lam)
    if is_sparse:
        # Convert sparse grad to dense for accumulator if needed
        grad = grad.toarray().reshape(-1, 1) if sparse.issparse(grad) else grad
        mu = mu + grad + mu_update
    else:
        mu = mu + grad + mu_update

    # Compute q-norm of accumulator for proximal step
    # Compute Hölder conjugate pair: q2 = 2*log(p), q1 = q2/(q2-1)
    # (matches original radar.py; uses log(p) not log(p+1) for consistency with glm_RADAR)
    q2_actual = q_coeff * np.log(p)              # q-norm order
    q1_actual = q2_actual / (q2_actual - 1)      # Hölder conjugate
    q_inv = 1.0 / q2_actual

    mu_q_norm = np.power(np.sum(np.power(np.abs(mu), q2_actual)), q_inv)

    # Proximal step with radius constraint
    xi = np.maximum((eta * mu_q_norm * R * (q1_actual - 1)) - 1.0, 0.0)

    # Update theta using proximal operation
    denominator = xi + 1.0

    # Add epsilon to prevent divide-by-zero with very small mu_q_norm
    eps = 1e-16
    mu_q_norm_safe = np.maximum(mu_q_norm, eps)

    numerator = (
        np.power(mu_q_norm_safe, 2 - q2_actual)
        * R
        * R
        * eta
        * (q1_actual - 1)
        * np.power(np.abs(mu), q2_actual - 1)
        * np.sign(mu)
    )
    theta_new = beta_bar - numerator / denominator

    return mu, theta_new
