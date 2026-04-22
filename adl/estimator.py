"""Main OnlineADL estimator class."""

import numpy as np
from typing import Optional, Union, List, Tuple, Dict
from scipy import stats, sparse
import warnings
import os

from .exceptions import NotFittedError, InputValidationError, DataShapeError
from .glm.families import get_family, GLMFamily
from .algorithms.radar import glm_RADAR, adaptive_RADAR
from .regularizers.penalties import get_penalty_gradient
from .utils.validation import check_X_y, check_X, check_n_features_in
from .utils.sparse import is_sparse, to_csr, row_slice, column_drop, get_n_features
from .config import ADLConfig

ArrayLike = Union[np.ndarray, sparse.spmatrix]


class OnlineADL:
    """
    Adaptive Debiased Lasso for online statistical inference in high-dimensional GLMs.

    Implements one-pass streaming algorithm for confidence interval estimation
    in generalized linear models where data arrives sequentially.

    Parameters
    ----------
    family : str, default='binomial'
        GLM family: 'binomial', 'gaussian', or 'poisson'.
    n_features : int, optional
        Number of features. Required if not provided in first partial_fit call.
    learning_rate : float, default=10.0
        Base learning rate for RADAR algorithm.
    radius_main : float, default=1.2
        Radius constraint for main RADAR (units of ||beta*||_1).
    radius_nodewise : float, default=1.0
        Radius constraint for adaptive RADAR.
    regularization_params : Union[float, List[float]], optional
        L1 penalty parameters for cross-validation.
        If None, uses default range from ADLConfig.
    endpoint_indices : Union[List[int], np.ndarray], optional
        Indices of features to estimate confidence intervals for.
        If None and n_endpoints provided, uses first n_endpoints features.
        If both None, uses first 10 features by default.
    n_endpoints : int, optional
        Number of features to estimate confidence intervals for (ignored if
        endpoint_indices is provided). If None, will estimate up to 10 features.
    min_epochs_for_inference : int, default=3
        Minimum epochs before confidence intervals become available.
    penalty : str, default='l1'
        Penalty type: 'l1', 'scad', or 'mcp'.
    penalty_gamma : float, default=2.7
        Concavity parameter for SCAD/MCP penalties.
    radar_epoch_multiplier : float, default=4.0
        Multiplier for RADAR epoch schedule: T1 = multiplier * ceil(log(p)).
        Use larger values (e.g., 10) for more aggressive debiasing in high-dimensional settings.
    epoch_schedule_style : str, default='original'
        Style of epoch schedule: 
        - 'original': Original paper style, non-cumulative exponential schedule (matches adl_trec.py)
        - 'cumulative': Modern style, timestamps as cumulative epoch boundaries
    feature_names : List[str], optional
        Names of features for interpretation.
    random_state : int, optional
        Random seed for reproducibility.
    verbose : bool, default=False
        Print convergence information.
    visualize : bool, default=False
        Enable real-time trajectory visualization during training.
    visualize_every_n_samples : int, default=1000
        Frequency of visualization updates (every N samples processed).
    plot_save_dir : str, optional
        Directory to save plot images. If None, plots are not saved to disk.
    plot_filename : str, optional
        Filename for saved plots (e.g., 'trajectory.png'). If None, defaults to 'trajectory.png'.
    force_dense : bool, default=False
        If True, always use dense algorithm path even if input is sparse.
        If False, automatically detect sparse format and use optimized sparse path.
    random_init : bool, default=False
        If True, initialize dual variables (mu1, theta1, mu2, theta2) with small random values
        instead of zeros. This can improve convergence on real high-dimensional data.
        Uses epsilon*random_uniform where epsilon ≈ 1e-7.
    """

    def __init__(
        self,
        family: str = "binomial",
        n_features: Optional[int] = None,
        learning_rate: float = 10.0,
        radius_main: float = 1.2,
        radius_nodewise: float = 1.0,
        regularization_params: Optional[Union[float, List[float]]] = None,
        endpoint_indices: Optional[Union[List[int], np.ndarray]] = None,
        n_endpoints: Optional[int] = None,
        min_epochs_for_inference: int = 3,
        penalty: str = "l1",
        penalty_gamma: float = 2.7,
        radar_epoch_multiplier: float = 4.0,
        epoch_schedule_style: str = "original",
        feature_names: Optional[List[str]] = None,
        random_state: Optional[int] = None,
        verbose: bool = False,
        visualize: bool = False,
        visualize_every_n_samples: int = 50,
        plot_save_dir: Optional[str] = None,
        plot_filename: Optional[str] = None,
        force_dense: bool = False,
        random_init: bool = False,
    ):
        self.family_name = family
        self.n_features = n_features
        self.learning_rate = learning_rate
        self.radius_main = radius_main
        self.radius_nodewise = radius_nodewise
        self.regularization_params = regularization_params
        self.endpoint_indices = endpoint_indices
        self.n_endpoints = n_endpoints
        self.min_epochs_for_inference = min_epochs_for_inference
        self.penalty = penalty
        self.penalty_gamma = penalty_gamma
        self.radar_epoch_multiplier = radar_epoch_multiplier
        self.epoch_schedule_style = epoch_schedule_style
        self.feature_names = feature_names
        self.random_state = random_state
        self.verbose = verbose
        self.visualize = visualize
        self.visualize_every_n_samples = visualize_every_n_samples
        self.plot_save_dir = plot_save_dir
        self.plot_filename = plot_filename if plot_filename else "trajectory.png"
        self.force_dense = force_dense
        self.random_init = random_init

        # Initialize GLM family
        self.family_ = get_family(family)
        self.penalty_grad_func_ = get_penalty_gradient(penalty, gamma=penalty_gamma)

        # State variables (initialized in first partial_fit)
        self._fitted = False
        self.n_samples_seen_ = 0
        self.n_features_ = None
        self._use_sparse_ops = False  # Will be set based on input format and force_dense flag
        
        # Pre-generate schedules if n_features is known
        self._schedules_generated = False
        if n_features is not None:
            self._generate_schedules(n_features)

    def _generate_schedules(self, n_features: int) -> None:
        """Generate schedules based on n_features. Called during init or first partial_fit."""
        if self._schedules_generated:
            return
        
        # Generate epoch schedule with configurable style
        if self.epoch_schedule_style == "original":
            # Original paper style (non-cumulative)
            self.T_list1_, self.T_list2_ = ADLConfig.get_epoch_schedule_direct(
                n_features, int(1e6), multiplier=self.radar_epoch_multiplier
            )
        else:
            # Cumulative style
            self.T_list1_, self.T_list2_ = ADLConfig.get_default_epoch_schedule(
                n_features, int(1e6), multiplier=self.radar_epoch_multiplier
            )

        # Generate learning rate schedule: alpha_{k} = base_lr * 2^{k-1}
        n_epochs = len(self.T_list1_) - 1
        self.alpha_schedule_ = [self.learning_rate * (2 ** (k - 1)) for k in range(1, n_epochs + 1)]

        # Generate radius schedules: R_{k} = R_0 / sqrt(2)^k
        sqrt2 = np.sqrt(2)
        self.R1_schedule_ = [self.radius_main / (sqrt2 ** k) for k in range(n_epochs)]
        self.R2_schedule_ = [self.radius_nodewise / (sqrt2 ** k) for k in range(n_epochs)]

        # Regularization parameters
        if self.regularization_params is None:
            self.reg_params_ = ADLConfig.DEFAULT_LAMBDA_RANGE
        elif isinstance(self.regularization_params, (list, np.ndarray)):
            self.reg_params_ = np.asarray(self.regularization_params)
        else:
            self.reg_params_ = np.array([self.regularization_params])
        
        self._schedules_generated = True

    def _initialize(self, n_features: int, X: ArrayLike = None) -> None:
        """Initialize internal state on first data."""
        if self._fitted:
            return

        self.n_features_ = n_features
        
        # Detect data format to optimize operations
        # Use sparse path only if data is sparse AND force_dense is False
        if X is not None:
            self._use_sparse_ops = sparse.issparse(X) and not self.force_dense
        else:
            self._use_sparse_ops = False

        # Determine endpoint indices
        if self.endpoint_indices is not None:
            # User-specified indices
            self.endpoint_indices_ = np.asarray(self.endpoint_indices, dtype=int)
            # Validate indices
            if len(self.endpoint_indices_) == 0:
                raise InputValidationError("endpoint_indices cannot be empty.")
            if np.any(self.endpoint_indices_ < 0) or np.any(self.endpoint_indices_ >= n_features):
                raise InputValidationError(
                    f"All endpoint indices must be in range [0, {n_features-1}]. "
                    f"Got: {self.endpoint_indices_}"
                )
            if len(np.unique(self.endpoint_indices_)) != len(self.endpoint_indices_):
                raise InputValidationError(
                    "endpoint_indices contains duplicates. All indices must be unique."
                )
        else:
            # Default: use first n_endpoints features
            n_to_use = min(self.n_endpoints or 10, n_features)
            self.endpoint_indices_ = np.arange(n_to_use)

        # Generate schedules if not already generated
        self._generate_schedules(n_features)

        # Initialize state variables
        # Use random initialization if requested (helps convergence on real high-dimensional data)
        if self.random_init:
            epsilon = 1e-7
            rng = np.random.RandomState(self.random_state)
            self.mu1_ = epsilon * rng.rand(n_features, 1)
            self.theta1_ = epsilon * rng.rand(n_features, 1)
            self.mu2_ = epsilon * rng.rand(n_features - 1, len(self.endpoint_indices_))
            self.theta2_ = epsilon * rng.rand(n_features - 1, len(self.endpoint_indices_))
        else:
            self.mu1_ = np.zeros((n_features, 1))
            self.theta1_ = np.zeros((n_features, 1))
            self.mu2_ = np.zeros((n_features - 1, len(self.endpoint_indices_)))
            self.theta2_ = np.zeros((n_features - 1, len(self.endpoint_indices_)))
        
        self.theta1_sum_ = np.zeros((n_features, 1))
        self.theta2_sum_ = np.zeros((n_features - 1, len(self.endpoint_indices_)))

        self.beta_estimate_ = np.zeros((n_features, 1))
        self.beta_bar_ = np.zeros((n_features, 1))
        self.beta_tilde_ = np.zeros((n_features, 1))
        self.gamma_bar_ = np.zeros((n_features - 1, len(self.endpoint_indices_)))
        self.gamma_tilde_ = np.zeros((n_features - 1, len(self.endpoint_indices_)))

        # Summary statistics for debiasing
        self.s1_ = np.zeros(len(self.endpoint_indices_))
        self.s2_ = np.zeros((n_features, len(self.endpoint_indices_)))
        self.s3_ = np.zeros(len(self.endpoint_indices_))
        self.s4_ = np.zeros(len(self.endpoint_indices_))
        self.s5_ = np.zeros(len(self.endpoint_indices_))

        self.beta_debiased_ = np.zeros(len(self.endpoint_indices_))
        self.confidence_lower_ = np.full(len(self.endpoint_indices_), np.nan)
        self.confidence_upper_ = np.full(len(self.endpoint_indices_), np.nan)
        self.std_error_ = np.full(len(self.endpoint_indices_), np.nan)

        # Epoch tracking
        self.h1_ = 1
        self.t1_ = 1
        self.h2_ = 1
        self.t2_ = 1
        self.R_current_ = float(self.radius_main)
        self.R_ldp_current_ = float(self.radius_nodewise)

        # Visualization storage (if enabled)
        if self.visualize:
            self.beta_debiased_trajectory_ = []
            self.ci_lower_trajectory_ = []
            self.ci_upper_trajectory_ = []
            self.sample_indices_trajectory_ = []

        self._fitted = True

    def partial_fit(self, X: ArrayLike, y: np.ndarray) -> "OnlineADL":
        """
        Update model with new batch of data.

        Parameters
        ----------
        X : ArrayLike
            Feature matrix, shape (n_samples, n_features).
        y : np.ndarray
            Target vector, shape (n_samples,).

        Returns
        -------
        self : OnlineADL
            Returns self for method chaining.
        """
        X, y = check_X_y(X, y, accept_sparse=True)

        n_features = get_n_features(X)
        n_samples = X.shape[0]

        # Initialize on first call
        if not self._fitted:
            self._initialize(n_features, X)
        else:
            check_n_features_in(n_features, self.n_features_)

        # Process each sample in batch
        # matching the original algorithm.
        for i in range(n_samples):
            X_i = row_slice(X, i)
            y_i = y[i]
            self._update_single(X_i, y_i)
            self.n_samples_seen_ += 1

        # Visualization: plot trajectories at regular intervals
        if self.visualize and self.n_samples_seen_ % self.visualize_every_n_samples == 0:
            self._update_trajectories()
            self._visualize_trajectories()
        
        return self

    def _update_single(self, X_i: np.ndarray, y_i: float) -> None:
        """Update with single sample using format-specific optimizations."""
        # Route to appropriate implementation based on data format
        if self._use_sparse_ops:
            self._update_single_sparse(X_i, y_i)
        else:
            self._update_single_dense(X_i, y_i)

    def _update_single_dense(self, X_i: np.ndarray, y_i: float) -> None:
        """Update with single sample - optimized for DENSE matrices."""
        p = self.n_features_

        # Check for epoch boundaries
        if self.n_samples_seen_ == self.T_list1_[self.h1_]:
            self.t1_ = 1
            self.beta_bar_ = self.beta_tilde_.copy()
            self.theta1_sum_ = np.zeros((p, 1))
            self.mu1_ = np.zeros((p, 1))
            self.theta1_ = self.beta_tilde_.copy()
            self.R_current_ = self.radius_main / (np.sqrt(2) ** self.h1_)
            self.h1_ += 1

        if self.n_samples_seen_ == self.T_list2_[self.h2_]:
            self.t2_ = 1
            self.gamma_bar_ = self.gamma_tilde_.copy()
            self.theta2_sum_ = np.zeros((p - 1, len(self.endpoint_indices_)))
            self.mu2_ = np.zeros((p - 1, len(self.endpoint_indices_)))
            self.theta2_ = self.gamma_tilde_.copy()
            self.R_ldp_current_ = self.radius_nodewise / (np.sqrt(2) ** self.h2_)
            self.h2_ += 1

        # Adaptive step sizes
        eta1 = (self.learning_rate / np.sqrt(self.t1_)) * ((self.radius_main / self.R_current_) ** 2)
        eta2 = (self.learning_rate / np.sqrt(self.t2_)) * ((self.radius_nodewise / self.R_ldp_current_) ** 2)

        # Lambda selection
        lam1_list = [l * (self.R_current_ / self.radius_main) for l in self.reg_params_]
        lam2_list = [l * (self.R_ldp_current_ / self.radius_nodewise) for l in self.reg_params_]

        err_list = []
        for lam in lam1_list:
            mu_cand, theta_cand = glm_RADAR(
                self.mu1_, self.theta1_, X_i, np.array([y_i]),
                self.beta_bar_, eta1, lam, self.R_current_,
                self.family_.mean, self.family_.variance, self.penalty_grad_func_,
            )
            theta_sum_cand = self.theta1_sum_ + theta_cand
            beta_cand = theta_sum_cand / self.t1_
            eta_pred = (X_i @ beta_cand).item()
            nll = self._negative_log_likelihood(y_i, eta_pred)
            err_list.append(nll)

        lam1 = lam1_list[np.argmin(err_list)]
        lam2 = lam2_list[np.argmin(err_list)]

        # RADAR step
        self.mu1_, self.theta1_ = glm_RADAR(
            self.mu1_, self.theta1_, X_i, np.array([y_i]),
            self.beta_bar_, eta1, lam1, self.R_current_,
            self.family_.mean, self.family_.variance, self.penalty_grad_func_,
        )
        self.theta1_sum_ += self.theta1_
        self.beta_tilde_ = self.theta1_sum_ / self.t1_
        self.beta_estimate_ = self.beta_bar_.copy()

        # DENSE PATH: Work directly with numpy arrays (no sparse conversion)
        # X_i is now (1, n_features) - convert to dense if sparse, then flatten to 1D for element access
        X_i_dense = X_i.toarray().ravel() if sparse.issparse(X_i) else X_i.ravel()

        # Compute linear predictor and variance term (shared across endpoints)
        eta_val = (X_i_dense @ self.beta_bar_.ravel()).item()
        var_term = self.family_.variance(eta_val)

        # Adaptive RADAR for nodewise lasso and debiasing
        for k_idx, endpoint_idx in enumerate(self.endpoint_indices_):
            # Remove column endpoint_idx using column_drop
            X_i_minus = column_drop(X_i_dense.reshape(1, -1), endpoint_idx).ravel()
            y_feature = np.array([[X_i_dense[endpoint_idx]]])

            # Adaptive RADAR step for nodewise lasso
            mu_new, theta_new = adaptive_RADAR(
                self.mu2_[:, k_idx:k_idx+1],
                self.theta2_[:, k_idx:k_idx+1],
                X_i_minus.reshape(1, -1),
                y_feature,
                self.gamma_bar_[:, k_idx:k_idx+1],
                eta2,
                lam2,
                self.R_ldp_current_,
                self.penalty_grad_func_,
                var_term,
            )
            self.mu2_[:, k_idx] = mu_new.ravel()
            self.theta2_[:, k_idx] = theta_new.ravel()
            
            # Update accumulated theta
            self.theta2_sum_[:, k_idx] += self.theta2_[:, k_idx]
            self.gamma_tilde_[:, k_idx] = self.theta2_sum_[:, k_idx] / self.t2_

            # Update summary statistics for debiasing
            # Gate accumulation on the same epoch condition as CI (matches original code)
            gamma_k_full = np.insert(self.gamma_bar_[:, k_idx], endpoint_idx, -1)
            pred_residual = self.family_.mean(eta_val) - y_i

            if self.h2_ >= self.min_epochs_for_inference:
                # Scalar inner product
                inner_prod = float(X_i_dense @ gamma_k_full)

                self.s1_[k_idx] += inner_prod * pred_residual
                self.s2_[:, k_idx] += inner_prod * var_term * X_i_dense
                self.s3_[k_idx] += inner_prod * var_term * eta_val
                self.s4_[k_idx] += inner_prod * X_i_dense[endpoint_idx] * var_term
                self.s5_[k_idx] += (inner_prod ** 2) * (pred_residual ** 2)

            # Compute debiased estimate and CI
            if self.h2_ >= self.min_epochs_for_inference:
                self.beta_debiased_[k_idx] = (
                    self.beta_bar_[endpoint_idx, 0]
                    - (self.s1_[k_idx] + (self.s2_[:, k_idx] @ self.beta_bar_).item() - self.s3_[k_idx])
                    / self.s4_[k_idx]
                )
                self.std_error_[k_idx] = np.sqrt(self.s5_[k_idx]) / np.abs(self.s4_[k_idx])
                zscore = stats.norm.ppf(0.975)  # 95% CI
                self.confidence_lower_[k_idx] = self.beta_debiased_[k_idx] - zscore * self.std_error_[k_idx]
                self.confidence_upper_[k_idx] = self.beta_debiased_[k_idx] + zscore * self.std_error_[k_idx]
            
            #print("beta_estimate_[{}]: {:.4f}".format(endpoint_idx, self.beta_estimate_[endpoint_idx, 0]))
            #print("beta_debiased_[{}]: {:.4f}, std_error_[{}]: {:.4f}".format(k_idx, self.beta_debiased_[k_idx], k_idx, self.std_error_[k_idx]))
            #print("confidence_lower_[{}]: {:.4f}, confidence_upper_[{}]: {:.4f}".format( k_idx, self.confidence_lower_[k_idx], k_idx, self.confidence_upper_[k_idx]))

        self.t1_ += 1
        self.t2_ += 1

    def _update_single_sparse(self, X_i: np.ndarray, y_i: float) -> None:
        """Update with single sample - optimized for SPARSE matrices."""
        p = self.n_features_

        # Check for epoch boundaries
        if self.n_samples_seen_ == self.T_list1_[self.h1_]:
            self.t1_ = 1
            self.beta_bar_ = self.beta_tilde_.copy()
            self.theta1_sum_ = np.zeros((p, 1))
            self.mu1_ = np.zeros((p, 1))
            self.theta1_ = self.beta_tilde_.copy()
            self.R_current_ = self.radius_main / (np.sqrt(2) ** self.h1_)
            self.h1_ += 1

        if self.n_samples_seen_ == self.T_list2_[self.h2_]:
            self.t2_ = 1
            self.gamma_bar_ = self.gamma_tilde_.copy()
            self.theta2_sum_ = np.zeros((p - 1, len(self.endpoint_indices_)))
            self.mu2_ = np.zeros((p - 1, len(self.endpoint_indices_)))
            self.theta2_ = self.gamma_tilde_.copy()
            self.R_ldp_current_ = self.radius_nodewise / (np.sqrt(2) ** self.h2_)
            self.h2_ += 1

        # Adaptive step sizes
        eta1 = (self.learning_rate / np.sqrt(self.t1_)) * ((self.radius_main / self.R_current_) ** 2)
        eta2 = (self.learning_rate / np.sqrt(self.t2_)) * ((self.radius_nodewise / self.R_ldp_current_) ** 2)

        # Lambda selection
        lam1_list = [l * (self.R_current_ / self.radius_main) for l in self.reg_params_]
        lam2_list = [l * (self.R_ldp_current_ / self.radius_nodewise) for l in self.reg_params_]

        err_list = []
        for lam in lam1_list:
            mu_cand, theta_cand = glm_RADAR(
                self.mu1_, self.theta1_, X_i, np.array([y_i]),
                self.beta_bar_, eta1, lam, self.R_current_,
                self.family_.mean, self.family_.variance, self.penalty_grad_func_,
            )
            theta_sum_cand = self.theta1_sum_ + theta_cand
            beta_cand = theta_sum_cand / self.t1_
            eta_pred = (X_i @ beta_cand).item()
            nll = self._negative_log_likelihood(y_i, eta_pred)
            err_list.append(nll)

        lam1 = lam1_list[np.argmin(err_list)]
        lam2 = lam2_list[np.argmin(err_list)]

        # RADAR step
        self.mu1_, self.theta1_ = glm_RADAR(
            self.mu1_, self.theta1_, X_i, np.array([y_i]),
            self.beta_bar_, eta1, lam1, self.R_current_,
            self.family_.mean, self.family_.variance, self.penalty_grad_func_,
        )
        self.theta1_sum_ += self.theta1_
        self.beta_tilde_ = self.theta1_sum_ / self.t1_
        self.beta_estimate_ = self.beta_bar_.copy()

        # SPARSE PATH: Keep X_i sparse for efficiency
        X_i_sparse = X_i if sparse.issparse(X_i) else sparse.csr_matrix(X_i)

        # Compute linear predictor and variance term (shared across endpoints)
        eta_val = (X_i_sparse @ self.beta_bar_).item()
        var_term = self.family_.variance(eta_val)
        pred_residual = self.family_.mean(eta_val) - y_i

        # Adaptive RADAR for nodewise lasso and debiasing
        for k_idx, endpoint_idx in enumerate(self.endpoint_indices_):
            # Extract feature value directly from sparse matrix (efficient)
            x_endpoint = X_i_sparse[0, endpoint_idx]

            # Create X_minus by removing the endpoint column efficiently
            mask = np.ones(X_i_sparse.shape[1], dtype=bool)
            mask[endpoint_idx] = False
            X_i_minus = X_i_sparse[:, mask]

            # Adaptive RADAR step for nodewise lasso
            mu_new, theta_new = adaptive_RADAR(
                self.mu2_[:, k_idx:k_idx+1],
                self.theta2_[:, k_idx:k_idx+1],
                X_i_minus,
                np.array([[x_endpoint]]),
                self.gamma_bar_[:, k_idx:k_idx+1],
                eta2,
                lam2,
                self.R_ldp_current_,
                self.penalty_grad_func_,
                var_term,
            )
            self.mu2_[:, k_idx] = mu_new.ravel()
            self.theta2_[:, k_idx] = theta_new.ravel()
        
            # Update accumulated theta
            self.theta2_sum_[:, k_idx] += self.theta2_[:, k_idx]
            self.gamma_tilde_[:, k_idx] = self.theta2_sum_[:, k_idx] / self.t2_

            # Update summary statistics for debiasing (using sparse operations)
            # Gate accumulation on the same epoch condition as CI (matches original code)
            gamma_k_full = np.insert(self.gamma_bar_[:, k_idx], endpoint_idx, -1)

            if self.h2_ >= self.min_epochs_for_inference:
                # Compute inner product efficiently with sparse matrix
                inner_prod = float((X_i_sparse @ gamma_k_full[:, np.newaxis]).item())

                self.s1_[k_idx] += inner_prod * pred_residual

                # For s2_, update only when needed
                if inner_prod != 0 and var_term != 0:
                    s2_sparse = X_i_sparse.multiply(inner_prod * var_term)
                    s2_update = s2_sparse.toarray().ravel()
                    self.s2_[:, k_idx] += s2_update

                self.s3_[k_idx] += inner_prod * var_term * eta_val
                self.s4_[k_idx] += inner_prod * x_endpoint * var_term
                self.s5_[k_idx] += (inner_prod ** 2) * (pred_residual ** 2)

            # Compute debiased estimate and CI
            if self.h2_ >= self.min_epochs_for_inference:
                self.beta_debiased_[k_idx] = (
                    self.beta_bar_[endpoint_idx, 0]
                    - (self.s1_[k_idx] + (self.s2_[:, k_idx] @ self.beta_bar_).item() - self.s3_[k_idx])
                    / self.s4_[k_idx]
                )
                self.std_error_[k_idx] = np.sqrt(self.s5_[k_idx]) / np.abs(self.s4_[k_idx])
                zscore = stats.norm.ppf(0.975)  # 95% CI
                self.confidence_lower_[k_idx] = self.beta_debiased_[k_idx] - zscore * self.std_error_[k_idx]
                self.confidence_upper_[k_idx] = self.beta_debiased_[k_idx] + zscore * self.std_error_[k_idx]
            #print("beta_estimate_[{}]: {:.4f}".format(endpoint_idx, self.beta_estimate_[endpoint_idx, 0]))
            #print("beta_debiased_[{}]: {:.4f}, std_error_[{}]: {:.4f}".format( k_idx, self.beta_debiased_[k_idx], k_idx, self.std_error_[k_idx]))
            #print("confidence_lower_[{}]: {:.4f}, confidence_upper_[{}]: {:.4f}".format( k_idx, self.confidence_lower_[k_idx], k_idx, self.confidence_upper_[k_idx]))
        self.t1_ += 1
        self.t2_ += 1

    def _negative_log_likelihood(self, y: float, eta: float) -> float:
        """Compute negative log-likelihood."""
        log_part = self.family_.log_partition(eta)
        return -(y * eta - log_part)

    def predict(self, X: ArrayLike) -> np.ndarray:
        """
        Predict using the linear model.

        Parameters
        ----------
        X : ArrayLike
            Feature matrix, shape (n_samples, n_features).

        Returns
        -------
        predictions : np.ndarray
            Predicted values, shape (n_samples,).
        """
        if not self._fitted:
            raise NotFittedError("Model must be fitted before prediction.")

        X = check_X(X, accept_sparse=True)
        check_n_features_in(get_n_features(X), self.n_features_)

        # Linear predictor
        eta = X @ self.beta_estimate_

        # Transform according to GLM family
        if self.family_name == "binomial":
            return 1.0 / (1.0 + np.exp(-np.clip(eta.ravel(), -500, 500)))
        elif self.family_name == "poisson":
            return np.exp(np.clip(eta.ravel(), -500, 500))
        else:  # gaussian
            return eta.ravel()

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """
        Predict class probabilities for binomial GLM.

        Parameters
        ----------
        X : ArrayLike
            Feature matrix, shape (n_samples, n_features).

        Returns
        -------
        proba : np.ndarray
            Probability matrix, shape (n_samples, 2).
        """
        if self.family_name != "binomial":
            raise ValueError("predict_proba only available for binomial family.")

        proba_1 = self.predict(X)
        proba_0 = 1 - proba_1
        return np.column_stack([proba_0, proba_1])

    def get_confidence_interval(
        self,
        X: ArrayLike = None,
        feature_indices: Optional[List[int]] = None,
        confidence: float = 0.95,
    ) -> Dict:
        """
        Get confidence intervals for regression coefficients.

        Parameters
        ----------
        X : ArrayLike, optional
            Feature matrix (for validation).
        feature_indices : List[int], optional
            Feature indices to get CIs for.
        confidence : float, default=0.95
            Confidence level.

        Returns
        -------
        ci_dict : Dict
            Dictionary with feature indices as keys and CI info as values.
        """
        if not self._fitted:
            raise NotFittedError("Model must be fitted before getting confidence intervals.")

        if self.h2_ < self.min_epochs_for_inference:
            raise RuntimeError(
                f"Not enough epochs for inference. Current: {self.h2_-1}, "
                f"required: {self.min_epochs_for_inference}."
            )

        # Determine which features to report CIs for
        if feature_indices is None:
            feature_indices = self.endpoint_indices_
        else:
            feature_indices = np.asarray(feature_indices)

        zscore = stats.norm.ppf(1 - (1 - confidence) / 2)

        ci_dict = {}
        for feature_idx in feature_indices:
            if feature_idx in self.endpoint_indices_:
                k_idx = np.where(self.endpoint_indices_ == feature_idx)[0][0]
                if not np.isnan(self.std_error_[k_idx]):
                    ci_dict[feature_idx] = {
                        "lower": self.confidence_lower_[k_idx],
                        "estimate": self.beta_debiased_[k_idx],
                        "upper": self.confidence_upper_[k_idx],
                        "std_error": self.std_error_[k_idx],
                    }

        return ci_dict

    def _update_trajectories(self) -> None:
        """Record current trajectory state for visualization."""
        if not self.visualize or self.h2_ < self.min_epochs_for_inference:
            return

        # Record debiased estimates and CIs for tracked endpoints
        debiased = []
        lower_ci = []
        upper_ci = []

        for i in range(len(self.endpoint_indices_)):
            debiased.append(self.beta_debiased_[i])
            lower_ci.append(self.confidence_lower_[i])
            upper_ci.append(self.confidence_upper_[i])

        self.beta_debiased_trajectory_.append(np.array(debiased))
        self.ci_lower_trajectory_.append(np.array(lower_ci))
        self.ci_upper_trajectory_.append(np.array(upper_ci))
        self.sample_indices_trajectory_.append(self.n_samples_seen_)

    def _visualize_trajectories(self) -> None:
        """Visualize current coefficient trajectories and confidence intervals."""
        if not self.visualize or len(self.beta_debiased_trajectory_) == 0:
            return

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            warnings.warn("matplotlib not found. Visualization disabled.")
            return

        # Close previous figures to avoid clutter
        plt.close('all')

        # Convert trajectories to arrays
        debeta_traj = np.array(self.beta_debiased_trajectory_).T
        ci_lower = np.array(self.ci_lower_trajectory_).T
        ci_upper = np.array(self.ci_upper_trajectory_).T
        sample_indices = np.array(self.sample_indices_trajectory_)

        n_features = len(self.endpoint_indices_)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols  # Ceiling division

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4.5 * n_rows))
        
        # Flatten axes to make iteration easier
        if n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])
        elif n_rows == 1 or n_cols == 1:
            axes = axes.reshape(n_rows, n_cols)
        else:
            axes = axes.reshape(n_rows, n_cols)

        # Plot each feature
        for i in range(n_features):
            row_idx = i // n_cols
            col_idx = i % n_cols
            ax = axes[row_idx, col_idx]
            feat_idx = self.endpoint_indices_[i]
            color = f'C{i}'  # Use different color for each feature

            # Debiased estimate
            valid_idx = ~np.isnan(debeta_traj[i, :])
            ax.plot(sample_indices[valid_idx], debeta_traj[i, valid_idx],
                    linewidth=2.5, color=color)

            # Confidence interval
            ax.fill_between(sample_indices[valid_idx],
                             ci_lower[i, valid_idx], ci_upper[i, valid_idx],
                             alpha=0.25, color=color)

            # Reference line at zero
            ax.axhline(y=0, color='black', linestyle='--', alpha=0.4, linewidth=1)

            ax.set_ylabel('Coefficient', fontsize=10)
            ax.set_xlabel('Sample #', fontsize=9)
            ax.set_title(f'Feature {feat_idx}', fontsize=11, fontweight='bold')
            ax.set_ylim([-3, 3])
            ax.grid(True, alpha=0.3, linestyle=':')

        # Hide unused subplots
        for i in range(n_features, n_rows * n_cols):
            row_idx = i // n_cols
            col_idx = i % n_cols
            axes[row_idx, col_idx].set_visible(False)

        plt.tight_layout()
        
        # Save plot if directory is specified
        if self.plot_save_dir is not None:
            save_path = os.path.join(self.plot_save_dir, self.plot_filename)
            try:
                os.makedirs(self.plot_save_dir, exist_ok=True)
                fig.savefig(save_path, dpi=100, bbox_inches='tight')
                if self.verbose:
                    print(f"Plot saved to: {save_path}")
            except Exception as e:
                warnings.warn(f"Failed to save plot to {save_path}: {e}")
        
        plt.show()

    def print_config(self) -> None:
        """Print detailed algorithm configuration and metadata."""
        print("\n" + "="*80)
        print("ONLINEADL MODEL CONFIGURATION")
        print("="*80)
        
        
        # Hyperparameters
        print("\n[HYPERPARAMETERS]")
        print(f"  Learning rate:             {self.learning_rate}")
        print(f"  Radius main (RADAR):       {self.radius_main}")
        print(f"  Radius nodewise (RADAR):   {self.radius_nodewise}")
        print(f"  Penalty type:              {self.penalty}")
        print(f"  Penalty gamma (SCAD/MCP):  {self.penalty_gamma}")
        print(f"  Min epochs for inference:  {self.min_epochs_for_inference}")
        print(f"  RADAR epoch multiplier:    {self.radar_epoch_multiplier}")
        print(f"  Epoch schedule style:      {self.epoch_schedule_style}")
        if hasattr(self, 'reg_params_'):
            print(f"  Regularization params:     {list(self.reg_params_)}")
        else:
            print(f"  Regularization params:     {self.regularization_params or 'default range'}")
        
        # Visualization settings
        print("\n[VISUALIZATION SETTINGS]")
        print(f"  Visualize:                 {self.visualize}")
        print(f"  Visualize every N samples: {self.visualize_every_n_samples}")
        if hasattr(self, 'beta_debiased_trajectory_') and self._fitted:
            print(f"  Trajectory checkpoints:    {len(self.sample_indices_trajectory_)}")
        
        # Schedule information (only if schedules generated)
        if self._schedules_generated:
            print("\n[EPOCH SCHEDULES]")
            print(f"  T_list1 (Main RADAR):      {list(self.T_list1_)}")
            print(f"  T_list2 (Nodewise RADAR):  {list(self.T_list2_)}")
            if self._fitted:
                print(f"  Current epoch (h1_):       {self.h1_}")
                print(f"  Current epoch (h2_):       {self.h2_}")
            else:
                print(f"  Current epoch (h1_):       1 (not started)")
                print(f"  Current epoch (h2_):       1 (not started)")
            
            print("\n[LEARNING RATE SCHEDULE]")
            alpha_str = ", ".join([f"{a:.6f}" for a in self.alpha_schedule_[:min(5, len(self.alpha_schedule_))]])
            if len(self.alpha_schedule_) > 5:
                alpha_str += ", ..."
            print(f"  Learning rates (first 5):  [{alpha_str}]")
            print(f"  Total epochs:              {len(self.alpha_schedule_)}")
            
            print("\n[RADIUS SCHEDULES]")
            r1_str = ", ".join([f"{r:.6f}" for r in self.R1_schedule_[:min(5, len(self.R1_schedule_))]])
            if len(self.R1_schedule_) > 5:
                r1_str += ", ..."
            print(f"  R1 schedule (first 5):     [{r1_str}]")
            
            r2_str = ", ".join([f"{r:.6f}" for r in self.R2_schedule_[:min(5, len(self.R2_schedule_))]])
            if len(self.R2_schedule_) > 5:
                r2_str += ", ..."
            print(f"  R2 schedule (first 5):     [{r2_str}]")
        else:
            print("\n[SCHEDULES]")
            print("  (Will be generated after first batch - depends on n_features)")
        
        # Current state (only if fitted)
        if self._fitted:
            print("\n[CURRENT STATE]")
            print(f"  Current R (main):          {self.R_current_:.6f}")
            print(f"  Current R (nodewise):      {self.R_ldp_current_:.6f}")
            print(f"  Sample index in epoch:     t1_={self.t1_}, t2_={self.t2_}")
        
        print("\n" + "="*80 + "\n")

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"OnlineADL(family='{self.family_name}', "
            f"n_features={self.n_features_}, "
            f"learning_rate={self.learning_rate})"
        )


