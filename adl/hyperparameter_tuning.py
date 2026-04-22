"""Hyperparameter tuning for OnlineADL using bisection and grid search."""

import numpy as np
from typing import Optional, Union, List, Tuple, Dict, Callable
from scipy import sparse
import warnings
from .estimator import OnlineADL
from .utils.validation import check_X_y, check_X
from .utils.sparse import get_n_features


class HyperparameterTuner:
    """
    Hyperparameter tuning for OnlineADL using multivariate bisection search.
    
    This tuner allows automatic selection of good hyperparameter combinations
    for new datasets without manual tuning. It uses a portion of data for
    hyperparameter screening and evaluates based on prediction accuracy
    (before debiasing).
    
    Algorithm: Multivariate Bisection
    - Each iteration: evaluate corner points of the parameter hypercube
    - Identify the best corner point
    - Contract the search space around that corner by bisecting each dimension
    - Repeat to progressively refine the parameter space
    
    This approach efficiently explores the parameter space by focusing on 
    promising regions rather than exhaustive grid search.
    
    Parameters
    ----------
    family : str, default='binomial'
        GLM family: 'binomial', 'gaussian', or 'poisson'.
    n_features : int, optional
        Number of features.
    tuning_frac : float, default=0.2
        Fraction of data to use for hyperparameter tuning (e.g., 0.2 = first 20%).
    validation_frac : float, default=0.1
        Fraction of remaining data after tuning to use for validation (e.g., 0.1 = 10%).
    metric : str, default='auto'
        Evaluation metric: 'accuracy' (binomial/poisson) or 'mse' (gaussian), or 'auto'.
    verbose : bool, default=True
        Print tuning progress and results.
    random_state : int, optional
        Random seed for reproducibility.
    
    Attributes
    ----------
    best_params_ : dict
        Best hyperparameter combination found.
    best_score_ : float
        Best validation score achieved.
    tuning_history_ : list of dict
        History of all evaluated parameter combinations.
    """
    
    def __init__(
        self,
        family: str = "binomial",
        n_features: Optional[int] = None,
        tuning_frac: float = 0.2,
        validation_frac: float = 0.1,
        metric: str = "auto",
        verbose: bool = True,
        random_state: Optional[int] = None,
    ):
        self.family = family
        self.n_features = n_features
        self.tuning_frac = tuning_frac
        self.validation_frac = validation_frac
        self.metric = metric
        self.verbose = verbose
        self.random_state = random_state
        
        # Determine metric
        if metric == "auto":
            if family == "gaussian":
                self.metric_ = "mse"
            else:
                self.metric_ = "accuracy"
        else:
            self.metric_ = metric
        
        # Default parameter ranges (bisection bounds)
        self.param_ranges_ = {
            "radius_main": (0.5, 20.0),
            "radius_nodewise": (0.5, 5.0),
            "learning_rate": (0.1, 10),
            "radar_epoch_multiplier": (1.0, 15.0),
        }
        
        self.best_params_ = None
        self.best_score_ = None
        self.tuning_history_ = []
    
    def fit(
        self,
        X: Union[np.ndarray, sparse.spmatrix],
        y: np.ndarray,
        param_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
        fixed_params: Optional[Dict[str, float]] = None,
        n_bisection_iterations: int = 2,
        n_grid_points_per_param: int = 3,
    ) -> "HyperparameterTuner":
        """
        Perform hyperparameter tuning using multivariate bisection search.
        
        Algorithm: Evaluates corner points of the parameter hypercube, identifies
        the best corner, then bisects each dimension around that corner's values.
        Repeats for n_bisection_iterations, progressively refining the search space.
        
        Parameters
        ----------
        X : array-like or sparse matrix
            Feature matrix, shape (n_samples, n_features).
        y : ndarray
            Target vector, shape (n_samples,).
        param_ranges : dict, optional
            Override default parameter ranges. Keys are parameter names,
            values are tuples (min, max).
        fixed_params : dict, optional
            Parameters to keep fixed (not tune). E.g., {'penalty': 'l1'}.
        n_bisection_iterations : int, default=2
            Number of bisection refinement iterations.
            Each iteration evaluates 2^d corner points (d = number of free parameters).
        n_grid_points_per_param : int, default=3
            Deprecated. Retained for backward compatibility (not used in bisection).
        
        Returns
        -------
        self : HyperparameterTuner
        """
        X, y = check_X_y(X, y, accept_sparse=True)
        
        n_samples = X.shape[0]
        n_tune = max(1, int(np.ceil(n_samples * self.tuning_frac)))
        n_val = max(1, int(np.ceil((n_samples - n_tune) * self.validation_frac)))
        
        # Split data: tune, validate, remaining
        X_tune, y_tune = X[:n_tune], y[:n_tune]
        X_val, y_val = X[n_tune:n_tune + n_val], y[n_tune:n_tune + n_val]
        
        if self.verbose:
            print(f"Hyperparameter Tuning Configuration:")
            print(f"  Family: {self.family}")
            print(f"  Metric: {self.metric_}")
            print(f"  Data split: {n_tune} tune, {n_val} validate")
            print(f"  Bisection iterations: {n_bisection_iterations}")
            print(f"  Grid points per iteration: {n_grid_points_per_param}\n")
        
        # Update ranges if provided
        if param_ranges is not None:
            self.param_ranges_.update(param_ranges)
        
        self.fixed_params_ = fixed_params or {}
        self.best_score_ = -np.inf
        self.tuning_history_ = []
        
        # Iterative multivariate bisection refinement
        ranges = self.param_ranges_.copy()
        
        for iteration in range(n_bisection_iterations):
            if self.verbose:
                print(f"Bisection iteration {iteration + 1}/{n_bisection_iterations}")
            
            # Generate corner points of the parameter hypercube
            corner_params_list = self._generate_corner_points(ranges)
            
            if self.verbose:
                print(f"  Evaluating {len(corner_params_list)} corner points...")
            
            # Evaluate each corner point
            for params in corner_params_list:
                score = self._evaluate_params(
                    params, X_tune, y_tune, X_val, y_val
                )
                self.tuning_history_.append({"params": params, "score": score})
                
                if score > self.best_score_:
                    self.best_score_ = score
                    self.best_params_ = params.copy()
                
                if self.verbose:
                    print(f"    {params}: {self.metric_}={score:.4f}")
            
            # Bisect ranges around best parameters for next iteration
            if iteration < n_bisection_iterations - 1:
                ranges = self._bisect_ranges(ranges, self.best_params_)
                if self.verbose:
                    print(f"  New ranges after bisection: {ranges}\n")
        
        if self.verbose:
            print(f"\nBest hyperparameters found:")
            for k, v in self.best_params_.items():
                print(f"  {k}: {v:.4f}")
            print(f"  Best {self.metric_}: {self.best_score_:.4f}\n")
        
        return self
    
    def _generate_corner_points(
        self, ranges: Dict[str, Tuple[float, float]]
    ) -> List[Dict[str, float]]:
        """
        Generate corner points of the parameter hypercube.
        
        For d parameters, generates 2^d corner points by taking all combinations
        of lower and upper bounds.
        """
        params_to_tune = {
            k: v for k, v in ranges.items() 
            if k not in self.fixed_params_
        }
        
        param_names = list(params_to_tune.keys())
        param_bounds = [params_to_tune[name] for name in param_names]
        
        # Generate all 2^d corners (binary indexing)
        n_dims = len(param_names)
        n_corners = 2 ** n_dims
        
        corners = []
        for corner_idx in range(n_corners):
            corner_dict = {}
            for dim, param_name in enumerate(param_names):
                # Check if this dimension should be at upper (1) or lower (0) bound
                if (corner_idx >> dim) & 1:
                    corner_dict[param_name] = param_bounds[dim][1]  # Upper
                else:
                    corner_dict[param_name] = param_bounds[dim][0]  # Lower
            
            # Add fixed parameters
            corner_dict.update(self.fixed_params_)
            corners.append(corner_dict)
        
        return corners
    
    def _bisect_ranges(
        self,
        ranges: Dict[str, Tuple[float, float]],
        best_params: Dict[str, float],
    ) -> Dict[str, Tuple[float, float]]:
        """
        Bisect parameter ranges around the best point.
        
        For each parameter, find which half of the range contains the best value,
        and set that half as the new range.
        """
        bisected = {}
        for param_name, (lo, hi) in ranges.items():
            if param_name not in self.fixed_params_:
                best_val = best_params.get(param_name, (lo + hi) / 2)
                mid = (lo + hi) / 2
                
                # Choose the half that contains best_val
                if best_val < mid:
                    # Best is in lower half
                    new_lo, new_hi = lo, mid
                else:
                    # Best is in upper half
                    new_lo, new_hi = mid, hi
                
                bisected[param_name] = (new_lo, new_hi)
            else:
                bisected[param_name] = ranges[param_name]
        
        return bisected
    
    def _generate_param_grid(
        self, ranges: Dict[str, Tuple[float, float]], n_points: int
    ) -> List[Dict[str, float]]:
        """Generate grid of parameter combinations (deprecated - kept for compatibility)."""
        params_to_tune = {
            k: v for k, v in ranges.items() 
            if k not in self.fixed_params_
        }
        
        # Create linspace for each parameter
        grid_dicts = [{}]
        for param_name, (lo, hi) in params_to_tune.items():
            values = np.linspace(lo, hi, n_points)
            new_grids = []
            for grid_dict in grid_dicts:
                for val in values:
                    new_dict = grid_dict.copy()
                    new_dict[param_name] = val
                    new_grids.append(new_dict)
            grid_dicts = new_grids
        
        # Add fixed parameters to each grid combination
        for grid_dict in grid_dicts:
            grid_dict.update(self.fixed_params_)
        
        return grid_dicts
    
    def _evaluate_params(
        self,
        params: Dict[str, float],
        X_tune: Union[np.ndarray, sparse.spmatrix],
        y_tune: np.ndarray,
        X_val: Union[np.ndarray, sparse.spmatrix],
        y_val: np.ndarray,
    ) -> float:
        """Train model with given parameters and evaluate on validation set."""
        try:
            # Create and train model
            model = OnlineADL(
                family=self.family,
                n_features=self.n_features or get_n_features(X_tune),
                radius_main=params.get("radius_main", 1.2),
                radius_nodewise=params.get("radius_nodewise", 1.0),
                learning_rate=params.get("learning_rate", 10.0),
                radar_epoch_multiplier=params.get("radar_epoch_multiplier", 4.0),
                **{k: v for k, v in params.items() 
                   if k not in ["radius_main", "radius_nodewise", "learning_rate", "radar_epoch_multiplier"]}
            )
            
            # Online streaming training
            n = X_tune.shape[0]
            for i in range(n):
                Xi = X_tune[i] if sparse.issparse(X_tune) else X_tune[i:i+1]
                model.partial_fit(Xi, y_tune[i:i+1])
            
            # Evaluate
            y_pred = model.predict(X_val)
            
            if self.metric_ == "accuracy":
                # Classification accuracy (for binomial/poisson)
                if self.family == "binomial":
                    y_pred_class = (y_pred > 0.5).astype(int)
                else:
                    y_pred_class = np.round(y_pred).astype(int)
                score = np.mean(y_pred_class == y_val)
            elif self.metric_ == "mse":
                # Mean squared error
                score = -np.mean((y_pred - y_val) ** 2)  # Negative so higher is better
            else:
                raise ValueError(f"Unknown metric: {self.metric_}")
            
            return score
        
        except Exception as e:
            if self.verbose:
                print(f"    WARNING: Parameter evaluation failed: {e}")
            return -np.inf  # Penalize failed evaluations
    
    def get_best_params(self) -> Dict[str, float]:
        """Return best hyperparameters found."""
        if self.best_params_ is None:
            raise ValueError("Tuner must be fitted first.")
        return self.best_params_.copy()


def fit_with_hyperparameter_tuning(
    X: Union[np.ndarray, sparse.spmatrix],
    y: np.ndarray,
    family: str = "binomial",
    endpoint_indices: Optional[Union[List[int], np.ndarray]] = None,
    n_endpoints: Optional[int] = None,
    tuning_frac: float = 0.2,
    validation_frac: float = 0.1,
    param_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    fixed_params: Optional[Dict[str, float]] = None,
    n_bisection_iterations: int = 2,
    n_grid_points_per_param: int = 3,
    n_features: Optional[int] = None,
    verbose: bool = True,
    **estimator_kwargs,
) -> OnlineADL:
    """
    Fit OnlineADL with automatic hyperparameter tuning.
    
    This is a convenience function that performs hyperparameter tuning on a
    portion of the data, then retrains on the full dataset with the best
    hyperparameters for final inference.
    
    Parameters
    ----------
    X : array-like or sparse matrix
        Feature matrix, shape (n_samples, n_features).
    y : ndarray
        Target vector, shape (n_samples,).
    family : str, default='binomial'
        GLM family: 'binomial', 'gaussian', or 'poisson'.
    endpoint_indices : list or array, optional
        Indices of features to estimate confidence intervals for.
    n_endpoints : int, optional
        Number of features to estimate confidence intervals for.
    tuning_frac : float, default=0.2
        Fraction of data to use for hyperparameter tuning.
    validation_frac : float, default=0.1
        Fraction of remaining data to use for validation.
    param_ranges : dict, optional
        Override default parameter ranges.
    fixed_params : dict, optional
        Parameters to keep fixed (not tune).
    n_bisection_iterations : int, default=2
        Number of bisection refinement iterations.
    n_grid_points_per_param : int, default=3
        Number of grid points per parameter per iteration.
    n_features : int, optional
        Number of features.
    verbose : bool, default=True
        Print tuning progress.
    **estimator_kwargs : dict
        Additional arguments to pass to OnlineADL.
    
    Returns
    -------
    model : OnlineADL
        Fitted OnlineADL model with tuned hyperparameters.
    """
    X, y = check_X_y(X, y, accept_sparse=True)
    
    # Perform hyperparameter tuning
    tuner = HyperparameterTuner(
        family=family,
        n_features=n_features or get_n_features(X),
        tuning_frac=tuning_frac,
        validation_frac=validation_frac,
        verbose=verbose,
    )
    
    tuner.fit(
        X, y,
        param_ranges=param_ranges,
        fixed_params=fixed_params,
        n_bisection_iterations=n_bisection_iterations,
        n_grid_points_per_param=n_grid_points_per_param,
    )
    
    best_params = tuner.get_best_params()
    
    # Train final model on full data with best hyperparameters
    if verbose:
        print(f"Training final model with tuned hyperparameters on full data...")
    
    model = OnlineADL(
        family=family,
        n_features=n_features or get_n_features(X),
        endpoint_indices=endpoint_indices,
        n_endpoints=n_endpoints,
        radius_main=best_params.get("radius_main", 1.2),
        radius_nodewise=best_params.get("radius_nodewise", 1.0),
        learning_rate=best_params.get("learning_rate", 10.0),
        radar_epoch_multiplier=best_params.get("radar_epoch_multiplier", 4.0),
        **estimator_kwargs,
    )
    
    # Online streaming fit
    n = X.shape[0]
    for i in range(n):
        if i % max(1, n // 10) == 0 and verbose:
            print(f"  Fitted {i}/{n} samples", end='\r')
        Xi = X[i] if sparse.issparse(X) else X[i:i+1]
        model.partial_fit(Xi, y[i:i+1])
    
    if verbose:
        print(f"  Fitted {n}/{n} samples - Done!")
    
    return model
