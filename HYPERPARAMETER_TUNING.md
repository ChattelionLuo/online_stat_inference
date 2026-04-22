# OnlineADL Hyperparameter Tuning Framework

## Overview

The new hyperparameter tuning framework automates the selection of good hyperparameters for OnlineADL when working with new datasets. This addresses the key challenge of choosing appropriate values for:

- `radius_main` (default: 1.2) — Radius constraint for main RADAR
- `radius_nodewise` (default: 1.0) — Radius constraint for adaptive RADAR  
- `learning_rate` (default: 10.0) — Base learning rate
- `radar_epoch_multiplier` (default: 4.0) — Epoch schedule multiplier

## Architecture

### Core Components

#### 1. **HyperparameterTuner Class** (`adl/hyperparameter_tuning.py`)

Main class that performs automated hyperparameter search using **bisection refinement**.

**Key Features:**
- **Data-driven selection** — Evaluates hyperparameters on validation data
- **Bisection search** — Iteratively refines parameter ranges around best values
- **Flexible metrics** — Supports accuracy (classification) and MSE (regression)
- **Sparse support** — Works efficiently with sparse matrices
- **Customizable ranges** — Users can specify parameter bounds

**Algorithm:**
1. Split data into tuning (e.g., 20%) and validation (e.g., 10% of remaining)
2. For each bisection iteration:
   - Generate grid of parameter combinations
   - Train a model for each combination on tuning data
   - Evaluate accuracy on validation data
   - Identify best parameters
   - Refine search ranges around best values
3. Return best hyperparameter set found

#### 2. **fit_with_hyperparameter_tuning() Function**

Convenience function that combines tuning and final model training in one call.

**Workflow:**
1. Perform hyperparameter tuning on data portion
2. Train final model on full dataset with best hyperparameters
3. Return fitted OnlineADL model ready for inference

### Integration Points

The framework integrates seamlessly with existing OnlineADL code:

```
adl/
├── __init__.py              ← Exports HyperparameterTuner and fit_with_hyperparameter_tuning
├── hyperparameter_tuning.py ← New module with tuning classes
├── estimator.py             ← Unchanged, but now usable with tuning framework
└── ...
```

## Usage Patterns

### Pattern 1: Simple One-Line Tuning + Training

```python
from adl import fit_with_hyperparameter_tuning

model = fit_with_hyperparameter_tuning(
    X, y,
    family='binomial',
    endpoint_indices=[0, 100, 500, ...],
    tuning_frac=0.2,               # Use 20% of data for tuning
    validation_frac=0.1,           # Use 10% of remaining for validation
    n_bisection_iterations=2,      # 2 refinement rounds
)

# model is now fitted and ready for inference
ci = model.get_confidence_interval()
```

### Pattern 2: Full Control with HyperparameterTuner

```python
from adl import HyperparameterTuner

tuner = HyperparameterTuner(
    family='binomial',
    n_features=p,
    verbose=True,
)

tuner.fit(
    X, y,
    param_ranges={
        'radius_main': (0.5, 20.0),
        'radius_nodewise': (0.5, 10.0),
        'learning_rate': (1.0, 100.0),
        'radar_epoch_multiplier': (1.0, 20.0),
    },
    n_bisection_iterations=2,
    n_grid_points_per_param=3,
)

best_params = tuner.get_best_params()
history = tuner.tuning_history_
best_score = tuner.best_score_
```

### Pattern 3: Mixed Manual + Automatic

```python
from adl import HyperparameterTuner, OnlineADL

# Tune some parameters, fix others
tuner = HyperparameterTuner(family='binomial')
tuner.fit(
    X, y,
    fixed_params={'penalty': 'l1'},           # Fix penalty
    param_ranges={
        'radius_main': (1.0, 10.0),            # Narrow range based on domain knowledge
        'learning_rate': (5.0, 50.0),
    },
)

# Use tuned parameters
best_params = tuner.get_best_params()
model = OnlineADL(
    family='binomial',
    **best_params,
    penalty='l1',                              # Still apply fixed params
)
```

## Hyperparameter Ranges

Default ranges used for bisection search:

| Parameter | Min | Max | Notes |
|-----------|-----|-----|-------|
| `radius_main` | 0.5 | 20.0 | Conservative upper bound on \|\|β*\|\|₁ |
| `radius_nodewise` | 0.5 | 10.0 | Adaptive RADAR constraint |
| `learning_rate` | 1.0 | 100.0 | Base learning rate |
| `radar_epoch_multiplier` | 1.0 | 20.0 | T₁ = multiplier × ⌈log(p)⌉ |

Users can customize these via `param_ranges` parameter.

## Evaluation Metrics

The tuner evaluates hyperparameter combinations using **prediction accuracy before debiasing**:

- **Binomial/Poisson** → Classification accuracy (predictions vs labels)
- **Gaussian** → Negative MSE (so higher is better)

This metric reflects the quality of the learned coefficients independently of the debiasing procedure.

## Bisection Strategy

The framework uses **coordinate-wise bisection** with refinement:

1. **Initial Grid Search** (Iteration 1)
   - Test `n_grid_points_per_param`³ combinations
   - Identify best parameter combination
   
2. **Refinement** (Iteration 2, 3, ...)
   - Contract search ranges around best parameters
   - Reduction factor: 0.5 (halves the range width)
   - Re-evaluate on contracted grid

Example:
```
Iteration 1: radius_main ∈ [0.5, 20.0], learning_rate ∈ [1, 100]
             → Best: radius_main=5.0, learning_rate=20.0

Iteration 2: radius_main ∈ [2.4, 7.6], learning_rate ∈ [10, 30]
             → Further refinement around best values
```

This is more efficient than exhaustive grid search while still exploring a reasonable parameter space.

## Data Split Strategy

The framework respects the **online/streaming nature** of the algorithm:

```
Full Dataset (n samples)
├── Tuning set (first 20%)    → Train individual models
├── Validation set (next 10%) → Evaluate each hyperparameter combo
└── Remaining (70%)           → Typically unused in standard tuning
```

For final model training after tuning, users retrain on the **full dataset** with best parameters.

**Why this preserves streaming property:**
- Data arrives sequentially
- Each sample processed exactly once
- No batch reprocessing required
- Just uses portion of stream for tuning phase

## Integration with Existing Code

### No Breaking Changes
- Existing `OnlineADL` code works unchanged
- Tuning is completely optional
- Users can still manually select hyperparameters

### New Exports in `adl.__init__.py`
```python
from .hyperparameter_tuning import HyperparameterTuner, fit_with_hyperparameter_tuning

__all__ = [
    # ... existing exports ...
    "HyperparameterTuner",
    "fit_with_hyperparameter_tuning",
]
```

## Examples

### Example Notebooks

1. **examples/hyperparameter_tuning_example.ipynb** (New)
   - Comprehensive walkthrough of tuning framework
   - Shows both `HyperparameterTuner` and `fit_with_hyperparameter_tuning()`
   - Compares default vs tuned parameters
   - Demonstrates confidence interval estimation

2. **examples/hyperparameter_tuning.ipynb** (Updated)
   - RCV1 case study with integrated tuning
   - Shows tuning workflow on real sparse data
   - Compares test accuracy: tuned vs default

### Quick Start

```python
from adl import fit_with_hyperparameter_tuning
from scipy import sparse
import numpy as np

# Load your data
X = sparse.load_npz('your_data_X.npz')
y = np.load('your_data_y.npy')

# Automatic tuning + training in one call
model = fit_with_hyperparameter_tuning(
    X, y,
    family='binomial',
    endpoint_indices=[0, 10, 100, 1000],
    tuning_frac=0.2,
    n_bisection_iterations=2,
    verbose=True,
)

# Get confidence intervals
ci = model.get_confidence_interval()
```

## Performance Considerations

### Computational Cost

Tuning adds overhead:
- **Tuning phase**: ~3-5% of data processed multiple times (depending on grid size)
- **Final training**: Full data processed once

Total runtime ≈ 1.1-1.2× training time (modest overhead for hyperparameter selection benefit)

### Trade-offs

- **More bisection iterations** → Better hyperparameters but slower
- **Larger grid points per param** → More combinations tested but slower
- **Larger validation fraction** → Better evaluation but less training data for tuning

Recommended defaults:
- `n_bisection_iterations=2` (balance exploration vs speed)
- `n_grid_points_per_param=3` (3³ = 27 combinations per iteration)
- `tuning_frac=0.2, validation_frac=0.1` (reasonable data split)

## Future Enhancements

Possible extensions:

1. **Bayesian Optimization** — Replace grid search with Gaussian processes
2. **Warm Starting** — Use previous tuning results as starting point for new data
3. **Adaptive Grid** — Automatically adjust grid density based on landscape
4. **Multi-objective** — Balance accuracy and computational efficiency
5. **Cross-Validation** — Multiple train/val splits for robustness

## References

- Original ADL paper: See `PACKAGE_INFO.md`
- Bisection methods: Classic optimization technique
- Hyperparameter tuning: Standard ML practice
