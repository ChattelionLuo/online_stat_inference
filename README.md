# Adaptive Debiased Lasso (ADL)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Production-ready Python package for **online statistical inference** in high-dimensional generalized linear models (GLMs) with streaming data.

## Overview

ADL implements the Adaptive Debiased Lasso algorithm from:

> **Adaptive Debiased Lasso in High-dimensional Generalized Linear Models with Streaming Data**  
> Han, R., Luo, L., Luo, Y., Lin, Y., & Huang, J. (2024)

This method enables:
- ✅ **One-pass streaming**: Process data once without storing raw data
- ✅ **O(p) memory**: Only store summary statistics, not matrices
- ✅ **High-dimensional**: Handle p >> n scenarios efficiently
- ✅ **Confidence intervals**: Get uncertainty estimates online
- ✅ **GLM support**: Binomial, Gaussian, Poisson families
- ✅ **Sparse matrices**: Native support for ultra-sparse datasets

## Installation

### From source
```bash
git clone https://github.com/yourusername/adl.git
cd adl
pip install -e .
```

## Quick Start

```python
from adl import OnlineADL
from adl.utils.data import generate_glm_data

# Generate data
X, y, beta_true = generate_glm_data(n_samples=500, p=50, k=5, family='binomial')

# Initialize model - Example 1: Default (first 5 features)
model = OnlineADL(family='binomial', n_features=X.shape[1], n_endpoints=5)

# Example 2: Track specific features of interest
model = OnlineADL(
    family='binomial', 
    endpoint_indices=[0, 5, 10, 15, 20]  # Custom feature indices
)

# Stream data in batches
for X_batch, y_batch in batch_iterator(X, y):
    model.partial_fit(X_batch, y_batch)

# Get predictions and CIs
predictions = model.predict(X_test)
ci = model.get_confidence_interval(X_test)
```

## API Reference

### OnlineADL

Main estimator class with sklearn-compatible interface.

**Key Parameters:**
- `family`: 'binomial', 'gaussian', or 'poisson'
- `learning_rate`: Step size for RADAR algorithm (default: 10.0)
- `radius_main`: Radius constraint for main RADAR (default: 1.2)
- `endpoint_indices`: Indices of features to track for confidence intervals.
  - If provided, will estimate CIs for these specific features
  - If None, uses first `n_endpoints` features (default: 10)
  - Supports lists, arrays, or random selection
- `n_endpoints`: Number of features to track if `endpoint_indices` not specified (default: 10)

**Key Methods:**
- `partial_fit(X, y)`: Update model with new batch
- `predict(X)`: Get point predictions
- `predict_proba(X)`: Get probability predictions (binomial only)  
- `get_confidence_interval(X, feature_indices=None, confidence=0.95)`: Get CIs

## Features

### Flexible Feature Selection

The package offers flexible endpoint selection for confidence interval estimation:

```python
# Option 1: Default - first 5 features
model = OnlineADL(family='binomial', n_endpoints=5)

# Option 2: Specific features of interest
model = OnlineADL(family='binomial', endpoint_indices=[0, 5, 10, 15, 20])

# Option 3: Random feature selection
import numpy as np
np.random.seed(42)
random_indices = np.random.choice(p, size=5, replace=False)
model = OnlineADL(family='binomial', endpoint_indices=random_indices)

# Option 4: Domain-specific selection
domain_features = ['age', 'income', 'credit_score']  # Your features of interest
feature_ids = [feature_names.index(f) for f in domain_features]
model = OnlineADL(family='binomial', endpoint_indices=feature_ids)
```

### Additional Features

- **Streaming Algorithm**: Process data in one pass
- **Low Memory**: O(p) space complexity vs O(p²) for alternative methods
- **Sparse Support**: Native support for sparse matrices
- **GLM Families**: Binomial (classification), Gaussian (regression), Poisson (count)
- **Confidence Intervals**: Valid statistical inference on streaming data
- **Production Ready**: Type hints, error handling, comprehensive tests

## Citation

```bibtex
@article{han2024adaptive,
  title={Adaptive Debiased Lasso in High-dimensional Generalized Linear Models with Streaming Data},
  author={Han, Ruijian and Luo, Lan and Luo, Yuanhang and Lin, Yuanyuan and Huang, Jian},
  journal={Biometrika},
  volume={111},
  number={1},
  pages={93--108},
  year={2024}
}
```

## License

MIT License
