"""
Advanced example: Flexible endpoint selection strategies.

This example demonstrates various ways to select which features to estimate
confidence intervals for using the endpoint_indices parameter.
"""

import numpy as np
from adl import OnlineADL
from adl.utils.data import generate_glm_data


def strategy_1_domain_specific():
    """Select features based on domain knowledge."""
    print("="*70)
    print("Strategy 1: Domain-Specific Selection")
    print("="*70)
    
    # Simulate a dataset with named features
    feature_names = [
        'age', 'income', 'credit_score', 'employment_years', 'debt_ratio',
        'payment_history', 'loan_amount', 'interest_rate', 'term_months',
        'marital_status', 'education_level', 'home_ownership'
    ]
    
    # Select features of primary interest for inference
    target_features = ['age', 'income', 'credit_score', 'debt_ratio']
    endpoint_indices = [feature_names.index(f) for f in target_features]
    
    print(f"Dataset features: {feature_names}")
    print(f"Target features: {target_features}")
    print(f"Endpoint indices: {endpoint_indices}\n")
    
    # Generate synthetic data
    X, y, _ = generate_glm_data(
        n_samples=300, 
        p=len(feature_names), 
        k=4,
        family='binomial', 
        random_state=42
    )
    
    # Train model
    model = OnlineADL(
        family='binomial',
        endpoint_indices=endpoint_indices,
        learning_rate=10.0,
        min_epochs_for_inference=1,  # Lower for small example
    )
    
    # Streaming updates
    for i in range(0, len(X), 50):
        model.partial_fit(X[i:i+50], y[i:i+50])
    
    # Get CIs
    ci = model.get_confidence_interval(confidence=0.95)
    
    print(f"Confidence intervals estimated for {len(ci)} features:")
    for idx in sorted(ci.keys()):
        feat_name = feature_names[idx]
        vals = ci[idx]
        print(f"  {feat_name:20s} [{vals['lower']:.4f}, {vals['upper']:.4f}]")


def strategy_2_sparse_selection():
    """Select top sparsity features for inference."""
    print("\n" + "="*70)
    print("Strategy 2: Sparse Selection (High-Dimensional Case)")
    print("="*70)
    
    n_features = 1000
    k = 5  # Number of sparse components
    
    print(f"Number of features: {n_features}")
    print(f"True sparsity: {k} non-zero components")
    
    # Generate high-dimensional data
    X, y, beta_true = generate_glm_data(
        n_samples=500,
        p=n_features,
        k=k,
        family='binomial',
        random_state=42
    )
    
    # Select true non-zero indices
    true_nonzero_idx = np.where(beta_true != 0)[0]
    
    print(f"True non-zero indices: {true_nonzero_idx}\n")
    
    # Train model for sparse features
    model = OnlineADL(
        family='binomial',
        endpoint_indices=true_nonzero_idx,
        learning_rate=10.0,
        min_epochs_for_inference=1,
    )
    
    # Streaming updates
    batch_size = 50
    for i in range(0, len(X), batch_size):
        model.partial_fit(X[i:i+batch_size], y[i:i+batch_size])
    
    # Get CIs for sparse components
    ci = model.get_confidence_interval(confidence=0.95)
    
    print(f"Confidence intervals for {len(ci)} sparse components:")
    for idx in sorted(ci.keys()):
        vals = ci[idx]
        true_val = beta_true[idx]
        ci_contains_true = vals['lower'] <= true_val <= vals['upper']
        marker = "PASS" if ci_contains_true else "FAIL"
        print(f"  Feature {idx:4d}: [{vals['lower']:7.4f}, {vals['upper']:7.4f}]  " +
              f"(true: {true_val:7.4f}) {marker}")


def strategy_3_random_selection():
    """Select random subset for exploratory analysis."""
    print("\n" + "="*70)
    print("Strategy 3: Random Selection (Exploratory Analysis)")
    print("="*70)
    
    n_features = 100
    n_explore = 8  # Randomly explore 8 features
    
    print(f"Total features: {n_features}")
    print(f"Exploratory sample size: {n_explore} features\n")
    
    # Random selection (different seeds give different subsets)
    np.random.seed(42)
    endpoint_indices = np.sort(np.random.choice(n_features, size=n_explore, replace=False))
    
    print(f"Randomly selected features: {endpoint_indices}\n")
    
    # Generate data
    X, y, _ = generate_glm_data(
        n_samples=400,
        p=n_features,
        k=6,
        family='binomial',
        random_state=42
    )
    
    # Train model
    model = OnlineADL(
        family='binomial',
        endpoint_indices=endpoint_indices,
        learning_rate=10.0,
        min_epochs_for_inference=1,
    )
    
    # Streaming updates
    for i in range(0, len(X), 50):
        model.partial_fit(X[i:i+50], y[i:i+50])
    
    # Get CIs
    ci = model.get_confidence_interval(confidence=0.95)
    
    print(f"Exploratory inference results:")
    print(f"{'Feature':<10} {'Estimate':<12} {'95% CI':<25} {'Std Error':<12}")
    print("-" * 60)
    for idx in sorted(ci.keys()):
        vals = ci[idx]
        ci_str = f"[{vals['lower']:.4f}, {vals['upper']:.4f}]"
        print(f"{idx:<10} {vals['estimate']:>11.4f}  {ci_str:<25} {vals['std_error']:>11.4f}")


def strategy_4_priority_ranking():
    """Select features using priority ranking (e.g., correlation with outcome)."""
    print("\n" + "="*70)
    print("Strategy 4: Priority-Based Selection")
    print("="*70)
    
    n_features = 50
    n_select = 5
    
    # Generate data
    X, y, _ = generate_glm_data(
        n_samples=200,
        p=n_features,
        k=5,
        family='binomial',
        random_state=42
    )
    
    # Compute correlations (priority metric)
    correlations = np.abs(np.corrcoef(X.T, y)[:-1, -1])
    
    # Select top features by absolute correlation
    top_indices = np.argsort(-correlations)[:n_select]
    top_indices = np.sort(top_indices)
    
    print(f"Dataset: {X.shape[0]} samples, {n_features} features")
    print(f"Selection criterion: Absolute correlation with outcome\n")
    print(f"Top {n_select} features by correlation:")
    for rank, idx in enumerate(top_indices, 1):
        print(f"  {rank}. Feature {idx:2d}: correlation = {correlations[idx]:.4f}")
    print()
    
    # Train model
    model = OnlineADL(
        family='binomial',
        endpoint_indices=top_indices,
        learning_rate=10.0,
        min_epochs_for_inference=1,
    )
    
    # Streaming updates
    batch_size = 40
    for i in range(0, len(X), batch_size):
        model.partial_fit(X[i:i+batch_size], y[i:i+batch_size])
    
    # Get CIs
    ci = model.get_confidence_interval(confidence=0.95)
    
    print(f"Inference on priority-selected features:")
    for idx in sorted(ci.keys()):
        vals = ci[idx]
        print(f"  Feature {idx:2d}: {vals['estimate']:>8.4f} ± {vals['std_error']:.4f} " +
              f"(95% CI: [{vals['lower']:.4f}, {vals['upper']:.4f}])")


def strategy_5_sequential_refinement():
    """Progressively refine feature selection based on early results."""
    print("\n" + "="*70)
    print("Strategy 5: Sequential Refinement")
    print("="*70)
    
    n_features = 100
    
    # Generate data
    X, y, _ = generate_glm_data(
        n_samples=500,
        p=n_features,
        k=5,
        family='binomial',
        random_state=42
    )
    
    # Phase 1: Initial exploration with random subset
    print("Phase 1: Initial exploration with random 10 features")
    np.random.seed(42)
    phase1_indices = np.sort(np.random.choice(n_features, size=10, replace=False))
    print(f"  Selected features: {phase1_indices}")
    
    model1 = OnlineADL(
        family='binomial', 
        endpoint_indices=phase1_indices,
        min_epochs_for_inference=1,
    )
    for i in range(0, len(X)//2, 50):  # Train on first half
        model1.partial_fit(X[i:i+50], y[i:i+50])
    
    ci1 = model1.get_confidence_interval(confidence=0.95)
    significant = [idx for idx, vals in ci1.items() 
                   if not (vals['lower'] <= 0 <= vals['upper'])]
    
    print(f"  Significant features (CI excludes 0): {sorted(significant)}\n")
    
    # Phase 2: Focus on significant features + adjacent features
    print("Phase 2: Refine selection based on significance")
    phase2_indices = list(set(significant + [s+1 for s in significant]))
    phase2_indices = sorted([idx for idx in phase2_indices if 0 <= idx < n_features])
    print(f"  Selected features: {phase2_indices}")
    
    model2 = OnlineADL(
        family='binomial', 
        endpoint_indices=phase2_indices,
        min_epochs_for_inference=1,
    )
    for i in range(len(X)//2, len(X), 50):  # Train on second half
        model2.partial_fit(X[i:i+50], y[i:i+50])
    
    ci2 = model2.get_confidence_interval(confidence=0.95)
    
    print(f"\nPhase 2 Results:")
    for idx in sorted(ci2.keys()):
        vals = ci2[idx]
        status = "Significant" if not (vals['lower'] <= 0 <= vals['upper']) else "Not significant"
        print(f"  Feature {idx:2d}: {vals['estimate']:>8.4f} " +
              f"[{vals['lower']:7.4f}, {vals['upper']:7.4f}]  ({status})")


if __name__ == '__main__':
    strategy_1_domain_specific()
    strategy_2_sparse_selection()
    strategy_3_random_selection()
    strategy_4_priority_ranking()
    strategy_5_sequential_refinement()
    
    print("\n" + "="*70)
    print("SUCCESS: All strategies demonstrated successfully!")
    print("="*70)
