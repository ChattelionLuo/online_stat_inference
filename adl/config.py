"""Configuration and hyperparameter defaults for ADL."""

import numpy as np
from typing import Tuple


class ADLConfig:
    """Configuration class for ADL hyperparameters."""

    # RADAR epoch configuration
    RADAR_EPOCH_MULTIPLIER = 4  # T1 = 4 * ceil(log(p))
    RADAR_EPOCH_GROWTH = 2.0  # T_{k+1} = growth_rate * T_k

    # Initial radius configuration
    DEFAULT_RADIUS_MAIN = 1.2  # Multiple of ||beta*||_1
    DEFAULT_RADIUS_NODEWISE = 1.0

    # Learning rate configuration
    DEFAULT_LEARNING_RATE = 10.0
    LEARNING_RATE_GROWTH = 2.0  # alpha_{k+1} = growth * alpha_k

    # Regularization parameters
    DEFAULT_LAMBDA_RANGE = np.logspace(-4, -2, 5, base=10)
    LAMBDA_DECAY = np.sqrt(2)

    # Dual averaging parameters
    DUAL_AVERAGING_P_COEFFICIENT = 2.0
    DUAL_AVERAGING_Q_COEFFICIENT = 2.0

    # Convergence and training
    MIN_EPOCHS_FOR_INFERENCE = 3  # Minimum epochs before inference
    Z_SCORE_95_PERCENT = 1.96  # For 95% confidence intervals
    Z_SCORE_99_PERCENT = 2.576  # For 99% confidence intervals

    @staticmethod
    def get_default_epoch_schedule(p: int, n_samples: int, multiplier: float = 4.0) -> Tuple[list, list]:
        """
        Generate default epoch schedules for RADAR and Adaptive RADAR.

        Parameters
        ----------
        p : int
            Number of features.
        n_samples : int
            Total number of samples.
        multiplier : float, default=4.0
            Multiplier for base epoch length.

        Returns
        -------
        T_list1 : list
            Epoch schedule for RADAR (cumulative timestamps).
        T_list2 : list
            Epoch schedule for Adaptive RADAR (cumulative timestamps).
        """
        base_T = multiplier * int(np.ceil(np.log(p)))
        T_list1 = [0]
        T_list2 = [0]

        cumsum = 0
        for i in range(15):
            T_k = 2**i * base_T
            if cumsum + T_k > n_samples:
                break
            T_list1.append(cumsum + T_k)
            cumsum += T_k

        # Adaptive RADAR uses 2x the base epoch length
        T_list2 = [0] + [2 * (T_list1[i+1] - T_list1[i]) for i in range(len(T_list1) - 1)]

        return T_list1, T_list2

    @staticmethod
    def get_epoch_schedule_direct(p: int, n_samples: int, multiplier: float = 4.0) -> Tuple[list, list]:
        """
        Generate epoch schedules using DIRECT (non-cumulative) style - matches original paper implementation.
        
        This method generates epoch schedules as direct exponential sequences rather than
        cumulative timestamps. Used to match the original adl_trec.py implementation.

        Parameters
        ----------
        p : int
            Number of features.
        n_samples : int
            Total number of samples.
        multiplier : float, default=4.0
            Multiplier for base epoch length (T parameter in original code).

        Returns
        -------
        T_list1 : list
            Epoch schedule for RADAR (direct: [0, base_T, 2*base_T, 4*base_T, ...]).
        T_list2 : list
            Epoch schedule for Adaptive RADAR (direct: [0, base_T+1, 2*base_T+1, 4*base_T+1, ...]).
        """
        base_T = multiplier * int(np.ceil(np.log(p)))
        T_list1 = [0]
        T_list2 = [0]

        for i in range(15):
            T_k = 2**i * base_T
            if T_k > n_samples:
                break
            T_list1.append(T_k)
            T_list2.append(T_k + 1)  # Original implementation: T_list2 = T_list1 + 1

        return T_list1, T_list2
