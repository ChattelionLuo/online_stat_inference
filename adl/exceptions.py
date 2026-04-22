"""Custom exception classes for ADL package."""


class ADLError(Exception):
    """Base exception class for ADL package."""

    pass


class InputValidationError(ADLError):
    """Raised when input validation fails."""

    pass


class DataShapeError(InputValidationError):
    """Raised when data has incompatible shape."""

    pass


class NotFittedError(ADLError):
    """Raised when attempting to use unfitted estimator."""

    pass


class HyperparameterError(ADLError):
    """Raised when hyperparameters are invalid."""

    pass
