"""Project-specific exceptions with actionable messages."""


class ConfigurationError(ValueError):
    """Raised when an experiment configuration is invalid."""


class DataValidationError(ValueError):
    """Raised when input observations violate the pilot data contract."""


class PraxisUnavailableError(RuntimeError):
    """Raised when the optional PRAXIS dependency is unavailable or incompatible."""

