"""Narrow artifact readers; optional harness dependencies are imported lazily."""


class AdapterError(ValueError):
    """Unsupported schema, missing optional dependency, or incompatible artifacts."""
