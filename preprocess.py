"""Compatibility import path for serialized FraudShield model artifacts.

The training scripts are executed from `src/`, which records preprocessing functions
under the module name `preprocess`. This module preserves that import path while the
application uses the package-based `src.preprocess` implementation.
"""

from src.preprocess import *  # noqa: F403
